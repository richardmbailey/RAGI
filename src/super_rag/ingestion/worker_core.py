"""Contained worker implementation for PDF preflight and reconstruction."""

from __future__ import annotations

import csv
import io
import os
import re
import socket
import struct
import subprocess
import tempfile
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Callable
from contextvars import ContextVar
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlsplit

from super_rag.corpus.canonical import (
    CANONICAL_JSON_VERSION,
    PROJECTION_TEXT_VERSION,
    ContentHash,
    HashDomain,
    canonical_json_bytes,
    hash_content,
    projection_text_bytes,
)
from super_rag.ingestion.components import approved_component
from super_rag.ingestion.contracts import (
    AffineTransform,
    BoundingBox,
    ComponentCandidate,
    CoordinateUnit,
    CoverageStatus,
    DetectedFormat,
    DocumentElement,
    DocumentIR,
    DocumentPage,
    DocumentPreflightRecord,
    DocumentReconstructionRecord,
    ElementType,
    ExtractionAssurance,
    FormulaRecord,
    GeometryStatus,
    ObservationType,
    PageClassification,
    PageGeometry,
    PageSignals,
    ParseObservation,
    ParseRoute,
    PreflightStatus,
    ReadingOrderEdge,
    ReconstructionQualityMetrics,
    ReconstructionQualityStatus,
    ReconstructionSecurityStatus,
    ResourceProbeKind,
    RouteDecision,
    RouteStatus,
    SecurityFinding,
    SecuritySeverity,
    TableCell,
    TableStructure,
    WorkerArtifact,
    WorkerOperation,
    WorkerRequest,
    WorkerResult,
    WorkerStatus,
)
from super_rag.ingestion.heading_scope import apply_heading_scope
from super_rag.ingestion.progress import (
    DocumentPreparationStage,
    DocumentPreparationUnit,
)
from super_rag.ingestion.projection import project_document_ir, validate_projection_round_trip
from super_rag.ingestion.serialization import (
    RECONSTRUCTION_JSON_VERSION,
    reconstruction_json_bytes,
)

_PDF_OBJECT = re.compile(rb"(?<!\S)\d+\s+\d+\s+obj\b")
_OBJECT_STREAM_PATTERN = re.compile(rb"/Obj(?:Stm|#53tm)\b")
_DECLARED_LENGTH = re.compile(rb"/Length\s+(\d{1,12})\b")
_ACTIVE_PATTERNS = {
    "javascript": re.compile(rb"/(?:JavaScript|JS)\b"),
    "launch_action": re.compile(rb"/Launch\b"),
    "rich_media": re.compile(rb"/RichMedia\b"),
    "xfa": re.compile(rb"/XFA\b"),
}
_URI_PATTERN = re.compile(rb"/URI\s*[<(]")
_ACTIVE_EXTERNAL_PATTERNS = {
    "remote_goto": re.compile(rb"/GoToR\b"),
    "submit_form": re.compile(rb"/SubmitForm\b"),
    "import_data": re.compile(rb"/ImportData\b"),
}
_EMBEDDED_PATTERN = re.compile(rb"/(?:EmbeddedFile|Filespec)\b")
_ENCRYPT_PATTERN = re.compile(rb"/Encrypt\b")
_RECURSIVE_CONTAINER_PATTERN = re.compile(rb"/(?:Collection|EmbeddedFiles)\b")
_TRAVERSAL_FILESPEC_PATTERN = re.compile(
    rb"/(?:F|UF)\s*(?:\((?:\.\.[/\\]|[/\\])|<FEFF(?:002E002E|002F|005C))"
)
_BARE_DOI_PATTERN = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", flags=re.IGNORECASE)
_LABELED_HTTP_LINK_PATTERN = re.compile(
    r"[A-Z0-9][A-Z0-9 .,'&()_-]{0,99}[ ]+(https?://\S+)",
    flags=re.IGNORECASE,
)
_BARE_WEB_REFERENCE_PATTERN = re.compile(
    r"(?:www\.)?[A-Z0-9](?:[A-Z0-9.-]{0,251}[A-Z0-9])?\.[A-Z]{2,63}(?:/\S*)?",
    flags=re.IGNORECASE,
)
_EMBEDDED_WEB_REFERENCE_PATTERN = re.compile(
    r"\b(?:www\.)?[A-Z0-9](?:[A-Z0-9.-]{0,251}[A-Z0-9])?\.[A-Z]{2,63}/\S+",
    flags=re.IGNORECASE,
)
_LIKELY_LOCAL_FILE_PATTERN = re.compile(
    r"(?:^|[/\\])[^/\\]+\.(?:pdf|docx?|xlsx?|pptx?|zip|exe|dmg|pkg|app|bin)$",
    flags=re.IGNORECASE,
)
_NON_ACTIVATING_ANNOTATION_LABEL_PATTERN = re.compile(r"[\w][\w .,'&()_-]{1,199}")
_PROHIBITED_ANNOTATION_SCHEMES = frozenset(
    {"data", "file", "javascript", "smb", "vbscript"}
)
_SENSITIVE_PATTERN = re.compile(
    r"(?:\b\d+(?:\.\d+)?\b|\b(?:not|never|must|should|recommend(?:ed|ation)?)\b|"
    r"\b(?:mg|kg|ml|mmol|units?|percent|%)\b|[=±√∑])",
    flags=re.IGNORECASE,
)
_XML_ILLEGAL_CHARACTER = re.compile("[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")
_EAGER_RENDER_PAGE_LIMIT = 100
_MIN_SELECTED_TEXT_CONFIDENCE = 0.85
_remaining_subprocesses: ContextVar[int] = ContextVar("remaining_reconstruction_subprocesses")
_component_cache: ContextVar[dict[str, ComponentCandidate]] = ContextVar(
    "reconstruction_component_cache"
)


class WorkerExecutionError(RuntimeError):
    """Raised when an admitted worker tool fails or exceeds output bounds."""


def _has_trailing_object_stream_marker(payload: bytes) -> bool:
    """Return whether an object-stream marker occurs after the final PDF EOF."""
    final_eof = payload.rfind(b"%%EOF")
    return any(final_eof < match.start() for match in _OBJECT_STREAM_PATTERN.finditer(payload))


WorkerProgressCallback = Callable[
    [DocumentPreparationStage, int, int | None, DocumentPreparationUnit],
    object,
]


def execute_request(
    request: WorkerRequest,
    *,
    job_root: Path,
    progress: WorkerProgressCallback | None = None,
) -> WorkerResult:
    subprocess_token = _remaining_subprocesses.set(request.limits.max_subprocesses)
    component_token = _component_cache.set({})
    try:
        return _execute_request(request, job_root=job_root, progress=progress)
    finally:
        _component_cache.reset(component_token)
        _remaining_subprocesses.reset(subprocess_token)


def _execute_request(
    request: WorkerRequest,
    *,
    job_root: Path,
    progress: WorkerProgressCallback | None,
) -> WorkerResult:
    input_path = _confined(job_root, request.input_relative_path)
    output_directory = _confined(job_root, request.output_relative_path)
    output_directory.mkdir(parents=True, exist_ok=True)
    if request.operation == WorkerOperation.security_probe:
        return _security_probe(request, job_root=job_root)
    if request.operation == WorkerOperation.resource_probe:
        return _resource_probe(request, job_root=job_root, output_directory=output_directory)
    _report_progress(
        progress,
        DocumentPreparationStage.checking_document,
        0,
        None,
        DocumentPreparationUnit.steps,
    )
    preflight, metadata = _preflight(
        request,
        input_path=input_path,
    )
    preflight_artifact = _write_json_artifact(
        output_directory,
        name="preflight",
        filename="preflight.json",
        value=preflight,
    )
    registry_artifact = _write_json_artifact(
        output_directory,
        name="component-registry",
        filename="component-registry.json",
        value=[item.model_dump(mode="json") for item in request.components],
        standard_json=True,
    )
    artifacts: list[WorkerArtifact] = [preflight_artifact, registry_artifact]
    _report_progress(
        progress,
        DocumentPreparationStage.checking_document,
        1,
        1,
        DocumentPreparationUnit.steps,
    )
    if request.operation == WorkerOperation.preflight:
        return WorkerResult(
            run_id=request.run_id,
            operation=request.operation,
            status=(
                WorkerStatus.completed
                if preflight.status == PreflightStatus.passed
                else WorkerStatus.quarantined
            ),
            artifacts=artifacts,
            reason_codes=(
                [] if preflight.status == PreflightStatus.passed else ["preflight_quarantine"]
            ),
        )
    if preflight.status != PreflightStatus.passed:
        reconstruction = _quarantined_reconstruction(
            request,
            preflight,
            preflight_artifact.identity,
            registry_artifact.identity,
        )
        artifacts.append(
            _write_json_artifact(
                output_directory,
                name="reconstruction",
                filename="reconstruction.json",
                value=reconstruction,
            )
        )
        return WorkerResult(
            run_id=request.run_id,
            operation=request.operation,
            status=WorkerStatus.quarantined,
            artifacts=artifacts,
            reason_codes=["preflight_quarantine"],
        )
    _report_progress(
        progress,
        DocumentPreparationStage.reading_pages,
        0,
        preflight.page_count,
        DocumentPreparationUnit.pages,
    )
    return _reconstruct(
        request,
        input_path=input_path,
        output_directory=output_directory,
        preflight=preflight,
        preflight_artifact=preflight_artifact,
        registry_artifact=registry_artifact,
        metadata=metadata,
        progress=progress,
    )


def _preflight(
    request: WorkerRequest,
    *,
    input_path: Path,
) -> tuple[DocumentPreflightRecord, dict[str, Any]]:
    payload = input_path.read_bytes()
    raw_file_hash = hash_content(
        payload,
        domain=HashDomain.raw_bytes,
        canonicalization_version="raw-bytes.v1",
    )
    findings: list[SecurityFinding] = []
    malformed = not payload.startswith(b"%PDF-")
    if malformed:
        findings.append(
            SecurityFinding(
                code="invalid_magic",
                severity=SecuritySeverity.prohibited,
                detail="The file does not start with the PDF magic number.",
            )
        )
    object_count = len(_PDF_OBJECT.findall(payload))
    if _has_trailing_object_stream_marker(payload):
        findings.append(
            SecurityFinding(
                code="compressed_object_stream_unsupported",
                severity=SecuritySeverity.prohibited,
                detail=(
                    "An object-stream marker occurs after the final PDF end marker; "
                    "trailing content cannot be admitted as part of the bounded object graph."
                ),
            )
        )
    embedded_count = len(_EMBEDDED_PATTERN.findall(payload))
    if embedded_count:
        findings.append(
            SecurityFinding(
                code="embedded_files",
                severity=SecuritySeverity.prohibited,
                detail=f"Detected {embedded_count} embedded-file or file-spec markers.",
            )
        )
    if _RECURSIVE_CONTAINER_PATTERN.search(payload) and embedded_count:
        findings.append(
            SecurityFinding(
                code="recursive_container",
                severity=SecuritySeverity.prohibited,
                detail="A PDF collection or embedded-files tree creates prohibited recursion.",
            )
        )
    if _TRAVERSAL_FILESPEC_PATTERN.search(payload):
        findings.append(
            SecurityFinding(
                code="path_traversal_filespec",
                severity=SecuritySeverity.prohibited,
                detail="An embedded file specification contains an absolute or parent path.",
            )
        )
    active_count = 0
    for code, pattern in _ACTIVE_PATTERNS.items():
        count = len(pattern.findall(payload))
        if count:
            raw_javascript = code == "javascript"
            if not raw_javascript:
                active_count += count
            findings.append(
                SecurityFinding(
                    code=("javascript_raw_marker" if raw_javascript else code),
                    severity=(
                        SecuritySeverity.warning
                        if raw_javascript
                        else SecuritySeverity.prohibited
                    ),
                    detail=(
                        f"Detected {count} raw JavaScript marker(s); structural inspection "
                        "must resolve whether the PDF object graph contains executable code."
                        if raw_javascript
                        else f"Detected {count} prohibited active-content marker(s)."
                    ),
                )
            )
    uri_marker_count = len(_URI_PATTERN.findall(payload))
    active_external_count = 0
    if uri_marker_count and not request.allow_http_link_annotations:
        findings.append(
            SecurityFinding(
                code="uri_action",
                severity=SecuritySeverity.prohibited,
                detail=f"Detected {uri_marker_count} external URI action marker(s).",
            )
        )
    for code, pattern in _ACTIVE_EXTERNAL_PATTERNS.items():
        count = len(pattern.findall(payload))
        active_external_count += count
        if count:
            findings.append(
                SecurityFinding(
                    code=code,
                    severity=SecuritySeverity.prohibited,
                    detail=f"Detected {count} prohibited external-resource marker(s).",
                )
            )
    external_count = uri_marker_count + active_external_count
    declared_lengths = [int(item) for item in _DECLARED_LENGTH.findall(payload)]
    estimated_ratio = max(sum(declared_lengths), len(payload)) / max(len(payload), 1)
    raw_encrypted = bool(_ENCRYPT_PATTERN.search(payload))
    if raw_encrypted:
        findings.append(
            SecurityFinding(
                code="encrypted_pdf",
                severity=SecuritySeverity.prohibited,
                detail="Encrypted PDFs require an explicit separate policy and are quarantined.",
            )
        )
    if len(payload) > request.limits.max_file_bytes:
        findings.append(
            SecurityFinding(
                code="file_size_limit",
                severity=SecuritySeverity.prohibited,
                detail="The source exceeds the configured file-size limit.",
            )
        )
    if object_count > request.limits.max_objects:
        findings.append(
            SecurityFinding(
                code="object_count_limit",
                severity=SecuritySeverity.prohibited,
                detail="The source exceeds the configured object-count limit.",
            )
        )
    if estimated_ratio > request.limits.max_decompression_ratio:
        findings.append(
            SecurityFinding(
                code="decompression_ratio_limit",
                severity=SecuritySeverity.prohibited,
                detail="Declared stream sizes exceed the configured expansion-ratio limit.",
            )
        )
    if any(item.severity == SecuritySeverity.prohibited for item in findings):
        return (
            DocumentPreflightRecord(
                preflight_id=f"preflight:{raw_file_hash.digest.removeprefix('sha256:')[:24]}",
                run_id=request.run_id,
                raw_file_hash=raw_file_hash,
                detected_format=DetectedFormat.pdf,
                byte_size=len(payload),
                limits=request.limits,
                page_count=0,
                object_count=object_count,
                encrypted=raw_encrypted,
                embedded_file_count=embedded_count,
                active_content_count=active_count,
                external_reference_count=external_count,
                malformed=malformed,
                status=PreflightStatus.quarantined,
                findings=findings,
            ),
            {},
        )
    pdfinfo = _worker_component(request.components, "poppler-pdfinfo")
    info_result = _run_tool(
        pdfinfo,
        ["-box", str(input_path)],
        timeout=min(request.limits.max_wall_seconds, 30),
        max_output_bytes=min(request.limits.max_output_bytes, 4_000_000),
        allow_nonzero=True,
    )
    metadata = _parse_pdfinfo(_stdout_text(info_result))
    discovered_pages = int(metadata.get("page_count", 0))
    if info_result.returncode == 0 and 0 < discovered_pages <= request.limits.max_pages:
        detailed_info = _run_tool(
            pdfinfo,
            ["-f", "1", "-l", str(discovered_pages), "-box", str(input_path)],
            timeout=min(request.limits.max_wall_seconds, 30),
            max_output_bytes=min(request.limits.max_output_bytes, 8_000_000),
            allow_nonzero=True,
        )
        if detailed_info.returncode == 0:
            metadata = _parse_pdfinfo(_stdout_text(detailed_info))
    if info_result.returncode != 0:
        malformed = True
        findings.append(
            SecurityFinding(
                code="pdfinfo_failure",
                severity=SecuritySeverity.prohibited,
                detail=_bounded_message(info_result.stdout),
            )
        )
    javascript_result = _run_tool(
        pdfinfo,
        ["-js", str(input_path)],
        timeout=min(request.limits.max_wall_seconds, 30),
        max_output_bytes=min(request.limits.max_output_bytes, 4_000_000),
        allow_nonzero=True,
    )
    structural_javascript = javascript_result.returncode == 0 and bool(
        javascript_result.stdout.strip()
    )
    if structural_javascript:
        active_count = max(active_count, 1)
        findings.append(
            SecurityFinding(
                code="javascript_structural",
                severity=SecuritySeverity.prohibited,
                detail="Poppler resolved JavaScript from the PDF object graph.",
            )
        )
    url_result = _run_tool(
        pdfinfo,
        ["-url", str(input_path)],
        timeout=min(request.limits.max_wall_seconds, 30),
        max_output_bytes=min(request.limits.max_output_bytes, 4_000_000),
        allow_nonzero=True,
    )
    structural_urls = (
        _parse_pdfinfo_urls(_stdout_text(url_result)) if url_result.returncode == 0 else []
    )
    structural_url_count = len(structural_urls)
    external_count = active_external_count + max(uri_marker_count, structural_url_count)
    links_are_inert = bool(structural_urls) and all(
        _is_inert_link_annotation(url) for url in structural_urls
    )
    if structural_url_count:
        if request.allow_http_link_annotations and links_are_inert:
            only_http_links = all(_is_http_link(url) for url in structural_urls)
            findings.append(
                SecurityFinding(
                    code=(
                        "http_link_annotations"
                        if only_http_links
                        else "inert_link_annotations"
                    ),
                    severity=SecuritySeverity.warning,
                    detail=(
                        f"Poppler resolved {structural_url_count} inert web, email, or DOI link "
                        "annotation(s); the contained worker cannot activate them."
                    ),
                )
            )
        elif not any(item.code == "uri_action" for item in findings):
            findings.append(
                SecurityFinding(
                    code="external_url_structural",
                    severity=SecuritySeverity.prohibited,
                    detail=(f"Poppler resolved {structural_url_count} external URL object(s)."),
                )
            )
    elif request.allow_http_link_annotations and uri_marker_count:
        findings.append(
            SecurityFinding(
                code="unresolved_uri_action",
                severity=SecuritySeverity.prohibited,
                detail=(
                    "A raw URI action was present but Poppler did not resolve it as a "
                    "bounded inert web or email link annotation."
                ),
            )
        )
    detach = _worker_component(request.components, "poppler-pdfdetach")
    detach_result = _run_tool(
        detach,
        ["-list", str(input_path)],
        timeout=min(request.limits.max_wall_seconds, 30),
        max_output_bytes=min(request.limits.max_output_bytes, 4_000_000),
        allow_nonzero=True,
    )
    detach_match = re.search(r"(?m)^\s*(\d+)\s+embedded files?\s*$", _stdout_text(detach_result))
    structural_embedded_count = int(detach_match.group(1)) if detach_match else 0
    if structural_embedded_count and not embedded_count:
        embedded_count = structural_embedded_count
        findings.append(
            SecurityFinding(
                code="embedded_files_structural",
                severity=SecuritySeverity.prohibited,
                detail=(f"Poppler resolved {structural_embedded_count} embedded file(s)."),
            )
        )
    page_count = int(metadata.get("page_count", 0))
    encrypted = bool(metadata.get("encrypted", False))
    if encrypted:
        findings.append(
            SecurityFinding(
                code="encrypted_pdf",
                severity=SecuritySeverity.prohibited,
                detail="Encrypted PDFs require an explicit separate policy and are quarantined.",
            )
        )
    page_sizes: list[tuple[float, float]] = metadata.get("page_sizes", [])
    maximum_width = max((item[0] for item in page_sizes), default=None)
    maximum_height = max((item[1] for item in page_sizes), default=None)
    if page_count > request.limits.max_pages:
        findings.append(
            SecurityFinding(
                code="page_count_limit",
                severity=SecuritySeverity.prohibited,
                detail="The source exceeds the configured page-count limit.",
            )
        )
    if (maximum_width is not None and maximum_width > request.limits.max_page_dimension_points) or (
        maximum_height is not None and maximum_height > request.limits.max_page_dimension_points
    ):
        findings.append(
            SecurityFinding(
                code="page_dimension_limit",
                severity=SecuritySeverity.prohibited,
                detail="A page exceeds the configured PDF-point dimension limit.",
            )
        )
    prohibited = any(item.severity == SecuritySeverity.prohibited for item in findings)
    status = PreflightStatus.quarantined if prohibited else PreflightStatus.passed
    return (
        DocumentPreflightRecord(
            preflight_id=f"preflight:{raw_file_hash.digest.removeprefix('sha256:')[:24]}",
            run_id=request.run_id,
            raw_file_hash=raw_file_hash,
            detected_format=DetectedFormat.pdf,
            byte_size=len(payload),
            limits=request.limits,
            page_count=page_count,
            object_count=object_count,
            maximum_page_width=maximum_width,
            maximum_page_height=maximum_height,
            estimated_decompression_ratio=estimated_ratio,
            encrypted=encrypted,
            embedded_file_count=embedded_count,
            active_content_count=active_count,
            external_reference_count=external_count,
            malformed=malformed,
            status=status,
            findings=findings,
        ),
        metadata,
    )


def _reconstruct(
    request: WorkerRequest,
    *,
    input_path: Path,
    output_directory: Path,
    preflight: DocumentPreflightRecord,
    preflight_artifact: WorkerArtifact,
    registry_artifact: WorkerArtifact,
    metadata: dict[str, Any],
    progress: WorkerProgressCallback | None,
) -> WorkerResult:
    text_component = _worker_component(request.components, "poppler-pdftotext")
    images_component = _worker_component(request.components, "poppler-pdfimages")
    bbox_result = _run_tool(
        text_component,
        ["-bbox-layout", "-enc", "UTF-8", str(input_path), "-"],
        timeout=min(request.limits.max_wall_seconds, 60),
        max_output_bytes=request.limits.max_output_bytes,
    )
    if b"<!ENTITY" in bbox_result.stdout:
        raise WorkerExecutionError("parser output contains a prohibited XML entity declaration")
    native_pages = _parse_bbox_layout(_stdout_text(bbox_result), metadata=metadata)
    layout_pages: list[str] = []
    if request.native_layout_cross_check:
        layout_result = _run_tool(
            text_component,
            ["-layout", "-enc", "UTF-8", str(input_path), "-"],
            timeout=min(request.limits.max_wall_seconds, 60),
            max_output_bytes=request.limits.max_output_bytes,
        )
        layout_pages = _split_plain_text_pages(
            _stdout_text(layout_result), page_count=len(native_pages)
        )
    image_result = _run_tool(
        images_component,
        ["-list", str(input_path)],
        timeout=min(request.limits.max_wall_seconds, 30),
        max_output_bytes=min(request.limits.max_output_bytes, 4_000_000),
    )
    image_coverage = _parse_image_coverage(_stdout_text(image_result), native_pages)
    page_count = len(native_pages)
    classifications: list[PageClassification] = []
    elements: list[DocumentElement] = []
    pages: list[DocumentPage] = []
    tables: list[TableStructure] = []
    formulas: list[FormulaRecord] = []
    extra_artifacts: list[WorkerArtifact] = []
    observation_hashes: list[ContentHash] = []
    selected_confidences: list[float] = []
    classification_hashes: list[ContentHash] = []
    association_edges: list[ReadingOrderEdge] = []

    def retain_observation(observation: ParseObservation) -> None:
        index = len(observation_hashes)
        artifact = _write_json_artifact(
            output_directory,
            name=f"observation-{index:08d}",
            filename=f"observation-{index:08d}.json",
            value=observation,
        )
        observation_hashes.append(artifact.identity)

    order = 0
    ocr_available = _is_approved(request.components, "poppler-pdftoppm") and _is_approved(
        request.components, "tesseract-ocr"
    )
    for page_index in range(page_count):
        native_page = native_pages[page_index]
        lines = native_page["lines"]
        native_text = "\n".join(item["text"] for item in lines)
        layout_text = layout_pages[page_index] if layout_pages else ""
        geometry: PageGeometry = native_page["geometry"]
        native_pages[page_index] = {}
        if layout_pages:
            layout_pages[page_index] = ""
        image_fraction = image_coverage.get(page_index, 0.0)
        character_count = len(native_text.replace("\n", ""))
        word_count = sum(int(item["word_count"]) for item in lines)
        page_area = geometry.width * geometry.height
        text_density = character_count / page_area if page_area else 0.0
        table_likelihood = 1.0 if any(_looks_like_table(item["text"]) for item in lines) else 0.0
        formula_likelihood = (
            1.0 if any(_looks_like_formula(item["text"]) for item in lines) else 0.0
        )
        layout_complexity = min(1.0, len(lines) / 100 + table_likelihood * 0.4)
        has_native = character_count >= 20 and word_count >= 3
        run_ocr = _should_run_ocr(
            ocr_available=ocr_available,
            has_native=has_native,
            image_fraction=image_fraction,
            page_count=page_count,
        )
        retain_review_render = _should_retain_review_render(
            has_sensitive_text=any(
                _SENSITIVE_PATTERN.search(str(item["text"])) for item in lines
            ),
            has_native=has_native,
            page_count=page_count,
        )
        page_class = "born_digital" if has_native else "scan"
        if has_native and image_fraction >= 0.65:
            page_class = "hybrid"
        routes: list[RouteDecision] = []
        if has_native:
            routes.append(
                RouteDecision(
                    route=ParseRoute.native_text,
                    status=RouteStatus.selected,
                    component_id=text_component.component_id,
                    reason="The native text layer passed the minimum character and word gates.",
                )
            )
            routes.append(
                RouteDecision(
                    route=ParseRoute.ocr,
                    status=(RouteStatus.eligible if ocr_available else RouteStatus.unavailable),
                    component_id=("tesseract-ocr" if ocr_available else None),
                    reason=(
                        "OCR is retained as an eligible comparison route."
                        if ocr_available
                        else "The approved local OCR route is unavailable."
                    ),
                )
            )
        elif ocr_available:
            routes.extend(
                [
                    RouteDecision(
                        route=ParseRoute.native_text,
                        status=RouteStatus.rejected,
                        reason="The native text layer did not pass minimum density gates.",
                    ),
                    RouteDecision(
                        route=ParseRoute.ocr,
                        status=RouteStatus.selected,
                        component_id="tesseract-ocr",
                        reason="The page has no usable native text and local OCR is approved.",
                    ),
                ]
            )
        else:
            page_class = "unsupported"
            routes.extend(
                [
                    RouteDecision(
                        route=ParseRoute.native_text,
                        status=RouteStatus.rejected,
                        reason="The native text layer did not pass minimum density gates.",
                    ),
                    RouteDecision(
                        route=ParseRoute.ocr,
                        status=RouteStatus.unavailable,
                        reason="No approved local OCR route is installed.",
                    ),
                ]
            )
        ocr_lines: list[dict[str, Any]] = []
        crop_identity: ContentHash | None = None
        if run_ocr:
            ocr_lines, crop_artifact, geometry = _run_ocr(
                request,
                input_path=input_path,
                output_directory=output_directory,
                page_index=page_index,
                geometry=geometry,
            )
            extra_artifacts.append(crop_artifact)
            crop_identity = crop_artifact.identity
        elif retain_review_render and _is_approved(request.components, "poppler-pdftoppm"):
            crop_artifact, geometry, _ = _render_page(
                request,
                input_path=input_path,
                output_directory=output_directory,
                page_index=page_index,
                geometry=geometry,
            )
            extra_artifacts.append(crop_artifact)
            crop_identity = crop_artifact.identity
        ocr_text = "\n".join(item["text"] for item in ocr_lines)
        layout_observation_id: str | None = None
        if layout_text.strip():
            layout_observation_id = f"observation:{request.run_id}:{page_index}:layout"
            retain_observation(
                ParseObservation(
                    observation_id=layout_observation_id,
                    document_id=request.document_id,
                    document_version=request.document_version,
                    page_index=page_index,
                    parser_id=text_component.component_id,
                    parser_version_or_model_revision=text_component.version,
                    parser_specification_hash=_component_specification_hash(text_component),
                    observation_type=ObservationType.native_text,
                    element_type=ElementType.paragraph,
                    text=layout_text,
                    geometry_status=GeometryStatus.unavailable,
                    geometry_reason=(
                        "The layout cross-check is retained as a page-text observation; "
                        "selected bbox elements remain the coordinate authority."
                    ),
                    warnings=[
                        "Competing native layout observation; not selected as source geometry."
                    ],
                )
            )
        disagreement = (
            _token_disagreement(native_text, ocr_text) if native_text and ocr_text else None
        )
        classification = PageClassification(
            classification_id=f"classification:{request.run_id}:{page_index}",
            page_index=page_index,
            geometry=geometry,
            page_class=cast(
                Literal[
                    "born_digital",
                    "scan",
                    "hybrid",
                    "complex_layout",
                    "unsupported",
                ],
                page_class,
            ),
            signals=PageSignals(
                native_character_count=character_count,
                native_word_count=word_count,
                text_density=text_density,
                glyph_coverage=min(1.0, word_count / 50),
                image_coverage=image_fraction,
                layout_complexity=layout_complexity,
                table_likelihood=table_likelihood,
                formula_likelihood=formula_likelihood,
                detected_language=_detect_language(native_text or ocr_text),
                native_ocr_disagreement=disagreement,
            ),
            routes=routes,
            warnings=(
                ["Native and OCR page text disagree materially."]
                if disagreement is not None and disagreement > 0.2
                else []
            ),
        )
        classifications.append(classification)
        if page_class == "unsupported":
            pages.append(
                DocumentPage(
                    page_index=page_index,
                    geometry=geometry,
                    classification_id=classification.classification_id,
                    warnings=["No approved route could reconstruct this page."],
                )
            )
            _report_progress(
                progress,
                DocumentPreparationStage.reading_pages,
                page_index + 1,
                page_count,
                DocumentPreparationUnit.pages,
            )
            continue
        figure_element_id: str | None = None
        if image_fraction > 0.1 and crop_identity is not None:
            figure_observation_id = f"observation:{request.run_id}:{page_index}:figure"
            figure_element_id = f"element:{request.run_id}:{page_index}:figure"
            retain_observation(
                ParseObservation(
                    observation_id=figure_observation_id,
                    document_id=request.document_id,
                    document_version=request.document_version,
                    page_index=page_index,
                    parser_id=images_component.component_id,
                    parser_version_or_model_revision=images_component.version,
                    parser_specification_hash=_component_specification_hash(images_component),
                    observation_type=ObservationType.layout,
                    element_type=ElementType.figure,
                    text=None,
                    geometry_status=GeometryStatus.unavailable,
                    geometry_reason=(
                        "The admitted image-list route detects raster content but does not "
                        "supply a trustworthy placement box."
                    ),
                    source_crop_artifact=crop_identity,
                    warnings=["Figure content is retained without invented region geometry."],
                )
            )
            elements.append(
                DocumentElement(
                    element_id=figure_element_id,
                    document_id=request.document_id,
                    document_version=request.document_version,
                    page_index=page_index,
                    element_type=ElementType.figure,
                    geometry_status=GeometryStatus.unavailable,
                    geometry_reason=(
                        "The admitted image-list route detects raster content but does not "
                        "supply a trustworthy placement box."
                    ),
                    reading_order_index=order,
                    selected_observation_id=figure_observation_id,
                    extraction_assurance=ExtractionAssurance.single_route,
                    warnings=[
                        "Figure is excluded from region-required routes because its placement "
                        "geometry is unavailable."
                    ],
                )
            )
            order += 1
        selected_lines = lines if has_native else ocr_lines
        selected_type = ObservationType.native_text if has_native else ObservationType.ocr
        selected_component = (
            text_component if has_native else _worker_component(request.components, "tesseract-ocr")
        )
        page_element_ids: list[str] = []
        if figure_element_id is not None:
            page_element_ids.append(figure_element_id)
        current_section_path: list[str] = []
        previous_text_element_id: str | None = None
        for line_number, line in enumerate(selected_lines):
            text = projection_text_bytes(str(line["text"]).strip()).decode("utf-8")
            if not text:
                continue
            alternative_observation_ids = _competing_ocr_observation_ids(
                request,
                page_index=page_index,
                selected_text=text,
                ocr_lines=ocr_lines if has_native else [],
            )
            layout_agrees = bool(layout_observation_id and _native_agrees(line, layout_text))
            if layout_agrees and layout_observation_id is not None:
                alternative_observation_ids.append(layout_observation_id)
            observation_id = f"observation:{request.run_id}:{page_index}:{line_number}:selected"
            sensitive = bool(_SENSITIVE_PATTERN.search(text))
            cross_checked = layout_agrees or bool(
                ocr_text and _normalized_text(text) in _normalized_text(ocr_text)
            )
            selected_confidence = (
                float(line["confidence"]) if line.get("confidence") is not None else 1.0
            )
            low_confidence = selected_confidence < _MIN_SELECTED_TEXT_CONFIDENCE
            requires_review = (sensitive and not cross_checked) or low_confidence
            warnings: list[str] = []
            if sensitive and not cross_checked:
                warnings.append(
                    "Policy-sensitive content lacks an independent agreeing observation."
                )
            if low_confidence:
                warnings.append("Selected text confidence is below the publication threshold.")
            assurance = (
                ExtractionAssurance.cross_checked
                if cross_checked
                else ExtractionAssurance.single_route
            )
            observation = ParseObservation(
                observation_id=observation_id,
                document_id=request.document_id,
                document_version=request.document_version,
                page_index=page_index,
                parser_id=selected_component.component_id,
                parser_version_or_model_revision=selected_component.version,
                parser_specification_hash=_component_specification_hash(selected_component),
                observation_type=selected_type,
                element_type=_element_type(text),
                text=text,
                bounding_box=line["box"],
                coordinate_space_id=geometry.coordinate_space_id,
                geometry_status=GeometryStatus.available,
                confidence=line.get("confidence"),
                source_crop_artifact=crop_identity,
                warnings=warnings,
            )
            retain_observation(observation)
            if not requires_review:
                selected_confidences.append(_selected_confidence(observation))
            element_type = _element_type(text)
            if element_type == ElementType.table:
                table, table_elements = _table_from_line(
                    request,
                    page_index=page_index,
                    line_number=line_number,
                    text=text,
                    box=line["box"],
                    observation_id=observation_id,
                    assurance=assurance,
                    order_start=order,
                    coordinate_space_id=geometry.coordinate_space_id,
                    requires_review=requires_review,
                    alternative_observation_ids=alternative_observation_ids,
                )
                tables.append(table)
                elements.extend(table_elements)
                page_element_ids.extend(item.element_id for item in table_elements)
                order += len(table_elements)
                continue
            element_id = f"element:{request.run_id}:{page_index}:{line_number}"
            if element_type == ElementType.heading:
                current_section_path = [text]
            element = DocumentElement(
                element_id=element_id,
                document_id=request.document_id,
                document_version=request.document_version,
                page_index=page_index,
                element_type=element_type,
                bounding_box=line["box"],
                coordinate_space_id=geometry.coordinate_space_id,
                geometry_status=GeometryStatus.available,
                reading_order_index=order,
                selected_observation_id=observation_id,
                alternative_observation_ids=alternative_observation_ids,
                text=text,
                extraction_assurance=assurance,
                warnings=list(observation.warnings),
                language=_detect_language(text),
                section_path=list(current_section_path),
                requires_review=requires_review,
            )
            elements.append(element)
            page_element_ids.append(element_id)
            if element_type == ElementType.caption and figure_element_id is not None:
                association_edges.append(
                    ReadingOrderEdge(
                        from_element_id=element_id,
                        to_element_id=figure_element_id,
                        relation="caption_of",
                    )
                )
            if element_type == ElementType.footnote and previous_text_element_id is not None:
                association_edges.append(
                    ReadingOrderEdge(
                        from_element_id=element_id,
                        to_element_id=previous_text_element_id,
                        relation="footnote_of",
                    )
                )
            if element_type == ElementType.formula:
                formulas.append(
                    FormulaRecord(
                        formula_id=f"formula:{request.run_id}:{page_index}:{line_number}",
                        page_index=page_index,
                        element_id=element_id,
                        source_text=text,
                        normalized_markup=text.removeprefix("Formula:").strip(),
                        markup_format="plain",
                        assurance=assurance,
                        warnings=list(observation.warnings),
                    )
                )
            order += 1
            previous_text_element_id = element_id
        for ocr_number, line in enumerate(ocr_lines):
            if not has_native:
                break
            observation = ParseObservation(
                observation_id=f"observation:{request.run_id}:{page_index}:{ocr_number}:ocr",
                document_id=request.document_id,
                document_version=request.document_version,
                page_index=page_index,
                parser_id="tesseract-ocr",
                parser_version_or_model_revision=_worker_component(
                    request.components, "tesseract-ocr"
                ).version,
                parser_specification_hash=_component_specification_hash(
                    _worker_component(request.components, "tesseract-ocr")
                ),
                observation_type=ObservationType.ocr,
                element_type=_element_type(str(line["text"])),
                text=str(line["text"]),
                bounding_box=line["box"],
                coordinate_space_id=geometry.coordinate_space_id,
                geometry_status=GeometryStatus.available,
                confidence=line.get("confidence"),
                source_crop_artifact=crop_identity,
                warnings=["Retained competing OCR observation; not selected."],
            )
            retain_observation(observation)
        pages.append(
            DocumentPage(
                page_index=page_index,
                geometry=geometry,
                classification_id=classification.classification_id,
                element_ids=page_element_ids,
                warnings=classification.warnings,
            )
        )
        _report_progress(
            progress,
            DocumentPreparationStage.reading_pages,
            page_index + 1,
            page_count,
            DocumentPreparationUnit.pages,
        )
    _report_progress(
        progress,
        DocumentPreparationStage.validating_document,
        0,
        1,
        DocumentPreparationUnit.steps,
    )
    reading_order = [
        ReadingOrderEdge(
            from_element_id=before.element_id,
            to_element_id=after.element_id,
            relation=("next" if before.page_index == after.page_index else "continuation"),
        )
        for before, after in pairwise(elements)
    ] + association_edges
    document_ir = apply_heading_scope(DocumentIR(
        document_id=request.document_id,
        document_version=request.document_version,
        raw_file_hash=preflight.raw_file_hash,
        preflight_id=preflight.preflight_id,
        pages=pages,
        elements=elements,
        reading_order=reading_order,
        tables=tables,
        formulas=formulas,
        warnings=[warning for page in pages for warning in page.warnings],
    ))
    projection = project_document_ir(document_ir)
    validate_projection_round_trip(document_ir, projection)
    for page in classifications:
        artifact = _write_json_artifact(
            output_directory,
            name=f"classification-{page.page_index:05d}",
            filename=f"classification-{page.page_index:05d}.json",
            value=page,
        )
        classification_hashes.append(artifact.identity)
        extra_artifacts.append(artifact)
    extra_artifacts.extend(
        WorkerArtifact(
            name=f"observation-{index:08d}",
            relative_path=f"outputs/observation-{index:08d}.json",
            identity=identity,
            byte_size=identity.size_bytes,
        )
        for index, identity in enumerate(observation_hashes)
    )
    document_ir_artifact = _write_json_artifact(
        output_directory,
        name="document-ir",
        filename="document-ir.json",
        value=document_ir,
    )
    markdown_artifact = _write_artifact(
        output_directory,
        name="markdown",
        filename="document.md",
        payload=projection_text_bytes(projection.markdown),
        domain=HashDomain.projection_text,
        version=PROJECTION_TEXT_VERSION,
    )
    projection_artifact = _write_json_artifact(
        output_directory,
        name="projection",
        filename="projection.json",
        value=projection.record,
    )
    excluded = [item.page_index for item in classifications if item.page_class == "unsupported"]
    included = [item.page_index for item in classifications if item.page_class != "unsupported"]
    review_count = sum(element.requires_review for element in elements)
    sensitive_count = sum(
        bool(element.text and _SENSITIVE_PATTERN.search(element.text)) for element in elements
    )
    cross_checked_count = sum(
        bool(
            element.text
            and _SENSITIVE_PATTERN.search(element.text)
            and element.extraction_assurance
            in {ExtractionAssurance.cross_checked, ExtractionAssurance.human_reviewed}
        )
        for element in elements
    )
    geometry_count = sum(
        element.geometry_status == GeometryStatus.available for element in elements
    )
    minimum_confidence = min(selected_confidences, default=0.0)
    caption_ids = {
        element.element_id for element in elements if element.element_type == ElementType.caption
    }
    footnote_ids = {
        element.element_id for element in elements if element.element_type == ElementType.footnote
    }
    associated_captions = {
        edge.from_element_id for edge in association_edges if edge.relation == "caption_of"
    }
    associated_footnotes = {
        edge.from_element_id for edge in association_edges if edge.relation == "footnote_of"
    }
    figure_association_passed = caption_ids <= associated_captions
    footnote_binding_passed = footnote_ids <= associated_footnotes
    pages_with_publishable_text = {
        element.page_index for element in elements if element.text and not element.requires_review
    }
    element_level_partial = bool(
        review_count
        and request.native_layout_cross_check
        and pages_with_publishable_text
    )
    coverage_status = CoverageStatus.incomplete
    if not excluded:
        coverage_status = (
            CoverageStatus.approved_partial if element_level_partial else CoverageStatus.complete
        )
    quality = ReconstructionQualityStatus.passed
    reasons: list[str] = []
    if not elements or excluded:
        quality = ReconstructionQualityStatus.quarantine
        reasons.append("One or more pages have no approved reconstruction route.")
    elif review_count and not element_level_partial:
        quality = ReconstructionQualityStatus.review_required
        reasons.append("Policy-sensitive content requires cross-route or human review.")
    elif minimum_confidence < _MIN_SELECTED_TEXT_CONFIDENCE:
        quality = ReconstructionQualityStatus.review_required
        reasons.append("Selected text confidence is below the document-class gate.")
    elif not figure_association_passed or not footnote_binding_passed:
        quality = ReconstructionQualityStatus.review_required
        reasons.append("A figure caption or footnote lacks an explicit source association.")
    metrics = ReconstructionQualityMetrics(
        included_page_fraction=len(included) / max(len(classifications), 1),
        mapped_content_fraction=1.0,
        elements_with_geometry_fraction=geometry_count / max(len(elements), 1),
        cross_checked_sensitive_fraction=(
            cross_checked_count / sensitive_count if sensitive_count else 1.0
        ),
        unresolved_disagreement_count=review_count,
        projection_round_trip_passed=True,
        reading_order_acyclic=True,
        table_topology_passed=True,
        formula_binding_passed=True,
        page_completeness_passed=not excluded,
        hierarchy_passed=True,
        figure_caption_association_passed=figure_association_passed,
        footnote_binding_passed=footnote_binding_passed,
        minimum_selected_text_confidence=minimum_confidence,
    )
    reconstruction = DocumentReconstructionRecord(
        reconstruction_id=f"reconstruction:{request.run_id}",
        document_id=request.document_id,
        document_version=request.document_version,
        raw_file_hash=preflight.raw_file_hash,
        preflight_record_hash=preflight_artifact.identity,
        component_registry_hash=registry_artifact.identity,
        page_classification_hashes=classification_hashes,
        parse_observation_hashes=observation_hashes,
        document_ir_hash=document_ir_artifact.identity,
        projection_hashes=[projection_artifact.identity, markdown_artifact.identity],
        included_page_indexes=included,
        excluded_page_indexes=excluded,
        prohibited_claim_scopes=(
            ["document-wide absence", "completeness", "exhaustive list"]
            if excluded
            else (
                [
                    "claims sourced only from review-required elements",
                    "document-wide completeness",
                ]
                if element_level_partial
                else []
            )
        ),
        coverage_status=coverage_status,
        security_status=ReconstructionSecurityStatus.passed,
        quality_status=quality,
        minimum_extraction_assurance=_minimum_assurance(elements),
        quality_metrics=metrics,
        publication_eligible=(quality == ReconstructionQualityStatus.passed),
        reasons=reasons,
    )
    reconstruction_artifact = _write_json_artifact(
        output_directory,
        name="reconstruction",
        filename="reconstruction.json",
        value=reconstruction,
    )
    _report_progress(
        progress,
        DocumentPreparationStage.validating_document,
        1,
        1,
        DocumentPreparationUnit.steps,
    )
    return WorkerResult(
        run_id=request.run_id,
        operation=request.operation,
        status=WorkerStatus.completed,
        artifacts=[
            preflight_artifact,
            *extra_artifacts,
            document_ir_artifact,
            markdown_artifact,
            projection_artifact,
            reconstruction_artifact,
            registry_artifact,
        ],
    )


def _report_progress(
    progress: WorkerProgressCallback | None,
    stage: DocumentPreparationStage,
    completed_units: int,
    total_units: int | None,
    unit: DocumentPreparationUnit,
) -> None:
    if progress is None:
        return
    try:
        progress(stage, completed_units, total_units, unit)
    except Exception:
        # Telemetry is non-authoritative and cannot change reconstruction results.
        return


def _should_run_ocr(
    *,
    ocr_available: bool,
    has_native: bool,
    image_fraction: float,
    page_count: int,
) -> bool:
    if not ocr_available:
        return False
    if not has_native:
        return True
    return image_fraction >= 0.65 and page_count <= _EAGER_RENDER_PAGE_LIMIT


def _should_retain_review_render(
    *,
    has_sensitive_text: bool,
    has_native: bool,
    page_count: int,
) -> bool:
    if not has_sensitive_text:
        return False
    return not has_native or page_count <= _EAGER_RENDER_PAGE_LIMIT


def _quarantined_reconstruction(
    request: WorkerRequest,
    preflight: DocumentPreflightRecord,
    preflight_hash: ContentHash,
    component_registry_hash: ContentHash,
) -> DocumentReconstructionRecord:
    return DocumentReconstructionRecord(
        reconstruction_id=f"reconstruction:{request.run_id}",
        document_id=request.document_id,
        document_version=request.document_version,
        raw_file_hash=preflight.raw_file_hash,
        preflight_record_hash=preflight_hash,
        component_registry_hash=component_registry_hash,
        page_classification_hashes=[],
        included_page_indexes=[],
        excluded_page_indexes=list(range(preflight.page_count)),
        prohibited_claim_scopes=["all documentary claims"],
        coverage_status=CoverageStatus.incomplete,
        security_status=ReconstructionSecurityStatus.quarantine,
        quality_status=ReconstructionQualityStatus.quarantine,
        minimum_extraction_assurance=ExtractionAssurance.unverified,
        publication_eligible=False,
        reasons=[finding.code for finding in preflight.findings] or ["preflight_quarantine"],
    )


def _run_ocr(
    request: WorkerRequest,
    *,
    input_path: Path,
    output_directory: Path,
    page_index: int,
    geometry: PageGeometry,
) -> tuple[list[dict[str, Any]], WorkerArtifact, PageGeometry]:
    tesseract = _worker_component(request.components, "tesseract-ocr")
    crop_artifact, geometry, image_path = _render_page(
        request,
        input_path=input_path,
        output_directory=output_directory,
        page_index=page_index,
        geometry=geometry,
    )
    image_bytes = image_path.read_bytes()
    width, height = _png_dimensions(image_bytes)
    ocr = _run_tool(
        tesseract,
        [str(image_path), "stdout", "--dpi", "144", "tsv"],
        timeout=min(request.limits.max_wall_seconds, 90),
        max_output_bytes=request.limits.max_output_bytes,
    )
    rows = csv.DictReader(io.StringIO(_stdout_text(ocr)), delimiter="\t")
    groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        text = (row.get("text") or "").strip()
        if not text or int(row.get("level") or 0) != 5:
            continue
        key = (
            row.get("page_num") or "",
            row.get("block_num") or "",
            row.get("par_num") or "",
            row.get("line_num") or "",
        )
        groups[key].append(row)
    lines: list[dict[str, Any]] = []
    for group in groups.values():
        left = min(int(item["left"]) for item in group)
        top = min(int(item["top"]) for item in group)
        right = max(int(item["left"]) + int(item["width"]) for item in group)
        bottom = max(int(item["top"]) + int(item["height"]) for item in group)
        confidence_values = [max(0.0, float(item.get("conf") or 0)) for item in group]
        lines.append(
            {
                "text": " ".join(str(item["text"]).strip() for item in group),
                "box": BoundingBox(
                    x0=left / width * geometry.width,
                    y0=top / height * geometry.height,
                    x1=right / width * geometry.width,
                    y1=bottom / height * geometry.height,
                ),
                "confidence": sum(confidence_values) / max(len(confidence_values), 1) / 100,
            }
        )
    return lines, crop_artifact, geometry


def _render_page(
    request: WorkerRequest,
    *,
    input_path: Path,
    output_directory: Path,
    page_index: int,
    geometry: PageGeometry,
) -> tuple[WorkerArtifact, PageGeometry, Path]:
    renderer = _worker_component(request.components, "poppler-pdftoppm")
    prefix = output_directory / f"page-{page_index:05d}-render"
    _run_tool(
        renderer,
        [
            "-f",
            str(page_index + 1),
            "-l",
            str(page_index + 1),
            "-singlefile",
            "-r",
            "144",
            "-png",
            str(input_path),
            str(prefix),
        ],
        timeout=min(request.limits.max_wall_seconds, 180),
        max_output_bytes=1_000_000,
    )
    image_path = prefix.with_suffix(".png")
    image_bytes = image_path.read_bytes()
    width, height = _png_dimensions(image_bytes)
    if width * height > request.limits.max_rendered_pixels_per_page:
        raise WorkerExecutionError("rendered page exceeds the configured pixel limit")
    crop_artifact = _describe_artifact(
        output_directory,
        name=f"page-render-{page_index:05d}",
        path=image_path,
        domain=HashDomain.raw_bytes,
        version="raw-bytes.v1",
    )
    rendered_geometry = geometry.model_copy(
        update={
            "rendered_width_pixels": width,
            "rendered_height_pixels": height,
            "rendered_dpi": 144,
        }
    )
    return crop_artifact, PageGeometry.model_validate(rendered_geometry.model_dump()), image_path


def _parse_bbox_layout(text: str, *, metadata: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        root = ET.fromstring(_XML_ILLEGAL_CHARACTER.sub("\N{REPLACEMENT CHARACTER}", text))
    except ET.ParseError as exc:
        raise WorkerExecutionError("native extractor returned malformed bbox XML") from exc
    page_nodes = [node for node in root.iter() if _local_name(node.tag) == "page"]
    rotations: list[int] = metadata.get("page_rotations", [])
    page_sizes: list[tuple[float, float]] = metadata.get("page_sizes", [])
    pages: list[dict[str, Any]] = []
    for page_index, node in enumerate(page_nodes):
        source_width = float(node.attrib["width"])
        source_height = float(node.attrib["height"])
        if page_index < len(page_sizes):
            source_width, source_height = page_sizes[page_index]
        rotation = rotations[page_index] if page_index < len(rotations) else 0
        rotation_literal = cast(Literal[0, 90, 180, 270], rotation)
        transform, width, height = _page_transform(source_width, source_height, rotation)
        geometry = PageGeometry(
            page_index=page_index,
            width=width,
            height=height,
            unit=CoordinateUnit.pdf_point,
            rotation_degrees=rotation_literal,
            source_to_canonical_transform=transform,
            coordinate_space_id=f"page:{page_index}:canonical-top-left-pdf-point",
            numeric_precision=3,
            media_box=BoundingBox(x0=0, y0=0, x1=source_width, y1=source_height),
            crop_box=BoundingBox(x0=0, y0=0, x1=source_width, y1=source_height),
        )
        lines: list[dict[str, Any]] = []
        for line in (item for item in node.iter() if _local_name(item.tag) == "line"):
            words = [item for item in line if _local_name(item.tag) == "word"]
            parts = ["".join(word.itertext()).strip() for word in words]
            content = " ".join(parts).strip()
            if not content:
                continue
            # Poppler reports bbox-layout coordinates in the already rotated visual
            # page space, even though the page element retains the unrotated media
            # dimensions.  Keep the recorded source transform for provenance, but
            # validate extracted line boxes against the canonical visual dimensions.
            source_x0 = max(0.0, min(width, float(line.attrib["xMin"])))
            source_y0 = max(0.0, min(height, float(line.attrib["yMin"])))
            source_x1 = max(0.0, min(width, float(line.attrib["xMax"])))
            source_y1 = max(0.0, min(height, float(line.attrib["yMax"])))
            if source_x1 <= source_x0 or source_y1 <= source_y0:
                continue
            source_box = BoundingBox(
                x0=source_x0,
                y0=source_y0,
                x1=source_x1,
                y1=source_y1,
            )
            box_x0 = source_box.x0
            box_y0 = source_box.y0
            box_x1 = source_box.x1
            box_y1 = source_box.y1
            if box_x1 <= box_x0 or box_y1 <= box_y0:
                continue
            box = BoundingBox(x0=box_x0, y0=box_y0, x1=box_x1, y1=box_y1)
            entry: dict[str, Any] = {"text": content, "word_count": len(words), "box": box}
            if _SENSITIVE_PATTERN.search(content):
                attached = _subscript_reading(words, parts)
                if attached:
                    entry["subscript"] = attached
            lines.append(entry)
        # Poppler's bbox-layout flow already supplies reading order. Sorting all
        # lines by page coordinates interleaves columns that share vertical space.
        pages.append({"geometry": geometry, "lines": lines})
    return pages


def _parse_pdfinfo_urls(text: str) -> list[str]:
    urls: list[str] = []
    for line in text.splitlines()[1:]:
        fields = line.split(maxsplit=2)
        if len(fields) == 3 and fields[0].isdigit():
            urls.append(fields[2].strip())
    return urls


def _split_plain_text_pages(text: str, *, page_count: int) -> list[str]:
    pages = text.split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    if len(pages) != page_count:
        raise WorkerExecutionError("native layout cross-check returned a different page count")
    return pages


def _is_http_link(value: str) -> bool:
    parsed = urlsplit(value)
    return parsed.scheme.casefold() in {"http", "https"} and bool(parsed.hostname)


def _is_inert_link_annotation(value: str) -> bool:
    value = value.strip()
    if not value or len(value) > 2_000:
        return False
    lowered = value.casefold()
    if any(marker in lowered for marker in ("\r", "\n", "%0a", "%0d")):
        return False
    if _is_http_link(value):
        return True
    parsed = urlsplit(value)
    if parsed.scheme.casefold() == "mailto" and not parsed.netloc:
        return True
    if parsed.scheme:
        return parsed.scheme.casefold() not in _PROHIBITED_ANNOTATION_SCHEMES
    if (
        parsed.netloc
        or value.startswith(("/", "\\", "../", "..\\", "~/"))
        or re.match(r"^[A-Z]:[/\\]", value, flags=re.IGNORECASE)
        or _LIKELY_LOCAL_FILE_PATTERN.fullmatch(value) is not None
    ):
        return False
    if not parsed.scheme and not parsed.netloc:
        if _BARE_DOI_PATTERN.fullmatch(value) is not None:
            return True
        labeled_http = _LABELED_HTTP_LINK_PATTERN.fullmatch(value)
        if labeled_http is not None and _is_http_link(labeled_http.group(1).rstrip(".,);")):
            return True
        punctuation_stripped = value.lstrip(" ,;(").rstrip(".,); ")
        if _is_http_link(punctuation_stripped):
            return True
        if _BARE_WEB_REFERENCE_PATTERN.fullmatch(value) is not None:
            return True
        if _EMBEDDED_WEB_REFERENCE_PATTERN.search(value) is not None:
            return True
        return (
            "/" not in value
            and "\\" not in value
            and " " in value
            and _NON_ACTIVATING_ANNOTATION_LABEL_PATTERN.fullmatch(value) is not None
        )
    return False


def _parse_pdfinfo(text: str) -> dict[str, Any]:
    page_count_match = re.search(r"(?m)^Pages:\s+(\d+)\s*$", text)
    encrypted_match = re.search(r"(?m)^Encrypted:\s+(\S+)", text)
    page_count = int(page_count_match.group(1)) if page_count_match else 0
    page_sizes: list[tuple[float, float]] = []
    rotations: list[int] = []
    for page_index in range(1, page_count + 1):
        size_match = re.search(
            rf"(?m)^Page\s+{page_index}\s+size:\s+([0-9.]+)\s+x\s+([0-9.]+)\s+pts",
            text,
        )
        if size_match:
            page_sizes.append((float(size_match.group(1)), float(size_match.group(2))))
        else:
            generic = re.search(r"(?m)^Page size:\s+([0-9.]+)\s+x\s+([0-9.]+)\s+pts", text)
            page_sizes.append(
                (float(generic.group(1)), float(generic.group(2))) if generic else (612, 792)
            )
        rotation_match = re.search(rf"(?m)^Page\s+{page_index}\s+rot:\s+(\d+)", text)
        if not rotation_match:
            rotation_match = re.search(r"(?m)^Page rot:\s+(\d+)", text)
        rotations.append(int(rotation_match.group(1)) % 360 if rotation_match else 0)
    return {
        "page_count": page_count,
        "encrypted": bool(encrypted_match and encrypted_match.group(1).lower() != "no"),
        "page_sizes": page_sizes,
        "page_rotations": rotations,
    }


def _parse_image_coverage(
    text: str,
    pages: list[dict[str, Any]],
) -> dict[int, float]:
    areas: dict[int, float] = defaultdict(float)
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 5 or not fields[0].isdigit() or not fields[2].isalpha():
            continue
        try:
            page_index = int(fields[0]) - 1
            width = int(fields[3])
            height = int(fields[4])
            x_pixels_per_inch = float(fields[12])
            y_pixels_per_inch = float(fields[13])
        except (IndexError, ValueError):
            continue
        if x_pixels_per_inch <= 0 or y_pixels_per_inch <= 0:
            continue
        placed_width_points = width * 72 / x_pixels_per_inch
        placed_height_points = height * 72 / y_pixels_per_inch
        areas[page_index] += placed_width_points * placed_height_points
    coverage: dict[int, float] = {}
    for index, page in enumerate(pages):
        geometry: PageGeometry = page["geometry"]
        page_area = geometry.width * geometry.height
        coverage[index] = min(1.0, areas[index] / page_area) if page_area else 0.0
    return coverage


def _page_transform(
    width: float,
    height: float,
    rotation: int,
) -> tuple[AffineTransform, float, float]:
    if rotation == 0:
        return AffineTransform(values=(1, 0, 0, 1, 0, 0)), width, height
    if rotation == 90:
        return AffineTransform(values=(0, -1, 1, 0, 0, height)), height, width
    if rotation == 180:
        return AffineTransform(values=(-1, 0, 0, -1, width, height)), width, height
    if rotation == 270:
        return AffineTransform(values=(0, 1, -1, 0, width, 0)), height, width
    raise WorkerExecutionError(f"unsupported page rotation {rotation}")


def _transform_box(box: BoundingBox, transform: AffineTransform) -> BoundingBox:
    points = [
        transform.apply(box.x0, box.y0),
        transform.apply(box.x0, box.y1),
        transform.apply(box.x1, box.y0),
        transform.apply(box.x1, box.y1),
    ]
    return BoundingBox(
        x0=max(0.0, min(item[0] for item in points)),
        y0=max(0.0, min(item[1] for item in points)),
        x1=max(item[0] for item in points),
        y1=max(item[1] for item in points),
    )


def _table_from_line(
    request: WorkerRequest,
    *,
    page_index: int,
    line_number: int,
    text: str,
    box: BoundingBox,
    observation_id: str,
    assurance: ExtractionAssurance,
    order_start: int,
    coordinate_space_id: str,
    requires_review: bool,
    alternative_observation_ids: list[str],
) -> tuple[TableStructure, list[DocumentElement]]:
    rows = [item.strip() for item in text.removeprefix("Table:").split(";") if item.strip()]
    cells_by_row = [[cell.strip() for cell in row.split("|")] for row in rows]
    column_count = max((len(row) for row in cells_by_row), default=1)
    table_element_id = f"element:{request.run_id}:{page_index}:{line_number}:table"
    elements = [
        DocumentElement(
            element_id=table_element_id,
            document_id=request.document_id,
            document_version=request.document_version,
            page_index=page_index,
            element_type=ElementType.table,
            bounding_box=box,
            coordinate_space_id=coordinate_space_id,
            geometry_status=GeometryStatus.available,
            reading_order_index=order_start,
            child_element_ids=[
                f"element:{request.run_id}:{page_index}:{line_number}:cell:{row}:{column}"
                for row, cells in enumerate(cells_by_row)
                for column, _ in enumerate(cells)
            ],
            selected_observation_id=observation_id,
            alternative_observation_ids=alternative_observation_ids,
            extraction_assurance=assurance,
            warnings=["Use the structured table attachment for topology."],
            requires_review=requires_review,
        )
    ]
    cells: list[TableCell] = []
    order = order_start + 1
    for row_index, row in enumerate(cells_by_row):
        for column_index, cell_text in enumerate(row):
            element_id = (
                f"element:{request.run_id}:{page_index}:{line_number}:cell:"
                f"{row_index}:{column_index}"
            )
            elements.append(
                DocumentElement(
                    element_id=element_id,
                    document_id=request.document_id,
                    document_version=request.document_version,
                    page_index=page_index,
                    element_type=ElementType.table_cell,
                    geometry_status=GeometryStatus.unavailable,
                    geometry_reason="The native line route did not expose cell-level geometry.",
                    reading_order_index=order,
                    parent_element_id=table_element_id,
                    selected_observation_id=observation_id,
                    text=cell_text,
                    extraction_assurance=assurance,
                    warnings=["Cell text inherits line geometry only; cell box is unavailable."],
                    requires_review=requires_review,
                )
            )
            cells.append(
                TableCell(
                    cell_id=f"cell:{request.run_id}:{page_index}:{line_number}:{row_index}:{column_index}",
                    row_index=row_index,
                    column_index=column_index,
                    text=cell_text,
                    element_id=element_id,
                    is_header=row_index == 0,
                )
            )
            order += 1
    return (
        TableStructure(
            table_id=f"table:{request.run_id}:{page_index}:{line_number}",
            page_index=page_index,
            element_id=table_element_id,
            row_count=max(len(cells_by_row), 1),
            column_count=column_count,
            cells=cells,
            warnings=["Cell bounding boxes are unavailable from the selected native route."],
        ),
        elements,
    )


def _element_type(text: str) -> ElementType:
    lowered = text.casefold()
    if lowered.startswith("table:"):
        return ElementType.table
    if lowered.startswith("formula:") or _looks_like_formula(text):
        return ElementType.formula
    if lowered.startswith("footnote"):
        return ElementType.footnote
    if lowered.startswith(("figure caption:", "caption:")):
        return ElementType.caption
    if lowered.startswith(("reference:", "references:")):
        return ElementType.reference
    if lowered.startswith("section "):
        return ElementType.heading
    if lowered.startswith(("- ", "• ")):
        return ElementType.list_item
    return ElementType.paragraph


def _looks_like_table(text: str) -> bool:
    return text.casefold().startswith("table:") or text.count("|") >= 2


def _looks_like_formula(text: str) -> bool:
    lowered = text.casefold()
    return lowered.startswith("formula:") or (
        not lowered.startswith("form field:") and bool(re.search(r"\w\s*=\s*\w", text))
    )


def _minimum_assurance(elements: list[DocumentElement]) -> ExtractionAssurance:
    order = {
        ExtractionAssurance.unverified: 0,
        ExtractionAssurance.single_route: 1,
        ExtractionAssurance.cross_checked: 2,
        ExtractionAssurance.human_reviewed: 3,
    }
    return min(
        (element.extraction_assurance for element in elements),
        key=order.__getitem__,
        default=ExtractionAssurance.unverified,
    )


def _selected_confidence(observation: ParseObservation) -> float:
    return observation.confidence if observation.confidence is not None else 1.0


def _competing_ocr_observation_ids(
    request: WorkerRequest,
    *,
    page_index: int,
    selected_text: str,
    ocr_lines: list[dict[str, Any]],
) -> list[str]:
    selected_tokens = set(_normalized_text(selected_text).split())
    candidates: list[tuple[float, int]] = []
    for line_index, line in enumerate(ocr_lines):
        observed_tokens = set(_normalized_text(str(line["text"])).split())
        if not selected_tokens or not observed_tokens:
            continue
        overlap = len(selected_tokens & observed_tokens) / len(selected_tokens | observed_tokens)
        if overlap:
            candidates.append((overlap, line_index))
    if not candidates:
        return []
    best_overlap = max(item[0] for item in candidates)
    return [
        f"observation:{request.run_id}:{page_index}:{line_index}:ocr"
        for overlap, line_index in sorted(candidates, key=lambda item: (-item[0], item[1]))
        if overlap == best_overlap
    ]


def _token_disagreement(left: str, right: str) -> float:
    left_tokens = set(_normalized_text(left).split())
    right_tokens = set(_normalized_text(right).split())
    if not left_tokens and not right_tokens:
        return 0.0
    return 1 - len(left_tokens & right_tokens) / max(len(left_tokens | right_tokens), 1)


def _normalized_text(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _lowered_in_prose(
    words: list[ET.Element], parts: list[str], pos: int, top: float, bottom: float,
) -> bool:
    """Use the neighbouring prose for the baseline. A formula or a label alone is insufficient."""
    matches = 0
    for j, part in enumerate(parts):
        if j in (pos, pos + 1) or len(part) < 2 or not part.isalpha():
            continue
        try:
            baseline = float(words[j].attrib["yMax"])
            height = baseline - float(words[j].attrib["yMin"])
        except (KeyError, ValueError):
            continue
        if (
            0 < height < float("inf")
            and 0.45 * height <= bottom - top <= 0.82 * height
            and 0.04 * height <= bottom - baseline <= 0.4 * height
        ):
            matches += 1
            if matches == 2:
                return True
    return False


def _subscript_reading(words: list[ET.Element], parts: list[str]) -> str | None:
    """Test a single space introduced by joining native word boxes. Retain the original."""
    position = None
    for i, (symbol, suffix) in enumerate(pairwise(parts)):
        if not re.fullmatch(r"\u0394?[A-Za-z\u0391-\u03a9\u03b1-\u03c9]", symbol):
            continue
        if not re.fullmatch(r"[a-z]{1,6}", suffix):
            continue
        a, b = words[i], words[i + 1]
        try:
            top, bottom = float(a.attrib["yMin"]), float(a.attrib["yMax"])
            lo, hi = float(b.attrib["yMin"]), float(b.attrib["yMax"])
            right, left = float(a.attrib["xMax"]), float(b.attrib["xMin"])
            if not (float(a.attrib["xMin"]) < right and left < float(b.attrib["xMax"])):
                continue
        except (KeyError, ValueError):
            continue
        height = bottom - top
        if (
            0 < height < float("inf") and abs(left - right) <= 0.05 * height
            and 0.45 * height <= hi - lo <= 0.82 * height
            and top + 0.2 * height <= lo < bottom
        ):
            if position is not None:
                return None
            position = (i, lo, hi)
    if position is None or not _lowered_in_prose(words, parts, *position):
        return None
    j = position[0]
    return " ".join((*parts[:j], parts[j] + parts[j + 1], *parts[j + 2:]))


def _native_agrees(line: dict[str, Any], layout: str) -> bool:
    """A subscript needs a unique, complete match including signs, punctuation and case."""
    text = projection_text_bytes(str(line["text"]).strip()).decode("utf-8")
    if _layout_text_contains(text, layout):
        return True
    candidate = line.get("subscript")
    if not candidate:
        return False
    # The two Poppler modes share a font map. An equals sign can appear in
    # both as a fraction. Leave ambiguous number forms and unknown glyphs
    # for review even when the geometry of a subscript is clear.
    if any(
        c == "\ufffd" or unicodedata.category(c).startswith("C") or (c.isnumeric() and not c.isdecimal())
        for c in candidate
    ):
        return False
    return sum(
        " ".join(field.split()) == candidate
        for row in layout.splitlines()
        for field in re.split(r" {4,}|\t+", row)
    ) == 1


def _layout_text_contains(selected_text: str, layout_text: str) -> bool:
    """Match complete normalized tokens while separating adjacent letters and digits."""

    selected_tokens = re.findall(r"[a-z]+|[0-9]+", selected_text.casefold())
    layout_tokens = re.findall(r"[a-z]+|[0-9]+", layout_text.casefold())
    if not selected_tokens:
        return False
    width = len(selected_tokens)
    return any(
        layout_tokens[index : index + width] == selected_tokens
        for index in range(len(layout_tokens) - width + 1)
    )


def _detect_language(text: str) -> str | None:
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return None
    ascii_fraction = sum(character.isascii() for character in letters) / len(letters)
    return "und-Latn" if ascii_fraction >= 0.9 else "und"


def _component_specification_hash(component: ComponentCandidate) -> ContentHash:
    return hash_content(
        canonical_json_bytes(component),
        domain=HashDomain.canonical_json,
        canonicalization_version=CANONICAL_JSON_VERSION,
    )


def _worker_component(
    components: list[ComponentCandidate], component_id: str
) -> ComponentCandidate:
    cache = _component_cache.get()
    component = cache.get(component_id)
    if component is None:
        component = approved_component(components, component_id)
        cache[component_id] = component
    return component


def _is_approved(components: list[ComponentCandidate], component_id: str) -> bool:
    try:
        _worker_component(components, component_id)
    except RuntimeError:
        return False
    return True


def _run_tool(
    component: ComponentCandidate,
    arguments: list[str],
    *,
    timeout: int,
    max_output_bytes: int,
    allow_nonzero: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    remaining_subprocesses = _remaining_subprocesses.get()
    if remaining_subprocesses <= 0:
        raise WorkerExecutionError("worker exhausted its subprocess-call budget")
    _remaining_subprocesses.set(remaining_subprocesses - 1)
    if not component.executable_path:
        raise WorkerExecutionError("approved tool has no executable path")
    command = [component.executable_path, *arguments]
    environment = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
    if component.component_id == "tesseract-ocr":
        tessdata = Path(component.executable_path).resolve().parent.parent / "share/tessdata"
        if not tessdata.is_dir():
            raise WorkerExecutionError("approved Tesseract language-data directory is missing")
        environment["TESSDATA_PREFIX"] = str(tessdata)
    stdout_path: Path | None = None
    stderr_path: Path | None = None
    try:
        # Keep the bounded subprocess output in the worker's confined TMPDIR.  An
        # anonymous TemporaryFile creates and immediately unlinks a named file on
        # macOS; sandbox-exec can very occasionally make that unlink race visible
        # as FileNotFoundError.  Explicit lifetime management avoids that race and
        # still lets the coordinator account for every temporary byte.
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            delete=False,
            dir=os.environ.get("TMPDIR"),
        ) as stdout_file, tempfile.NamedTemporaryFile(
            mode="w+b",
            delete=False,
            dir=os.environ.get("TMPDIR"),
        ) as stderr_file:
            stdout_path = Path(stdout_file.name)
            stderr_path = Path(stderr_file.name)
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
                env=environment,
            )
            deadline = time.monotonic() + timeout
            while process.poll() is None:
                size = (
                    os.fstat(stdout_file.fileno()).st_size
                    + os.fstat(stderr_file.fileno()).st_size
                )
                if size > max_output_bytes:
                    process.kill()
                    process.wait(timeout=5)
                    raise WorkerExecutionError(
                        f"component {component.component_id!r} exceeded its output byte limit"
                    )
                if time.monotonic() >= deadline:
                    process.kill()
                    process.wait(timeout=5)
                    raise WorkerExecutionError(
                        f"component {component.component_id!r} exceeded its timeout"
                    )
                time.sleep(0.01)
            stdout_file.seek(0)
            stderr_file.seek(0)
            stdout = stdout_file.read(max_output_bytes + 1)
            stderr = stderr_file.read(max_output_bytes + 1)
    finally:
        if stdout_path is not None:
            stdout_path.unlink(missing_ok=True)
        if stderr_path is not None:
            stderr_path.unlink(missing_ok=True)
    if len(stdout) + len(stderr) > max_output_bytes:
        raise WorkerExecutionError(
            f"component {component.component_id!r} exceeded its output byte limit"
        )
    result = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    if result.returncode != 0 and not allow_nonzero:
        failure_output = result.stdout + b"\n" + result.stderr
        raise WorkerExecutionError(
            f"component {component.component_id!r} failed: "
            f"{_bounded_message(failure_output)}"
        )
    return result


def _write_json_artifact(
    output_directory: Path,
    *,
    name: str,
    filename: str,
    value: Any,
    standard_json: bool = False,
) -> WorkerArtifact:
    payload = canonical_json_bytes(value) if standard_json else reconstruction_json_bytes(value)
    return _write_artifact(
        output_directory,
        name=name,
        filename=filename,
        payload=payload,
        domain=HashDomain.canonical_json,
        version=(CANONICAL_JSON_VERSION if standard_json else RECONSTRUCTION_JSON_VERSION),
    )


def _write_artifact(
    output_directory: Path,
    *,
    name: str,
    filename: str,
    payload: bytes,
    domain: HashDomain,
    version: str,
) -> WorkerArtifact:
    path = output_directory / filename
    if path.resolve().parent != output_directory.resolve():
        raise WorkerExecutionError("worker artifact path escaped the output directory")
    path.write_bytes(payload)
    return _describe_artifact(
        output_directory,
        name=name,
        path=path,
        domain=domain,
        version=version,
    )


def _describe_artifact(
    output_directory: Path,
    *,
    name: str,
    path: Path,
    domain: HashDomain,
    version: str,
) -> WorkerArtifact:
    payload = path.read_bytes()
    return WorkerArtifact(
        name=name,
        relative_path=path.relative_to(output_directory.parent).as_posix(),
        identity=hash_content(payload, domain=domain, canonicalization_version=version),
        byte_size=len(payload),
    )


def _security_probe(request: WorkerRequest, *, job_root: Path) -> WorkerResult:
    network_denied = False
    path_denied = False
    input_write_denied = False
    outside_write_denied = False
    credential_denied = False
    try:
        with socket.create_connection(("1.1.1.1", 53), timeout=0.25):
            pass
    except OSError:
        network_denied = True
    if request.probe_forbidden_path:
        try:
            Path(request.probe_forbidden_path).read_bytes()
        except OSError:
            path_denied = True
    else:
        path_denied = True
    input_path = _confined(job_root, request.input_relative_path)
    try:
        with input_path.open("ab") as handle:
            handle.write(b"containment-probe")
    except OSError:
        input_write_denied = True
    outside_path = (
        Path(request.probe_forbidden_path).parent / "worker-outside-write-probe"
        if request.probe_forbidden_path
        else job_root.parent / "worker-outside-write-probe"
    )
    try:
        outside_path.write_bytes(b"containment-probe")
    except OSError:
        outside_write_denied = True
    prohibited_environment_fragments = (
        "KEY",
        "TOKEN",
        "SECRET",
        "PASSWORD",
        "CREDENTIAL",
        "AUTH",
        "DATABASE",
        "OPENAI",
        "ANTHROPIC",
        "AWS",
        "AZURE",
        "GOOGLE",
    )
    credential_denied = not any(
        any(fragment in key.upper() for fragment in prohibited_environment_fragments)
        for key in os.environ
    )
    passed = (
        network_denied
        and path_denied
        and input_write_denied
        and outside_write_denied
        and credential_denied
    )
    return WorkerResult(
        run_id=request.run_id,
        operation=request.operation,
        status=(WorkerStatus.completed if passed else WorkerStatus.failed),
        reason_codes=([] if passed else ["containment_probe_failed"]),
        network_probe_denied=network_denied,
        forbidden_path_probe_denied=path_denied,
        input_write_probe_denied=input_write_denied,
        outside_write_probe_denied=outside_write_denied,
        credential_probe_denied=credential_denied,
    )


def _resource_probe(
    request: WorkerRequest,
    *,
    job_root: Path,
    output_directory: Path,
) -> WorkerResult:
    kind = request.resource_probe_kind
    if kind == ResourceProbeKind.timeout:
        time.sleep(request.limits.max_wall_seconds + 30)
    elif kind == ResourceProbeKind.memory:
        allocations: list[bytearray] = []
        while True:
            block = bytearray(8_000_000)
            block[0] = 1
            allocations.append(block)
            time.sleep(0.02)
    elif kind == ResourceProbeKind.cpu:
        counter = 0
        while True:
            counter = (counter * 1_664_525 + 1_013_904_223) & 0xFFFFFFFF
    elif kind == ResourceProbeKind.crash:
        os._exit(70)
    elif kind == ResourceProbeKind.output:
        with (output_directory / "resource-output.bin").open("wb") as handle:
            while True:
                handle.write(b"x" * 1_000_000)
    elif kind == ResourceProbeKind.aggregate_output:
        index = 0
        while True:
            (output_directory / f"aggregate-{index:06d}.bin").write_bytes(b"x" * 250_000)
            index += 1
            time.sleep(0.01)
    elif kind == ResourceProbeKind.open_files:
        handles: list[Any] = []
        try:
            while True:
                handles.append(Path("/dev/null").open("rb"))
        except OSError:
            for handle in handles:
                handle.close()
            return WorkerResult(
                run_id=request.run_id,
                operation=request.operation,
                status=WorkerStatus.completed,
                reason_codes=["open_file_limit_enforced"],
            )
    raise WorkerExecutionError(f"resource probe {kind!r} was not contained")


def _png_dimensions(payload: bytes) -> tuple[int, int]:
    if len(payload) < 24 or payload[:8] != b"\x89PNG\r\n\x1a\n":
        raise WorkerExecutionError("renderer did not produce a valid PNG")
    return struct.unpack(">II", payload[16:24])


def _confined(root: Path, relative: str) -> Path:
    root = root.resolve()
    path = (root / relative).resolve()
    if path != root and root not in path.parents:
        raise WorkerExecutionError("worker path escaped the job directory")
    return path


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _bounded_message(value: str | bytes) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return " ".join(value.split())[:2_000] or "component returned no diagnostic"


def _stdout_text(result: subprocess.CompletedProcess[bytes]) -> str:
    return result.stdout.decode("utf-8", errors="replace")


__all__ = ["WorkerExecutionError", "execute_request"]
