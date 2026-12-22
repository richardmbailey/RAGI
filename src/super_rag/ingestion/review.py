"""Deterministic human-review decisions and offline visual review artifacts."""

from __future__ import annotations

import base64
import html
from dataclasses import dataclass

from super_rag.corpus.canonical import (
    PROJECTION_TEXT_VERSION,
    ContentHash,
    HashDomain,
    hash_content,
    projection_text_bytes,
)
from super_rag.ingestion.contracts import (
    DocumentElement,
    DocumentIR,
    DocumentReconstructionRecord,
    ExtractionAssurance,
    FormulaRecord,
    HumanReviewCorrection,
    HumanReviewRecord,
    ObservationType,
    ParseObservation,
    ReconstructionQualityStatus,
    ReviewDecision,
)
from super_rag.ingestion.projection import (
    MarkdownProjection,
    project_document_ir,
    validate_projection_round_trip,
)
from super_rag.ingestion.serialization import (
    RECONSTRUCTION_JSON_VERSION,
    reconstruction_json_bytes,
)


class ReconstructionReviewError(ValueError):
    """Raised when review evidence cannot authorize a reconstruction."""


@dataclass(frozen=True)
class ApprovedReviewOutcome:
    review: HumanReviewRecord
    document_ir: DocumentIR
    projection: MarkdownProjection
    reconstruction: DocumentReconstructionRecord
    artifact_payloads: dict[str, bytes]
    artifact_identities: dict[str, ContentHash]
    human_observations: list[ParseObservation]


def compare_observation_routes(
    observations: list[ParseObservation],
) -> list[dict[str, object]]:
    """Return stable page-level route comparisons without selecting new content."""

    by_page: dict[int, list[ParseObservation]] = {}
    for observation in observations:
        by_page.setdefault(observation.page_index, []).append(observation)
    comparisons: list[dict[str, object]] = []
    for page_index, page_observations in sorted(by_page.items()):
        routes: dict[str, list[ParseObservation]] = {}
        for observation in page_observations:
            routes.setdefault(observation.observation_type.value, []).append(observation)
        route_payload: dict[str, object] = {}
        for route, items in sorted(routes.items()):
            text = "\n".join(item.text or "" for item in items)
            route_payload[route] = {
                "observation_ids": sorted(item.observation_id for item in items),
                "text": text,
                "confidence_minimum": min(
                    (item.confidence for item in items if item.confidence is not None),
                    default=None,
                ),
                "warning_count": sum(len(item.warnings) for item in items),
            }
        comparisons.append(
            {
                "page_index": page_index,
                "routes": route_payload,
                "route_count": len(route_payload),
            }
        )
    return comparisons


def reject_reconstruction(
    reconstruction: DocumentReconstructionRecord,
    *,
    review_id: str,
    reviewer_reference: str,
    reason: str,
    reviewed_at: str,
    reviewed_element_ids: list[str],
) -> HumanReviewRecord:
    return HumanReviewRecord(
        review_id=review_id,
        reconstruction_hash=_identity(reconstruction_json_bytes(reconstruction)),
        reviewer_reference=reviewer_reference,
        decision=ReviewDecision.rejected,
        reason=reason,
        reviewed_element_ids=sorted(set(reviewed_element_ids)),
        reviewed_at=reviewed_at,
    )


def approve_reconstruction(
    document_ir: DocumentIR,
    reconstruction: DocumentReconstructionRecord,
    *,
    review_id: str,
    reviewer_reference: str,
    reason: str,
    reviewed_at: str,
    reviewed_element_ids: list[str],
    corrections: list[HumanReviewCorrection] | None = None,
) -> ApprovedReviewOutcome:
    """Apply a complete explicit review; incomplete reviews fail closed."""

    if reconstruction.document_id != document_ir.document_id or (
        reconstruction.document_version != document_ir.document_version
    ):
        raise ReconstructionReviewError("review inputs do not share document identity")
    if reconstruction.document_ir_hash != _identity(reconstruction_json_bytes(document_ir)):
        raise ReconstructionReviewError("reconstruction is not bound to the supplied DocumentIR")
    if reconstruction.quality_status != ReconstructionQualityStatus.review_required:
        raise ReconstructionReviewError("only review-required reconstructions can be approved")
    required = {element.element_id for element in document_ir.elements if element.requires_review}
    reviewed = set(reviewed_element_ids)
    unknown = reviewed - {element.element_id for element in document_ir.elements}
    if unknown:
        raise ReconstructionReviewError(f"review contains unknown element IDs: {sorted(unknown)!r}")
    missing = required - reviewed
    if missing:
        raise ReconstructionReviewError(
            f"review omits required policy-sensitive elements: {sorted(missing)!r}"
        )
    correction_items = list(corrections or [])
    correction_ids = [item.element_id for item in correction_items]
    if len(correction_ids) != len(set(correction_ids)):
        raise ReconstructionReviewError("review corrections contain duplicate element IDs")
    correction_by_id = {item.element_id: item for item in correction_items}
    elements_by_id = {element.element_id: element for element in document_ir.elements}
    for correction in correction_items:
        if correction.element_id not in reviewed:
            raise ReconstructionReviewError("corrected elements must be explicitly reviewed")
        element = elements_by_id.get(correction.element_id)
        if element is None:
            raise ReconstructionReviewError(
                f"correction references unknown element {correction.element_id!r}"
            )
        if element.text is None:
            raise ReconstructionReviewError("structural elements without text cannot be corrected")
        if element.text != correction.original_text:
            raise ReconstructionReviewError(
                f"correction original text differs for {correction.element_id!r}"
            )
    review = HumanReviewRecord(
        review_id=review_id,
        reconstruction_hash=_identity(reconstruction_json_bytes(reconstruction)),
        reviewer_reference=reviewer_reference,
        decision=ReviewDecision.approved,
        reason=reason,
        reviewed_element_ids=sorted(reviewed),
        corrections=correction_items,
        reviewed_at=reviewed_at,
    )
    human_observations = [
        _human_correction_observation(
            elements_by_id[correction.element_id],
            correction,
            review_id=review_id,
            reviewer_reference=reviewer_reference,
        )
        for correction in correction_items
    ]
    human_observation_by_element = {
        correction.element_id: observation
        for correction, observation in zip(correction_items, human_observations, strict=True)
    }
    updated_elements = [
        _review_element(
            element,
            correction=correction_by_id.get(element.element_id),
            human_observation=human_observation_by_element.get(element.element_id),
        )
        if element.element_id in reviewed
        else element
        for element in document_ir.elements
    ]
    updated_formulas = [
        _review_formula(formula, correction=correction_by_id.get(formula.element_id))
        if formula.element_id in reviewed
        else formula
        for formula in document_ir.formulas
    ]
    updated_tables = [
        table.model_copy(
            update={
                "cells": [
                    cell.model_copy(
                        update={"text": correction_by_id[cell.element_id].corrected_text}
                    )
                    if cell.element_id in correction_by_id
                    else cell
                    for cell in table.cells
                ]
            }
        )
        for table in document_ir.tables
    ]
    reviewed_ir = document_ir.model_copy(
        update={
            "elements": updated_elements,
            "tables": updated_tables,
            "formulas": updated_formulas,
        }
    )
    reviewed_ir = DocumentIR.model_validate(reviewed_ir.model_dump(mode="json"))
    projection = project_document_ir(reviewed_ir)
    validate_projection_round_trip(reviewed_ir, projection)
    ir_payload = reconstruction_json_bytes(reviewed_ir)
    projection_payload = reconstruction_json_bytes(projection.record)
    markdown_payload = projection_text_bytes(projection.markdown)
    review_payload = reconstruction_json_bytes(review)
    identities = {
        "document-ir": _identity(ir_payload),
        "projection": _identity(projection_payload),
        "markdown": hash_content(
            markdown_payload,
            domain=HashDomain.projection_text,
            canonicalization_version=PROJECTION_TEXT_VERSION,
        ),
        "review": _identity(review_payload),
    }
    observation_payloads: dict[str, bytes] = {}
    for index, observation in enumerate(human_observations):
        name = f"review-observation-{index:08d}"
        payload = reconstruction_json_bytes(observation)
        observation_payloads[name] = payload
        identities[name] = _identity(payload)
    metrics = reconstruction.quality_metrics
    if metrics is None:
        raise ReconstructionReviewError("review-required reconstruction has no quality metrics")
    updated_metrics = metrics.model_copy(
        update={
            "cross_checked_sensitive_fraction": 1.0,
            "unresolved_disagreement_count": 0,
        }
    )
    reviewed_reconstruction = reconstruction.model_copy(
        update={
            "reconstruction_id": f"{reconstruction.reconstruction_id}:review:{review_id}",
            "document_ir_hash": identities["document-ir"],
            "projection_hashes": [identities["projection"], identities["markdown"]],
            "review_record_hashes": [
                *reconstruction.review_record_hashes,
                identities["review"],
            ],
            "parse_observation_hashes": [
                *reconstruction.parse_observation_hashes,
                *(identities[name] for name in sorted(observation_payloads)),
            ],
            "quality_status": ReconstructionQualityStatus.passed,
            "minimum_extraction_assurance": _minimum_assurance(updated_elements),
            "quality_metrics": updated_metrics,
            "publication_eligible": True,
            "reasons": [],
        }
    )
    reviewed_reconstruction = DocumentReconstructionRecord.model_validate(
        reviewed_reconstruction.model_dump(mode="json")
    )
    reconstruction_payload = reconstruction_json_bytes(reviewed_reconstruction)
    identities["reconstruction"] = _identity(reconstruction_payload)
    return ApprovedReviewOutcome(
        review=review,
        document_ir=reviewed_ir,
        projection=projection,
        reconstruction=reviewed_reconstruction,
        artifact_payloads={
            "document-ir": ir_payload,
            "projection": projection_payload,
            "markdown": markdown_payload,
            "review": review_payload,
            **observation_payloads,
            "reconstruction": reconstruction_payload,
        },
        artifact_identities=identities,
        human_observations=human_observations,
    )


def render_review_html(
    document_ir: DocumentIR,
    reconstruction: DocumentReconstructionRecord,
    *,
    page_render_payloads: dict[int, bytes] | None = None,
) -> str:
    """Create a standalone, script-free region review artifact."""

    renders = page_render_payloads or {}
    element_map = {element.element_id: element for element in document_ir.elements}
    pages: list[str] = []
    for page in document_ir.pages:
        geometry = page.geometry
        image = ""
        payload = renders.get(page.page_index)
        if payload is not None:
            encoded = base64.b64encode(payload).decode("ascii")
            image = (
                f'<image href="data:image/png;base64,{encoded}" x="0" y="0" '
                f'width="{geometry.width}" height="{geometry.height}" preserveAspectRatio="none"/>'
            )
        overlays: list[str] = []
        rows: list[str] = []
        for element_id in page.element_ids:
            element = element_map[element_id]
            css_class = "needs-review" if element.requires_review else "observed"
            if element.bounding_box is not None:
                box = element.bounding_box
                overlays.append(
                    f'<rect class="{css_class}" x="{box.x0}" y="{box.y0}" '
                    f'width="{box.x1 - box.x0}" height="{box.y1 - box.y0}"/>'
                )
            rows.append(
                "<tr>"
                f"<td><code>{html.escape(element.element_id)}</code></td>"
                f"<td>{html.escape(element.element_type.value)}</td>"
                f"<td>{html.escape(element.extraction_assurance.value)}</td>"
                f"<td>{'yes' if element.requires_review else 'no'}</td>"
                f"<td>{html.escape(element.text or '')}</td>"
                "</tr>"
            )
        pages.append(
            f"<section><h2>Page {page.page_index + 1}</h2>"
            f'<svg viewBox="0 0 {geometry.width} {geometry.height}" '
            'role="img" aria-label="Page regions">'
            f'<rect class="page" x="0" y="0" width="{geometry.width}" '
            f'height="{geometry.height}"/>{image}{"".join(overlays)}</svg>'
            "<table><thead><tr><th>Element</th><th>Type</th><th>Assurance</th>"
            f"<th>Needs review</th><th>Text</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
            "</section>"
        )
    return (
        "<!doctype html><html><head><meta charset=\"utf-8\">"
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; "
        "img-src data:; style-src 'unsafe-inline'\">"
        "<title>Super-RAG reconstruction review</title><style>"
        "body{font:14px system-ui;margin:2rem;line-height:1.4}svg{width:min(100%,900px);"
        "max-height:70vh;border:1px solid #777;background:#fff}.page{fill:#fff}.observed{fill:none;"
        "stroke:#1677ff;stroke-width:1}.needs-review{fill:rgba(220,40,40,.15);stroke:#dc2828;"
        "stroke-width:2}table{border-collapse:collapse;width:100%;margin:1rem 0 3rem}td,th{"
        "border:1px solid #bbb;padding:.35rem;text-align:left;vertical-align:top}code{font-size:.85em}"
        "</style></head><body><h1>Super-RAG reconstruction review</h1>"
        f"<p>Document <code>{html.escape(document_ir.document_id)}</code>; reconstruction "
        f"<code>{html.escape(reconstruction.reconstruction_id)}</code>; decision "
        f"<strong>{html.escape(reconstruction.quality_status.value)}</strong>.</p>"
        "<p>Red regions require explicit review. Blue regions are retained observations. "
        "A blank page background means no page render artifact was retained; the recorded "
        "coordinate system and text remain visible.</p>"
        f"{''.join(pages)}</body></html>"
    )


def _review_element(
    element: DocumentElement,
    *,
    correction: HumanReviewCorrection | None,
    human_observation: ParseObservation | None,
) -> DocumentElement:
    alternatives = list(element.alternative_observation_ids)
    selected_observation_id = element.selected_observation_id
    text = element.text
    if correction is not None:
        if human_observation is None:
            raise ReconstructionReviewError("human correction has no binding observation")
        if selected_observation_id is not None:
            alternatives.append(selected_observation_id)
        selected_observation_id = human_observation.observation_id
        text = correction.corrected_text
    return element.model_copy(
        update={
            "extraction_assurance": ExtractionAssurance.human_reviewed,
            "requires_review": False,
            "text": text,
            "selected_observation_id": selected_observation_id,
            "alternative_observation_ids": sorted(set(alternatives)),
            "warnings": [
                warning
                for warning in element.warnings
                if "requires cross-route or human review" not in warning.casefold()
                and "lacks an independent agreeing observation" not in warning.casefold()
            ],
        }
    )


def _review_formula(
    formula: FormulaRecord,
    *,
    correction: HumanReviewCorrection | None,
) -> FormulaRecord:
    source_text = formula.source_text
    normalized_markup = formula.normalized_markup
    if correction is not None:
        source_text = correction.corrected_text
        normalized_markup = correction.corrected_text.removeprefix("Formula:").strip()
    return formula.model_copy(
        update={
            "assurance": ExtractionAssurance.human_reviewed,
            "source_text": source_text,
            "normalized_markup": normalized_markup,
            "warnings": [
                warning
                for warning in formula.warnings
                if "lacks an independent agreeing observation" not in warning.casefold()
            ],
        }
    )


def _human_correction_observation(
    element: DocumentElement,
    correction: HumanReviewCorrection,
    *,
    review_id: str,
    reviewer_reference: str,
) -> ParseObservation:
    specification_hash = _identity(
        reconstruction_json_bytes(
            {
                "schema_version": "super-rag-human-correction-route.v1",
                "review_id": review_id,
                "reviewer_reference": reviewer_reference,
            }
        )
    )
    return ParseObservation(
        observation_id=f"observation:{review_id}:{element.element_id}:human-correction",
        document_id=element.document_id,
        document_version=element.document_version,
        page_index=element.page_index,
        parser_id=reviewer_reference,
        parser_version_or_model_revision=review_id,
        parser_specification_hash=specification_hash,
        observation_type=ObservationType.human_review,
        element_type=element.element_type,
        text=correction.corrected_text,
        bounding_box=element.bounding_box,
        coordinate_space_id=element.coordinate_space_id,
        geometry_status=element.geometry_status,
        geometry_reason=element.geometry_reason,
        warnings=[f"Human correction: {correction.reason}"],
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


def _identity(payload: bytes) -> ContentHash:
    return hash_content(
        payload,
        domain=HashDomain.canonical_json,
        canonicalization_version=RECONSTRUCTION_JSON_VERSION,
    )


__all__ = [
    "ApprovedReviewOutcome",
    "ReconstructionReviewError",
    "approve_reconstruction",
    "compare_observation_routes",
    "reject_reconstruction",
    "render_review_html",
]
