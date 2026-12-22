"""Strict reconstruction, geometry, table, formula, and projection contracts."""

from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from super_rag.corpus.canonical import HashDomain, hash_content
from super_rag.ingestion import worker_core
from super_rag.ingestion.contracts import (
    AffineTransform,
    BoundingBox,
    ComponentCandidate,
    ComponentDecision,
    CoordinateUnit,
    CoverageStatus,
    DocumentElement,
    DocumentIR,
    DocumentPage,
    DocumentPreflightRecord,
    DocumentReconstructionRecord,
    ElementType,
    ExtractionAssurance,
    GeometryStatus,
    HumanReviewCorrection,
    HumanReviewRecord,
    MarkdownProjectionRecord,
    PageGeometry,
    PreflightStatus,
    ProjectionMapping,
    ProjectionSpanKind,
    ReconstructionLimits,
    ReconstructionQualityMetrics,
    ReconstructionQualityStatus,
    ReconstructionSecurityStatus,
    ReviewDecision,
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


def _identity(payload: bytes = b"fixture"):
    return hash_content(
        payload,
        domain=HashDomain.raw_bytes,
        canonicalization_version="raw-bytes.v1",
    )


def _geometry(page_index: int = 0) -> PageGeometry:
    return PageGeometry(
        page_index=page_index,
        width=612,
        height=792,
        unit=CoordinateUnit.pdf_point,
        rotation_degrees=0,
        source_to_canonical_transform=AffineTransform(values=(1, 0, 0, 1, 0, 0)),
        coordinate_space_id=f"page:{page_index}:canonical",
        numeric_precision=3,
        media_box=BoundingBox(x0=0, y0=0, x1=612, y1=792),
        crop_box=BoundingBox(x0=0, y0=0, x1=612, y1=792),
    )


def _element(element_id: str, order: int) -> DocumentElement:
    return DocumentElement(
        element_id=element_id,
        document_id="document:test",
        document_version="raw:1",
        page_index=0,
        element_type=ElementType.paragraph,
        bounding_box=BoundingBox(x0=10, y0=10 + order * 20, x1=300, y1=25 + order * 20),
        coordinate_space_id="page:0:canonical",
        geometry_status=GeometryStatus.available,
        reading_order_index=order,
        selected_observation_id=f"observation:{order}",
        text=f"Line {order}",
        extraction_assurance=ExtractionAssurance.single_route,
    )


def test_affine_transform_round_trips_and_rejects_singular_values() -> None:
    transform = AffineTransform(values=(2, 0, 0, 3, 4, 5))
    point = transform.apply(7, 11)
    assert transform.inverse().apply(*point) == pytest.approx((7, 11))
    with pytest.raises(ValidationError, match="invertible"):
        AffineTransform(values=(1, 2, 2, 4, 0, 0))


def test_preflight_cannot_pass_prohibited_or_oversized_content() -> None:
    base = {
        "preflight_id": "preflight:test",
        "run_id": "run:test",
        "raw_file_hash": _identity(),
        "detected_format": "pdf",
        "byte_size": 100,
        "limits": ReconstructionLimits(max_file_bytes=1_000),
        "page_count": 1,
        "object_count": 2,
        "maximum_page_width": 612,
        "maximum_page_height": 792,
        "estimated_decompression_ratio": 1.0,
        "encrypted": False,
        "embedded_file_count": 0,
        "active_content_count": 0,
        "external_reference_count": 0,
        "malformed": False,
        "status": PreflightStatus.passed,
        "findings": [],
    }
    assert DocumentPreflightRecord.model_validate(base).status == PreflightStatus.passed
    dangerous = deepcopy(base)
    dangerous["findings"] = [
        SecurityFinding(
            code="active_content",
            severity=SecuritySeverity.prohibited,
            detail="JavaScript action found",
        )
    ]
    with pytest.raises(ValidationError, match="unsafe preflight"):
        DocumentPreflightRecord.model_validate(dangerous)
    oversized = deepcopy(base)
    oversized["byte_size"] = 1_001
    with pytest.raises(ValidationError, match="unsafe preflight"):
        DocumentPreflightRecord.model_validate(oversized)



def test_extended_wall_limit_round_trips_without_extending_cpu_limit() -> None:
    request = WorkerRequest(
        operation=WorkerOperation.preflight,
        run_id="worker:offline-preparation",
        document_id="document:test",
        document_version="raw:1",
        input_relative_path="input/source.pdf",
        output_relative_path="outputs",
        limits=ReconstructionLimits(max_wall_seconds=14_400, max_cpu_seconds=1_800),
    )
    assert WorkerRequest.model_validate_json(request.model_dump_json()) == request
    assert ReconstructionLimits().max_wall_seconds == 120
    with pytest.raises(ValidationError, match="max_wall_seconds"):
        ReconstructionLimits(max_wall_seconds=14_401)
    with pytest.raises(ValidationError, match="max_cpu_seconds"):
        ReconstructionLimits(max_cpu_seconds=3_601)


def test_document_ir_rejects_out_of_page_geometry_and_reading_order_cycle() -> None:
    first = _element("element:1", 0)
    second = _element("element:2", 1)
    base = {
        "document_id": "document:test",
        "document_version": "raw:1",
        "raw_file_hash": _identity(),
        "preflight_id": "preflight:test",
        "pages": [
            DocumentPage(
                page_index=0,
                geometry=_geometry(),
                classification_id="classification:0",
                element_ids=[first.element_id, second.element_id],
            )
        ],
        "elements": [first, second],
        "reading_order": [
            {"from_element_id": "element:1", "to_element_id": "element:2", "relation": "next"}
        ],
    }
    assert len(DocumentIR.model_validate(base).elements) == 2
    cyclic = deepcopy(base)
    cyclic["reading_order"].append(
        {"from_element_id": "element:2", "to_element_id": "element:1", "relation": "next"}
    )
    with pytest.raises(ValidationError, match="reading order contains a cycle"):
        DocumentIR.model_validate(cyclic)
    outside = deepcopy(base)
    outside["elements"][0] = outside["elements"][0].model_copy(
        update={"bounding_box": BoundingBox(x0=10, y0=10, x1=700, y1=20)}
    )
    with pytest.raises(ValidationError, match="outside its page"):
        DocumentIR.model_validate(outside)


def test_document_ir_requires_reciprocal_acyclic_same_page_hierarchy() -> None:
    parent = _element("element:parent", 0).model_copy(
        update={"child_element_ids": ["element:child"]}
    )
    child = _element("element:child", 1).model_copy(
        update={"parent_element_id": "element:parent"}
    )
    base = {
        "document_id": "document:test",
        "document_version": "raw:1",
        "raw_file_hash": _identity(),
        "preflight_id": "preflight:test",
        "pages": [
            DocumentPage(
                page_index=0,
                geometry=_geometry(),
                classification_id="classification:0",
                element_ids=[parent.element_id, child.element_id],
            )
        ],
        "elements": [parent, child],
    }
    assert DocumentIR.model_validate(base).elements[1].parent_element_id == parent.element_id
    asymmetric = deepcopy(base)
    asymmetric["elements"][0] = parent.model_copy(update={"child_element_ids": []})
    with pytest.raises(ValidationError, match="not reciprocal"):
        DocumentIR.model_validate(asymmetric)
    cyclic = deepcopy(base)
    cyclic["elements"] = [
        parent.model_copy(update={"parent_element_id": child.element_id}),
        child.model_copy(update={"child_element_ids": [parent.element_id]}),
    ]
    with pytest.raises(ValidationError, match="element hierarchy contains a cycle"):
        DocumentIR.model_validate(cyclic)


def test_document_ir_rejects_a_table_cell_from_another_page() -> None:
    table = _element("element:table", 0).model_copy(
        update={
            "element_type": ElementType.table,
            "child_element_ids": ["element:cell"],
        }
    )
    cell = _element("element:cell", 0).model_copy(
        update={
            "page_index": 1,
            "element_type": ElementType.table_cell,
            "parent_element_id": table.element_id,
            "coordinate_space_id": "page:1:canonical",
        }
    )
    payload = {
        "document_id": "document:test",
        "document_version": "raw:1",
        "raw_file_hash": _identity(),
        "preflight_id": "preflight:test",
        "pages": [
            DocumentPage(
                page_index=0,
                geometry=_geometry(0),
                classification_id="classification:0",
                element_ids=[table.element_id],
            ),
            DocumentPage(
                page_index=1,
                geometry=_geometry(1),
                classification_id="classification:1",
                element_ids=[cell.element_id],
            ),
        ],
        "elements": [table, cell],
        "tables": [
            TableStructure(
                table_id="table:cross-page",
                page_index=0,
                element_id=table.element_id,
                row_count=1,
                column_count=1,
                cells=[
                    TableCell(
                        cell_id="cell:cross-page",
                        row_index=0,
                        column_index=0,
                        text=cell.text or "Line 0",
                        element_id=cell.element_id,
                    )
                ],
            )
        ],
    }

    with pytest.raises(ValidationError, match="hierarchy cannot cross pages"):
        DocumentIR.model_validate(payload)


def test_table_spans_cannot_overlap_or_escape_table() -> None:
    valid = TableStructure(
        table_id="table:1",
        page_index=0,
        element_id="element:table",
        row_count=2,
        column_count=2,
        cells=[
            TableCell(
                cell_id="cell:header",
                row_index=0,
                column_index=0,
                column_span=2,
                text="Header",
                element_id="element:header",
                is_header=True,
            ),
            TableCell(
                cell_id="cell:a",
                row_index=1,
                column_index=0,
                text="A",
                element_id="element:a",
            ),
            TableCell(
                cell_id="cell:b",
                row_index=1,
                column_index=1,
                text="B",
                element_id="element:b",
            ),
        ],
    )
    assert valid.column_count == 2
    payload = valid.model_dump(mode="json")
    payload["cells"][2]["column_index"] = 0
    with pytest.raises(ValidationError, match="overlap"):
        TableStructure.model_validate(payload)
    payload = valid.model_dump(mode="json")
    payload["cells"][2]["column_index"] = 2
    with pytest.raises(ValidationError, match="span exceeds"):
        TableStructure.model_validate(payload)


def test_projection_requires_complete_gap_free_typed_mapping() -> None:
    base = {
        "projection_id": "projection:test",
        "document_ir_hash": _identity(b"ir"),
        "generator_specification_hash": _identity(b"generator"),
        "markdown_hash": _identity(b"# A"),
        "markdown_character_count": 3,
        "mappings": [
            ProjectionMapping(
                start=0,
                end=2,
                kind=ProjectionSpanKind.exporter_syntax,
            ),
            ProjectionMapping(
                start=2,
                end=3,
                kind=ProjectionSpanKind.content,
                element_ids=["element:a"],
                source_region_ids=["region:a"],
            ),
        ],
    }
    assert MarkdownProjectionRecord.model_validate(base).markdown_character_count == 3
    gap = deepcopy(base)
    gap["mappings"][1] = gap["mappings"][1].model_copy(update={"start": 3, "end": 4})
    with pytest.raises(ValidationError, match="gap free"):
        MarkdownProjectionRecord.model_validate(gap)
    with pytest.raises(ValidationError, match="require source elements"):
        ProjectionMapping(start=0, end=1, kind=ProjectionSpanKind.content)


def test_partial_and_publication_eligibility_cannot_overclaim() -> None:
    metrics = ReconstructionQualityMetrics(
        included_page_fraction=0.5,
        mapped_content_fraction=1,
        elements_with_geometry_fraction=1,
        cross_checked_sensitive_fraction=1,
        unresolved_disagreement_count=0,
        projection_round_trip_passed=True,
        reading_order_acyclic=True,
        table_topology_passed=True,
        formula_binding_passed=True,
        page_completeness_passed=True,
        hierarchy_passed=True,
        figure_caption_association_passed=True,
        footnote_binding_passed=True,
        minimum_selected_text_confidence=1.0,
    )
    base = {
        "reconstruction_id": "reconstruction:test",
        "document_id": "document:test",
        "document_version": "raw:1",
        "raw_file_hash": _identity(),
        "preflight_record_hash": _identity(b"preflight"),
        "component_registry_hash": _identity(b"component-registry"),
        "page_classification_hashes": [
            _identity(b"classification-0"),
            _identity(b"classification-1"),
        ],
        "parse_observation_hashes": [_identity(b"observation")],
        "document_ir_hash": _identity(b"ir"),
        "projection_hashes": [
            _identity(b"projection"),
            _identity(b"markdown"),
        ],
        "included_page_indexes": [0],
        "excluded_page_indexes": [1],
        "prohibited_claim_scopes": ["document-wide absence", "completeness"],
        "coverage_status": CoverageStatus.approved_partial,
        "security_status": ReconstructionSecurityStatus.passed,
        "quality_status": ReconstructionQualityStatus.passed,
        "minimum_extraction_assurance": ExtractionAssurance.single_route,
        "quality_metrics": metrics,
        "publication_eligible": True,
    }
    assert DocumentReconstructionRecord.model_validate(base).publication_eligible
    overclaim = deepcopy(base)
    overclaim["prohibited_claim_scopes"] = []
    with pytest.raises(ValidationError, match="prohibited scopes"):
        DocumentReconstructionRecord.model_validate(overclaim)
    contradictory = deepcopy(base)
    contradictory["publication_eligible"] = False
    contradictory["reasons"] = ["operator set false"]
    with pytest.raises(ValidationError, match="does not match"):
        DocumentReconstructionRecord.model_validate(contradictory)


def _subscript_line(
    *, x: float = 37.02, top: float = 14, bottom: float = 21, suffix: str = "max",
    symbol_top: float = 10, symbol_bottom: float = 20, in_text: bool = True, operator: str = "=",
) -> dict[str, object]:
    context = '<word yMin="10" yMax="20">Outlet</word><word yMin="10" yMax="20">rate</word>'
    page = f"""<page width="220" height="200">
      <line xMin="1" yMin="7" xMax="190" yMax="25">
        {context if in_text else ""}
        <word xMin="31" xMax="37" yMin="{symbol_top}" yMax="{symbol_bottom}">v</word>
        <word xMin="{x}" xMax="49" yMin="{top}" yMax="{bottom}">{suffix}</word>
        <word>{operator}</word><word>\u22121.6</word><word>±</word><word>0.3</word><word>m/s</word>
      </line>
    </page>"""
    line: dict[str, object] = worker_core._parse_bbox_layout(page, metadata={})[0]["lines"][0]
    return line


def test_subscript_can_be_checked_against_one_complete_layout_column() -> None:
    line = _subscript_line()
    left = "Outlet rate vmax = \u22121.6 ± 0.3 m/s"
    assert line["text"] == "Outlet rate v max = \u22121.6 ± 0.3 m/s"
    assert not worker_core._layout_text_contains(str(line["text"]), left)
    assert worker_core._native_agrees(line, left + "        Other column")
    assert worker_core._native_agrees(line, "Prior row\nSome text      " + left)
    assert worker_core._native_agrees(line, "  Outlet rate   vmax = \u22121.6 ± 0.3 m/s ")
    assert line["text"] == "Outlet rate v max = \u22121.6 ± 0.3 m/s"


@pytest.mark.parametrize("layout", [
    "Outlet rate vmax = 1.6 ± 0.3 m/s", "Outlet rate vmax = \u22121.8 ± 0.3 m/s",
    "Outlet rate vmax = \u22121.6 + 0.3 m/s", "Outlet rate vmax = \u22121.6 ± 0.3 M/s",
    "Outlet rate vmax = \u22121.6 ± 0.3 m/s²", "Outlet rate vmax = \u22121.6 ± 0.3 ms",
    "Outlet rate vmax = \u22121.6 ± 0.3\nm/s", "Outlet rate vmax = \u22121.6        ± 0.3 m/s",
    "Outlet rate vmax = \u22121.6 ± 0.3 m/s\nOutlet rate vmax = \u22121.6 ± 0.3 m/s",
    "Outlet rate vmin = \u22121.6 ± 0.3 m/s", "Outlet rate vmax = \u221216 ± 0.3 m/s",
    "Earlier Outlet rate vmax = \u22121.6 ± 0.3 m/s", "", "Outlet rate vmax = \u22121.6 ± 0.3 m/s extra",
])
def test_subscript_join_still_requires_an_exact_unambiguous_line(layout: str) -> None:
    assert not worker_core._native_agrees(_subscript_line(), layout)


@pytest.mark.parametrize("x,top,bottom", [
    (39, 14, 21), (34, 14, 21), (37, 10, 20), (37, 8, 15),
    (37, 10, 17), (37, 18, 19), (37, 20, 27), (37, 19, 13),
])
def test_subscript_needs_an_attached_smaller_lower_word(x: float, top: float, bottom: float) -> None:
    line = _subscript_line(x=x, top=top, bottom=bottom)
    assert not worker_core._native_agrees(line, "Outlet rate vmax = \u22121.6 ± 0.3 m/s")


def test_subscript_uses_the_surrounding_text_baseline() -> None:
    line = _subscript_line(symbol_top=8, symbol_bottom=22)
    assert worker_core._native_agrees(line, "Outlet rate vmax = \u22121.6 ± 0.3 m/s")


@pytest.mark.parametrize("operator", ["\u00bc", "\u215e", "\u2075", "\ufffd", "\ue025"])
def test_subscript_does_not_clear_an_ambiguous_glyph(operator: str) -> None:
    # Both readings of a PDF can reproduce the same character mapping error.
    line = _subscript_line(operator=operator)
    assert not worker_core._native_agrees(line, f"Outlet rate vmax {operator} \u22121.6 ± 0.3 m/s")


def test_subscript_does_not_admit_detached_formulas() -> None:
    assert not worker_core._native_agrees(
        _subscript_line(in_text=False), "vmax = \u22121.6 ± 0.3 m/s",
    )


def test_subscript_cannot_join_ordinary_words_or_ocr() -> None:
    assert not worker_core._native_agrees(
        {"text": "Outlet rate v max = \u22121.6 ± 0.3 m/s"}, "Outlet rate vmax = \u22121.6 ± 0.3 m/s",
    )
    assert not worker_core._native_agrees(
        _subscript_line(suffix="MAX"), "Outlet rate vMAX = \u22121.6 ± 0.3 m/s",
    )
    assert worker_core._native_agrees({"text": "Original value"}, "Original value")


def test_approved_component_must_be_pinned_local_and_offline() -> None:
    base = {
        "component_id": "component:native",
        "component_kind": "native_pdf",
        "name": "native",
        "version": "1",
        "source_url": "https://example.invalid/native",
        "source_revision": "revision-1",
        "licence_id": "BSD-3-Clause",
        "executable_path": "/opt/example/native",
        "executable_hash": _identity(b"binary"),
        "dependency_inventory": [
            {
                "dependency_path": "/opt/example/native",
                "file_hash": _identity(b"binary"),
                "linked_from_paths": [],
                "resolution_status": "resolved",
            }
        ],
        "dependency_inventory_hash": _identity(b"dependencies"),
        "no_fee": True,
        "remote_code_required": False,
        "runtime_network_required": False,
        "install_hooks_reviewed": True,
        "vulnerability_decision": "No unresolved prohibited issue in the reviewed record.",
        "resource_profile": "CPU-only bounded subprocess.",
        "decision": ComponentDecision.approved,
        "decision_reason": "Approved for contained evaluation.",
    }
    assert ComponentCandidate.model_validate(base).decision == ComponentDecision.approved
    remote = deepcopy(base)
    remote["runtime_network_required"] = True
    with pytest.raises(ValidationError, match="no-fee, local, and offline"):
        ComponentCandidate.model_validate(remote)
    unpinned = deepcopy(base)
    unpinned["executable_hash"] = None
    with pytest.raises(ValidationError, match="path and hash"):
        ComponentCandidate.model_validate(unpinned)


def test_human_review_and_worker_envelopes_reject_ambiguous_bindings() -> None:
    correction = HumanReviewCorrection(
        element_id="element:1",
        original_text="old",
        corrected_text="new",
        reason="The source region shows the corrected text.",
    )
    review = HumanReviewRecord(
        review_id="review:1",
        reconstruction_hash=_identity(b"reconstruction"),
        reviewer_reference="reviewer:fixture",
        decision=ReviewDecision.approved,
        reason="All required regions were inspected.",
        reviewed_element_ids=["element:1"],
        corrections=[correction],
        reviewed_at="2026-07-28T10:00:00Z",
    )
    assert review.corrections == [correction]
    with pytest.raises(ValidationError, match="explicit timezone"):
        HumanReviewRecord.model_validate(
            {**review.model_dump(mode="json"), "reviewed_at": "2026-07-28T10:00:00"}
        )
    with pytest.raises(ValidationError, match="rejected reviews"):
        HumanReviewRecord.model_validate(
            {**review.model_dump(mode="json"), "decision": "rejected"}
        )

    component = ComponentCandidate.model_validate(
        {
            "component_id": "component:native",
            "component_kind": "native_pdf",
            "name": "native",
            "version": "1",
            "source_url": "https://example.invalid/native",
            "source_revision": "revision-1",
            "licence_id": "BSD-3-Clause",
            "executable_path": "/opt/example/native",
            "executable_hash": _identity(b"binary"),
            "dependency_inventory": [
                {
                    "dependency_path": "/opt/example/native",
                    "file_hash": _identity(b"binary"),
                    "linked_from_paths": [],
                    "resolution_status": "resolved",
                }
            ],
            "dependency_inventory_hash": _identity(b"dependencies"),
            "no_fee": True,
            "remote_code_required": False,
            "runtime_network_required": False,
            "install_hooks_reviewed": True,
            "vulnerability_decision": "Reviewed fixture component.",
            "resource_profile": "Bounded fixture component.",
            "decision": "approved",
            "decision_reason": "Fixture only.",
        }
    )
    with pytest.raises(ValidationError, match="component IDs must be unique"):
        WorkerRequest(
            operation=WorkerOperation.preflight,
            run_id="worker:duplicate-components",
            document_id="document:test",
            document_version="raw:1",
            input_relative_path="input/source.pdf",
            output_relative_path="outputs",
            components=[component, component],
        )
    artifact = WorkerArtifact(
        name="first",
        relative_path="outputs/shared.json",
        identity=_identity(b"artifact"),
        byte_size=8,
    )
    with pytest.raises(ValidationError, match="artifact paths must be unique"):
        WorkerResult(
            run_id="worker:duplicate-artifacts",
            operation=WorkerOperation.preflight,
            status=WorkerStatus.completed,
            artifacts=[artifact, artifact.model_copy(update={"name": "second"})],
        )
