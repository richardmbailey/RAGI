"""Reconstruction-owned logical paragraph behaviour and provenance tests."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest
from pydantic import ValidationError

from super_rag.corpus.canonical import HashDomain, hash_content
from super_rag.ingestion.contracts import (
    AffineTransform,
    BoundingBox,
    CoordinateUnit,
    DocumentElement,
    DocumentIR,
    DocumentPage,
    ElementType,
    ExtractionAssurance,
    GeometryStatus,
    PageGeometry,
    ReadingOrderEdge,
)
from super_rag.ingestion.paragraphs import (
    PARAGRAPH_RECONSTRUCTION_VERSION,
    ParagraphBoundaryReason,
    ParagraphExclusionReason,
    reconstruct_logical_paragraphs,
    validate_logical_paragraph_structure,
)
from super_rag.ingestion.serialization import reconstruction_json_bytes
from super_rag.text_mapping import (
    SourceTextRange,
    TextMappingOperation,
    TextMappingSegment,
    validate_text_mapping,
)


def _element(
    suffix: str,
    *,
    page_index: int,
    text: str,
    box: tuple[float, float, float, float] | None,
    order: int,
    element_type: ElementType = ElementType.paragraph,
    section_path: tuple[str, ...] = ("Section",),
    requires_review: bool = False,
    language: str | None = "en",
) -> DocumentElement:
    return DocumentElement(
        element_id=f"element:{suffix}",
        document_id="document:paragraphs",
        document_version="raw:v1",
        page_index=page_index,
        element_type=element_type,
        bounding_box=(
            BoundingBox(x0=box[0], y0=box[1], x1=box[2], y1=box[3])
            if box is not None
            else None
        ),
        coordinate_space_id=f"page:{page_index}:canonical" if box is not None else None,
        geometry_status=(GeometryStatus.available if box is not None else GeometryStatus.unavailable),
        geometry_reason=None if box is not None else "fixture has no trustworthy geometry",
        reading_order_index=order,
        selected_observation_id=f"observation:{suffix}",
        text=text,
        extraction_assurance=ExtractionAssurance.single_route,
        section_path=list(section_path),
        requires_review=requires_review,
        language=language,
    )


def _document(
    elements: list[DocumentElement],
    *,
    cross_page_continuation: bool = False,
) -> DocumentIR:
    page_indexes = sorted({element.page_index for element in elements})
    pages = [
        DocumentPage(
            page_index=page_index,
            geometry=PageGeometry(
                page_index=page_index,
                width=612,
                height=792,
                unit=CoordinateUnit.pdf_point,
                rotation_degrees=0,
                source_to_canonical_transform=AffineTransform(
                    values=(1, 0, 0, 1, 0, 0)
                ),
                coordinate_space_id=f"page:{page_index}:canonical",
                numeric_precision=3,
            ),
            classification_id=f"classification:{page_index}",
            element_ids=[
                element.element_id
                for element in elements
                if element.page_index == page_index
            ],
        )
        for page_index in page_indexes
    ]
    edges: list[ReadingOrderEdge] = []
    for page_index in page_indexes:
        page_elements = [
            element for element in elements if element.page_index == page_index
        ]
        for left, right in pairwise(page_elements):
            edges.append(
                ReadingOrderEdge(
                    from_element_id=left.element_id,
                    to_element_id=right.element_id,
                    relation="next",
                )
            )
    if cross_page_continuation:
        for left_page, right_page in pairwise(page_indexes):
            left = [element for element in elements if element.page_index == left_page][-1]
            right = next(element for element in elements if element.page_index == right_page)
            edges.append(
                ReadingOrderEdge(
                    from_element_id=left.element_id,
                    to_element_id=right.element_id,
                    relation="continuation",
                )
            )
    return DocumentIR(
        document_id="document:paragraphs",
        document_version="raw:v1",
        raw_file_hash=hash_content(
            b"paragraph-fixture",
            domain=HashDomain.raw_bytes,
            canonicalization_version="raw-bytes.v1",
        ),
        preflight_id="preflight:paragraphs",
        pages=pages,
        elements=elements,
        reading_order=edges,
    )


def _leaf_ids(document_ir: DocumentIR) -> dict[str, str]:
    return {
        element.element_id: f"leaf:{index}"
        for index, element in enumerate(document_ir.elements)
        if element.element_type
        in {ElementType.paragraph, ElementType.recommendation, ElementType.list_item}
        and not element.requires_review
    }


def test_wrapped_lines_form_one_exact_mapped_paragraph_and_gap_starts_another() -> None:
    document_ir = _document(
        [
            _element("1", page_index=0, text="Complex sys-", box=(50, 100, 560, 112), order=0),
            _element("2", page_index=0, text="tems can be modelled.", box=(50, 114, 420, 126), order=1),
            _element("3", page_index=0, text="A separated paragraph.", box=(50, 150, 430, 162), order=2),
        ]
    )
    original = reconstruction_json_bytes(document_ir)

    first = reconstruct_logical_paragraphs(
        document_ir,
        source_leaf_id_by_element_id=_leaf_ids(document_ir),
    )
    second = reconstruct_logical_paragraphs(
        document_ir,
        source_leaf_id_by_element_id=_leaf_ids(document_ir),
    )

    assert first == second
    assert reconstruction_json_bytes(document_ir) == original
    assert [paragraph.text for paragraph in first.paragraphs] == [
        "Complex systems can be modelled.",
        "A separated paragraph.",
    ]
    assert first.paragraphs[0].source_leaf_ids == ("leaf:0", "leaf:1")
    assert [mapping.operation for mapping in first.paragraphs[0].text_mappings] == [
        TextMappingOperation.exact_copy,
        TextMappingOperation.removed_line_break_hyphen,
        TextMappingOperation.exact_copy,
    ]
    assert [decision.reason for decision in first.boundary_decisions] == [
        ParagraphBoundaryReason.compatible_line_wrap,
        ParagraphBoundaryReason.vertical_gap,
    ]


def test_explicit_recommendation_is_content_bearing_and_joins_surrounding_prose() -> None:
    document_ir = _document(
        [
            _element(
                "1",
                page_index=0,
                text="Future work should compare",
                box=(50, 100, 560, 112),
                order=0,
            ),
            _element(
                "2",
                page_index=0,
                text="alternative interaction rules",
                box=(50, 114, 560, 126),
                order=1,
                element_type=ElementType.recommendation,
            ),
            _element(
                "3",
                page_index=0,
                text="before drawing conclusions.",
                box=(50, 128, 420, 140),
                order=2,
            ),
        ]
    )

    structure = reconstruct_logical_paragraphs(
        document_ir,
        source_leaf_id_by_element_id=_leaf_ids(document_ir),
    )

    assert [paragraph.text for paragraph in structure.paragraphs] == [
        "Future work should compare alternative interaction rules before drawing conclusions."
    ]
    assert structure.paragraphs[0].element_ids == (
        "element:1",
        "element:2",
        "element:3",
    )
    assert "element:2" not in structure.excluded_element_ids


def test_list_items_are_separate_but_wrapped_continuation_stays_with_its_item() -> None:
    document_ir = _document(
        [
            _element(
                "1",
                page_index=0,
                text="• First item continues",
                box=(50, 100, 430, 112),
                order=0,
                element_type=ElementType.list_item,
            ),
            _element(
                "2",
                page_index=0,
                text="on its next line.",
                box=(70, 114, 360, 126),
                order=1,
            ),
            _element(
                "3",
                page_index=0,
                text="• A second item.",
                box=(50, 128, 320, 140),
                order=2,
                element_type=ElementType.list_item,
            ),
        ]
    )

    structure = reconstruct_logical_paragraphs(
        document_ir,
        source_leaf_id_by_element_id=_leaf_ids(document_ir),
    )

    assert [paragraph.text for paragraph in structure.paragraphs] == [
        "• First item continues on its next line.",
        "• A second item.",
    ]
    assert [paragraph.element_ids for paragraph in structure.paragraphs] == [
        ("element:1", "element:2"),
        ("element:3",),
    ]
    assert [decision.reason for decision in structure.boundary_decisions] == [
        ParagraphBoundaryReason.compatible_line_wrap,
        ParagraphBoundaryReason.list_item_boundary,
    ]


def test_review_required_list_item_remains_excluded() -> None:
    document_ir = _document(
        [
            _element(
                "reviewed-item",
                page_index=0,
                text="• Unverified item.",
                box=(50, 100, 400, 112),
                order=0,
                element_type=ElementType.list_item,
                requires_review=True,
            ),
            _element(
                "eligible",
                page_index=0,
                text="A verified paragraph.",
                box=(50, 128, 400, 140),
                order=1,
            ),
        ]
    )

    structure = reconstruct_logical_paragraphs(
        document_ir,
        source_leaf_id_by_element_id=_leaf_ids(document_ir),
    )

    assert [paragraph.element_ids for paragraph in structure.paragraphs] == [
        ("element:eligible",),
    ]
    assert structure.excluded_element_ids == ("element:reviewed-item",)
    assert structure.exclusion_decisions[0].reason == ParagraphExclusionReason.review_required


def test_line_wrap_reconstruction_preserves_compounds_and_repairs_split_words() -> None:
    document_ir = _document(
        [
            _element(
                "1",
                page_index=0,
                text="An efficient-",
                box=(50, 100, 560, 112),
                order=0,
            ),
            _element(
                "2",
                page_index=0,
                text="serving system preserves.",
                box=(50, 114, 560, 126),
                order=1,
            ),
            _element(
                "3",
                page_index=0,
                text="It is state-of-",
                box=(50, 128, 560, 140),
                order=2,
            ),
            _element(
                "4",
                page_index=0,
                text="the-art, while require-",
                box=(50, 142, 560, 154),
                order=3,
            ),
            _element(
                "5",
                page_index=0,
                text="ments reduce har-",
                box=(50, 156, 560, 168),
                order=4,
            ),
            _element(
                "6",
                page_index=0,
                text="ness.",
                box=(50, 170, 560, 182),
                order=5,
            ),
        ]
    )

    structure = reconstruct_logical_paragraphs(
        document_ir,
        source_leaf_id_by_element_id=_leaf_ids(document_ir),
    )

    assert [paragraph.text for paragraph in structure.paragraphs] == [
        (
            "An efficient-serving system preserves. It is state-of-the-art, "
            "while requirements reduce harness."
        )
    ]
    assert [
        mapping.operation for mapping in structure.paragraphs[0].text_mappings
    ] == [
        TextMappingOperation.exact_copy,
        TextMappingOperation.exact_copy,
        TextMappingOperation.inserted_separator,
        TextMappingOperation.exact_copy,
        TextMappingOperation.exact_copy,
        TextMappingOperation.removed_line_break_hyphen,
        TextMappingOperation.exact_copy,
        TextMappingOperation.removed_line_break_hyphen,
        TextMappingOperation.exact_copy,
    ]


def test_section_heading_column_and_review_boundaries_fail_to_separate_paragraphs() -> None:
    elements = [
        _element("1", page_index=0, text="First line.", box=(50, 100, 560, 112), order=0),
        _element(
            "heading",
            page_index=0,
            text="Heading",
            box=(50, 130, 300, 144),
            order=1,
            element_type=ElementType.heading,
        ),
        _element("2", page_index=0, text="After heading.", box=(50, 160, 560, 172), order=2),
        _element(
            "review",
            page_index=0,
            text="Uncertain text.",
            box=(50, 174, 560, 186),
            order=3,
            requires_review=True,
        ),
        _element("3", page_index=0, text="After review.", box=(50, 188, 560, 200), order=4),
        _element(
            "4",
            page_index=0,
            text="Different section.",
            box=(50, 202, 560, 214),
            order=5,
            section_path=("Other",),
        ),
        _element(
            "5",
            page_index=0,
            text="Other column.",
            box=(330, 100, 590, 112),
            order=6,
            section_path=("Other",),
        ),
    ]
    structure = reconstruct_logical_paragraphs(
        _document(elements),
        source_leaf_id_by_element_id=_leaf_ids(_document(elements)),
    )

    assert [paragraph.element_ids for paragraph in structure.paragraphs] == [
        ("element:1",),
        ("element:2",),
        ("element:3",),
        ("element:4",),
        ("element:5",),
    ]
    assert {decision.reason for decision in structure.boundary_decisions} >= {
        ParagraphBoundaryReason.modality_boundary,
        ParagraphBoundaryReason.review_required_gap,
        ParagraphBoundaryReason.section_boundary,
        ParagraphBoundaryReason.column_boundary,
    }
    assert set(structure.excluded_element_ids) == {"element:heading", "element:review"}


def test_cross_page_join_requires_explicit_edge_and_conservative_margin_geometry() -> None:
    elements = [
        _element("1", page_index=0, text="A paragraph continues", box=(50, 750, 570, 770), order=0),
        _element("2", page_index=1, text="onto the next page.", box=(50, 24, 420, 38), order=1),
    ]
    without_edge = _document(elements)
    with_edge = _document(elements, cross_page_continuation=True)

    separated = reconstruct_logical_paragraphs(
        without_edge,
        source_leaf_id_by_element_id=_leaf_ids(without_edge),
    )
    joined = reconstruct_logical_paragraphs(
        with_edge,
        source_leaf_id_by_element_id=_leaf_ids(with_edge),
    )

    assert len(separated.paragraphs) == 2
    assert separated.boundary_decisions[0].reason == ParagraphBoundaryReason.page_boundary
    assert [paragraph.text for paragraph in joined.paragraphs] == [
        "A paragraph continues onto the next page."
    ]
    assert joined.boundary_decisions[0].reason == (
        ParagraphBoundaryReason.explicit_cross_page_continuation
    )


def test_cross_page_edge_without_margin_or_alignment_evidence_does_not_join() -> None:
    document_ir = _document(
        [
            _element("1", page_index=0, text="Short line.", box=(50, 300, 300, 314), order=0),
            _element("2", page_index=1, text="Other column.", box=(330, 300, 580, 314), order=1),
        ],
        cross_page_continuation=True,
    )

    structure = reconstruct_logical_paragraphs(
        document_ir,
        source_leaf_id_by_element_id=_leaf_ids(document_ir),
    )

    assert len(structure.paragraphs) == 2
    assert structure.boundary_decisions[0].reason == ParagraphBoundaryReason.page_boundary


def test_text_mapping_rejects_gaps_mismatched_sources_and_false_dehyphenation() -> None:
    exact = TextMappingSegment(
        output_start=0,
        output_end=2,
        operation=TextMappingOperation.exact_copy,
        source_ranges=(
            SourceTextRange(
                source_leaf_id="leaf:1",
                source_element_id="element:1",
                start_char=0,
                end_char=2,
            ),
        ),
    )
    with pytest.raises(ValueError, match="gap free"):
        validate_text_mapping(
            "abc",
            (
                TextMappingSegment(
                    output_start=0,
                    output_end=1,
                    operation=TextMappingOperation.exact_copy,
                    source_ranges=(
                        SourceTextRange(
                            source_leaf_id="leaf:1",
                            source_element_id="element:1",
                            start_char=0,
                            end_char=1,
                        ),
                    ),
                ),
                TextMappingSegment(
                    output_start=2,
                    output_end=3,
                    operation=TextMappingOperation.exact_copy,
                    source_ranges=(
                        SourceTextRange(
                            source_leaf_id="leaf:1",
                            source_element_id="element:1",
                            start_char=1,
                            end_char=2,
                        ),
                    ),
                ),
            ),
        )
    with pytest.raises(ValueError, match="differs from the exact source"):
        validate_text_mapping(
            "ab",
            (exact,),
            source_text_by_element_id={"element:1": "xy"},
            source_leaf_id_by_element_id={"element:1": "leaf:1"},
        )
    with pytest.raises(ValueError, match="source leaf differs"):
        validate_text_mapping(
            "ab",
            (exact,),
            source_text_by_element_id={"element:1": "ab"},
            source_leaf_id_by_element_id={"element:1": "leaf:other"},
        )
    with pytest.raises(ValidationError, match="source and output lengths"):
        TextMappingSegment(
            output_start=0,
            output_end=3,
            operation=TextMappingOperation.exact_copy,
            source_ranges=exact.source_ranges,
        )
    removed = TextMappingSegment(
        output_start=0,
        output_end=0,
        operation=TextMappingOperation.removed_line_break_hyphen,
        source_ranges=(
            SourceTextRange(
                source_leaf_id="leaf:1",
                source_element_id="element:1",
                start_char=0,
                end_char=1,
            ),
        ),
    )
    with pytest.raises(ValueError, match="is not a hyphen"):
        validate_text_mapping(
            "a",
            (
                removed,
                TextMappingSegment(
                    output_start=0,
                    output_end=1,
                    operation=TextMappingOperation.exact_copy,
                    source_ranges=(
                        SourceTextRange(
                            source_leaf_id="leaf:2",
                            source_element_id="element:2",
                            start_char=0,
                            end_char=1,
                        ),
                    ),
                ),
            ),
            source_text_by_element_id={"element:1": "x", "element:2": "a"},
            source_leaf_id_by_element_id={"element:1": "leaf:1", "element:2": "leaf:2"},
        )


def test_repeated_margin_text_and_page_numbers_are_excluded_with_reasons() -> None:
    elements: list[DocumentElement] = []
    order = 0
    for page_index in range(3):
        elements.extend(
            [
                _element(
                    f"header-{page_index}",
                    page_index=page_index,
                    text="Repeated running header",
                    box=(50, 20, 300, 32),
                    order=order,
                ),
                _element(
                    f"body-{page_index}",
                    page_index=page_index,
                    text=f"Body paragraph {page_index}.",
                    box=(50, 100, 400, 114),
                    order=order + 1,
                ),
                _element(
                    f"page-{page_index}",
                    page_index=page_index,
                    text=str(page_index + 1),
                    box=(300, 760, 312, 772),
                    order=order + 2,
                ),
            ]
        )
        order += 3
    document_ir = _document(elements)

    structure = reconstruct_logical_paragraphs(
        document_ir,
        source_leaf_id_by_element_id=_leaf_ids(document_ir),
    )

    reasons = {decision.reason for decision in structure.exclusion_decisions}
    assert reasons == {
        ParagraphExclusionReason.repeated_marginal,
        ParagraphExclusionReason.page_number,
    }
    assert [paragraph.text for paragraph in structure.paragraphs] == [
        "Body paragraph 0.",
        "Body paragraph 1.",
        "Body paragraph 2.",
    ]
    assert ParagraphBoundaryReason.repeated_marginal_gap in {
        decision.reason for decision in structure.boundary_decisions
    }


def test_mapping_operations_validate_derived_whitespace_and_exact_overlap() -> None:
    segments = (
        TextMappingSegment(
            output_start=0,
            output_end=1,
            operation=TextMappingOperation.forced_overlap,
            source_ranges=(
                SourceTextRange(
                    source_leaf_id="leaf:1",
                    source_element_id="element:1",
                    start_char=0,
                    end_char=1,
                ),
            ),
        ),
        TextMappingSegment(
            output_start=1,
            output_end=2,
            operation=TextMappingOperation.preserved_newline,
        ),
        TextMappingSegment(
            output_start=2,
            output_end=3,
            operation=TextMappingOperation.inserted_separator,
        ),
    )

    validate_text_mapping(
        "a\n ",
        segments,
        source_text_by_element_id={"element:1": "a"},
        source_leaf_id_by_element_id={"element:1": "leaf:1"},
    )
    with pytest.raises(ValueError, match="only newline"):
        validate_text_mapping("aX ", segments)


def test_binding_errors_fail_before_paragraph_construction() -> None:
    document_ir = _document(
        [_element("1", page_index=0, text="Text.", box=(50, 100, 300, 112), order=0)]
    )
    with pytest.raises(ValueError, match="lacks a source leaf"):
        reconstruct_logical_paragraphs(document_ir, source_leaf_id_by_element_id={})
    with pytest.raises(ValueError, match="unknown elements"):
        reconstruct_logical_paragraphs(
            document_ir,
            source_leaf_id_by_element_id={"element:1": "leaf:1", "element:missing": "leaf:2"},
        )


def test_retained_born_digital_fixture_is_reconstructed_without_mutation() -> None:
    path = Path(
        "tests/fixtures/document_reconstruction/v1/golden/"
        "born-digital-simple/document-ir.json"
    )
    original = path.read_bytes()
    document_ir = DocumentIR.model_validate_json(original)

    structure = reconstruct_logical_paragraphs(
        document_ir,
        source_leaf_id_by_element_id=_leaf_ids(document_ir),
    )

    assert path.read_bytes() == original
    assert structure.algorithm_version == PARAGRAPH_RECONSTRUCTION_VERSION
    assert [len(paragraph.text) for paragraph in structure.paragraphs] == [61, 21, 47]
    assert sum(len(paragraph.element_ids) for paragraph in structure.paragraphs) == 3
    assert all(
        decision.algorithm_version == PARAGRAPH_RECONSTRUCTION_VERSION
        for decision in structure.boundary_decisions
    )
    assert all(
        decision.algorithm_version == PARAGRAPH_RECONSTRUCTION_VERSION
        for decision in structure.exclusion_decisions
    )


@pytest.mark.parametrize(
    ("left", "right", "keep_edge", "expected"),
    [
        (
            _element("indent-a", page_index=0, text="First", box=(50, 100, 560, 112), order=0),
            _element("indent-b", page_index=0, text="Second", box=(90, 114, 560, 126), order=1),
            True,
            ParagraphBoundaryReason.indentation,
        ),
        (
            _element("short-a", page_index=0, text="Sentence.", box=(50, 100, 250, 112), order=0),
            _element("short-b", page_index=0, text="Next paragraph", box=(50, 114, 560, 126), order=1),
            True,
            ParagraphBoundaryReason.terminal_short_line,
        ),
        (
            _element("edge-a", page_index=0, text="First", box=(50, 100, 560, 112), order=0),
            _element("edge-b", page_index=0, text="Second", box=(50, 114, 560, 126), order=1),
            False,
            ParagraphBoundaryReason.ambiguous_reading_order,
        ),
        (
            _element("geo-a", page_index=0, text="First", box=None, order=0),
            _element("geo-b", page_index=0, text="Second", box=(50, 114, 560, 126), order=1),
            True,
            ParagraphBoundaryReason.missing_geometry,
        ),
        (
            _element("empty-a", page_index=0, text="First", box=(50, 100, 560, 112), order=0),
            _element("empty-b", page_index=0, text="", box=(50, 114, 560, 126), order=1),
            True,
            ParagraphBoundaryReason.excluded_element_gap,
        ),
    ],
)
def test_remaining_boundary_reasons_are_explicit_and_conservative(
    left: DocumentElement,
    right: DocumentElement,
    keep_edge: bool,
    expected: ParagraphBoundaryReason,
) -> None:
    document_ir = _document([left, right])
    if not keep_edge:
        document_ir = DocumentIR.model_validate(
            {**document_ir.model_dump(mode="json"), "reading_order": []}
        )

    structure = reconstruct_logical_paragraphs(
        document_ir,
        source_leaf_id_by_element_id=_leaf_ids(document_ir),
    )

    assert structure.boundary_decisions[0].reason == expected
    assert structure.boundary_decisions[0].joined is False


def test_external_validation_rejects_tampered_structure_identity() -> None:
    document_ir = _document(
        [_element("1", page_index=0, text="Text.", box=(50, 100, 300, 112), order=0)]
    )
    bindings = _leaf_ids(document_ir)
    structure = reconstruct_logical_paragraphs(
        document_ir,
        source_leaf_id_by_element_id=bindings,
    )

    with pytest.raises(ValueError, match="identity is not canonical"):
        validate_logical_paragraph_structure(
            document_ir,
            structure.model_copy(update={"structure_id": "logical-paragraph-structure:tampered"}),
            source_leaf_id_by_element_id=bindings,
        )


@pytest.mark.parametrize("text", ["Cafe\u0301", "Plain ASCII", "Café"])
def test_canonical_paragraph_roundtrip_preserves_source_offsets(text: str) -> None:
    from super_rag.ingestion.paragraphs import LogicalParagraphStructure
    from super_rag.retrieval.contracts import canonical_json_bytes

    document = _document([_element("nfc", page_index=0, text=text, box=None, order=0)])
    original = document.model_dump_json()
    bindings = _leaf_ids(document)
    structure = reconstruct_logical_paragraphs(document, source_leaf_id_by_element_id=bindings)
    reopened = LogicalParagraphStructure.model_validate_json(canonical_json_bytes(structure))
    canonical_document = DocumentIR.model_validate_json(reconstruction_json_bytes(document))
    validate_logical_paragraph_structure(canonical_document, reopened, source_leaf_id_by_element_id=bindings)
    assert document.model_dump_json() == original
    assert reopened.paragraphs[0].source_bindings[0].text_length == len(canonical_document.elements[0].text or "")
    damaged = reopened.model_dump(mode="json")
    damaged["paragraphs"][0]["text_mappings"][-1]["output_end"] += 1
    with pytest.raises(ValidationError, match="exact mapping source and output lengths"):
        LogicalParagraphStructure.model_validate(damaged)


def test_canonical_offsets_with_dehyphenation_and_multiple_sources() -> None:
    from super_rag.ingestion.paragraphs import LogicalParagraphStructure
    from super_rag.retrieval.contracts import canonical_json_bytes

    document = _document([
        _element("first", page_index=0, text="Cafe\u0301 sys-", box=(72, 100, 500, 112), order=0),
        _element("second", page_index=0, text="tems cafe\u0301.", box=(72, 114, 500, 126), order=1),
    ])
    bindings = _leaf_ids(document)
    structure = reconstruct_logical_paragraphs(document, source_leaf_id_by_element_id=bindings)
    reopened = LogicalParagraphStructure.model_validate_json(canonical_json_bytes(structure))
    validate_logical_paragraph_structure(
        DocumentIR.model_validate_json(reconstruction_json_bytes(document)), reopened,
        source_leaf_id_by_element_id=bindings,
    )
    assert len(reopened.paragraphs) == 1
    assert reopened.paragraphs[0].text == "Café systems café."


def test_mixed_unicode_marginals_match_canonical_ir_exclusions() -> None:
    from super_rag.ingestion.paragraphs import LogicalParagraphStructure

    elements = []
    for page, text in enumerate(["Cafe\u0301", "Café", "Cafe\u0301"]):
        elements.extend([
            _element(f"header{page}", page_index=page, text=text,
                     box=(72, 10, 500, 22), order=page * 2),
            _element(f"body{page}", page_index=page, text="Body prose.",
                     box=(72, 100, 500, 112), order=page * 2 + 1),
        ])
    document = _document(elements)
    before = document.model_dump_json()
    bindings = _leaf_ids(document)
    structure = reconstruct_logical_paragraphs(document, source_leaf_id_by_element_id=bindings)
    canonical = DocumentIR.model_validate_json(reconstruction_json_bytes(document))
    cold = LogicalParagraphStructure.model_validate_json(reconstruction_json_bytes(structure))
    validate_logical_paragraph_structure(canonical, cold, source_leaf_id_by_element_id=bindings)
    rebuilt = reconstruct_logical_paragraphs(canonical, source_leaf_id_by_element_id=bindings)
    assert reconstruction_json_bytes(structure) == reconstruction_json_bytes(rebuilt)
    assert set(cold.excluded_element_ids) == {f"element:header{page}" for page in range(3)}
    assert document.model_dump_json() == before


def test_page_number_between_fragments_is_skipped_by_navigation_and_reconstruction():
    from super_rag.ingestion.reading_order import prose_neighbours

    document = _document([
        _element("opening", page_index=0, order=0, box=(60, 600, 400, 615),
                 text="The measured increase was"),
        _element("footer", page_index=0, order=1, box=(295, 766, 315, 780), text="17"),
        _element("continuation", page_index=1, order=0, box=(60, 100, 400, 114),
                 text="eight units in the second trial."),
        _element("number-in-body", page_index=1, order=1, box=(60, 250, 90, 264), text="17"),
    ])
    neighbours = prose_neighbours(document)
    assert neighbours["element:opening"] == (None, "element:continuation")
    assert neighbours["element:continuation"] == ("element:opening", "element:number-in-body")
    assert "element:footer" not in neighbours

    structure = reconstruct_logical_paragraphs(document, source_leaf_id_by_element_id=_leaf_ids(document))
    assert structure.excluded_element_ids == ("element:footer",)
    assert "element:continuation" not in structure.prose_run_starts
    continuation = next(p for p in structure.paragraphs if "element:continuation" in p.element_ids)
    assert continuation.page_indexes == (1,)


def test_repeated_page_ordinals_preserve_sentence_navigation_and_page_citation():
    ir = _document([
        _element("first", page_index=0, order=0, box=None, text="Opening sentence."),
        _element("anchor", page_index=0, order=1, box=None, text="The measured increase was"),
        _element("figure", page_index=0, order=2, box=None, text="Figure",
                 element_type=ElementType.figure),
        _element("claim", page_index=1, order=0, box=None, text="eight units in the second trial."),
        _element("new", page_index=1, order=2, box=None, text="another subject entirely.",
                 section_path=("Another section",)),
    ])
    structure = reconstruct_logical_paragraphs(ir, source_leaf_id_by_element_id=_leaf_ids(ir))
    assert [p.element_ids[0] for p in structure.paragraphs] == [
        "element:first", "element:anchor", "element:claim", "element:new",
    ]
    from super_rag.ingestion.reading_order import adjacent_prose_element_ids
    assert adjacent_prose_element_ids(ir, "element:anchor")[1] == "element:claim"
    assert adjacent_prose_element_ids(ir, "element:claim")[1] is None
    assert structure.paragraphs[2].page_indexes == (1,)
    from super_rag.ingestion.reading_order import continues_unfinished_text
    from super_rag.library.provider import _is_substantive_paragraph_retrieval_text
    from super_rag.retrieval.paragraph_chunking import (
        ParagraphChunkingProfile,
        build_paragraph_representations,
    )
    bundle = build_paragraph_representations(
        structure, generation_id="fixture", profile=ParagraphChunkingProfile(),
        access_scope_by_leaf_id={leaf: ("public",) for leaf in _leaf_ids(ir).values()},
    )
    _, anchor, claim, unrelated = bundle.children
    assert anchor.next_representation_id == claim.reference.representation_id
    assert claim.next_representation_id is None
    assert unrelated.previous_representation_id is None
    assert claim.page_indexes == (1,)
    assert _is_substantive_paragraph_retrieval_text(claim.retrieval_text, verify_lowercase=lambda:
        continues_unfinished_text(anchor.retrieval_text, claim.retrieval_text))
    assert not _is_substantive_paragraph_retrieval_text(unrelated.retrieval_text)



@pytest.mark.parametrize("competitor", [False, True])
def test_numbered_prose_caption_requires_unique_layout_match(competitor):
    from super_rag.retrieval.internal_reference_store import project_internal_reference_base
    elements = [
        _element("title", page_index=0, order=0, box=(60, 470, 400, 486),
                 text="Table 2.1 Estimated sources of methane, 2017"),
        _element("note", page_index=0, order=1, box=(60, 490, 450, 580), text="Note: Ranges in brackets."),
        _element("body", page_index=0, order=2, box=(60, 60, 510, 445),
                 element_type=ElementType.table, text="Source | Mt/yr\nRice | 30"),
    ]
    if competitor:
        elements.append(_element("second", page_index=0, order=3, box=(60, 500, 510, 700),
                                 element_type=ElementType.table, text="Source | Tonnes\nRice | 80"))
    result = project_internal_reference_base(
        document_ir=_document(elements), generation_id="g",
        source_leaf_ids_by_element={e.element_id: (f"leaf:{e.element_id}",) for e in elements},
        representation_ids_by_element={e.element_id: (f"rep:{e.element_id}",) for e in elements},
        parser_component_id="parser", parser_artifact_digest="sha256:" + "1"*64,
    )
    matches = [a for a in result.anchors if "Table 2.1" in a.exact_aliases]
    if competitor:
        assert not matches
    else:
        assert len(matches) == 1
        assert matches[0].target_element_ids == ("element:title", "element:body")
        assert matches[0].source_leaf_ids == ("leaf:element:title", "leaf:element:body")


def test_legacy_reference_projection_preserves_the_row_header_and_page():
    from super_rag.library.learned_runtime import _legacy_layout_table_anchors
    from super_rag.library.marker_references import marker_table_reference_representations
    from super_rag.retrieval.contracts import text_digest
    from super_rag.retrieval.local_index import IndexedLeaf

    def marker_element(suffix, *, order, box, text, kind):
        element = _element(suffix, page_index=0, order=order, box=box, text=text, element_type=kind)
        return element.model_copy(update={"element_id": "marker:" + suffix})

    caption = marker_element("caption", order=1, box=(60, 470, 400, 486),
                             text="Table 4.1 Regional output estimates", kind=ElementType.paragraph)
    body = marker_element("body", order=0, box=(60, 60, 510, 445), kind=ElementType.table,
                          text="Area | Output 2017 (GWh) | Output 2020 (MWh)\nWest | 30 | 60")
    ir = _document([body, caption])
    leaves = tuple(
        IndexedLeaf(leaf_id=f"leaf:{e.element_id}", element_ids=(e.element_id,), document_id=ir.document_id,
                    generation_id="g", page_index=0, text=e.text, content_digest=text_digest(e.text),
                    source_order=i, modality=e.element_type.value)
        for i, e in enumerate(ir.elements)
    )
    anchor, = _legacy_layout_table_anchors(ir, "g", leaves)
    views = marker_table_reference_representations(
        leaves, table_element_ids=frozenset([body.element_id]), caption_element_ids=frozenset([caption.element_id]),
    )
    assert "Table 4.1" in anchor.exact_aliases
    title, data = (views[key] for key in anchor.target_representation_ids)
    assert title.retrieval_text == caption.text
    assert data.retrieval_text.splitlines() == ["Area | Output 2017 (GWh) | Output 2020 (MWh)", "West | 30 | 60"]
    assert data.source_element_ids == (body.element_id,)
    assert data.page_indexes == (0,)
    assert not _legacy_layout_table_anchors(ir, "other-generation", leaves)
    assert not _legacy_layout_table_anchors(ir, "g", (*leaves, leaves[0]))


def test_reading_order_uses_explicit_within_page_edges_before_tied_ordinals():
    from super_rag.ingestion.reading_order import ordered_elements
    first = _element("z", page_index=0, box=None, order=0, text="The first column.")
    next_column = _element("a", page_index=0, box=None, order=0, text="The next column.")
    page_two = _element("second-page", page_index=1, box=None, order=0, text="The second page.")
    assert ordered_elements(_document([first, next_column, page_two])) == [first, next_column, page_two]


@pytest.mark.parametrize("left,right,kind,section,joined", [
    ("The measured increase was", "18 units in the final trial.", ElementType.paragraph, "Section", True),
    ("The survey team travelled to", "Lake Arden in late spring.", ElementType.paragraph, "Section", True),
    ("The survey ended.", "Lake Arden was surveyed next.", ElementType.paragraph, "Section", False),
    ("The survey ended", "Lake Arden was surveyed next.", ElementType.paragraph, "Section", False),
    ("The survey team travelled to", "Lake Arden in late spring.", ElementType.paragraph, "Other", False),
    ("The measured increase was", "1. Check the previous reading.", ElementType.paragraph, "Section", False),
    ("The measured increase was", "18 units in the final trial.", ElementType.list_item, "Section", False),
    ("The survey team travelled to", "Figure 3. Lake Arden.", ElementType.paragraph, "Section", False),
    ("The measured increase was", "18", ElementType.paragraph, "Section", False),
])
def test_mapped_retrieval_continuation_keeps_native_page_sources(left, right, kind, section, joined):
    from super_rag.library.provider import (
        paragraph_evidence_leaves,
        paragraph_evidence_source_lineage,
    )
    from super_rag.retrieval.contracts import text_digest
    from super_rag.retrieval.local_index import IndexedLeaf
    from super_rag.retrieval.paragraph_chunking import (
        ParagraphChunkingProfile,
        build_paragraph_representations,
    )

    ir = _document([
        _element("left", text=left, page_index=0, order=0, box=None),
        _element("right", text=right, page_index=1, order=0, box=None, element_type=kind, section_path=(section,)),
    ])
    bindings = _leaf_ids(ir)
    structure = reconstruct_logical_paragraphs(ir, source_leaf_id_by_element_id=bindings)
    bundle = build_paragraph_representations(
        structure, generation_id="fixture", profile=ParagraphChunkingProfile(
            target_characters=16, preferred_min_characters=8, preferred_max_characters=36,
        ), access_scope_by_leaf_id={leaf: ("public",) for leaf in bindings.values()},
    )
    leaves = tuple(IndexedLeaf(
        leaf_id=bindings[e.element_id], generation_id="fixture", document_id=e.document_id,
        text=e.text, content_digest=text_digest(e.text), modality=e.element_type.value,
        page_index=e.page_index, element_ids=(e.element_id,), source_order=i,
    ) for i, e in enumerate(ir.elements))
    actual = [item for item in paragraph_evidence_leaves(leaves, (bundle,)) if item.text == f"{left} {right}"]
    assert bool(actual) == joined
    if joined:
        lineage = paragraph_evidence_source_lineage(leaves, (bundle,))
        assert lineage[actual[0].leaf_id] == tuple(bindings.values())
        assert actual[0].element_ids == ("element:left", "element:right")


@pytest.mark.parametrize("explicit,right,kind,expected", [
    (True, "17 strips under tension.", ElementType.paragraph, True),
    (False, "17 strips under tension.", ElementType.paragraph, False),
    (True, "1. Inspect the ledger.", ElementType.paragraph, False),
    (True, "17 strips under tension.", ElementType.list_item, False),
])
def test_saved_declared_continuation_accepts_transitive_verb_without_guessing(
    monkeypatch, explicit, right, kind, expected,
):
    from types import SimpleNamespace

    from super_rag.ragi.saved_project_search import _ProjectIndex
    from super_rag.retrieval.contracts import text_digest
    from super_rag.retrieval.local_index import IndexedLeaf

    left = "The downstream ledger lists"
    ir = _document([
        _element("left", text=left, page_index=0, order=0, box=None),
        _element("right", text=right, page_index=1, order=0, box=None, element_type=kind),
    ], cross_page_continuation=explicit)
    monkeypatch.setattr("super_rag.ragi.saved_project_search._load_retained_document_ir", lambda *args: ir)
    leaves = {e.element_id: IndexedLeaf(
        leaf_id=e.element_id, document_id=e.document_id, generation_id="g", text=e.text,
        content_digest=text_digest(e.text), modality=e.element_type.value, page_index=e.page_index,
        element_ids=(e.element_id,), source_order=i,
    ) for i, e in enumerate(ir.elements)}
    index = _ProjectIndex(None, None, (), {}, leaves, {ir.document_id: object()}, None, corpus=object())
    artifact = SimpleNamespace(reference=SimpleNamespace(source_leaf_ids=("element:right",)), retrieval_text=right)
    assert index.verified_continuation(artifact) is expected

    from super_rag.library.contracts import CorpusSnapshot, ParagraphArtifactRef, StoredDocument
    from super_rag.library.provider import RAGI_PARAGRAPH_CHILD_PROFILE, LocalLibraryProvider
    from super_rag.retrieval.contracts import GenerationRef
    from super_rag.retrieval.paragraph_chunking import (
        ParagraphChunkingProfile,
        build_paragraph_representations,
    )

    structure = reconstruct_logical_paragraphs(ir, source_leaf_id_by_element_id={key: key for key in leaves})
    bundle = build_paragraph_representations(
        structure, generation_id="g", profile=ParagraphChunkingProfile(
            target_characters=20, preferred_min_characters=8, preferred_max_characters=38,
        ), access_scope_by_leaf_id={identity: ("public",) for identity in leaves},
    )
    ref = ParagraphArtifactRef(
        document_id=ir.document_id, source_generation_id="g", document_ir_digest=bundle.document_ir_digest,
        structure_id=bundle.paragraph_structure_id, structure_digest=bundle.paragraph_structure_digest,
        structure_relative_path="structure.json", bundle_id=bundle.bundle_id,
        bundle_digest=text_digest(bundle.model_dump_json()), bundle_relative_path="bundle.json",
        profile_id=bundle.profile_id, profile_digest=bundle.profile_digest, declared_language=bundle.declared_language,
    )
    generation = GenerationRef(generation_id="g", manifest_digest=text_digest("manifest"),
                               corpus_root_digest=text_digest("root"), activation_sequence=1)
    snapshot = CorpusSnapshot(schema_version="super-rag-library-corpus.v5", generation=generation, created_at="now",
        documents=(StoredDocument(document_id=ir.document_id, raw_digest=text_digest("ledger"), document_version="1",
            original_name="ledger.pdf", artifact_directory="ledger", reconstruction_id="ledger", ingested_at="now"),),
        leaves=tuple(leaves.values()), paragraph_artifacts=(ref,))
    provider = LocalLibraryProvider(snapshot, top_k=1, profile=RAGI_PARAGRAPH_CHILD_PROFILE,
        paragraph_bundles=(bundle,), native_continuation=index.native_continuation)
    result = provider.retrieve("downstream", generation=generation)
    cited = {tuple(item.element_ids): item.citation_label for item in result.source_leaves}
    assert ("element:left",) in cited
    assert (("element:right",) in cited) is expected
    if expected:
        assert cited[("element:right",)] == "[ledger.pdf, page 2, paragraph]"
