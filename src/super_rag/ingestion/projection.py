"""Reversible Markdown projection from canonical DocumentIR."""

from __future__ import annotations

from dataclasses import dataclass

from super_rag.corpus.canonical import (
    PROJECTION_TEXT_VERSION,
    HashDomain,
    hash_content,
    projection_text_bytes,
)
from super_rag.ingestion.contracts import (
    DocumentElement,
    DocumentIR,
    ElementType,
    MarkdownProjectionRecord,
    ProjectionMapping,
    ProjectionSpanKind,
)
from super_rag.ingestion.reading_order import ordered_elements
from super_rag.ingestion.serialization import (
    RECONSTRUCTION_JSON_VERSION,
    reconstruction_json_bytes,
)

MARKDOWN_EXPORTER_VERSION = "super-rag-document-ir-markdown.v2"


@dataclass(frozen=True)
class MarkdownProjection:
    markdown: str
    record: MarkdownProjectionRecord


class _ProjectionBuilder:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.mappings: list[ProjectionMapping] = []
        self.cursor = 0

    def append(
        self,
        text: str,
        *,
        kind: ProjectionSpanKind,
        element_ids: list[str] | None = None,
        source_region_ids: list[str] | None = None,
    ) -> None:
        # Offsets must address the same Unicode and line endings we persist.
        text = projection_text_bytes(text).decode("utf-8")
        if not text:
            return
        start = self.cursor
        self.parts.append(text)
        self.cursor += len(text)
        self.mappings.append(
            ProjectionMapping(
                start=start,
                end=self.cursor,
                kind=kind,
                element_ids=element_ids or [],
                source_region_ids=source_region_ids or [],
            )
        )

    def text(self) -> str:
        return "".join(self.parts)


def project_document_ir(document_ir: DocumentIR) -> MarkdownProjection:
    builder = _ProjectionBuilder()
    page_elements: dict[int, list[DocumentElement]] = {}
    for element in ordered_elements(document_ir):
        page_elements.setdefault(element.page_index, []).append(element)
    warnings = list(document_ir.warnings)
    for page in document_ir.pages:
        builder.append(
            f"<!-- super-rag-page:{page.page_index} -->\n",
            kind=ProjectionSpanKind.exporter_syntax,
        )
        for element in page_elements.get(page.page_index, ()):
            if element.element_type in {ElementType.table, ElementType.figure} and not element.text:
                warning = (
                    f"[!WARNING] {element.element_type.value} {element.element_id} has no "
                    "faithful Markdown content; inspect its structured attachment.\n"
                )
                builder.append(warning, kind=ProjectionSpanKind.warning)
                warnings.append(warning.strip())
                continue
            if element.text is None:
                continue
            prefix, suffix = _syntax_for(element)
            builder.append(prefix, kind=ProjectionSpanKind.exporter_syntax)
            builder.append(
                element.text,
                kind=ProjectionSpanKind.content,
                element_ids=[element.element_id],
                source_region_ids=_region_ids(element),
            )
            builder.append(suffix, kind=ProjectionSpanKind.exporter_syntax)
        builder.append("\n", kind=ProjectionSpanKind.exporter_syntax)
    markdown = builder.text()
    markdown_bytes = projection_text_bytes(markdown)
    document_ir_bytes = reconstruction_json_bytes(document_ir)
    generator_specification = reconstruction_json_bytes(
        {
            "schema_version": MARKDOWN_EXPORTER_VERSION,
            "offset_unit": "unicode_codepoint",
            "page_marker": "html_comment",
            "source": "DocumentIR only",
        }
    )
    return MarkdownProjection(
        markdown=markdown,
        record=MarkdownProjectionRecord(
            projection_id=(
                f"projection:{document_ir.document_id}:{document_ir.document_version}"
            ),
            document_ir_hash=hash_content(
                document_ir_bytes,
                domain=HashDomain.canonical_json,
                canonicalization_version=RECONSTRUCTION_JSON_VERSION,
            ),
            generator_specification_hash=hash_content(
                generator_specification,
                domain=HashDomain.canonical_json,
                canonicalization_version=RECONSTRUCTION_JSON_VERSION,
            ),
            markdown_hash=hash_content(
                markdown_bytes,
                domain=HashDomain.projection_text,
                canonicalization_version=PROJECTION_TEXT_VERSION,
            ),
            markdown_character_count=len(markdown),
            mappings=builder.mappings,
            projection_warnings=warnings,
        ),
    )


def validate_projection_round_trip(
    document_ir: DocumentIR,
    projection: MarkdownProjection,
) -> None:
    elements = {element.element_id: element for element in document_ir.elements}
    observed: dict[str, str] = {}
    for mapping in projection.record.mappings:
        if mapping.kind != ProjectionSpanKind.content:
            continue
        content = projection.markdown[mapping.start : mapping.end]
        for element_id in mapping.element_ids:
            if element_id not in elements:
                raise ValueError(f"projection references unknown element {element_id!r}")
            if element_id in observed:
                raise ValueError(f"element {element_id!r} is projected more than once")
            if mapping.source_region_ids != _region_ids(elements[element_id]):
                raise ValueError(
                    f"projection source regions differ for element {element_id!r}"
                )
            observed[element_id] = content
    expected = {
        element.element_id: projection_text_bytes(element.text).decode("utf-8")
        for element in document_ir.elements
        if element.text is not None
    }
    if observed != expected:
        missing = sorted(set(expected) - set(observed))
        changed = sorted(
            element_id
            for element_id in set(expected) & set(observed)
            if expected[element_id] != observed[element_id]
        )
        raise ValueError(
            f"projection round trip failed; missing={missing!r}, changed={changed!r}"
        )
    if hash_content(
        projection_text_bytes(projection.markdown),
        domain=HashDomain.projection_text,
        canonicalization_version=PROJECTION_TEXT_VERSION,
    ) != projection.record.markdown_hash:
        raise ValueError("projection Markdown hash does not match its text")


def _syntax_for(element: DocumentElement) -> tuple[str, str]:
    if element.element_type == ElementType.heading:
        level = min(max(len(element.section_path), 1), 6)
        return ("#" * level + " ", "\n\n")
    if element.element_type == ElementType.list_item:
        return ("- ", "\n")
    if element.element_type == ElementType.formula:
        return ("`", "`\n\n")
    if element.element_type == ElementType.footnote:
        return ("[^note]: ", "\n\n")
    if element.element_type == ElementType.code:
        return ("```text\n", "\n```\n\n")
    return ("", "\n\n")


def _region_ids(element: DocumentElement) -> list[str]:
    if element.bounding_box is None or element.coordinate_space_id is None:
        return []
    box = element.bounding_box
    coordinates = ",".join(f"{value:.3f}" for value in (box.x0, box.y0, box.x1, box.y1))
    return [f"{element.coordinate_space_id}:bbox:{coordinates}"]


__all__ = [
    "MARKDOWN_EXPORTER_VERSION",
    "MarkdownProjection",
    "project_document_ir",
    "validate_projection_round_trip",
]
