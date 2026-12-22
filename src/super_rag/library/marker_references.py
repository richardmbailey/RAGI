"""Exact mapped views of Marker table/caption leaves for existing reference lookup."""

from __future__ import annotations

from collections.abc import Iterable

from super_rag.retrieval.contracts import canonical_digest
from super_rag.retrieval.local_index import IndexedLeaf
from super_rag.retrieval.representations import (
    RepresentationArtifact,
    RepresentationSource,
    build_text_representations,
)
from super_rag.text_mapping import SourceTextRange, TextMappingOperation, TextMappingSegment

MARKER_TABLE_REFERENCE_GENERATOR = "marker_table_reference"


def marker_table_reference_representations(
    leaves: Iterable[IndexedLeaf],
    *,
    caption_element_ids: frozenset[str] = frozenset(),
    table_element_ids: frozenset[str] = frozenset(),
) -> dict[str, RepresentationArtifact]:
    """Reuse authenticated local public leaves; do not index an HTML-derived guess.

    These deterministic views use the same representation/mapping contracts as
    prose. They add no store, embedding, model, or new source text. The library's
    existing public access scope is retained, with source policy checked normally
    when the reference is hydrated.
    """
    artifacts: dict[str, RepresentationArtifact] = {}
    for leaf in leaves:
        if (
            not (
                (leaf.modality == "table" and set(leaf.element_ids).issubset(table_element_ids))
                or (leaf.modality in {"caption", "paragraph", "heading"}
                and set(leaf.element_ids).issubset(caption_element_ids))
            )
            or len(leaf.element_ids) != 1
            or not leaf.element_ids[0].startswith("marker:")
            or len(leaf.text) > 1_000_000
        ):
            continue
        mappings = (
            TextMappingSegment(
                output_start=0,
                output_end=len(leaf.text),
                operation=TextMappingOperation.exact_copy,
                source_ranges=(
                    SourceTextRange(
                        source_leaf_id=leaf.leaf_id,
                        source_element_id=leaf.element_ids[0],
                        start_char=0,
                        end_char=len(leaf.text),
                    ),
                ),
            ),
        )
        mapping_digest = canonical_digest([m.model_dump(mode="json") for m in mappings])
        identity = canonical_digest(
            {
                "profile": "marker-table-reference.v1",
                "leaf": leaf.model_dump(mode="json"),
                "mapping_digest": mapping_digest,
            }
        )
        base = build_text_representations(
            RepresentationSource(
                generation_id=leaf.generation_id,
                source_leaf_id=leaf.leaf_id,
                document_title=leaf.document_id,
                source_text=leaf.text,
                access_scope=("public",),
            ),
            include_contextual_prefix=False,
            include_late_chunk=False,
        )[0]
        reference = base.reference.model_copy(
            update={
                "representation_id": "representation:marker-table-reference:"
                + identity.removeprefix("sha256:"),
                "generator_type": MARKER_TABLE_REFERENCE_GENERATOR,
                "input_digest": canonical_digest(
                    {
                        "mapping_digest": mapping_digest,
                        "source_leaf_ids": base.reference.source_leaf_ids,
                        "taint_access_scope": base.reference.taint_access_scope,
                        "source_element_lengths": ((leaf.element_ids[0], len(leaf.text)),),
                        "source_region_ids": leaf.region_ids,
                        "page_indexes": (leaf.page_index,),
                        "upstream_artifact_digests": (leaf.content_digest,),
                    }
                ),
                "specification_digest": canonical_digest({"profile": "marker-table-reference.v1"}),
            }
        )
        artifact = RepresentationArtifact(
            reference=reference,
            retrieval_text=leaf.text,
            text_mappings=mappings,
            mapping_digest=mapping_digest,
            source_element_ids=leaf.element_ids,
            source_element_lengths=((leaf.element_ids[0], len(leaf.text)),),
            source_region_ids=leaf.region_ids,
            page_indexes=(leaf.page_index,),
            section_path=leaf.heading_path,
            upstream_artifact_digests=(leaf.content_digest,),
        )
        artifacts[reference.representation_id] = artifact
    return artifacts
