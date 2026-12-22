"""Immutable generation-bound storage for document-internal reference structure."""

from __future__ import annotations

import os
import re
import shutil
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.ingestion.contracts import (
    DocumentElement,
    DocumentIR,
    ElementType,
    ExtractionAssurance,
)
from super_rag.ingestion.reading_order import ordered_elements
from super_rag.locking import body_application_root, body_component_mutation_lock
from super_rag.retrieval.artifact_io import (
    _digest_component,
    _safe_component,
    _safe_read,
    _write_new,
)
from super_rag.retrieval.contracts import (
    canonical_digest,
    canonical_json_bytes,
    text_digest,
)
from super_rag.retrieval.graphs import (
    CorpusGraphEdge,
    CorpusGraphNode,
    CorpusNodeType,
    CorpusRetrievalGraph,
)
from super_rag.retrieval.internal_reference_contracts import (
    DocumentInternalReferenceObservation,
    InternalReferenceArtifactManifest,
    ReferenceArtifactState,
    ReferenceDirection,
    ReferenceMentionSpan,
    ReferenceResolutionDecision,
    ReferenceTargetAnchor,
    ReferenceTargetKind,
    build_cross_reference_edge,
)
from super_rag.retrieval.table_identifiers import is_table_title, leading_table_label

_MAX_REFERENCE_TARGET_LABEL_LENGTH = 2_000


class _ReferenceBaseArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "ragi-internal-reference-base.v1"
    generation_id: str
    anchors: tuple[ReferenceTargetAnchor, ...]
    native_observations: tuple[DocumentInternalReferenceObservation, ...]
    graph_edges: tuple[CorpusGraphEdge, ...]

    @model_validator(mode="after")
    def _closed(self) -> _ReferenceBaseArtifact:
        for label, values in (
            ("anchor", tuple(item.anchor_id for item in self.anchors)),
            ("native observation", tuple(item.observation_id for item in self.native_observations)),
            ("graph edge", tuple(item.edge_id for item in self.graph_edges)),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"internal reference base repeats a {label}")
        anchor_ids = {item.anchor_id for item in self.anchors}
        if any(item.generation_id != self.generation_id for item in self.anchors):
            raise ValueError("internal reference anchor belongs to another generation")
        if any(item.generation_id != self.generation_id for item in self.native_observations):
            raise ValueError("native reference belongs to another generation")
        if any(item.selected_anchor_id not in anchor_ids for item in self.native_observations):
            raise ValueError("native reference selects an unknown anchor")
        if any(item.generation_id != self.generation_id for item in self.graph_edges):
            raise ValueError("internal reference graph edge belongs to another generation")
        return self


class _ReferenceBuildReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: str = "ragi-internal-reference-build-receipt.v1"
    artifact_id: str
    generation_id: str
    manifest_digest: str
    anchor_count: int = Field(ge=0)
    native_observation_count: int = Field(ge=0)
    graph_edge_count: int = Field(ge=0)
    receipt_digest: str

    @model_validator(mode="after")
    def _exact(self) -> _ReferenceBuildReceipt:
        if self.receipt_digest != canonical_digest(
            self.model_dump(mode="json", exclude={"receipt_digest"})
        ):
            raise ValueError("internal reference build receipt digest differs")
        return self


class ReferenceResolutionCacheEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: str = "ragi-reference-resolution-cache.v1"
    cache_key: str
    base_manifest_digest: str
    generation_id: str
    mention_id: str
    source_text_digest: str
    resolver_profile_digest: str
    candidate_set_digest: str
    decision: ReferenceResolutionDecision
    entry_digest: str

    @model_validator(mode="after")
    def _exact(self) -> ReferenceResolutionCacheEntry:
        if self.decision.mention_id != self.mention_id:
            raise ValueError("resolution decision names another mention")
        if self.decision.candidate_set_digest != self.candidate_set_digest:
            raise ValueError("resolution decision candidate set differs")
        expected_cache_key = canonical_digest(
            {
                "base_manifest_digest": self.base_manifest_digest,
                "generation_id": self.generation_id,
                "mention_id": self.mention_id,
                "source_text_digest": self.source_text_digest,
                "resolver_profile_digest": self.resolver_profile_digest,
                "candidate_set_digest": self.candidate_set_digest,
            }
        )
        if self.cache_key != expected_cache_key:
            raise ValueError("reference resolution cache key material differs")
        if self.entry_digest != canonical_digest(
            self.model_dump(mode="json", exclude={"entry_digest"})
        ):
            raise ValueError("reference resolution cache digest differs")
        return self


@dataclass(frozen=True, slots=True)
class OpenInternalReferenceArtifact:
    manifest: InternalReferenceArtifactManifest
    anchors: tuple[ReferenceTargetAnchor, ...]
    native_observations: tuple[DocumentInternalReferenceObservation, ...]
    graph_edges: tuple[CorpusGraphEdge, ...]
    graph: CorpusRetrievalGraph


@dataclass(frozen=True, slots=True)
class ProjectedInternalReferenceBase:
    anchors: tuple[ReferenceTargetAnchor, ...]
    native_observations: tuple[DocumentInternalReferenceObservation, ...]
    graph_edges: tuple[CorpusGraphEdge, ...]
    unsupported_native_kinds: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TableCaptionBindings:
    declared: dict[str, DocumentElement]
    inferred: dict[str, DocumentElement]
    rejected_table_ids: frozenset[str]
    reserved_caption_ids: frozenset[str]


def resolve_table_captions(document_ir: DocumentIR) -> TableCaptionBindings:
    """Resolve explicit declarations first and reserve both ends even when invalid."""
    elements = {element.element_id: element for element in document_ir.elements}
    captions_by_target: dict[str, set[str]] = defaultdict(set)
    targets_by_caption: dict[str, set[str]] = defaultdict(set)
    declarations = [
        (edge.to_element_id, edge.from_element_id)
        for edge in document_ir.reading_order if edge.relation == "caption_of"
    ]
    declarations.extend(
        (table.element_id, table.caption_element_id)
        for table in document_ir.tables if table.caption_element_id is not None
    )
    for target_id, caption_id in declarations:
        captions_by_target[target_id].add(caption_id)
        targets_by_caption[caption_id].add(target_id)

    declared = {}
    rejected = {
        element.element_id for element in document_ir.elements
        if element.element_type == ElementType.table and not _caption_member_is_usable(element)
    }
    rejected.update(
        table.element_id for table in document_ir.tables
        if any(elements[cell.element_id].requires_review for cell in table.cells)
    )
    for target_id, caption_ids in captions_by_target.items():
        target = elements.get(target_id)
        if target is None or target.element_type != ElementType.table or target_id in rejected:
            continue
        rejected.add(target_id)
        if len(caption_ids) != 1:
            continue
        caption_id, = caption_ids
        caption = elements.get(caption_id)
        if (
            targets_by_caption[caption_id] != {target_id}
            or caption is None
            or caption.element_type != ElementType.caption
            or caption.page_index != target.page_index
            or not (caption.text or "").strip()
            or not _caption_member_is_usable(caption)
        ):
            continue
        declared[target_id] = caption
        rejected.remove(target_id)

    declared_table_ids = declared.keys() | rejected
    return TableCaptionBindings(
        declared=declared,
        inferred=_infer_table_captions(
            document_ir, captions_by_target.keys() | targets_by_caption.keys() | rejected,
        ),
        rejected_table_ids=frozenset(rejected),
        reserved_caption_ids=frozenset(
            caption_id for caption_id, target_ids in targets_by_caption.items()
            if caption_id in elements and elements[caption_id].element_type == ElementType.caption
            and target_ids.issubset(declared_table_ids)
        ),
    )


def _caption_member_is_usable(element: DocumentElement) -> bool:
    return not element.requires_review and element.extraction_assurance != ExtractionAssurance.unverified


def _infer_table_captions(document_ir: DocumentIR, declared_members: set[str]) -> dict[str, DocumentElement]:
    """Match a numbered title to one vertically adjacent, horizontally aligned body.

    Both ends must be unique. Existing native associations take precedence, and
    other nearby table bodies (including reviewed or already bound ones) compete.
    """
    table_by_id = {e.element_id: e for e in document_ir.elements if e.element_type == ElementType.table}
    tables = defaultdict(list)
    for element in table_by_id.values():
        if element.bounding_box is not None:
            tables[element.page_index].append(element)
    candidates_by_caption: dict[str, list[DocumentElement]] = {}
    captions_by_table: dict[str, list[DocumentElement]] = defaultdict(list)
    for caption in document_ir.elements:
        if caption.element_type not in {ElementType.heading, ElementType.paragraph, ElementType.caption}:
            continue
        text = " ".join((caption.text or "").split())
        if len(text) > 400 or not is_table_title(
            text, structural_caption=caption.element_type == ElementType.caption,
        ):
            continue
        box = caption.bounding_box
        if box is None:
            continue
        candidates = []
        for table in tables[caption.page_index]:
            body = table.bounding_box
            assert body is not None
            if table.coordinate_space_id != caption.coordinate_space_id:
                continue
            overlap = min(body.x1, box.x1) - max(body.x0, box.x0)
            if overlap < 0.65 * min(body.x1 - body.x0, box.x1 - box.x0):
                continue
            height = box.y1 - box.y0
            distance = max(body.y0 - box.y1, box.y0 - body.y1)
            if -0.25 * height <= distance <= 2.5 * height:
                candidates.append(table)
        candidates_by_caption[caption.element_id] = candidates
        for candidate in candidates:
            captions_by_table[candidate.element_id].append(caption)
    inferred = {}
    for table_id, captions in captions_by_table.items():
        table = table_by_id[table_id]
        if len(captions) != 1 or table_id in declared_members or not _caption_member_is_usable(table):
            continue
        caption, = captions
        if (len(candidates_by_caption[caption.element_id]) != 1
                or caption.element_id in declared_members or not _caption_member_is_usable(caption)):
            continue
        if leading_table_label(" ".join((table.text or "").split())):
            # An independently labelled body keeps its own number and title.
            continue
        inferred[table_id] = caption
    return inferred


def project_internal_reference_base(
    *,
    document_ir: DocumentIR,
    generation_id: str,
    source_leaf_ids_by_element: dict[str, tuple[str, ...]],
    representation_ids_by_element: dict[str, tuple[str, ...]],
    parser_component_id: str,
    parser_artifact_digest: str,
    source_order_by_element: dict[str, int] | None = None,
    reviewed_table_groups: tuple[tuple[str, tuple[str, ...]], ...] = (),
) -> ProjectedInternalReferenceBase:
    """Project only exact structural targets and parser-native relations.

    Free-form prose such as "see the discussion above" is deliberately left for the
    bounded semantic resolver. This projection never guesses an edge from wording.
    """

    source_order_by_element = source_order_by_element or {}
    anchors: list[ReferenceTargetAnchor] = []
    anchor_by_element: dict[str, ReferenceTargetAnchor] = {}
    elements = {element.element_id: element for element in document_ir.elements}
    bindings = resolve_table_captions(document_ir)
    table_captions = bindings.declared | bindings.inferred
    bound_table_caption_ids = bindings.reserved_caption_ids | {
        caption.element_id for caption in table_captions.values()
    }
    ordered = [element for element in ordered_elements(document_ir) if not element.requires_review]
    order_by_id = {element.element_id: order for order, element in enumerate(ordered)}
    for fallback_order, element in enumerate(ordered):
        if element.element_id in bound_table_caption_ids or element.element_id in bindings.rejected_table_ids:
            continue
        target_elements: tuple[DocumentElement, ...] = (element,)
        table_caption = table_captions.get(element.element_id)
        if table_caption is not None:
            target_elements = (table_caption, element)
            if any(
                candidate.requires_review
                or not source_leaf_ids_by_element.get(candidate.element_id)
                or not representation_ids_by_element.get(candidate.element_id)
                for candidate in target_elements
            ):
                continue
        if element.element_type == ElementType.heading and element.text:
            label_key = " ".join(element.text.split()).casefold()
            target_elements = tuple(
                candidate
                for candidate in ordered
                if not candidate.requires_review
                and (
                    candidate.element_id == element.element_id
                    or (
                        order_by_id[candidate.element_id] >= fallback_order
                        and label_key
                        in {" ".join(item.split()).casefold() for item in candidate.section_path}
                    )
                )
            )
        mapped_elements = tuple(
            candidate
            for candidate in target_elements
            if not candidate.requires_review
            and source_leaf_ids_by_element.get(candidate.element_id)
            and representation_ids_by_element.get(candidate.element_id)
        )
        leaves = tuple(
            dict.fromkeys(
                leaf_id
                for candidate in mapped_elements
                for leaf_id in source_leaf_ids_by_element[candidate.element_id]
            )
        )
        representations = tuple(
            dict.fromkeys(
                representation_id
                for candidate in mapped_elements
                for representation_id in representation_ids_by_element[candidate.element_id]
            )
        )
        if not leaves or not representations:
            continue
        label = " ".join(
            ((table_caption.text if table_caption is not None else element.text) or "").split()
        )
        kind = _target_kind(element.element_type, label, tuple(element.section_path))
        if kind is None:
            continue
        if not label:
            label = f"{kind.value.replace('_', ' ').title()} on page {element.page_index + 1}"
        label = _bounded_target_label(label)
        aliases = _target_aliases(label, kind)
        source_orders = tuple(
            source_order_by_element.get(
                candidate.element_id,
                order_by_id[candidate.element_id],
            )
            for candidate in mapped_elements
        )
        order = min(source_orders) if source_orders else fallback_order
        anchor = ReferenceTargetAnchor(
            anchor_id="reference-anchor:"
            + canonical_digest(
                {
                    "generation_id": generation_id,
                    "document_id": document_ir.document_id,
                    "element_id": element.element_id,
                    "target_kind": kind.value,
                    "label": label,
                }
            ).removeprefix("sha256:"),
            generation_id=generation_id,
            document_id=document_ir.document_id,
            target_kind=kind,
            canonical_label=label,
            exact_aliases=aliases,
            target_element_ids=tuple(candidate.element_id for candidate in mapped_elements),
            target_representation_ids=representations,
            source_leaf_ids=leaves,
            heading_path=tuple(element.section_path),
            source_order_start=order,
            source_order_end=max(source_orders) if source_orders else order,
        )
        anchors.append(anchor)
        anchor_by_element[element.element_id] = anchor

    # Reviewed identity is an explicit input, distinct from native caption edges.
    used_members: set[str] = set()
    for association_digest, member_ids in reviewed_table_groups:
        if len(member_ids) < 4 or len(set(member_ids)) != len(member_ids):
            raise ValueError("reviewed table association needs distinct complete fragments")
        if used_members.intersection(member_ids):
            raise ValueError("reviewed table associations overlap")
        used_members.update(member_ids)
        members = [elements.get(element_id) for element_id in member_ids]
        if any(
            member is None or member.element_type not in {ElementType.table, ElementType.caption}
            for member in members
        ):
            raise ValueError("reviewed table member is missing or has wrong type")
        if any(member is not None and member.requires_review for member in members):
            raise ValueError("reviewed table association includes review-required content")
        if any(
            not source_leaf_ids_by_element.get(element_id)
            or not representation_ids_by_element.get(element_id)
            for element_id in member_ids
        ):
            raise ValueError(
                "reviewed table association has incomplete leaf or representation mapping"
            )
        verified_members = [elements[element_id] for element_id in member_ids]
        table_ids = [
            member.element_id
            for member in verified_members
            if member.element_type == ElementType.table
        ]
        fragments = [anchor_by_element.get(element_id) for element_id in table_ids]
        if len(fragments) < 2 or any(anchor is None for anchor in fragments):
            raise ValueError("reviewed table association has incomplete target mapping")
        verified_fragments = [anchor_by_element[element_id] for element_id in table_ids]
        if set(member_ids) != {
            element_id for anchor in verified_fragments for element_id in anchor.target_element_ids
        }:
            raise ValueError("reviewed table association differs from caption membership")
        merged = verified_fragments[0].model_copy(
            update={
                "anchor_id": "reference-anchor:"
                + canonical_digest(
                    {
                        "generation_id": generation_id,
                        "document_id": document_ir.document_id,
                        "reviewed_association_digest": association_digest,
                    }
                ).removeprefix("sha256:"),
                "target_element_ids": tuple(member_ids),
                "source_leaf_ids": tuple(
                    dict.fromkeys(
                        value
                        for element_id in member_ids
                        for value in source_leaf_ids_by_element[element_id]
                    )
                ),
                "target_representation_ids": tuple(
                    dict.fromkeys(
                        value
                        for element_id in member_ids
                        for value in representation_ids_by_element[element_id]
                    )
                ),
                "exact_aliases": tuple(
                    dict.fromkeys(
                        alias for anchor in verified_fragments for alias in anchor.exact_aliases
                    )
                ),
                "source_order_start": min(
                    anchor.source_order_start for anchor in verified_fragments
                ),
                "source_order_end": max(anchor.source_order_end for anchor in verified_fragments),
            }
        )
        merged = ReferenceTargetAnchor.model_validate(merged.model_dump(mode="json"))
        fragment_anchor_ids = {anchor.anchor_id for anchor in verified_fragments}
        anchors = [anchor for anchor in anchors if anchor.anchor_id not in fragment_anchor_ids]
        anchors.append(merged)
        for element_id in table_ids:
            anchor_by_element[element_id] = merged

    for page in document_ir.pages:
        page_elements = tuple(
            elements[element_id]
            for element_id in page.element_ids
            if element_id in elements and not elements[element_id].requires_review
        )
        page_representations = tuple(
            dict.fromkeys(
                representation_id
                for element in page_elements
                for representation_id in representation_ids_by_element.get(element.element_id, ())
            )
        )
        page_leaves = tuple(
            dict.fromkeys(
                leaf_id
                for element in page_elements
                for leaf_id in source_leaf_ids_by_element.get(element.element_id, ())
            )
        )
        if not page_elements or not page_representations or not page_leaves:
            continue
        source_orders = tuple(
            source_order_by_element.get(element.element_id, order_by_id[element.element_id])
            for element in page_elements
        )
        order_start = min(source_orders) if source_orders else page.page_index
        order_end = max(source_orders) if source_orders else page.page_index
        page_label = f"Page {page.page_index + 1}"
        anchors.append(
            ReferenceTargetAnchor(
                anchor_id="reference-anchor:"
                + canonical_digest(
                    {
                        "generation_id": generation_id,
                        "document_id": document_ir.document_id,
                        "page_index": page.page_index,
                    }
                ).removeprefix("sha256:"),
                generation_id=generation_id,
                document_id=document_ir.document_id,
                target_kind=ReferenceTargetKind.parser_target,
                canonical_label=page_label,
                exact_aliases=(page_label, f"p. {page.page_index + 1}"),
                target_element_ids=tuple(element.element_id for element in page_elements),
                target_representation_ids=page_representations,
                source_leaf_ids=page_leaves,
                heading_path=(page_label,),
                source_order_start=order_start,
                source_order_end=order_end,
            )
        )

    observations: list[DocumentInternalReferenceObservation] = []
    graph_edges: list[CorpusGraphEdge] = []
    native_pairs = dict.fromkeys(
        (relation.from_element_id, relation.to_element_id)
        for relation in document_ir.reading_order
        if relation.relation == "caption_of"
        and (elements[relation.to_element_id].element_type != ElementType.table
             or relation.to_element_id in bindings.declared)
    )
    native_pairs.update(dict.fromkeys(
        (caption.element_id, target_id) for target_id, caption in bindings.declared.items()
    ))
    for source_id, target_id in native_pairs:
        source = elements[source_id]
        if source.requires_review or elements[target_id].requires_review:
            continue
        target = anchor_by_element.get(target_id)
        source_text = " ".join((source.text or "").split())
        source_leaves = source_leaf_ids_by_element.get(source.element_id, ())
        source_representations = representation_ids_by_element.get(source.element_id, ())
        if target is None or not source_text or not source_leaves or not source_representations:
            continue
        source_order = source_order_by_element.get(
            source.element_id,
            order_by_id[source.element_id],
        )
        mention = ReferenceMentionSpan(
            mention_id="reference-mention:"
            + canonical_digest(
                {
                    "generation_id": generation_id,
                    "source_element_id": source.element_id,
                    "target_anchor_id": target.anchor_id,
                }
            ).removeprefix("sha256:"),
            generation_id=generation_id,
            document_id=document_ir.document_id,
            source_element_id=source.element_id,
            source_representation_id=source_representations[0],
            source_leaf_ids=source_leaves,
            mention_text=source_text,
            mention_text_digest=text_digest(source_text),
            start_char=0,
            end_char=len(source_text),
            source_text_digest=text_digest(source_text),
            source_order=source_order,
        )
        direction = (
            ReferenceDirection.forward
            if target.source_order_start > source_order
            else ReferenceDirection.backward
            if target.source_order_start < source_order
            else ReferenceDirection.same_position
        )
        observation = DocumentInternalReferenceObservation(
            observation_id="native-reference:"
            + canonical_digest(
                {"mention_id": mention.mention_id, "target_anchor_id": target.anchor_id}
            ).removeprefix("sha256:"),
            generation_id=generation_id,
            document_id=document_ir.document_id,
            mention=mention,
            target_kind=target.target_kind,
            native_target_identifier=target_id,
            selected_anchor_id=target.anchor_id,
            direction=direction,
            parser_component_id=parser_component_id,
            parser_artifact_digest=parser_artifact_digest,
        )
        observations.append(observation)
        graph_edges.append(
            build_cross_reference_edge(
                mention=mention,
                target=target,
                source_node_id=f"reference-representation:{mention.source_representation_id}",
                target_node_id=f"reference-anchor:{target.anchor_id}",
                generator=parser_component_id,
                confidence=1.0,
            )
        )
    return ProjectedInternalReferenceBase(
        anchors=tuple(anchors),
        native_observations=tuple(observations),
        graph_edges=tuple(graph_edges),
        unsupported_native_kinds=("bookmarks", "annotations"),
    )


def _target_kind(
    element_type: ElementType, label: str, section_path: tuple[str, ...]
) -> ReferenceTargetKind | None:
    lowered = label.casefold()
    if element_type == ElementType.heading:
        return (
            ReferenceTargetKind.appendix
            if lowered.startswith("appendix")
            else ReferenceTargetKind.section
        )
    if element_type == ElementType.table:
        return ReferenceTargetKind.table
    if element_type == ElementType.caption and lowered.startswith("table"):
        return None
    if element_type == ElementType.formula or (
        element_type == ElementType.caption and lowered.startswith(("equation", "eq."))
    ):
        return ReferenceTargetKind.formula
    if element_type == ElementType.footnote:
        return ReferenceTargetKind.footnote
    if element_type in {ElementType.figure, ElementType.caption}:
        return ReferenceTargetKind.figure
    if (
        element_type == ElementType.reference
        and section_path
        and section_path[-1].casefold() in {"references", "bibliography"}
        and re.match(r"^(?:\[\d+\]|\d+[.)])\s", label)
    ):
        return ReferenceTargetKind.bibliography_entry
    if element_type in {
        ElementType.paragraph,
        ElementType.list_item,
        ElementType.reference,
        ElementType.unknown,
    } and re.match(
        r"^(?:Example|Box|Glossary(?:\s+entry)?|Definition)\s+[A-Z0-9][A-Z0-9.-]*\b",
        label,
        flags=re.IGNORECASE,
    ):
        return ReferenceTargetKind.parser_target
    return None


def _bounded_target_label(label: str) -> str:
    """Keep pathological extracted labels valid without discarding their identity."""

    if len(label) <= _MAX_REFERENCE_TARGET_LABEL_LENGTH:
        return label
    suffix = f"… [{text_digest(label)[7:23]}]"
    prefix_length = _MAX_REFERENCE_TARGET_LABEL_LENGTH - len(suffix)
    return label[:prefix_length].rstrip() + suffix


def _target_aliases(label: str, kind: ReferenceTargetKind) -> tuple[str, ...]:
    aliases = [label]
    pattern = {
        ReferenceTargetKind.appendix: r"\bAppendix\s+[A-Z0-9]+\b",
        ReferenceTargetKind.section: r"\bSection\s+[A-Z0-9][A-Z0-9.]*\b",
        ReferenceTargetKind.figure: r"\b(?:Figure|Fig\.)\s+[A-Z0-9][A-Z0-9.-]*\b",
        ReferenceTargetKind.formula: r"\b(?:Equation|Eq\.)\s*\(?[A-Z0-9.-]+\)?",
        ReferenceTargetKind.footnote: r"\bFootnote\s+[A-Z0-9]+\b",
    }.get(kind)
    if kind == ReferenceTargetKind.table:
        printed = leading_table_label(label)
        if printed:
            aliases.append(printed["label"])
    if pattern is not None:
        match = re.search(pattern, label, flags=re.IGNORECASE)
        if match:
            aliases.append(match.group(0))
    if kind == ReferenceTargetKind.section:
        numbered_heading = re.match(r"^([0-9]+(?:\.[0-9]+)*)[.)]?\s+", label)
        if numbered_heading:
            aliases.append(f"Section {numbered_heading.group(1)}")
    aliases.append(label.casefold())
    return tuple(dict.fromkeys(alias for alias in aliases if alias))


def internal_reference_corpus_graph(
    *,
    generation_id: str,
    anchors: tuple[ReferenceTargetAnchor, ...],
    native_observations: tuple[DocumentInternalReferenceObservation, ...],
    graph_edges: tuple[CorpusGraphEdge, ...],
) -> CorpusRetrievalGraph:
    """Materialize the reference layer through the shared corpus-graph contracts."""

    nodes_by_id: dict[str, CorpusGraphNode] = {}
    for anchor in anchors:
        node = CorpusGraphNode(
            node_id=f"reference-anchor:{anchor.anchor_id}",
            generation_id=generation_id,
            node_type=CorpusNodeType.document_anchor,
            label=anchor.canonical_label,
            source_leaf_ids=anchor.source_leaf_ids,
            evidential=True,
        )
        nodes_by_id[node.node_id] = node
    for observation in native_observations:
        mention = observation.mention
        node = CorpusGraphNode(
            node_id=f"reference-representation:{mention.source_representation_id}",
            generation_id=generation_id,
            node_type=CorpusNodeType.representation,
            label=mention.mention_text,
            source_leaf_ids=mention.source_leaf_ids,
            evidential=True,
        )
        existing = nodes_by_id.get(node.node_id)
        if existing is not None and existing != node:
            raise ValueError("internal reference graph repeats a representation differently")
        nodes_by_id[node.node_id] = node
    available_source_leaf_ids = tuple(
        dict.fromkeys(leaf_id for node in nodes_by_id.values() for leaf_id in node.source_leaf_ids)
    )
    return CorpusRetrievalGraph(
        generation_id=generation_id,
        nodes=tuple(nodes_by_id.values()),
        edges=graph_edges,
        available_source_leaf_ids=available_source_leaf_ids,
    )


class InternalReferenceArtifactStore:
    """Publish structural reference facts separately from lazy semantic resolutions."""

    def __init__(self, library_root: Path, *, initialize: bool = True) -> None:
        self.root = library_root.expanduser().resolve()
        self.body_application_root = body_application_root(self.root)
        application_root = self.body_application_root or self.root
        self.artifacts = self.root / "indexes" / "internal-references"
        self.resolutions = (
            application_root / "state" / "knowledge-bodies" / "caches" / "reference-resolution"
            if application_root != self.root
            else self.root / "reference-resolution-cache"
        )
        self.staging = application_root / ".scratch" / "internal-references"
        self.mutation_lock_path = (
            application_root
            / "state"
            / "knowledge-bodies"
            / "component-locks"
            / "internal-references.lock"
            if application_root != self.root
            else self.root / ".internal-references-mutation.lock"
        )
        if initialize:
            for directory in (self.artifacts, self.resolutions, self.staging):
                directory.mkdir(parents=True, exist_ok=True, mode=0o700)
                os.chmod(directory, 0o700)
        elif self.artifacts.resolve() != self.artifacts or not self.artifacts.is_dir():
            raise ValueError("internal-reference index directory is unsafe")

    @contextmanager
    def _body_mutation(self, *, actor: str) -> Iterator[None]:
        if self.body_application_root is None:
            yield
            return
        with body_component_mutation_lock(
            self.root,
            self.mutation_lock_path,
            actor=actor,
            local_busy_message="another internal-reference mutation holds the lock",
        ):
            yield

    def manifest_path(self, generation_id: str, profile_digest: str) -> Path:
        return (
            self.artifacts
            / _safe_component(generation_id)
            / _digest_component(profile_digest)
            / "manifest.json"
        )

    def artifact_relative_path(self, manifest: InternalReferenceArtifactManifest) -> Path:
        return self.manifest_path(
            manifest.generation_id, manifest.profile_digest
        ).parent.relative_to(self.root)

    def build(
        self,
        *,
        generation_id: str,
        corpus_manifest_digest: str,
        structure_artifact_digest: str,
        profile_digest: str,
        access_domain_digest: str,
        anchors: tuple[ReferenceTargetAnchor, ...],
        native_observations: tuple[DocumentInternalReferenceObservation, ...],
        graph_edges: tuple[CorpusGraphEdge, ...],
    ) -> InternalReferenceArtifactManifest:
        return self._build_unlocked(
            generation_id=generation_id,
            corpus_manifest_digest=corpus_manifest_digest,
            structure_artifact_digest=structure_artifact_digest,
            profile_digest=profile_digest,
            access_domain_digest=access_domain_digest,
            anchors=anchors,
            native_observations=native_observations,
            graph_edges=graph_edges,
        )

    def _build_unlocked(
        self,
        *,
        generation_id: str,
        corpus_manifest_digest: str,
        structure_artifact_digest: str,
        profile_digest: str,
        access_domain_digest: str,
        anchors: tuple[ReferenceTargetAnchor, ...],
        native_observations: tuple[DocumentInternalReferenceObservation, ...],
        graph_edges: tuple[CorpusGraphEdge, ...],
    ) -> InternalReferenceArtifactManifest:
        base = _ReferenceBaseArtifact(
            generation_id=generation_id,
            anchors=anchors,
            native_observations=native_observations,
            graph_edges=graph_edges,
        )
        internal_reference_corpus_graph(
            generation_id=generation_id,
            anchors=anchors,
            native_observations=native_observations,
            graph_edges=graph_edges,
        )
        anchor_digest = canonical_digest([item.model_dump(mode="json") for item in anchors])
        native_digest = canonical_digest(
            [item.model_dump(mode="json") for item in native_observations]
        )
        edge_digest = canonical_digest([item.model_dump(mode="json") for item in graph_edges])
        resolution_identity = canonical_digest(
            {
                "schema_version": "ragi-reference-resolution-cache-identity.v1",
                "generation_id": generation_id,
                "profile_digest": profile_digest,
                "access_domain_digest": access_domain_digest,
                "anchor_catalog_digest": anchor_digest,
            }
        )
        identity = {
            "generation_id": generation_id,
            "corpus_manifest_digest": corpus_manifest_digest,
            "structure_artifact_digest": structure_artifact_digest,
            "profile_digest": profile_digest,
            "access_domain_digest": access_domain_digest,
            "anchor_catalog_digest": anchor_digest,
            "native_observations_digest": native_digest,
            "graph_edges_digest": edge_digest,
            "resolution_cache_identity_digest": resolution_identity,
        }
        artifact_id = "internal-reference-index:" + canonical_digest(identity).removeprefix(
            "sha256:"
        )
        data = {
            "artifact_id": artifact_id,
            **identity,
            "anchor_count": len(anchors),
            "native_observation_count": len(native_observations),
            "cross_reference_edge_count": len(graph_edges),
            "state": ReferenceArtifactState.ready,
            "failure_reason": None,
        }
        manifest = InternalReferenceArtifactManifest.model_validate(
            {
                **data,
                "manifest_digest": canonical_digest(
                    {
                        "schema_version": "ragi-internal-reference-artifact-manifest.v1",
                        **data,
                        "state": ReferenceArtifactState.ready.value,
                    }
                ),
            }
        )
        existing_path = self.manifest_path(generation_id, profile_digest)
        if existing_path.exists():
            existing = InternalReferenceArtifactManifest.model_validate_json(
                _safe_read(existing_path, 256 * 1024)
            )
            if existing != manifest:
                raise ValueError("existing internal reference artifact has a conflicting identity")
            self._validate_base(existing, base)
            return existing
        receipt_data = {
            "artifact_id": artifact_id,
            "generation_id": generation_id,
            "manifest_digest": manifest.manifest_digest,
            "anchor_count": len(anchors),
            "native_observation_count": len(native_observations),
            "graph_edge_count": len(graph_edges),
        }
        receipt = _ReferenceBuildReceipt.model_validate(
            {
                **receipt_data,
                "receipt_digest": canonical_digest(
                    {
                        "schema_version": "ragi-internal-reference-build-receipt.v1",
                        **receipt_data,
                    }
                ),
            }
        )
        self._publish(manifest, base, receipt)
        return manifest

    def open(
        self,
        *,
        generation_id: str,
        profile_digest: str,
        corpus_manifest_digest: str,
        structure_artifact_digest: str,
        access_domain_digest: str,
    ) -> OpenInternalReferenceArtifact:
        manifest = InternalReferenceArtifactManifest.model_validate_json(
            _safe_read(self.manifest_path(generation_id, profile_digest), 256 * 1024)
        )
        if (self.manifest_path(generation_id, profile_digest).parent / "DEACTIVATED").exists():
            raise ValueError("internal reference artifact is deactivated")
        checks = (
            (manifest.generation_id, generation_id, "generation"),
            (manifest.profile_digest, profile_digest, "profile"),
            (manifest.corpus_manifest_digest, corpus_manifest_digest, "corpus"),
            (manifest.structure_artifact_digest, structure_artifact_digest, "structure"),
            (manifest.access_domain_digest, access_domain_digest, "access"),
        )
        for observed, expected, label in checks:
            if observed != expected:
                raise ValueError(f"internal reference {label} identity differs")
        if manifest.state != ReferenceArtifactState.ready:
            raise ValueError("internal reference artifact is not ready")
        directory = self.root / self.artifact_relative_path(manifest)
        try:
            base = _ReferenceBaseArtifact.model_validate_json(
                _safe_read(directory / "anchors.json", 512 * 1024 * 1024)
            )
        except ValueError as exc:
            raise ValueError("internal reference anchor artifact is invalid") from exc
        self._validate_base(manifest, base)
        graph = internal_reference_corpus_graph(
            generation_id=manifest.generation_id,
            anchors=base.anchors,
            native_observations=base.native_observations,
            graph_edges=base.graph_edges,
        )
        return OpenInternalReferenceArtifact(
            manifest,
            base.anchors,
            base.native_observations,
            base.graph_edges,
            graph,
        )

    def put_resolution(
        self,
        *,
        base_manifest: InternalReferenceArtifactManifest,
        source_mention: ReferenceMentionSpan,
        resolver_profile_digest: str,
        candidate_set_digest: str,
        decision: ReferenceResolutionDecision,
    ) -> ReferenceResolutionCacheEntry:
        if source_mention.generation_id != base_manifest.generation_id:
            raise ValueError("resolution mention belongs to another generation")
        material = {
            "base_manifest_digest": base_manifest.manifest_digest,
            "generation_id": base_manifest.generation_id,
            "mention_id": source_mention.mention_id,
            "source_text_digest": source_mention.source_text_digest,
            "resolver_profile_digest": resolver_profile_digest,
            "candidate_set_digest": candidate_set_digest,
            "decision": decision.model_dump(mode="json"),
        }
        cache_key = self.resolution_cache_key(
            base_manifest=base_manifest,
            source_mention=source_mention,
            resolver_profile_digest=resolver_profile_digest,
            candidate_set_digest=candidate_set_digest,
        )
        entry_data = {**material, "cache_key": cache_key, "decision": decision}
        entry = ReferenceResolutionCacheEntry.model_validate(
            {
                **entry_data,
                "entry_digest": canonical_digest(
                    {
                        "schema_version": "ragi-reference-resolution-cache.v1",
                        **material,
                        "cache_key": cache_key,
                    }
                ),
            }
        )
        path = self.resolutions / f"{_digest_component(cache_key)}.json"
        payload = canonical_json_bytes(entry)
        try:
            _write_new(path, payload)
        except FileExistsError as exc:
            existing = _safe_read(path, 2 * 1024 * 1024)
            if existing != payload:
                raise ValueError("reference resolution cache winner differs") from exc
        return entry

    @staticmethod
    def resolution_cache_key(
        *,
        base_manifest: InternalReferenceArtifactManifest,
        source_mention: ReferenceMentionSpan,
        resolver_profile_digest: str,
        candidate_set_digest: str,
    ) -> str:
        return canonical_digest(
            {
                "base_manifest_digest": base_manifest.manifest_digest,
                "generation_id": base_manifest.generation_id,
                "mention_id": source_mention.mention_id,
                "source_text_digest": source_mention.source_text_digest,
                "resolver_profile_digest": resolver_profile_digest,
                "candidate_set_digest": candidate_set_digest,
            }
        )

    def get_resolution(self, cache_key: str) -> ReferenceResolutionDecision | None:
        path = self.resolutions / f"{_digest_component(cache_key)}.json"
        if not path.exists():
            return None
        entry = ReferenceResolutionCacheEntry.model_validate_json(_safe_read(path, 2 * 1024 * 1024))
        if entry.cache_key != cache_key:
            raise ValueError("reference resolution cache key differs")
        return entry.decision

    def deactivate(self, generation_id: str, profile_digest: str) -> None:
        with self._body_mutation(actor="internal-reference-deactivate"):
            # Immutable artifacts remain available for rollback/audit. Deactivation is the
            # absence of an application-level active binding, not destructive deletion.
            _ = self.open
            path = self.manifest_path(generation_id, profile_digest).parent / "DEACTIVATED"
            if not path.exists():
                _write_new(path, b"deactivated\n")

    def remove(self, generation_id: str, profile_digest: str) -> None:
        with self._body_mutation(actor="internal-reference-remove"):
            directory = self.manifest_path(generation_id, profile_digest).parent
            if not (directory / "DEACTIVATED").exists():
                raise ValueError(
                    "internal reference artifact must be deactivated before bounded removal"
                )
            shutil.rmtree(directory)

    def activate(
        self,
        *,
        generation_id: str,
        profile_digest: str,
        corpus_manifest_digest: str,
        structure_artifact_digest: str,
        access_domain_digest: str,
    ) -> None:
        with self._body_mutation(actor="internal-reference-activate"):
            marker = self.manifest_path(generation_id, profile_digest).parent / "DEACTIVATED"
            if not marker.exists():
                return
            marker.unlink()
            try:
                self.open(
                    generation_id=generation_id,
                    profile_digest=profile_digest,
                    corpus_manifest_digest=corpus_manifest_digest,
                    structure_artifact_digest=structure_artifact_digest,
                    access_domain_digest=access_domain_digest,
                )
            except Exception:
                _write_new(marker, b"deactivated\n")
                raise

    def garbage_collect_resolutions(
        self, *, retained_cache_keys: frozenset[str], maximum_removals: int = 1_000
    ) -> int:
        if maximum_removals < 0 or maximum_removals > 100_000:
            raise ValueError("reference-cache garbage-collection bound is invalid")
        retained = {_digest_component(item) for item in retained_cache_keys}
        removed = 0
        for path in sorted(self.resolutions.glob("*.json")):
            if removed >= maximum_removals:
                break
            if path.stem in retained or path.is_symlink():
                continue
            path.unlink()
            removed += 1
        return removed

    def _validate_base(
        self, manifest: InternalReferenceArtifactManifest, base: _ReferenceBaseArtifact
    ) -> None:
        if base.generation_id != manifest.generation_id:
            raise ValueError("internal reference base generation differs")
        anchors = canonical_digest([item.model_dump(mode="json") for item in base.anchors])
        native = canonical_digest(
            [item.model_dump(mode="json") for item in base.native_observations]
        )
        edges = canonical_digest([item.model_dump(mode="json") for item in base.graph_edges])
        if anchors != manifest.anchor_catalog_digest or len(base.anchors) != manifest.anchor_count:
            raise ValueError("internal reference anchor catalogue differs")
        if (
            native != manifest.native_observations_digest
            or len(base.native_observations) != manifest.native_observation_count
        ):
            raise ValueError("internal reference native observations differ")
        if (
            edges != manifest.graph_edges_digest
            or len(base.graph_edges) != manifest.cross_reference_edge_count
        ):
            raise ValueError("internal reference graph edges differ")

    def _publish(
        self,
        manifest: InternalReferenceArtifactManifest,
        base: _ReferenceBaseArtifact,
        receipt: _ReferenceBuildReceipt,
    ) -> None:
        final = self.manifest_path(manifest.generation_id, manifest.profile_digest).parent
        stage = self.staging / f"build-{uuid4().hex}"
        stage.mkdir(mode=0o700)
        try:
            _write_new(stage / "anchors.json", canonical_json_bytes(base))
            _write_new(stage / "build-receipt.json", canonical_json_bytes(receipt))
            _write_new(stage / "manifest.json", canonical_json_bytes(manifest))
            with self._body_mutation(actor="internal-reference-publish"):
                final.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                try:
                    os.rename(stage, final)
                except OSError as exc:
                    if not final.exists():
                        raise
                    existing = InternalReferenceArtifactManifest.model_validate_json(
                        _safe_read(final / "manifest.json", 256 * 1024)
                    )
                    if existing != manifest:
                        raise ValueError(
                            "concurrent reference publisher has a conflicting winner"
                        ) from exc
                    opened = self.open(
                        generation_id=existing.generation_id,
                        profile_digest=existing.profile_digest,
                        corpus_manifest_digest=existing.corpus_manifest_digest,
                        structure_artifact_digest=existing.structure_artifact_digest,
                        access_domain_digest=existing.access_domain_digest,
                    )
                    self._validate_base(
                        existing,
                        _ReferenceBaseArtifact(
                            generation_id=opened.manifest.generation_id,
                            anchors=opened.anchors,
                            native_observations=opened.native_observations,
                            graph_edges=opened.graph_edges,
                        ),
                    )
                    return
        finally:
            shutil.rmtree(stage, ignore_errors=True)


__all__ = [
    "InternalReferenceArtifactStore",
    "OpenInternalReferenceArtifact",
    "ProjectedInternalReferenceBase",
    "ReferenceResolutionCacheEntry",
    "TableCaptionBindings",
    "internal_reference_corpus_graph",
    "project_internal_reference_base",
    "resolve_table_captions",
]
