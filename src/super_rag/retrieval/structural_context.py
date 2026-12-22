"""Bounded traversal of authenticated paragraph relationships.

This module resolves identities only. It does not judge whether neighbouring prose is
relevant and it does not admit source evidence; those responsibilities remain with the
semantic assessor and the ordinary admission boundary respectively.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.answer_detail import StructuralContextEnvelope
from super_rag.retrieval.contracts import canonical_digest
from super_rag.retrieval.representations import RepresentationArtifact


class StructuralDirection(StrEnum):
    previous = "previous"
    next = "next"
    both = "both"


class StructuralRecoveryDisposition(StrEnum):
    selected = "selected"
    no_relation = "no_relation"
    duplicate = "duplicate"
    limit_reached = "limit_reached"


class StructuralContextRecoveryPolicy(BaseModel):
    """Immutable first-release limits for one local structural recovery wave."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_id: str = "ragi-structural-context-recovery.v1"
    maximum_waves: int = Field(default=1, ge=1, le=1)
    maximum_anchors: int = Field(default=4, ge=1, le=4)
    maximum_anchors_per_requirement: int = Field(default=2, ge=1, le=2)
    maximum_neighbours: int = Field(default=4, ge=1, le=4)
    maximum_per_anchor_and_direction: int = Field(default=1, ge=1, le=1)
    require_reciprocal_links: bool = True
    require_same_section_path: bool = True

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class StructuralContextRecoveryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1, max_length=200)
    requirement_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=200)
    anchor_evidence_ids: tuple[str, ...] = Field(min_length=1, max_length=4)
    direction: StructuralDirection = StructuralDirection.both
    publication_context_fields: tuple[Literal["publisher", "publication_time"], ...] = Field(
        default=(), max_length=2, exclude_if=lambda value: not value,
    )
    wave_number: int = Field(default=1, ge=1, le=1)

    @model_validator(mode="after")
    def _anchors_are_unique(self) -> StructuralContextRecoveryRequest:
        if len(self.anchor_evidence_ids) != len(set(self.anchor_evidence_ids)):
            raise ValueError("structural recovery anchors must be unique")
        return self


class StructuralNeighbourDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    anchor_evidence_id: str = Field(min_length=1, max_length=300)
    anchor_representation_id: str = Field(min_length=1, max_length=300)
    direction: StructuralDirection
    candidate_representation_id: str | None = Field(default=None, max_length=300)
    disposition: StructuralRecoveryDisposition
    reason: str = Field(min_length=1, max_length=300)


class StructuralContextRecoveryRecord(BaseModel):
    """Replayable identity-level provenance without source text or hidden reasoning."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "super-rag-structural-context-recovery-record.v1"
    record_id: str = Field(min_length=1, max_length=300)
    request_id: str = Field(min_length=1, max_length=200)
    requirement_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=200)
    policy_id: str = Field(min_length=1, max_length=200)
    policy_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    wave_number: int = Field(ge=1, le=1)
    anchor_evidence_ids: tuple[str, ...]
    anchor_representation_ids: tuple[str, ...]
    decisions: tuple[StructuralNeighbourDecision, ...]
    candidate_representation_ids: tuple[str, ...]
    publication_evidence_ids: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    considered_count: int = Field(ge=0)
    selected_count: int = Field(ge=0)
    duplicate_count: int = Field(ge=0)
    omitted_by_limit_count: int = Field(ge=0)


class StructuralContextSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_representation_ids: tuple[str, ...]
    record: StructuralContextRecoveryRecord


def build_structural_context_envelopes(
    *,
    selection: StructuralContextSelection,
    representation_catalog: Mapping[str, RepresentationArtifact],
) -> tuple[StructuralContextEnvelope, ...]:
    """Package exact selected neighbours as source-mapped, non-authoritative context."""

    envelopes: list[StructuralContextEnvelope] = []
    for anchor_id in selection.record.anchor_representation_ids:
        anchor = representation_catalog.get(anchor_id)
        if anchor is None:
            raise ValueError("structural envelope anchor is outside the representation catalog")
        related = [
            item
            for item in selection.record.decisions
            if item.anchor_representation_id == anchor_id
            and item.disposition == StructuralRecoveryDisposition.selected
            and item.candidate_representation_id is not None
        ]
        previous_ids: list[str] = []
        next_ids: list[str] = []
        for item in related:
            candidate_id = item.candidate_representation_id
            if candidate_id is None:
                continue
            if item.direction == StructuralDirection.previous:
                previous_ids.append(candidate_id)
            elif item.direction == StructuralDirection.next:
                next_ids.append(candidate_id)
        ordered_ids = tuple(dict.fromkeys((*previous_ids, anchor_id, *next_ids)))
        artifacts: list[RepresentationArtifact] = []
        for representation_id in ordered_ids:
            artifact = representation_catalog.get(representation_id)
            if artifact is None:
                raise ValueError("structural envelope relation is outside the catalog")
            if artifact.reference.generation_id != selection.record.generation_id:
                raise ValueError("structural envelope crossed the pinned generation")
            artifacts.append(artifact)
        source_leaf_ids = tuple(
            dict.fromkeys(
                source_leaf_id
                for artifact in artifacts
                for source_leaf_id in artifact.reference.source_leaf_ids
            )
        )
        flags = tuple(
            dict.fromkeys(
                flag
                for artifact in artifacts
                for flag in (
                    ("source_text_mapping_unavailable",)
                    if artifact.mapping_digest is None
                    else ()
                )
                + (
                    ("visual_pixels_not_inspected",)
                    if artifact.reference.modality.value != "text"
                    else ()
                )
            )
        )
        envelopes.append(
            StructuralContextEnvelope(
                envelope_id=(
                    "structural-envelope:"
                    + canonical_digest(
                        [selection.record.record_id, anchor_id, ordered_ids]
                    ).removeprefix("sha256:")[:32]
                ),
                generation_id=selection.record.generation_id,
                anchor_representation_id=anchor_id,
                ordered_representation_ids=ordered_ids,
                source_leaf_ids=source_leaf_ids,
                relation_kinds=tuple(item.direction.value for item in related),
                extraction_quality_flags=flags,
            )
        )
    return tuple(envelopes)


def resolve_structural_neighbours(
    *,
    request: StructuralContextRecoveryRequest,
    policy: StructuralContextRecoveryPolicy,
    admitted_evidence_to_source_leaf_id: dict[str, str],
    anchor_representation_id_by_evidence_id: dict[str, str] | None = None,
    admitted_context: tuple[RepresentationArtifact, ...],
    representation_catalog: Mapping[str, RepresentationArtifact],
    document_id_by_source_leaf_id: dict[str, str],
    allowed_document_ids: frozenset[str],
    allowed_access_scope: frozenset[str],
) -> StructuralContextSelection:
    """Resolve a bounded set of exact neighbours from named admitted anchors."""

    if request.wave_number > policy.maximum_waves:
        raise ValueError("structural recovery wave limit exceeded")
    if len(request.anchor_evidence_ids) > policy.maximum_anchors:
        raise ValueError("structural recovery anchor limit exceeded")

    unknown_anchors = sorted(
        set(request.anchor_evidence_ids) - set(admitted_evidence_to_source_leaf_id)
    )
    if unknown_anchors:
        raise ValueError(f"structural recovery named unknown evidence: {unknown_anchors}")
    explicit_anchor_representations = anchor_representation_id_by_evidence_id or {}
    unknown_explicit_anchors = sorted(
        set(explicit_anchor_representations) - set(request.anchor_evidence_ids)
    )
    if unknown_explicit_anchors:
        raise ValueError(
            "structural recovery representation mapping names an unrequested anchor: "
            f"{unknown_explicit_anchors}"
        )

    context_by_id = {
        item.reference.representation_id: item for item in admitted_context
    }
    if len(context_by_id) != len(admitted_context):
        raise ValueError("admitted structural context contains duplicate identities")
    if set(context_by_id) - set(representation_catalog):
        raise ValueError("admitted structural context is outside the representation catalog")

    contexts_by_leaf_id: dict[str, list[RepresentationArtifact]] = {}
    for context in admitted_context:
        if context.reference.generation_id != request.generation_id:
            raise ValueError("admitted structural context belongs to another generation")
        for leaf_id in context.reference.source_leaf_ids:
            contexts_by_leaf_id.setdefault(leaf_id, []).append(context)

    directions = (
        (StructuralDirection.previous, StructuralDirection.next)
        if request.direction == StructuralDirection.both
        else (request.direction,)
    )
    selected_ids: list[str] = []
    selected_set: set[str] = set()
    anchor_representation_ids: list[str] = []
    decisions: list[StructuralNeighbourDecision] = []

    for anchor_evidence_id in request.anchor_evidence_ids:
        source_leaf_id = admitted_evidence_to_source_leaf_id[anchor_evidence_id]
        explicit_representation_id = explicit_anchor_representations.get(
            anchor_evidence_id
        )
        matches = (
            [context_by_id[explicit_representation_id]]
            if explicit_representation_id in context_by_id
            else contexts_by_leaf_id.get(source_leaf_id, [])
        )
        if explicit_representation_id is not None and explicit_representation_id not in (
            context_by_id
        ):
            raise ValueError(
                "structural recovery anchor representation is not admitted context"
            )
        if len(matches) != 1:
            raise ValueError(
                "structural recovery anchor must resolve to exactly one admitted context"
            )
        anchor = matches[0]
        anchor_id = anchor.reference.representation_id
        anchor_representation_ids.append(anchor_id)
        anchor_document_id = _single_document_id(
            anchor,
            document_id_by_source_leaf_id=document_id_by_source_leaf_id,
        )
        if allowed_document_ids and anchor_document_id not in allowed_document_ids:
            raise ValueError("structural recovery anchor document is outside request scope")

        for direction in directions:
            candidate_id = (
                anchor.previous_representation_id
                if direction == StructuralDirection.previous
                else anchor.next_representation_id
            )
            if candidate_id is None:
                decisions.append(
                    StructuralNeighbourDecision(
                        anchor_evidence_id=anchor_evidence_id,
                        anchor_representation_id=anchor_id,
                        direction=direction,
                        disposition=StructuralRecoveryDisposition.no_relation,
                        reason="anchor_has_no_authenticated_relation",
                    )
                )
                continue
            candidate = representation_catalog.get(candidate_id)
            if candidate is None:
                raise ValueError("structural relation names an unknown representation")
            _validate_candidate(
                anchor=anchor,
                candidate=candidate,
                direction=direction,
                request=request,
                policy=policy,
                anchor_document_id=anchor_document_id,
                document_id_by_source_leaf_id=document_id_by_source_leaf_id,
                allowed_document_ids=allowed_document_ids,
                allowed_access_scope=allowed_access_scope,
            )
            if candidate_id in selected_set or candidate_id in context_by_id:
                decisions.append(
                    StructuralNeighbourDecision(
                        anchor_evidence_id=anchor_evidence_id,
                        anchor_representation_id=anchor_id,
                        direction=direction,
                        candidate_representation_id=candidate_id,
                        disposition=StructuralRecoveryDisposition.duplicate,
                        reason="representation_already_available",
                    )
                )
                continue
            if len(selected_ids) >= policy.maximum_neighbours:
                decisions.append(
                    StructuralNeighbourDecision(
                        anchor_evidence_id=anchor_evidence_id,
                        anchor_representation_id=anchor_id,
                        direction=direction,
                        candidate_representation_id=candidate_id,
                        disposition=StructuralRecoveryDisposition.limit_reached,
                        reason="structural_neighbour_limit_reached",
                    )
                )
                continue
            selected_set.add(candidate_id)
            selected_ids.append(candidate_id)
            decisions.append(
                StructuralNeighbourDecision(
                    anchor_evidence_id=anchor_evidence_id,
                    anchor_representation_id=anchor_id,
                    direction=direction,
                    candidate_representation_id=candidate_id,
                    disposition=StructuralRecoveryDisposition.selected,
                    reason="authenticated_structural_relation",
                )
            )

    record_material = {
        "request": request.model_dump(mode="json"),
        "policy_digest": policy.digest,
        "anchor_representation_ids": anchor_representation_ids,
        "decisions": [item.model_dump(mode="json") for item in decisions],
        "candidate_representation_ids": selected_ids,
    }
    record_id = (
        "structural-recovery:"
        + canonical_digest(record_material).removeprefix("sha256:")[:32]
    )
    record = StructuralContextRecoveryRecord(
        record_id=record_id,
        request_id=request.request_id,
        requirement_id=request.requirement_id,
        generation_id=request.generation_id,
        policy_id=policy.policy_id,
        policy_digest=policy.digest,
        wave_number=request.wave_number,
        anchor_evidence_ids=request.anchor_evidence_ids,
        anchor_representation_ids=tuple(anchor_representation_ids),
        decisions=tuple(decisions),
        candidate_representation_ids=tuple(selected_ids),
        considered_count=sum(item.candidate_representation_id is not None for item in decisions),
        selected_count=len(selected_ids),
        duplicate_count=sum(
            item.disposition == StructuralRecoveryDisposition.duplicate for item in decisions
        ),
        omitted_by_limit_count=sum(
            item.disposition == StructuralRecoveryDisposition.limit_reached
            for item in decisions
        ),
    )
    return StructuralContextSelection(
        candidate_representation_ids=tuple(selected_ids),
        record=record,
    )


def _single_document_id(
    representation: RepresentationArtifact,
    *,
    document_id_by_source_leaf_id: dict[str, str],
) -> str:
    try:
        document_ids = {
            document_id_by_source_leaf_id[leaf_id]
            for leaf_id in representation.reference.source_leaf_ids
        }
    except KeyError as exc:
        raise ValueError("representation source lineage is incomplete") from exc
    if len(document_ids) != 1:
        raise ValueError("a structural representation must close over one document")
    return next(iter(document_ids))


def _validate_candidate(
    *,
    anchor: RepresentationArtifact,
    candidate: RepresentationArtifact,
    direction: StructuralDirection,
    request: StructuralContextRecoveryRequest,
    policy: StructuralContextRecoveryPolicy,
    anchor_document_id: str,
    document_id_by_source_leaf_id: dict[str, str],
    allowed_document_ids: frozenset[str],
    allowed_access_scope: frozenset[str],
) -> None:
    candidate_id = candidate.reference.representation_id
    anchor_id = anchor.reference.representation_id
    if candidate.reference.generation_id != request.generation_id:
        raise ValueError("structural relation crosses corpus generations")
    candidate_document_id = _single_document_id(
        candidate,
        document_id_by_source_leaf_id=document_id_by_source_leaf_id,
    )
    if candidate_document_id != anchor_document_id:
        raise ValueError("structural relation crosses documents")
    if allowed_document_ids and candidate_document_id not in allowed_document_ids:
        raise ValueError("structural candidate document is outside request scope")
    if not set(candidate.reference.taint_access_scope).issubset(allowed_access_scope):
        raise ValueError("structural candidate access scope is not allowed")
    if policy.require_same_section_path and candidate.section_path != anchor.section_path:
        raise ValueError("structural relation crosses section scope")
    if policy.require_reciprocal_links:
        reciprocal_id = (
            candidate.next_representation_id
            if direction == StructuralDirection.previous
            else candidate.previous_representation_id
        )
        if reciprocal_id != anchor_id:
            raise ValueError("structural relation is not reciprocal")
    if candidate_id == anchor_id:
        raise ValueError("structural relation is cyclic")


__all__ = [
    "StructuralContextRecoveryPolicy",
    "StructuralContextRecoveryRecord",
    "StructuralContextRecoveryRequest",
    "StructuralContextSelection",
    "StructuralDirection",
    "StructuralNeighbourDecision",
    "StructuralRecoveryDisposition",
    "resolve_structural_neighbours",
]
