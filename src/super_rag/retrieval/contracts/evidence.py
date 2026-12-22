"""Canonical source, representation, candidate, and admitted-evidence contracts."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any, Literal, TypeAlias

from pydantic import Field, field_validator, model_validator

from super_rag.retrieval.contracts.base import (
    SHA256_PATTERN,
    CanonicalContract,
    canonical_digest,
)
from super_rag.retrieval.contracts.status import (
    CoverageStatus,
    ProvenanceDecision,
    SemanticUsability,
    SufficiencyStatus,
)


class ExtractionAssurance(StrEnum):
    verified = "verified"
    cross_checked = "cross_checked"
    human_reviewed = "human_reviewed"
    unverified = "unverified"


class RepresentationKind(StrEnum):
    contextual_text = "contextual_text"
    late_chunk = "late_chunk"
    visual = "visual"
    table = "table"
    formula = "formula"
    summary = "summary"
    graph = "graph"
    embedding_input = "embedding_input"


class RepresentationUse(StrEnum):
    routing_only = "routing_only"
    retrieval_only = "retrieval_only"
    claim_support = "claim_support"


class RepresentationModality(StrEnum):
    text = "text"
    page_image = "page_image"
    visual_region = "visual_region"
    table = "table"
    formula = "formula"


class RepresentationGranularity(StrEnum):
    document = "document"
    section = "section"
    passage = "passage"
    sentence = "sentence"
    proposition = "proposition"
    page = "page"
    region = "region"
    table = "table"
    cell = "cell"
    formula = "formula"


class RetrievalLane(StrEnum):
    lexical = "lexical"
    dense = "dense"
    reasoning = "reasoning"
    relatedness = "relatedness"
    visual = "visual"
    table = "table"
    graph = "graph"
    structural = "structural"


class SourceLeafRef(CanonicalContract):
    registered_publication_time: str | None = Field(
        default=None, max_length=40, exclude_if=lambda value: value is None,
    )
    # Set by native reading-order verification, independently of retrieval rank.
    sentence_continuation_id: str | None = Field(
        default=None, max_length=300, exclude_if=lambda value: value is None,
    )
    evidence_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=200)
    document_id: str = Field(min_length=1, max_length=300)
    leaf_id: str = Field(min_length=1, max_length=300)
    citation_label: str = Field(min_length=1, max_length=2_000)
    content_digest: str = Field(pattern=SHA256_PATTERN)
    extraction_assurance: ExtractionAssurance
    source_modality: str | None = Field(default=None, max_length=100)
    element_ids: list[str] = Field(default_factory=list, max_length=500)
    region_ids: list[str] = Field(default_factory=list, max_length=500)

    @field_validator(
        "evidence_id",
        "generation_id",
        "document_id",
        "leaf_id",
        "citation_label",
    )
    @classmethod
    def _clean_identity(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("source-leaf identity fields must be non-empty")
        return cleaned


class FigureObservation(CanonicalContract):
    """One explicitly labelled value read from a source-bound figure image."""

    panel_label: str | None = Field(default=None, max_length=500)
    category_label: str | None = Field(default=None, max_length=1_000)
    series_label: str | None = Field(default=None, max_length=1_000)
    measure_label: str | None = Field(default=None, max_length=1_000)
    value_text: str = Field(min_length=1, max_length=500)
    unit_text: str | None = Field(default=None, max_length=300)
    period_text: str | None = Field(default=None, max_length=300)
    qualifiers: tuple[str, ...] = Field(default_factory=tuple, max_length=20)

    @model_validator(mode="after")
    def _observation_has_a_subject(self) -> FigureObservation:
        if not any(
            (self.panel_label, self.category_label, self.series_label, self.measure_label)
        ):
            raise ValueError(
                "figure observation must identify a panel, category, series, or measure"
            )
        if len(self.qualifiers) != len(set(self.qualifiers)):
            raise ValueError("figure observation qualifiers must be unique")
        return self


class FigureReadResponse(CanonicalContract):
    """A typed visual reading; it records unreadable charts without guessing."""

    status: Literal["readable", "partially_readable", "unreadable"]
    observations: tuple[FigureObservation, ...] = Field(default_factory=tuple, max_length=100)
    ambiguity_notes: tuple[str, ...] = Field(default_factory=tuple, max_length=50)

    @model_validator(mode="after")
    def _reading_status_matches_content(self) -> FigureReadResponse:
        if self.status == "readable" and (not self.observations or self.ambiguity_notes):
            raise ValueError("readable figure response requires observations and no ambiguities")
        if self.status == "partially_readable" and not (
            self.observations or self.ambiguity_notes
        ):
            raise ValueError(
                "partially readable figure response must report observations or ambiguity"
            )
        if self.status == "unreadable" and self.observations:
            raise ValueError("unreadable figure response cannot contain observations")
        if len(self.ambiguity_notes) != len(set(self.ambiguity_notes)):
            raise ValueError("figure ambiguity notes must be unique")
        return self


class ReferencedFigureObservationOriginBinding(CanonicalContract):
    """Authentication path from a figure candidate to retained source-leaf records."""

    parent_artifact_id: str = Field(min_length=1, max_length=500)
    source_leaf_ids: list[str] = Field(min_length=1, max_length=500)
    source_leaves: list[SourceLeafRef] = Field(min_length=1, max_length=500)
    excerpt_digest: str = Field(pattern=SHA256_PATTERN)
    excerpt_characters: int = Field(gt=0, le=8_000)

    @model_validator(mode="after")
    def _origin_leaf_records_match_ids(self) -> ReferencedFigureObservationOriginBinding:
        if [leaf.leaf_id for leaf in self.source_leaves] != self.source_leaf_ids:
            raise ValueError("figure observation origin records differ from authenticated IDs")
        if len(self.source_leaf_ids) != len(set(self.source_leaf_ids)):
            raise ValueError("figure observation origin repeats a source leaf")
        return self


class ReferencedFigureObservationSourceBinding(CanonicalContract):
    """Authenticated caption, image, and citing-source identities for one candidate."""

    candidate_id: str = Field(pattern=r"^figure-candidate:[0-9a-f]{64}$")
    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    document_raw_digest: str = Field(pattern=SHA256_PATTERN)
    printed_label: str = Field(min_length=1, max_length=100)
    normalized_label: str = Field(min_length=1, max_length=100)
    caption_artifact_id: str = Field(min_length=1, max_length=500)
    caption_leaf_id: str = Field(min_length=1, max_length=500)
    caption_source_leaf: SourceLeafRef
    caption_element_id: str = Field(min_length=1, max_length=500)
    caption_content_digest: str = Field(pattern=SHA256_PATTERN)
    origins: list[ReferencedFigureObservationOriginBinding] = Field(
        min_length=1,
        max_length=256,
    )
    image_sha256: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _candidate_is_bound_to_source(self) -> ReferencedFigureObservationSourceBinding:
        if self.normalized_label != self.printed_label.strip().casefold():
            raise ValueError("figure observation source label normalization differs")
        material = json.dumps(
            [self.generation_id, self.document_id, self.normalized_label],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        expected_candidate_id = (
            "figure-candidate:" + hashlib.sha256(material.encode("utf-8")).hexdigest()
        )
        if self.candidate_id != expected_candidate_id:
            raise ValueError("figure observation candidate identity differs from its source")
        caption = self.caption_source_leaf
        if (
            caption.leaf_id != self.caption_leaf_id
            or caption.evidence_id != self.caption_artifact_id
            or caption.generation_id != self.generation_id
            or caption.document_id != self.document_id
            or caption.content_digest != self.caption_content_digest
            or caption.source_modality != "caption"
            or self.caption_element_id not in caption.element_ids
        ):
            raise ValueError("figure observation caption record differs from its source binding")
        if any(
            leaf.generation_id != self.generation_id
            or leaf.document_id != self.document_id
            for origin in self.origins
            for leaf in origin.source_leaves
        ):
            raise ValueError("figure observation origin source record differs from its source")
        return self


def referenced_figure_observation_evidence_id(
    *,
    request_id: str,
    generation_id: str,
    document_id: str,
    document_raw_digest: str,
    figure_element_id: str,
    caption_element_id: str,
    caption_content_digest: str,
    image_sha256: str,
    asset_id: str,
    output_digest: str,
    invocation_digest: str,
    observation: FigureObservation,
    source_bindings: list[ReferencedFigureObservationSourceBinding]
    | tuple[ReferencedFigureObservationSourceBinding, ...],
) -> str:
    """Derive a stable identity from the exact request, visual source, output, and reading."""

    digest = canonical_digest(
        {
            "evidence_lane": "referenced_figure_observation",
            "request_id": request_id,
            "generation_id": generation_id,
            "document_id": document_id,
            "document_raw_digest": document_raw_digest,
            "figure_element_id": figure_element_id,
            "caption_element_id": caption_element_id,
            "caption_content_digest": caption_content_digest,
            "image_sha256": image_sha256,
            "asset_id": asset_id,
            "output_digest": output_digest,
            "invocation_digest": invocation_digest,
            "observation": observation.model_dump(mode="json"),
            "source_bindings": [item.model_dump(mode="json") for item in source_bindings],
        }
    )
    return "figure-observation:v1:" + digest.removeprefix("sha256:")


class ReferencedFigureObservationEvidence(CanonicalContract):
    """One typed visual observation, kept separate from extracted source text."""

    evidence_id: str = Field(min_length=1, max_length=300)
    evidence_lane: Literal["referenced_figure_observation"] = "referenced_figure_observation"
    request_id: str = Field(min_length=1, max_length=200)
    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    document_raw_digest: str = Field(pattern=SHA256_PATTERN)
    figure_element_id: str = Field(min_length=1, max_length=500)
    caption_element_id: str = Field(min_length=1, max_length=500)
    caption_content_digest: str = Field(pattern=SHA256_PATTERN)
    image_sha256: str = Field(pattern=SHA256_PATTERN)
    asset_id: str = Field(pattern=r"^marker-figure-[0-9a-f]{64}$")
    output_digest: str = Field(pattern=SHA256_PATTERN)
    invocation_digest: str = Field(pattern=SHA256_PATTERN)
    observation: FigureObservation
    source_bindings: list[ReferencedFigureObservationSourceBinding] = Field(
        min_length=1,
        max_length=128,
    )

    @model_validator(mode="after")
    def _visual_evidence_identity_is_closed(self) -> ReferencedFigureObservationEvidence:
        if self.asset_id != "marker-figure-" + self.image_sha256.removeprefix("sha256:"):
            raise ValueError("figure observation asset identity differs from image digest")
        representative = self.source_bindings[0]
        if (
            representative.generation_id != self.generation_id
            or representative.document_id != self.document_id
            or representative.document_raw_digest != self.document_raw_digest
            or representative.caption_element_id != self.caption_element_id
            or representative.caption_content_digest != self.caption_content_digest
            or representative.image_sha256 != self.image_sha256
        ):
            raise ValueError("figure observation identity differs from its representative source")
        if any(
            binding.generation_id != self.generation_id or binding.image_sha256 != self.image_sha256
            for binding in self.source_bindings
        ):
            raise ValueError(
                "figure observation source bindings differ from its generation or image"
            )
        expected_id = referenced_figure_observation_evidence_id(
            request_id=self.request_id,
            generation_id=self.generation_id,
            document_id=self.document_id,
            document_raw_digest=self.document_raw_digest,
            figure_element_id=self.figure_element_id,
            caption_element_id=self.caption_element_id,
            caption_content_digest=self.caption_content_digest,
            image_sha256=self.image_sha256,
            asset_id=self.asset_id,
            output_digest=self.output_digest,
            invocation_digest=self.invocation_digest,
            observation=self.observation,
            source_bindings=self.source_bindings,
        )
        if self.evidence_id != expected_id:
            raise ValueError("figure observation evidence ID differs from its bound identity")
        return self

    @property
    def origin_source_leaf_ids(self) -> list[str]:
        return list(
            dict.fromkeys(
                source_leaf_id
                for binding in self.source_bindings
                for origin in binding.origins
                for source_leaf_id in origin.source_leaf_ids
            )
        )

    @property
    def source_leaf_ids(self) -> list[str]:
        return list(
            dict.fromkeys(
                [binding.caption_leaf_id for binding in self.source_bindings]
                + self.origin_source_leaf_ids
            )
        )

    @property
    def rendered_observation_text(self) -> str:
        """Present the visual reading without implying it is native PDF text."""

        labels = "; ".join(
            f"{name}={value}"
            for name, value in (
                ("panel", self.observation.panel_label),
                ("category", self.observation.category_label),
                ("series", self.observation.series_label),
                ("measure", self.observation.measure_label),
            )
            if value is not None
        )
        details = [f"value={self.observation.value_text}"]
        if self.observation.unit_text is not None:
            details.append(f"unit={self.observation.unit_text}")
        if self.observation.period_text is not None:
            details.append(f"period={self.observation.period_text}")
        if self.observation.qualifiers:
            details.append("qualifiers=" + ", ".join(self.observation.qualifiers))
        return (
            "Figure observation (visual evidence; not extracted PDF text): "
            + labels
            + "; "
            + "; ".join(details)
            + "."
        )


class ReferencedFigureCaptionDiscoveryOriginBindingV2(CanonicalContract):
    """A retrieval hit tied to the exact caption leaf that produced a discovery."""

    retrieval_wave: int = Field(ge=1)
    lane_id: str = Field(min_length=1, max_length=300)
    method: str = Field(min_length=1, max_length=100)
    native_rank: int = Field(ge=1)
    native_score: float = Field(allow_inf_nan=False)
    query_digest: str = Field(pattern=SHA256_PATTERN)
    caption_leaf_id: str = Field(min_length=1, max_length=500)
    caption_source_leaf: SourceLeafRef
    caption_content_digest: str = Field(pattern=SHA256_PATTERN)
    caption_element_id: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _discovery_is_bound_to_caption_leaf(
        self,
    ) -> ReferencedFigureCaptionDiscoveryOriginBindingV2:
        leaf = self.caption_source_leaf
        if (
            leaf.leaf_id != self.caption_leaf_id
            or leaf.content_digest != self.caption_content_digest
            or leaf.source_modality != "caption"
            or leaf.element_ids != [self.caption_element_id]
        ):
            raise ValueError("caption discovery origin differs from its authenticated caption leaf")
        return self


class ReferencedFigureObservationSourceBindingV2(CanonicalContract):
    """Candidate/source binding that keeps citation and caption discovery separate."""

    candidate_id: str = Field(pattern=r"^figure-candidate:[0-9a-f]{64}$")
    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    document_raw_digest: str = Field(pattern=SHA256_PATTERN)
    figure_element_id: str = Field(min_length=1, max_length=500)
    asset_id: str = Field(pattern=r"^marker-figure-[0-9a-f]{64}$")
    printed_label: str = Field(min_length=1, max_length=100)
    normalized_label: str = Field(min_length=1, max_length=100)
    caption_artifact_id: str = Field(min_length=1, max_length=500)
    caption_leaf_id: str = Field(min_length=1, max_length=500)
    caption_source_leaf: SourceLeafRef
    caption_element_id: str = Field(min_length=1, max_length=500)
    caption_content_digest: str = Field(pattern=SHA256_PATTERN)
    explicit_origins: list[ReferencedFigureObservationOriginBinding] = Field(
        default_factory=list,
        max_length=256,
    )
    discovery_origins: list[ReferencedFigureCaptionDiscoveryOriginBindingV2] = Field(
        default_factory=list,
        max_length=4,
    )
    provenance: tuple[Literal["explicit_reference", "caption_discovery"], ...] = Field(
        min_length=1,
        max_length=2,
    )
    image_sha256: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _candidate_and_provenance_are_closed(
        self,
    ) -> ReferencedFigureObservationSourceBindingV2:
        if self.normalized_label != self.printed_label.strip().casefold():
            raise ValueError("figure observation source label normalization differs")
        material = json.dumps(
            [self.generation_id, self.document_id, self.normalized_label],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        expected_candidate_id = (
            "figure-candidate:" + hashlib.sha256(material.encode("utf-8")).hexdigest()
        )
        if self.candidate_id != expected_candidate_id:
            raise ValueError("figure observation candidate identity differs from its source")
        if self.asset_id != "marker-figure-" + self.image_sha256.removeprefix("sha256:"):
            raise ValueError("figure observation source asset differs from its image digest")

        caption = self.caption_source_leaf
        if (
            caption.leaf_id != self.caption_leaf_id
            or caption.evidence_id != self.caption_artifact_id
            or caption.generation_id != self.generation_id
            or caption.document_id != self.document_id
            or caption.content_digest != self.caption_content_digest
            or caption.source_modality != "caption"
            or caption.element_ids != [self.caption_element_id]
        ):
            raise ValueError("figure observation caption record differs from its source binding")

        expected_provenance: list[Literal["explicit_reference", "caption_discovery"]] = []
        if self.explicit_origins:
            expected_provenance.append("explicit_reference")
        if self.discovery_origins:
            expected_provenance.append("caption_discovery")
        if self.provenance != tuple(expected_provenance):
            raise ValueError("figure observation provenance differs from its source bindings")

        if any(
            leaf.generation_id != self.generation_id or leaf.document_id != self.document_id
            for origin in self.explicit_origins
            for leaf in origin.source_leaves
        ):
            raise ValueError("figure observation explicit origin belongs to another source")
        if any(
            origin.caption_source_leaf != caption
            or origin.caption_leaf_id != self.caption_leaf_id
            or origin.caption_content_digest != self.caption_content_digest
            or origin.caption_element_id != self.caption_element_id
            for origin in self.discovery_origins
        ):
            raise ValueError("figure observation discovery origin differs from its caption source")
        discovery_keys = [canonical_digest(origin) for origin in self.discovery_origins]
        if len(discovery_keys) != len(set(discovery_keys)):
            raise ValueError("figure observation repeats a caption discovery origin")
        return self


def referenced_figure_observation_evidence_v2_id(
    *,
    request_id: str,
    generation_id: str,
    document_id: str,
    document_raw_digest: str,
    figure_element_id: str,
    caption_element_id: str,
    caption_content_digest: str,
    image_sha256: str,
    asset_id: str,
    output_digest: str,
    invocation_digest: str,
    observation: FigureObservation,
    source_bindings: list[ReferencedFigureObservationSourceBindingV2]
    | tuple[ReferencedFigureObservationSourceBindingV2, ...],
) -> str:
    """Derive a V2 identity from the visual reading and all citation/discovery bindings."""

    digest = canonical_digest(
        {
            "schema_version": "ragi-referenced-figure-observation-evidence.v2",
            "evidence_lane": "referenced_figure_observation_v2",
            "request_id": request_id,
            "generation_id": generation_id,
            "document_id": document_id,
            "document_raw_digest": document_raw_digest,
            "figure_element_id": figure_element_id,
            "caption_element_id": caption_element_id,
            "caption_content_digest": caption_content_digest,
            "image_sha256": image_sha256,
            "asset_id": asset_id,
            "output_digest": output_digest,
            "invocation_digest": invocation_digest,
            "observation": observation.model_dump(mode="json"),
            "source_bindings": [item.model_dump(mode="json") for item in source_bindings],
        }
    )
    return "figure-observation:v2:" + digest.removeprefix("sha256:")


class ReferencedFigureObservationEvidenceV2(CanonicalContract):
    """V2 visual observation with explicit, discovery, and merged provenance."""

    schema_version: Literal["ragi-referenced-figure-observation-evidence.v2"] = (
        "ragi-referenced-figure-observation-evidence.v2"  # type: ignore[assignment]
    )
    evidence_id: str = Field(pattern=r"^figure-observation:v2:[0-9a-f]{64}$")
    evidence_lane: Literal["referenced_figure_observation_v2"] = (
        "referenced_figure_observation_v2"
    )
    request_id: str = Field(min_length=1, max_length=200)
    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    document_raw_digest: str = Field(pattern=SHA256_PATTERN)
    figure_element_id: str = Field(min_length=1, max_length=500)
    caption_element_id: str = Field(min_length=1, max_length=500)
    caption_content_digest: str = Field(pattern=SHA256_PATTERN)
    image_sha256: str = Field(pattern=SHA256_PATTERN)
    asset_id: str = Field(pattern=r"^marker-figure-[0-9a-f]{64}$")
    output_digest: str = Field(pattern=SHA256_PATTERN)
    invocation_digest: str = Field(pattern=SHA256_PATTERN)
    observation: FigureObservation
    source_bindings: list[ReferencedFigureObservationSourceBindingV2] = Field(
        min_length=1,
        max_length=128,
    )

    @model_validator(mode="after")
    def _visual_evidence_identity_is_closed(self) -> ReferencedFigureObservationEvidenceV2:
        if self.asset_id != "marker-figure-" + self.image_sha256.removeprefix("sha256:"):
            raise ValueError("figure observation asset identity differs from image digest")
        if len({binding.candidate_id for binding in self.source_bindings}) != len(
            self.source_bindings
        ):
            raise ValueError("figure observation repeats a source candidate")
        representative = self.source_bindings[0]
        if any(
            (
                representative.generation_id != self.generation_id,
                representative.document_id != self.document_id,
                representative.document_raw_digest != self.document_raw_digest,
                representative.figure_element_id != self.figure_element_id,
                representative.caption_element_id != self.caption_element_id,
                representative.caption_content_digest != self.caption_content_digest,
                representative.image_sha256 != self.image_sha256,
                representative.asset_id != self.asset_id,
            )
        ):
            raise ValueError("figure observation identity differs from its representative source")
        if any(
            binding.generation_id != self.generation_id
            or binding.image_sha256 != self.image_sha256
            or binding.asset_id != self.asset_id
            for binding in self.source_bindings
        ):
            raise ValueError("figure observation source bindings differ from its generation or image")
        expected_id = referenced_figure_observation_evidence_v2_id(
            request_id=self.request_id,
            generation_id=self.generation_id,
            document_id=self.document_id,
            document_raw_digest=self.document_raw_digest,
            figure_element_id=self.figure_element_id,
            caption_element_id=self.caption_element_id,
            caption_content_digest=self.caption_content_digest,
            image_sha256=self.image_sha256,
            asset_id=self.asset_id,
            output_digest=self.output_digest,
            invocation_digest=self.invocation_digest,
            observation=self.observation,
            source_bindings=self.source_bindings,
        )
        if self.evidence_id != expected_id:
            raise ValueError("figure observation evidence ID differs from its bound identity")
        return self

    @property
    def origin_source_leaf_ids(self) -> list[str]:
        return list(
            dict.fromkeys(
                leaf_id
                for binding in self.source_bindings
                for origin in binding.explicit_origins
                for leaf_id in origin.source_leaf_ids
            )
        )

    @property
    def source_leaf_ids(self) -> list[str]:
        return list(
            dict.fromkeys(
                [binding.caption_leaf_id for binding in self.source_bindings]
                + self.origin_source_leaf_ids
            )
        )

    @property
    def rendered_observation_text(self) -> str:
        """Present the visual reading without implying it is native PDF text."""

        labels = "; ".join(
            f"{name}={value}"
            for name, value in (
                ("panel", self.observation.panel_label),
                ("category", self.observation.category_label),
                ("series", self.observation.series_label),
                ("measure", self.observation.measure_label),
            )
            if value is not None
        )
        details = [f"value={self.observation.value_text}"]
        if self.observation.unit_text is not None:
            details.append(f"unit={self.observation.unit_text}")
        if self.observation.period_text is not None:
            details.append(f"period={self.observation.period_text}")
        if self.observation.qualifiers:
            details.append("qualifiers=" + ", ".join(self.observation.qualifiers))
        return (
            "Figure observation (visual evidence; not extracted PDF text): "
            + labels
            + "; "
            + "; ".join(details)
            + "."
        )


ReferencedFigureObservation: TypeAlias = (
    ReferencedFigureObservationEvidence | ReferencedFigureObservationEvidenceV2
)


def render_figure_interpretation(response: FigureReadResponse) -> str:
    """Format typed figure readings into quoteable text without changing native source text."""

    lines: list[str] = [f"Figure reading status: {response.status}."]
    for index, observation in enumerate(response.observations, start=1):
        subject = "; ".join(
            f"{label}={value}"
            for label, value in (
                ("panel", observation.panel_label),
                ("category", observation.category_label),
                ("series", observation.series_label),
                ("measure", observation.measure_label),
            )
            if value is not None
        )
        details = [f"value={observation.value_text}"]
        if observation.unit_text is not None:
            details.append(f"unit={observation.unit_text}")
        if observation.period_text is not None:
            details.append(f"period={observation.period_text}")
        if observation.qualifiers:
            details.append("qualifiers=" + ", ".join(observation.qualifiers))
        lines.append(f"Observation {index}: {subject}; " + "; ".join(details) + ".")
    lines.extend(f"Ambiguity: {note}" for note in response.ambiguity_notes)
    return "\n".join(lines)


class FigureInterpretationEvidence(CanonicalContract):
    """Validated image interpretation linked to an admitted source leaf and image digest."""

    schema_version: Literal["ragi-figure-interpretation-evidence.v1"] = (
        "ragi-figure-interpretation-evidence.v1"  # type: ignore[assignment]  # intentional version override
    )
    source_evidence_alias: str = Field(
        pattern=r"^E(?:[1-9]|[1-9][0-9]{1,2}|[1-3][0-9]{3}|40(?:[0-8][0-9]|9[0-6]))$"
    )
    source_evidence_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=200)
    document_id: str = Field(min_length=1, max_length=300)
    document_raw_digest: str = Field(pattern=SHA256_PATTERN)
    figure_element_id: str = Field(min_length=1, max_length=500)
    caption_element_id: str = Field(min_length=1, max_length=500)
    image_sha256: str = Field(pattern=SHA256_PATTERN)
    asset_id: str = Field(pattern=r"^marker-figure-[0-9a-f]{64}$")
    caption_text: str = Field(min_length=1, max_length=10_000)
    response: FigureReadResponse
    raw_model_response_json: str = Field(min_length=1, max_length=100_000)
    response_digest: str = Field(pattern=SHA256_PATTERN)
    invocation_digest: str = Field(pattern=SHA256_PATTERN)
    semantic_profile_id: Literal[
        "ragi-codex-semantic-pipeline.v78",
        "ragi-codex-semantic-pipeline.v79",
        "ragi-codex-semantic-pipeline.v80",
    ]
    model_id: Literal["gpt-6-sol"]
    reasoning_effort: Literal["high"]

    @model_validator(mode="after")
    def _response_is_exact_and_asset_bound(self) -> FigureInterpretationEvidence:
        if self.asset_id != "marker-figure-" + self.image_sha256.removeprefix("sha256:"):
            raise ValueError("figure interpretation asset identity differs from image digest")
        try:
            raw_response = FigureReadResponse.model_validate_json(self.raw_model_response_json)
        except (ValueError, TypeError) as exc:
            raise ValueError("raw figure model response is not a typed reading") from exc
        if raw_response != self.response:
            raise ValueError("typed figure reading differs from the exact model response")
        digest = "sha256:" + hashlib.sha256(self.raw_model_response_json.encode("utf-8")).hexdigest()
        if digest != self.response_digest:
            raise ValueError("figure model response digest differs")
        return self

    @property
    def interpretation_text(self) -> str:
        return render_figure_interpretation(self.response)


class DerivedRepresentationRef(CanonicalContract):
    representation_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=200)
    kind: RepresentationKind
    source_leaf_ids: list[str] = Field(min_length=1, max_length=100_000)
    content_digest: str = Field(pattern=SHA256_PATTERN)
    input_digest: str = Field(pattern=SHA256_PATTERN)
    generator_type: str = Field(min_length=1, max_length=200)
    generator_version: str = Field(min_length=1, max_length=200)
    model_id: str | None = Field(default=None, max_length=300)
    prompt_specification_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    decoding_settings: dict[str, Any] = Field(default_factory=dict, max_length=100)
    seed: int | None = None
    permitted_use: RepresentationUse
    modality: RepresentationModality
    granularity: RepresentationGranularity
    taint_access_scope: list[str] = Field(min_length=1, max_length=100)
    stochastic_run_id: str | None = Field(default=None, max_length=300)
    specification_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _generated_content_has_reproducibility_identity(self) -> DerivedRepresentationRef:
        if self.model_id is not None and self.prompt_specification_digest is None:
            raise ValueError("model-generated representations require a prompt specification")
        if self.stochastic_run_id is not None and self.seed is None:
            raise ValueError("stochastic representations require an explicit seed")
        if (
            self.kind == RepresentationKind.contextual_text
            and self.permitted_use != RepresentationUse.routing_only
        ):
            raise ValueError("generated contextual text is routing-only and cannot become evidence")
        if (
            self.permitted_use == RepresentationUse.claim_support
            and self.kind != RepresentationKind.summary
        ):
            raise ValueError("derived retrieval representations cannot directly support claims")
        return self


class RetrievalCandidate(CanonicalContract):
    candidate_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=200)
    lane: RetrievalLane
    representation_id: str = Field(min_length=1, max_length=300)
    source_leaf_ids: list[str] = Field(min_length=1, max_length=500)
    rank: int = Field(ge=1)
    score: float | None = Field(default=None, allow_inf_nan=False)
    diagnostics: dict[str, Any] = Field(default_factory=dict, max_length=200)


class AdmittedEvidenceItem(CanonicalContract):
    evidence_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=200)
    source_leaf_ids: list[str] = Field(min_length=1, max_length=500)
    candidate_ids: list[str] = Field(default_factory=list, max_length=500)
    provenance: ProvenanceDecision
    usability: SemanticUsability
    coverage: CoverageStatus
    warnings: list[str] = Field(default_factory=list, max_length=100)

    @model_validator(mode="after")
    def _rejected_evidence_is_not_usable(self) -> AdmittedEvidenceItem:
        if (
            self.provenance
            in {
                ProvenanceDecision.rejected,
                ProvenanceDecision.quarantined,
            }
            and self.usability != SemanticUsability.not_usable
        ):
            raise ValueError("rejected provenance cannot be usable")
        return self


class CanonicalHopEvidence(CanonicalContract):
    hop_id: str = Field(min_length=1, max_length=200)
    generation_id: str = Field(min_length=1, max_length=200)
    admitted_items: list[AdmittedEvidenceItem] = Field(default_factory=list, max_length=500)
    available_source_leaf_ids: list[str] = Field(default_factory=list, max_length=1_000)
    available_candidate_ids: list[str] = Field(default_factory=list, max_length=1_000)
    coverage: CoverageStatus
    sufficiency: SufficiencyStatus
    missing_requirements: list[str] = Field(default_factory=list, max_length=100)
    warnings: list[str] = Field(default_factory=list, max_length=100)

    @property
    def admitted_evidence_ids(self) -> list[str]:
        return [item.evidence_id for item in self.admitted_items]

    @model_validator(mode="after")
    def _validate_items_and_sufficiency(self) -> CanonicalHopEvidence:
        ids = self.admitted_evidence_ids
        if len(ids) != len(set(ids)):
            raise ValueError("canonical hop evidence contains duplicate evidence IDs")
        wrong_generation = sorted(
            item.evidence_id
            for item in self.admitted_items
            if item.generation_id != self.generation_id
        )
        if wrong_generation:
            raise ValueError(
                f"canonical hop evidence contains cross-generation items: {wrong_generation}"
            )
        unknown_leaves = sorted(
            {
                source_leaf_id
                for item in self.admitted_items
                for source_leaf_id in item.source_leaf_ids
                if source_leaf_id not in self.available_source_leaf_ids
            }
        )
        if unknown_leaves:
            raise ValueError(
                f"canonical hop evidence references unknown source leaves: {unknown_leaves}"
            )
        unknown_candidates = sorted(
            {
                candidate_id
                for item in self.admitted_items
                for candidate_id in item.candidate_ids
                if candidate_id not in self.available_candidate_ids
            }
        )
        if unknown_candidates:
            raise ValueError(
                f"canonical hop evidence references unknown candidates: {unknown_candidates}"
            )
        if self.sufficiency == SufficiencyStatus.sufficient and not self.admitted_items:
            raise ValueError("sufficient hop evidence requires admitted items")
        return self


__all__ = [
    "AdmittedEvidenceItem",
    "CanonicalHopEvidence",
    "DerivedRepresentationRef",
    "ExtractionAssurance",
    "ReferencedFigureObservationEvidence",
    "ReferencedFigureObservationOriginBinding",
    "ReferencedFigureObservationSourceBinding",
    "RepresentationGranularity",
    "RepresentationKind",
    "RepresentationModality",
    "RepresentationUse",
    "RetrievalCandidate",
    "RetrievalLane",
    "SourceLeafRef",
]
