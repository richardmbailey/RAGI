"""Validate Marker figure assets and their source-bound manifest."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.ingestion.contracts import BoundingBox, DocumentIR, ElementType

_IMAGE_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_ARTIFACT_NAME = re.compile(r"^marker-figure-[0-9a-f]{64}$")
_UNLOCATED_ARTIFACT_NAME = re.compile(r"^marker-unlocated-figure-[0-9a-f]{64}$")
_PNG = b"\x89PNG\r\n\x1a\n"


class MarkerFigureManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact_name: str = Field(pattern=_ARTIFACT_NAME)
    image_sha256: str = Field(pattern=_IMAGE_DIGEST)
    content_type: Literal["image/jpeg", "image/png"]
    caption_element_id: str | None = Field(default=None, max_length=500)
    page_index: int = Field(ge=0)
    bbox: BoundingBox

    @model_validator(mode="after")
    def _name_matches_image_digest(self) -> MarkerFigureManifestEntry:
        if self.artifact_name != "marker-figure-" + self.image_sha256.removeprefix("sha256:"):
            raise ValueError("figure artifact name differs from its image digest")
        return self


class MarkerFigureManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["super-rag-marker-figure-manifest.v1"] = (
        "super-rag-marker-figure-manifest.v1"
    )
    figures: dict[str, MarkerFigureManifestEntry] = Field(min_length=1, max_length=100_000)


@dataclass(frozen=True, slots=True)
class ResolvedFigureAsset:
    generation_id: str
    document_id: str
    document_raw_digest: str
    figure_element_id: str
    caption_element_id: str | None
    image_sha256: str
    asset_id: str
    image_path: Path
    caption_text: str | None


def marker_image_extension(name: str, payload: bytes) -> str:
    if not (_ARTIFACT_NAME.fullmatch(name) or _UNLOCATED_ARTIFACT_NAME.fullmatch(name)):
        raise ValueError("Marker image artifact name is invalid")
    if payload.startswith(_PNG):
        return "png"
    if payload.startswith(b"\xff\xd8") and payload.endswith(b"\xff\xd9"):
        return "jpg"
    raise ValueError("Marker image artifact is neither PNG nor JPEG")


def validate_marker_figure_payloads(
    document_ir: DocumentIR,
    artifact_payloads: Mapping[str, bytes],
) -> MarkerFigureManifest | None:
    """Bind every published image to an indexed figure and authentic bytes."""

    image_names = {
        name
        for name in artifact_payloads
        if name.startswith("marker-figure-") and name != "marker-figure-manifest"
    }
    unlocated_names = {
        name for name in artifact_payloads if name.startswith("marker-unlocated-figure-")
    }
    for name in unlocated_names:
        if not _UNLOCATED_ARTIFACT_NAME.fullmatch(name):
            raise ValueError("unlocated Marker image artifact name is invalid")
        payload = artifact_payloads[name]
        if len(payload) > 20 * 1024 * 1024:
            raise ValueError("unlocated Marker image exceeds its byte limit")
        marker_image_extension(name, payload)
        if hashlib.sha256(payload).hexdigest() != name.removeprefix("marker-unlocated-figure-"):
            raise ValueError("unlocated Marker image digest differs from its name")
    manifest_payload = artifact_payloads.get("marker-figure-manifest")
    if manifest_payload is None:
        if image_names:
            raise ValueError("Marker images require a figure manifest")
        return None
    if len(manifest_payload) > 10 * 1024 * 1024:
        raise ValueError("Marker figure manifest exceeds its byte limit")
    manifest = MarkerFigureManifest.model_validate_json(manifest_payload)
    elements = {item.element_id: item for item in document_ir.elements}
    caption_edges = {
        (edge.from_element_id, edge.to_element_id)
        for edge in document_ir.reading_order
        if edge.relation == "caption_of"
    }
    referenced_names: set[str] = set()
    for figure_id, entry in manifest.figures.items():
        figure = elements.get(figure_id)
        if figure is None or figure.element_type != ElementType.figure:
            raise ValueError("Marker manifest references a non-figure element")
        if figure.page_index != entry.page_index or figure.bounding_box != entry.bbox:
            raise ValueError("Marker manifest figure geometry differs from DocumentIR")
        if figure.text is None or f"Source image: {entry.image_sha256}" not in figure.text:
            raise ValueError("Marker figure text does not bind its image digest")
        caption_id = entry.caption_element_id
        if caption_id is not None:
            caption = elements.get(caption_id)
            if (
                caption is None
                or caption.element_type != ElementType.caption
                or caption.page_index != figure.page_index
                or (caption_id, figure_id) not in caption_edges
            ):
                raise ValueError("Marker figure caption binding is invalid")
        figure_payload = artifact_payloads.get(entry.artifact_name)
        if figure_payload is None:
            raise ValueError("Marker figure image artifact is missing")
        if len(figure_payload) > 20 * 1024 * 1024:
            raise ValueError("Marker figure image exceeds its byte limit")
        if "sha256:" + hashlib.sha256(figure_payload).hexdigest() != entry.image_sha256:
            raise ValueError("Marker figure image digest differs from its manifest")
        extension = marker_image_extension(entry.artifact_name, figure_payload)
        if (extension == "jpg") != (entry.content_type == "image/jpeg"):
            raise ValueError("Marker figure MIME type differs from its bytes")
        referenced_names.add(entry.artifact_name)
    if referenced_names != image_names:
        raise ValueError("Marker figure manifest does not close over its image artifacts")
    return manifest
