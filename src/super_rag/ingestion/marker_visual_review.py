"""Source-bound reviews of retained illustrations and image-only labels.

The v1 visual record remains restricted to textless illustrations. The distinct
image-label record retains literal reviewer annotations only in its proof. Neither
record adds extracted text or changes extraction assurance.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from super_rag.corpus.canonical import canonical_json_bytes
from super_rag.ingestion.marker_native import (
    MarkerEmptyBlock,
    MarkerFigureBlock,
    parse_marker_native_json,
)
from super_rag.ingestion.marker_provider_payload import MarkerMetadataContext

MAX_VISUAL_PAGE_REVIEW_BYTES = 128 * 1024
MAX_VISUAL_PAGE_REVIEWS = 100
_HEX = re.compile(r"^[0-9a-f]{64}$")
Digest = Annotated[str, Field(strict=True, pattern=r"^[0-9a-f]{64}$")]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ReviewedMarkerRender(_Record):
    render_scale: StrictInt = Field(ge=2, le=2)
    width: StrictInt = Field(gt=0)
    height: StrictInt = Field(gt=0)
    rgb_sha256: Digest


class _ReviewedMarkerPage(_Record):
    source_sha256: Digest
    original_native_sha256: Digest
    marker_meta_sha256: Digest
    driver_sha256: Digest
    page_index: StrictInt = Field(ge=0)
    source_page_bbox: tuple[float, float, float, float]
    render: ReviewedMarkerRender
    located_images: dict[
        Annotated[str, Field(strict=True, min_length=1, max_length=1_000)], Digest
    ] = Field(min_length=1, max_length=1_000)
    reviewer_reference: str = Field(strict=True, min_length=1, max_length=1_000)
    reviewed_at: datetime
    review_basis: str = Field(strict=True, min_length=1, max_length=8_000)
    source_observation: str = Field(strict=True, min_length=1, max_length=8_000)

    @field_validator("reviewer_reference", "review_basis", "source_observation")
    @classmethod
    def _nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("review fields must contain an explicit observation")
        return value

    @field_validator("source_page_bbox", mode="before")
    @classmethod
    def _frame(cls, value: Any) -> tuple[float, float, float, float]:
        if (
            not isinstance(value, (tuple, list))
            or len(value) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
        ):
            raise ValueError("source frame requires four finite numeric coordinates")
        x0, y0, x1, y1 = map(float, value)
        if x1 <= x0 or y1 <= y0:
            raise ValueError("source frame must have positive area")
        return x0, y0, x1, y1

    @field_validator("reviewed_at", mode="before")
    @classmethod
    def _timestamp_input(cls, value: Any) -> Any:
        if not isinstance(value, (str, datetime)):
            raise ValueError("review timestamp must be an aware ISO timestamp")
        return value

    @field_validator("reviewed_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("review timestamp must include its timezone")
        return value


class ReviewedMarkerVisualPage(_ReviewedMarkerPage):
    schema_version: Literal["reviewed-marker-visual-page.v1"] = "reviewed-marker-visual-page.v1"


class ReviewedMarkerImageLabel(_Record):
    image_id: str = Field(strict=True, min_length=1, max_length=1_000)
    image_sha256: Digest
    literal_text: str = Field(strict=True, min_length=1, max_length=8_000)
    geometry_status: Literal["unknown"] = "unknown"

    @field_validator("literal_text")
    @classmethod
    def _literal_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reviewed image label must contain literal text")
        return value


class ReviewedMarkerImageLabelPage(_ReviewedMarkerPage):
    schema_version: Literal["reviewed-marker-image-label-page.v1"] = (
        "reviewed-marker-image-label-page.v1"
    )
    semantic_disposition: Literal["reviewed_image_label_only"]
    labels: tuple[ReviewedMarkerImageLabel, ...] = Field(min_length=1, max_length=1_000)


class ReviewedMarkerPhotographicScenePage(_ReviewedMarkerPage):
    schema_version: Literal["reviewed-marker-photographic-scene-page.v1"] = (
        "reviewed-marker-photographic-scene-page.v1"
    )
    semantic_disposition: Literal["reviewed_photograph_with_untranscribed_incidental_markings"]
    markings_status: Literal["present_untranscribed"]
    transcription_completeness: Literal["not_established"]
    markings_geometry: Literal["unknown"]
    content_kind: Literal["photograph_without_document_text_or_data_panels"]


BACK_COVER_IMAGE_WARNING = (
    "Reviewed back cover has branding that remains untranscribed. "
    "Textual and quantitative claims from this image are prohibited."
)
BACK_COVER_DOCUMENT_WARNING = (
    "Reviewed back cover retains source artwork; blurred branding remains untranscribed "
    "and transcription completeness is not established: "
)


class ReviewedMarkerBackCoverPage(_ReviewedMarkerPage):
    schema_version: Literal["reviewed-marker-back-cover-page.v1"] = (
        "reviewed-marker-back-cover-page.v1"
    )
    content_kind: Literal["back_cover_artwork_with_unreadable_branding"]
    transcription_completeness: Literal["not_established"]
    branding_image_id: str = Field(strict=True, min_length=1, max_length=1_000)


class ReviewedMarkerSourceRenderPhotographPage(_ReviewedMarkerPage):
    schema_version: Literal["reviewed-marker-source-render-photograph-page.v1"] = (
        "reviewed-marker-source-render-photograph-page.v1"
    )
    semantic_disposition: Literal["reviewed_source_render_photograph_without_native_image"]
    located_images: dict[str, Digest] = Field(max_length=0)
    native_empty_blocks: dict[str, Digest] = Field(min_length=1, max_length=1_000)
    native_empty_block_ids: tuple[str, ...] = Field(min_length=1, max_length=1_000)
    native_image_status: Literal["absent"]
    transcription_completeness: Literal["not_established"]
    markings_geometry: Literal["unknown"]
    content_kind: Literal["photograph_without_document_text_or_data_panels"]


def source_render_empty_block_inventory(
    native_page: dict[str, Any],
) -> dict[str, str]:
    """Bind exact leaf nodes; no image, readable text or structural group is substituted."""
    children = native_page.get("children")
    if native_page.get("images") or not isinstance(children, list) or not children:
        raise ValueError("source-render review requires native empty leaf provenance")
    inventory = {}
    for node in children:
        if (not isinstance(node, dict) or node.get("block_type") != "Text"
                or node.get("children") or node.get("images")):
            raise ValueError("source-render review cannot replace a native image or semantic structure")
        inventory[node["id"]] = hashlib.sha256(
            json.dumps(node, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
    if len(inventory) != len(children):
        raise ValueError("duplicate source-render native leaf")
    return inventory


MarkerVisualPageReview = (
    ReviewedMarkerVisualPage | ReviewedMarkerImageLabelPage | ReviewedMarkerPhotographicScenePage
    | ReviewedMarkerSourceRenderPhotographPage | ReviewedMarkerBackCoverPage
)


def _parse_record(value: Any) -> MarkerVisualPageReview:
    if not isinstance(value, dict):
        raise ValueError("visual review must be an object")
    if value.get("schema_version") == "reviewed-marker-back-cover-page.v1":
        back_cover = ReviewedMarkerBackCoverPage.model_validate(value)
        if back_cover.branding_image_id not in back_cover.located_images:
            raise ValueError("back cover branding must bind a retained image")
        return back_cover
    if value.get("schema_version") == "reviewed-marker-source-render-photograph-page.v1":
        return ReviewedMarkerSourceRenderPhotographPage.model_validate(value)
    if value.get("schema_version") == "reviewed-marker-photographic-scene-page.v1":
        return ReviewedMarkerPhotographicScenePage.model_validate(value)
    if value.get("schema_version") == "reviewed-marker-image-label-page.v1":
        record = ReviewedMarkerImageLabelPage.model_validate(value)
        keys = [(label.image_id, label.literal_text) for label in record.labels]
        if len(keys) != len(set(keys)) or any(
            record.located_images.get(label.image_id) != label.image_sha256
            for label in record.labels
        ):
            raise ValueError("image label must bind a unique retained image annotation")
        return record
    return ReviewedMarkerVisualPage.model_validate(value)


def _records(reviews: Sequence[MarkerVisualPageReview]) -> tuple[MarkerVisualPageReview, ...]:
    if len(reviews) > MAX_VISUAL_PAGE_REVIEWS:
        raise ValueError("too many reviewed visual pages")
    records = tuple(_parse_record(item.model_dump()) for item in reviews)
    if len({item.page_index for item in records}) != len(records):
        raise ValueError("duplicate reviewed source page")
    return records


def _envelope_version(reviews: Sequence[MarkerVisualPageReview]) -> str:
    for version, review_type in (
        (5, ReviewedMarkerBackCoverPage),
        (4, ReviewedMarkerSourceRenderPhotographPage),
        (3, ReviewedMarkerPhotographicScenePage),
        (2, ReviewedMarkerImageLabelPage),
    ):
        if any(isinstance(record, review_type) for record in reviews):
            return f"marker-visual-page-reviews.v{version}"
    return "marker-visual-page-reviews.v1"


def serialize_visual_page_reviews(reviews: Sequence[MarkerVisualPageReview]) -> bytes:
    """Retain canonical bounded bytes, with lossless decimal frame coordinates."""
    items = []
    for record in _records(reviews):
        item = record.model_dump(mode="json")
        item["source_page_bbox"] = [repr(v) for v in record.source_page_bbox]
        items.append(item)
    payload = canonical_json_bytes(
        {"schema_version": _envelope_version(reviews), "reviews": items}
    )
    if len(payload) > MAX_VISUAL_PAGE_REVIEW_BYTES:
        raise ValueError("visual page review artifact exceeds its byte limit")
    return payload


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key in visual page evidence")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON number: {value}")


def _json(payload: bytes) -> Any:
    try:
        return json.loads(
            payload,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid visual page evidence JSON") from exc


def parse_visual_page_reviews(payload: bytes) -> tuple[MarkerVisualPageReview, ...]:
    if not isinstance(payload, bytes) or len(payload) > MAX_VISUAL_PAGE_REVIEW_BYTES:
        raise ValueError("visual page review artifact exceeds its byte limit")
    envelope = _json(payload)
    if (
        not isinstance(envelope, dict)
        or set(envelope) != {"schema_version", "reviews"}
        or envelope["schema_version"] not in {"marker-visual-page-reviews.v1", "marker-visual-page-reviews.v2",
                                               "marker-visual-page-reviews.v3", "marker-visual-page-reviews.v4",
                                               "marker-visual-page-reviews.v5"}
        or not isinstance(envelope["reviews"], list)
        or len(envelope["reviews"]) > MAX_VISUAL_PAGE_REVIEWS
    ):
        raise ValueError("invalid visual page review artifact envelope")
    records = []
    for item in envelope["reviews"]:
        if not isinstance(item, dict):
            raise ValueError("visual page review must be an object")
        frame = item.get("source_page_bbox")
        if (
            not isinstance(frame, list)
            or len(frame) != 4
            or any(not isinstance(v, str) for v in frame)
        ):
            raise ValueError("retained source frame requires decimal strings")
        try:
            item["source_page_bbox"] = [float(v) for v in frame]
        except (ValueError, OverflowError) as exc:
            raise ValueError("invalid retained source frame") from exc
        records.append(_parse_record(item))
    if envelope["schema_version"] != _envelope_version(records):
        raise ValueError("visual review envelope does not match its discriminated records")
    return _records(records)


def _native_with_images(
    native: dict[str, Any], artifacts: Mapping[str, bytes] | None, reviewed_pages: set[int]
) -> dict[str, Any]:
    if artifacts is None:
        return native
    restored = copy.deepcopy(native)

    def restore(node: Any, reviewed: bool = False) -> None:
        if not isinstance(node, dict):
            raise ValueError("invalid archived Marker node")
        images = node.get("images")
        if images:
            if not isinstance(images, dict):
                raise ValueError("invalid archived Marker image references")
            for block_id, reference in images.items():
                if not isinstance(reference, str) or not reference.startswith(
                    ("marker-figure-", "marker-unlocated-figure-")
                ):
                    raise ValueError("invalid Marker image artifact reference")
                prefix = (
                    "marker-unlocated-figure-"
                    if reference.startswith("marker-unlocated-figure-")
                    else "marker-figure-"
                )
                if reviewed and prefix != "marker-figure-":
                    raise ValueError("review requires located Marker image artifacts")
                data = artifacts.get(reference)
                if (
                    not isinstance(data, bytes)
                    or reference != prefix + hashlib.sha256(data).hexdigest()
                ):
                    raise ValueError("missing or altered Marker image artifact")
                images[block_id] = base64.b64encode(data).decode("ascii")
        for child in node.get("children") or []:
            restore(child, reviewed)

    # Page ordering is subsequently authenticated by the strict native parser.
    pages = restored.get("children")
    if not isinstance(pages, list):
        raise ValueError("invalid archived Marker pages")
    for index, page in enumerate(pages):
        restore(page, index in reviewed_pages)
    return restored


def validate_visual_page_reviews(
    reviews: Sequence[MarkerVisualPageReview],
    *,
    source_sha256: str,
    original_native_sha256: str,
    native_document: dict[str, Any],
    marker_meta_json: bytes,
    artifact_payloads: Mapping[str, bytes] | None = None,
    driver_sha256: str | None = None,
    max_rendered_pixels_per_page: int = 50_000_000,
    metadata_context: MarkerMetadataContext | None = None,
) -> tuple[MarkerVisualPageReview, ...]:
    """Authenticate explicit dispositions against independently authenticated inputs.

    Callers supply the actual source, raw extraction and contained-driver hashes.
    Archive callers authenticate the raw extraction hash from their native envelope.
    This function does not infer the required page set; publication must independently
    require a disposition for every unresolved nonwhite page it accepts.
    """
    records = _records(reviews)
    if not records:
        return records
    serialize_visual_page_reviews(records)
    if (
        any(
            not isinstance(v, str) or not _HEX.fullmatch(v)
            for v in (source_sha256, original_native_sha256, driver_sha256)
        )
        or type(max_rendered_pixels_per_page) is not int
        or max_rendered_pixels_per_page < 1
    ):
        raise ValueError("visual page evidence requires authenticated source and contained driver")
    native = parse_marker_native_json(
        _native_with_images(
            native_document, artifact_payloads, {record.page_index for record in records}
        )
    )
    from super_rag.ingestion.marker_provider_payload import hydrate_marker_metadata
    if metadata_context is None:
        metadata_context = hydrate_marker_metadata(marker_meta_json, None,
            source_sha256=source_sha256, driver_sha256=driver_sha256,
            page_indexes=[p.page_index for p in native.pages])
    metadata_context.require_binding(marker_meta_json, source_sha256, driver_sha256,
                                     [p.page_index for p in native.pages])
    metadata = metadata_context.metadata
    if not isinstance(metadata, dict):
        raise ValueError("visual page review requires Marker metadata")
    observations = metadata.get("ragi_page_observations")
    providers = metadata.get("ragi_provider_text", [])
    if not isinstance(observations, list) or not isinstance(providers, list):
        raise ValueError("missing source-render or provider observations")
    indexed = {}
    observation_fields = {
        "page_index",
        "render_scale",
        "width",
        "height",
        "rgb_sha256",
        "all_white",
        "recovery",
    }
    for item in observations:
        if (
            not isinstance(item, dict)
            or set(item) != observation_fields
            or type(item["page_index"]) is not int
            or item["page_index"] in indexed
            or not 0 <= item["page_index"] < len(native.pages)
        ):
            raise ValueError("invalid or duplicate source-render observation")
        indexed[item["page_index"]] = item
    for record in records:
        if (
            record.source_sha256,
            record.original_native_sha256,
            record.marker_meta_sha256,
            record.driver_sha256,
        ) != (
            source_sha256,
            original_native_sha256,
            hashlib.sha256(marker_meta_json).hexdigest(),
            driver_sha256,
        ):
            raise ValueError("visual page review belongs to different source evidence")
        if record.page_index >= len(native.pages):
            raise ValueError("reviewed source page is missing")
        page = native.pages[record.page_index]
        box = page.source_page_bbox
        if record.source_page_bbox != (box.x0, box.y0, box.x1, box.y1):
            raise ValueError("reviewed source frame differs from native frame")
        observation = indexed.get(record.page_index)
        if (
            observation is None
            or observation["all_white"] is not False
            or observation["recovery"] != "unresolved"
        ):
            raise ValueError("review requires an unresolved nonwhite source render")
        render = ReviewedMarkerRender.model_validate(
            {k: observation[k] for k in ("render_scale", "width", "height", "rgb_sha256")}
        )
        if (
            render != record.render
            or render.width * render.height > max_rendered_pixels_per_page
            or abs(render.width - math.ceil((box.x1 - box.x0) * 2)) > 1
            or abs(render.height - math.ceil((box.y1 - box.y0) * 2)) > 1
        ):
            raise ValueError("reviewed render does not match the bounded full source render")
        # A mislabeled white render cannot establish an illustration disposition.
        white = hashlib.sha256()
        remaining = render.width * render.height * 3
        chunk = b"\xff" * min(remaining, 1024 * 1024)
        while remaining:
            size = min(remaining, len(chunk))
            white.update(chunk[:size])
            remaining -= size
        if white.hexdigest() == render.rgb_sha256:
            raise ValueError("reviewed source render is entirely white")
        if any(
            not isinstance(item, dict)
            or type(item.get("page_index")) is not int
            or item["page_index"] == record.page_index
            for item in providers
        ):
            raise ValueError("reviewed visual page has provider text or invalid provider evidence")
        if isinstance(record, ReviewedMarkerSourceRenderPhotographPage):
            if not page.blocks or any(
                not isinstance(block, MarkerEmptyBlock) or block.marker_block_type != "Text"
                or block.nested_source_block_ids
                or not (box.x0 <= block.source_page_bbox.x0 < block.source_page_bbox.x1 <= box.x1
                        and box.y0 <= block.source_page_bbox.y0 < block.source_page_bbox.y1 <= box.y1)
                for block in page.blocks
            ):
                raise ValueError("source-render review requires only located empty native Text leaves")
            inventory = source_render_empty_block_inventory(native_document["children"][record.page_index])
            if (inventory != record.native_empty_blocks
                    or tuple(inventory) != record.native_empty_block_ids
                    or tuple(inventory) != tuple(b.block_id for b in page.blocks)):
                raise ValueError("source-render review differs from exact empty native inventory")
            continue
        if isinstance(record, ReviewedMarkerBackCoverPage) and (
            record.page_index != len(native.pages) - 1
            or any(block.marker_block_type != "Picture" for block in page.blocks)
        ):
            raise ValueError("back cover review requires the final page and only native Pictures")
        images = {}
        for block in page.blocks:
            if not isinstance(block, MarkerFigureBlock):
                raise ValueError(
                    "reviewed visual page has native text or unaccounted visual blocks"
                )
            image_box = block.source_page_bbox
            if not (
                box.x0 <= image_box.x0 < image_box.x1 <= box.x1
                and box.y0 <= image_box.y0 < image_box.y1 <= box.y1
            ):
                raise ValueError("reviewed native image is not located within its page")
            images[block.block_id] = block.image_sha256.removeprefix("sha256:")
        if not images or images != record.located_images:
            raise ValueError("review does not account for the exact native image set")
    return records
