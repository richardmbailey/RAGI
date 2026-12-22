"""Pure source-bound evidence for literal provider text with unavailable geometry.

Raw provider coordinates stay inert in metadata. This module neither repairs those
coordinates nor treats record order as page reading order.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from super_rag.corpus.canonical import ContentHash, HashDomain, canonical_json_bytes, hash_content
from super_rag.ingestion.marker_provider_payload import MarkerMetadataContext

MAX_CANDIDATE_BYTES = 16_000_000
MAX_PROVIDER_LINES = 10_000
MAX_PROVIDER_SPANS = 100_000
MAX_PROVIDER_TEXT = 5_000_000
MAX_PROOF_BYTES = 16_000_000
Digest = Annotated[str, Field(strict=True, pattern=r"^[0-9a-f]{64}$")]
Identity = Annotated[str, Field(strict=True, min_length=1, max_length=500)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _frame(value: Any) -> tuple[float, float, float, float]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 4
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
    ):
        raise ValueError("source frame requires finite nonboolean coordinates")
    if value[0] >= value[2] or value[1] >= value[3]:
        raise ValueError("source frame must have positive area")
    return tuple(float(v) for v in value)  # type: ignore[return-value]


class ValidatedUnlocatedProviderCandidate(_Record):
    page_index: StrictInt = Field(ge=0)
    source_page_bbox: tuple[float, float, float, float]
    candidate_sha256: Digest
    text: str = Field(strict=True, min_length=1, max_length=MAX_PROVIDER_TEXT)
    text_sha256: Digest

    _check_frame = field_validator("source_page_bbox", mode="before")(_frame)


class UnlocatedProviderPage(_Record):
    page_index: StrictInt = Field(ge=0)
    source_page_bbox: tuple[float, float, float, float]
    candidate_sha256: Digest
    text_sha256: Digest
    element_id: Identity
    observation_id: Identity

    _check_frame = field_validator("source_page_bbox", mode="before")(_frame)


class UnlocatedProviderProof(_Record):
    schema_version: Literal["marker-unlocated-provider-text.v1"] = (
        "marker-unlocated-provider-text.v1"
    )
    source_sha256: Digest
    original_native_sha256: Digest
    marker_meta_sha256: Digest
    driver_sha256: Digest
    run_id: Identity
    document_id: Identity
    document_version: Identity
    pages: tuple[UnlocatedProviderPage, ...] = Field(min_length=1, max_length=10_000)


def _json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise ValueError("invalid provider JSON") from exc


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate evidence JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError("nonfinite JSON constant: " + value)


def _json(payload: bytes) -> Any:
    try:
        return json.loads(payload, object_pairs_hook=_unique, parse_constant=_reject_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("invalid evidence JSON") from exc


_BLOCK_KEYS = {
    "polygon",
    "block_description",
    "block_type",
    "block_id",
    "page_id",
    "text_extraction_method",
    "structure",
    "ignore_for_output",
    "replace_output_newlines",
    "source",
    "top_k",
    "layout_token_count",
    "metadata",
    "lowres_image",
    "highres_image",
    "removed",
    "formats",
}
_SPAN_KEYS = _BLOCK_KEYS | {
    "text",
    "font",
    "font_weight",
    "font_size",
    "minimum_position",
    "maximum_position",
    "has_superscript",
    "has_subscript",
    "url",
    "html",
}


def validate_rejected_provider_candidate(
    candidate: Any,
    *,
    source_sha256: str,
    driver_sha256: str,
    page_index: int,
    source_page_bbox: Sequence[float],
) -> ValidatedUnlocatedProviderCandidate:
    """Validate every companion before deriving the complete literal provider text."""
    frame = _frame(source_page_bbox)
    if any(
        not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
        for value in (source_sha256, driver_sha256)
    ):
        raise ValueError("source and driver require exact SHA256 identities")
    if type(page_index) is not int or page_index < 0:
        raise ValueError("invalid source page index")
    if not isinstance(candidate, dict) or set(candidate) != {
        "source_sha256",
        "driver_sha256",
        "page_index",
        "page_bbox",
        "reason",
        "invalid_polygons",
        "lines",
    }:
        raise ValueError("invalid rejected candidate envelope")
    encoded = _json_bytes(candidate)
    if (
        len(json.dumps(candidate, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        > MAX_CANDIDATE_BYTES
    ):
        raise ValueError("provider candidate exceeds byte bound")
    if (
        candidate["source_sha256"] != source_sha256
        or candidate["driver_sha256"] != driver_sha256
        or type(candidate["page_index"]) is not int
        or candidate["page_index"] != page_index
        or _frame(candidate["page_bbox"]) != frame
        or candidate["reason"] != "polygon_outside_source_page"
    ):
        raise ValueError("rejected provider source, driver, page or reason differs")
    lines = candidate["lines"]
    if not isinstance(lines, list) or not 1 <= len(lines) <= MAX_PROVIDER_LINES:
        raise ValueError("invalid provider line count")
    positions = []
    texts: list[str] = []
    span_count = 0
    seen_lines: set[str] = set()
    block_ids: set[tuple[str, int]] = set()
    seen_spans: set[str] = set()
    text_size = 0
    for li, record in enumerate(lines):
        if not isinstance(record, dict) or set(record) != {"line", "spans", "chars"}:
            raise ValueError("invalid complete provider line")
        digest = _sha(_json_bytes(record))
        if digest in seen_lines:
            raise ValueError("duplicate provider line")
        seen_lines.add(digest)
        spans, chars = record["spans"], record["chars"]
        if (
            not isinstance(spans, list)
            or (
                chars is not None
                and (
                    not isinstance(chars, list)
                    or len(chars) != len(spans)
                    or any(not isinstance(row, list) for row in chars)
                )
            )
        ):
            raise ValueError("invalid provider spans or companion chars")
        span_count += len(spans)
        if span_count > MAX_PROVIDER_SPANS:
            raise ValueError("provider span bound exceeded")
        line_text = []
        for block, kind, si in [
            (record["line"], "1", None),
            *((span, "2", i) for i, span in enumerate(spans)),
        ]:
            if (
                not isinstance(block, dict)
                or set(block) - (_BLOCK_KEYS if kind == "1" else _SPAN_KEYS)
                or type(block.get("page_id")) is not int
                or block["page_id"] != page_index
                or block.get("block_type") != kind
                or block.get("removed") is not False
                or block.get("ignore_for_output") is not False
            ):
                raise ValueError("invalid provider line/span identity or flags")
            block_id = block.get("block_id")
            if block_id is not None:
                if type(block_id) is not int or block_id < 0 or (kind, block_id) in block_ids:
                    raise ValueError("invalid or duplicate provider block identity")
                block_ids.add((kind, block_id))
            if block.get("replace_output_newlines", False) is not False:
                raise ValueError("provider output replacement is unsupported")
            polygon = block.get("polygon")
            if not isinstance(polygon, dict) or set(polygon) != {"polygon", "bbox"}:
                raise ValueError("invalid provider polygon")
            points, bbox = polygon["polygon"], polygon["bbox"]
            if (
                not isinstance(points, list)
                or len(points) != 4
                or any(not isinstance(point, list) or len(point) != 2 for point in points)
                or any(
                    type(v) not in (int, float) or not math.isfinite(v)
                    for point in points
                    for v in point
                )
                or not isinstance(bbox, list)
                or len(bbox) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in bbox)
                or bbox
                != [
                    min(p[0] for p in points),
                    min(p[1] for p in points),
                    max(p[0] for p in points),
                    max(p[1] for p in points),
                ]
            ):
                raise ValueError("invalid finite polygon or bbox extrema")
            if any(
                not frame[0] <= x <= frame[2] or not frame[1] <= y <= frame[3] for x, y in points
            ):
                positions.append({"line_index": li, "span_index": si})
            if kind == "2":
                span_digest = _sha(_json_bytes(block))
                if span_digest in seen_spans:
                    raise ValueError("duplicate provider span")
                seen_spans.add(span_digest)
                if any(
                    type(block[key]) is not bool
                    for key in ("has_superscript", "has_subscript")
                    if key in block
                ):
                    raise ValueError("invalid provider span flags")
                text = block.get("text")
                if block.get("text_extraction_method") != "pdftext" or not isinstance(text, str):
                    raise ValueError("provider span must contain genuine pdftext")
                text_size += len(text.encode("utf-8"))
                if text_size > MAX_PROVIDER_TEXT:
                    raise ValueError("provider text bound exceeded")
                line_text.append(text)
            elif block.get("text_extraction_method") not in (None, "pdftext"):
                raise ValueError("invalid provider line method")
        texts.append("".join(line_text))
    declared = candidate["invalid_polygons"]
    if not isinstance(declared, list):
        raise ValueError("invalid rejected polygon positions")
    for position in declared:
        if (
            not isinstance(position, dict)
            or set(position) != {"line_index", "span_index"}
            or type(position["line_index"]) is not int
            or position["line_index"] < 0
            or (
                position["span_index"] is not None
                and (type(position["span_index"]) is not int or position["span_index"] < 0)
            )
        ):
            raise ValueError("invalid rejected polygon position identity")
    if not positions or declared != positions:
        raise ValueError("rejected polygon positions differ")
    text = "\n".join(texts)
    if not text.strip() or len(text.encode("utf-8")) > MAX_PROVIDER_TEXT:
        raise ValueError("provider candidate has no readable bounded literal text")
    return ValidatedUnlocatedProviderCandidate(
        page_index=page_index,
        source_page_bbox=frame,
        candidate_sha256=_sha(encoded),
        text=text,
        text_sha256=_sha(text.encode("utf-8")),
    )


def derive_unlocated_provider_candidates(
    *,
    marker_meta_json: bytes,
    source_sha256: str,
    driver_sha256: str,
    source_page_bboxes: Mapping[int, Sequence[float]],
    page_indexes: Sequence[int],
    metadata_context: MarkerMetadataContext | None = None,
) -> tuple[ValidatedUnlocatedProviderCandidate, ...]:
    """Select explicitly eligible pages; callers also check native readability/coverage."""
    if (
        not isinstance(marker_meta_json, bytes)
        or len(marker_meta_json) > 256_000_000
        or not page_indexes
        or len(page_indexes) > 10_000
        or any(type(page) is not int or page < 0 for page in source_page_bboxes)
        or any(type(p) is not int or p < 0 for p in page_indexes)
        or len(set(page_indexes)) != len(page_indexes)
    ):
        raise ValueError("invalid provider metadata or requested pages")
    from super_rag.ingestion.marker_provider_payload import hydrate_marker_metadata
    if metadata_context is None:
        metadata_context = hydrate_marker_metadata(marker_meta_json, None,
            source_sha256=source_sha256, driver_sha256=driver_sha256,
            page_indexes=sorted(source_page_bboxes))
    metadata_context.require_binding(marker_meta_json, source_sha256, driver_sha256,
                                     sorted(source_page_bboxes))
    metadata = metadata_context.metadata
    if not isinstance(metadata, dict):
        raise ValueError("invalid Marker metadata")
    records = metadata.get("ragi_rejected_provider_text", [])
    if not isinstance(records, list):
        raise ValueError("invalid rejected provider candidate collection")
    by_page: dict[int, Any] = {}
    for record in records:
        if not isinstance(record, dict) or type(record.get("page_index")) is not int:
            raise ValueError("invalid rejected candidate page identity")
        page = record["page_index"]
        if page in by_page:
            raise ValueError("duplicate rejected provider page")
        by_page[page] = record
    derived = []
    for page in sorted(page_indexes):
        if page not in by_page or page not in source_page_bboxes:
            raise ValueError("missing rejected provider page/frame")
        observations = metadata.get("ragi_page_observations", [])
        if not isinstance(observations, list):
            raise ValueError("invalid page observations")
        selected = [
            o
            for o in observations
            if isinstance(o, dict) and type(o.get("page_index")) is int and o["page_index"] == page
        ]
        if (
            len(selected) != 1
            or selected[0].get("all_white") is not False
            or selected[0].get("recovery") != "unresolved"
        ):
            raise ValueError("unlocated provider requires unresolved nonwhite source page")
        accepted = metadata.get("ragi_provider_text", [])
        if not isinstance(accepted, list) or any(not isinstance(v, dict) for v in accepted):
            raise ValueError("invalid accepted provider collection")
        if any(v.get("page_index") == page for v in accepted):
            raise ValueError("accepted provider text overlaps unlocated page")
        derived.append(
            validate_rejected_provider_candidate(
                by_page[page],
                source_sha256=source_sha256,
                driver_sha256=driver_sha256,
                page_index=page,
                source_page_bbox=source_page_bboxes[page],
            )
        )
    return tuple(derived)


def build_unlocated_provider_proof(
    *,
    source_sha256: str,
    original_native_sha256: str,
    marker_meta_json: bytes,
    driver_sha256: str,
    run_id: str,
    document_id: str,
    document_version: str,
    source_page_bboxes: Mapping[int, Sequence[float]],
    page_indexes: Sequence[int],
    metadata_context: MarkerMetadataContext | None = None,
) -> UnlocatedProviderProof:
    derived = derive_unlocated_provider_candidates(
        marker_meta_json=marker_meta_json,
        metadata_context=metadata_context,
        source_sha256=source_sha256,
        driver_sha256=driver_sha256,
        source_page_bboxes=source_page_bboxes,
        page_indexes=page_indexes,
    )
    pages = []
    for item in derived:
        identity = _sha(_json_bytes([source_sha256, item.candidate_sha256]))
        observation = _sha(_json_bytes([run_id, document_id, document_version, identity]))
        pages.append(
            UnlocatedProviderPage(
                page_index=item.page_index,
                source_page_bbox=item.source_page_bbox,
                candidate_sha256=item.candidate_sha256,
                text_sha256=item.text_sha256,
                element_id=f"marker-provider-unlocated:{item.page_index}:{identity}",
                observation_id=f"observation:marker-provider-unlocated:{item.page_index}:{observation}",
            )
        )
    proof = UnlocatedProviderProof(
        source_sha256=source_sha256,
        original_native_sha256=original_native_sha256,
        marker_meta_sha256=_sha(marker_meta_json),
        driver_sha256=driver_sha256,
        run_id=run_id,
        document_id=document_id,
        document_version=document_version,
        pages=tuple(pages),
    )
    serialize_unlocated_provider_proof(proof)
    return proof


def serialize_unlocated_provider_proof(proof: UnlocatedProviderProof) -> bytes:
    proof = UnlocatedProviderProof.model_validate(proof.model_dump())
    indexes = [p.page_index for p in proof.pages]
    if indexes != sorted(set(indexes)):
        raise ValueError("proof pages must be unique and ordered")
    value = proof.model_dump(mode="json")
    for page, record in zip(value["pages"], proof.pages, strict=True):
        page["source_page_bbox"] = [repr(v) for v in record.source_page_bbox]
    payload = canonical_json_bytes(value)
    if len(payload) > MAX_PROOF_BYTES:
        raise ValueError("unlocated proof byte bound exceeded")
    return payload


def parse_unlocated_provider_proof(payload: bytes) -> UnlocatedProviderProof:
    if not isinstance(payload, bytes) or len(payload) > MAX_PROOF_BYTES:
        raise ValueError("unlocated proof byte bound exceeded")
    value = _json(payload)
    if not isinstance(value, dict) or not isinstance(value.get("pages"), list):
        raise ValueError("invalid unlocated proof envelope")
    for page in value["pages"]:
        if not isinstance(page, dict):
            raise ValueError("invalid unlocated proof page")
        frame = page.get("source_page_bbox")
        if (
            not isinstance(frame, list)
            or len(frame) != 4
            or any(not isinstance(v, str) for v in frame)
        ):
            raise ValueError("proof frames require lossless decimal strings")
        try:
            page["source_page_bbox"] = [float(v) for v in frame]
        except (ValueError, OverflowError) as exc:
            raise ValueError("invalid proof frame") from exc
    proof = UnlocatedProviderProof.model_validate(value)
    if serialize_unlocated_provider_proof(proof) != payload:
        raise ValueError("unlocated proof must use canonical exact serialization")
    return proof


def validate_unlocated_provider_proof(
    proof: UnlocatedProviderProof,
    *,
    source_sha256: str,
    original_native_sha256: str,
    marker_meta_json: bytes,
    driver_sha256: str,
    run_id: str,
    document_id: str,
    document_version: str,
    source_page_bboxes: Mapping[int, Sequence[float]],
    page_indexes: Sequence[int],
    metadata_context: MarkerMetadataContext | None = None,
) -> tuple[ValidatedUnlocatedProviderCandidate, ...]:
    expected = build_unlocated_provider_proof(
        source_sha256=source_sha256,
        original_native_sha256=original_native_sha256,
        marker_meta_json=marker_meta_json,
        metadata_context=metadata_context,
        driver_sha256=driver_sha256,
        run_id=run_id,
        document_id=document_id,
        document_version=document_version,
        source_page_bboxes=source_page_bboxes,
        page_indexes=page_indexes,
    )
    if serialize_unlocated_provider_proof(proof) != serialize_unlocated_provider_proof(expected):
        raise ValueError(
            "unlocated proof differs from exact source metadata and derived identities"
        )
    return derive_unlocated_provider_candidates(
        marker_meta_json=marker_meta_json,
        metadata_context=metadata_context,
        source_sha256=source_sha256,
        driver_sha256=driver_sha256,
        source_page_bboxes=source_page_bboxes,
        page_indexes=page_indexes,
    )


def proof_identity(payload: bytes) -> ContentHash:
    """Identify a canonical proof separately from unrelated reconstruction reviews."""
    parse_unlocated_provider_proof(payload)
    return hash_content(
        payload,
        domain=HashDomain.canonical_json,
        canonicalization_version="marker-unlocated-provider-text.v1",
    )


def is_unlocated_provider_identity(identity: ContentHash) -> bool:
    """Recognize the proof kind; callers must still authenticate its exact bytes."""
    return (
        identity.domain == HashDomain.canonical_json
        and identity.canonicalization_version == "marker-unlocated-provider-text.v1"
    )
