"""Lossless, bounded transport of source-bound Marker provider records."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any

PROVIDER_FILENAME = "provider-records.json"
PROVIDER_ARTIFACT = "marker-provider-records"
PROVIDER_VERSION = "marker-provider-records.v1"
METADATA_VERSION = "marker-provider-records.v2"
PROVIDER_DESCRIPTOR = "ragi_provider_records"
MAX_PROVIDER_BYTES = 128 * 1024 * 1024


def _provider_records_v1(
    metadata: dict[str, Any], payload: bytes | None, *, source_sha256: str,
    driver_sha256: str | None, page_indexes: list[int],
) -> list[Any]:
    """Authenticate the entire external envelope before returning any record."""
    descriptor = metadata.get(PROVIDER_DESCRIPTOR)
    if PROVIDER_DESCRIPTOR not in metadata:
        if payload is not None:
            raise ValueError("orphan Marker provider payload")
        return metadata.get("ragi_provider_text", [])
    fields = {"schema_version", "filename", "sha256", "bytes", "source_sha256",
              "driver_sha256", "page_indexes"}
    if (not isinstance(descriptor, dict) or set(descriptor) != fields
            or "ragi_provider_text" in metadata or payload is None
            or not 0 < len(payload) <= MAX_PROVIDER_BYTES
            or descriptor["schema_version"] != PROVIDER_VERSION
            or descriptor["filename"] != PROVIDER_FILENAME
            or type(descriptor["bytes"]) is not int
            or descriptor["bytes"] != len(payload)
            or descriptor["sha256"] != hashlib.sha256(payload).hexdigest()
            or descriptor["source_sha256"] != source_sha256
            or not isinstance(driver_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", driver_sha256) is None
            or descriptor["driver_sha256"] != driver_sha256):
        raise ValueError("invalid Marker provider payload descriptor or identity")
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate provider JSON key")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError("non-finite provider JSON number")

    envelope = json.loads(payload, object_pairs_hook=unique_object, parse_constant=reject_constant)
    if (not isinstance(envelope, dict)
            or set(envelope) != {"schema_version", "source_sha256", "driver_sha256", "records"}
            or envelope["schema_version"] != PROVIDER_VERSION
            or envelope["source_sha256"] != source_sha256
            or envelope["driver_sha256"] != driver_sha256
            or not isinstance(envelope["records"], list) or not envelope["records"]):
        raise ValueError("invalid Marker provider payload envelope")
    indexes = _validate_provider_records(envelope["records"], page_indexes)
    declared = descriptor["page_indexes"]
    if (not isinstance(declared, list) or any(type(i) is not int for i in declared)
            or indexes != sorted(indexes) or declared != indexes):
        raise ValueError("Marker provider payload page identity differs")
    return envelope["records"]


def _validate_provider_records(records: list[Any], page_indexes: list[int]) -> list[int]:
    indexes = []
    for record in records:
        if (not isinstance(record, dict)
                or set(record) != {"page_index", "page_bbox", "lines"}
                or type(record["page_index"]) is not int
                or record["page_index"] not in page_indexes
                or record["page_index"] in indexes
                or not isinstance(record["lines"], list)
                or not 1 <= len(record["lines"]) <= 10_000):
            raise ValueError("invalid Marker provider payload page scope")
        spans = []
        encoded_bytes = 0
        text_bytes = 0
        for line in record["lines"]:
            if (not isinstance(line, dict) or not isinstance(line.get("spans"), list)
                    or not line["spans"]):
                raise ValueError("invalid provider spans")
            for span in line["spans"]:
                if not isinstance(span, dict) or not isinstance(span.get("text"), str):
                    raise ValueError("invalid provider span text")
                spans.append(span)
            encoded_bytes += len(json.dumps(
                line, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode("utf-8"))
            text_bytes += len("".join(span["text"] for span in line["spans"]).strip().encode("utf-8"))
        if len(spans) > 100_000 or encoded_bytes > 16_000_000 or text_bytes > 5_000_000:
            raise ValueError("provider page exceeds span or text bound")
        indexes.append(record["page_index"])
    return indexes


@dataclass(frozen=True)
class ProviderRecordContext:
    """Only the retained source fields consumed by provider geometry validation."""

    marker_meta_json: bytes
    provider_records_json: bytes | None
    source_sha256: str
    driver_sha256: str | None
    page_batch_size: int | None
    table_recognition: str


def provider_descriptor_signal(payload: bytes | None) -> bool:
    if payload is None:
        return False
    try:
        metadata = json.loads(payload)
    except (ValueError, UnicodeDecodeError):
        return False
    return isinstance(metadata, dict) and PROVIDER_DESCRIPTOR in metadata


@dataclass(frozen=True)
class MarkerMetadataContext:
    """Authenticated logical metadata; raw evidence bytes keep separate identities."""

    raw_metadata: bytes
    payload: bytes | None
    metadata: dict[str, Any]
    records: list[Any]
    payload_version: str | None
    source_sha256: str
    driver_sha256: str | None
    page_indexes: tuple[int, ...]

    def require_binding(self, raw_metadata: bytes, source_sha256: str,
                        driver_sha256: str | None, page_indexes: list[int]) -> None:
        if (self.raw_metadata != raw_metadata or self.source_sha256 != source_sha256
                or self.driver_sha256 != driver_sha256 or self.page_indexes != tuple(page_indexes)):
            raise ValueError("logical metadata context belongs to different evidence")


def _strict_json(payload: bytes) -> Any:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate metadata JSON key")
            result[key] = value
        return result

    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite metadata JSON number")
        return number

    def reject(value):
        raise ValueError("non-finite metadata JSON constant")

    return json.loads(payload, object_pairs_hook=unique, parse_float=finite, parse_constant=reject)


def hydrate_marker_metadata(
    raw_metadata: bytes, payload: bytes | None, *, source_sha256: str,
    driver_sha256: str | None, page_indexes: list[int],
) -> MarkerMetadataContext:
    """Validate one transport once before any metadata-dependent semantic decision."""
    if not isinstance(raw_metadata, bytes) or len(raw_metadata) > 2 * 1024 * 1024:
        raise ValueError("Marker metadata exceeds its byte bound")
    metadata = _strict_json(raw_metadata)
    if not isinstance(metadata, dict):
        raise ValueError("Marker metadata must be an object")
    descriptor = metadata.get(PROVIDER_DESCRIPTOR)
    if not isinstance(descriptor, dict) or descriptor.get("schema_version") != METADATA_VERSION:
        records = _provider_records_v1(metadata, payload, source_sha256=source_sha256,
                                      driver_sha256=driver_sha256, page_indexes=page_indexes)
        return MarkerMetadataContext(raw_metadata, payload, metadata, records,
                                     PROVIDER_VERSION if payload is not None else None,
                                     source_sha256, driver_sha256, tuple(page_indexes))
    fields = {"schema_version", "filename", "sha256", "bytes", "source_sha256",
              "driver_sha256", "page_indexes"}
    if (set(metadata) != {PROVIDER_DESCRIPTOR} or set(descriptor) != fields
            or payload is None or not 0 < len(payload) <= MAX_PROVIDER_BYTES
            or descriptor["filename"] != PROVIDER_FILENAME
            or type(descriptor["bytes"]) is not int or descriptor["bytes"] != len(payload)
            or descriptor["sha256"] != hashlib.sha256(payload).hexdigest()
            or not isinstance(source_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", source_sha256) is None
            or not isinstance(driver_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", driver_sha256) is None
            or descriptor["source_sha256"] != source_sha256
            or descriptor["driver_sha256"] != driver_sha256
            or not page_indexes or any(type(i) is not int for i in page_indexes)
            or page_indexes != list(range(len(page_indexes)))
            or not isinstance(descriptor["page_indexes"], list)
            or any(type(i) is not int for i in descriptor["page_indexes"])
            or descriptor["page_indexes"] != page_indexes):
        raise ValueError("invalid complete Marker metadata descriptor or identity")
    envelope = _strict_json(payload)
    if (not isinstance(envelope, dict)
            or set(envelope) != {"schema_version", "source_sha256", "driver_sha256", "metadata"}
            or envelope["schema_version"] != METADATA_VERSION
            or envelope["source_sha256"] != source_sha256
            or envelope["driver_sha256"] != driver_sha256
            or not isinstance(envelope["metadata"], dict)):
        raise ValueError("invalid complete Marker metadata envelope")
    logical = envelope["metadata"]
    pending = [logical]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if PROVIDER_DESCRIPTOR in value:
                raise ValueError("nested Marker metadata transport descriptor")
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    stats = logical.get("page_stats")
    if (not isinstance(stats, list) or len(stats) != len(page_indexes)
            or any(not isinstance(v, dict) or type(v.get("page_id")) is not int for v in stats)
            or [v["page_id"] for v in stats] != page_indexes):
        raise ValueError("complete Marker metadata page scope differs")
    records = logical.get("ragi_provider_text", [])
    if not isinstance(records, list):
        raise ValueError("invalid complete metadata provider collection")
    # Apply the unchanged provider admission metrics, including empty lists only
    # for metadata-inclusive v2. The canonical provider view has no transport key.
    indexes = _validate_provider_records(records, page_indexes)
    if indexes != sorted(indexes):
        raise ValueError("complete metadata provider page order differs")
    return MarkerMetadataContext(raw_metadata, payload, logical, records, METADATA_VERSION,
                                 source_sha256, driver_sha256, tuple(page_indexes))


def provider_records(
    metadata: dict[str, Any], payload: bytes | None, *, source_sha256: str,
    driver_sha256: str | None, page_indexes: list[int],
) -> list[Any]:
    if isinstance(metadata.get(PROVIDER_DESCRIPTOR), dict) and metadata[PROVIDER_DESCRIPTOR].get("schema_version") == METADATA_VERSION:
        return hydrate_marker_metadata(json.dumps(metadata, ensure_ascii=False).encode(), payload,
            source_sha256=source_sha256, driver_sha256=driver_sha256, page_indexes=page_indexes).records
    return _provider_records_v1(metadata, payload, source_sha256=source_sha256,
                               driver_sha256=driver_sha256, page_indexes=page_indexes)
