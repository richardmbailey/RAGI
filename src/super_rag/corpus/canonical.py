"""Domain-separated canonical bytes and content identities."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SHA256_DIGEST_PATTERN = r"^sha256:[0-9a-f]{64}$"
CANONICAL_JSON_VERSION = "canonical-json-nfc-v1"
PROJECTION_TEXT_VERSION = "projection-text-nfc-lf-v1"


class HashDomain(StrEnum):
    raw_bytes = "raw_bytes"
    canonical_json = "canonical_json"
    projection_text = "projection_text"
    vector_bytes = "vector_bytes"


class ContentHash(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    algorithm: Literal["sha256"] = "sha256"
    domain: HashDomain
    canonicalization_version: str = Field(min_length=1, max_length=200)
    digest: str = Field(pattern=SHA256_DIGEST_PATTERN)
    size_bytes: int = Field(ge=0)

    @field_validator("canonicalization_version")
    @classmethod
    def _canonicalization_version_is_clean(cls, value: str) -> str:
        if value != value.strip():
            raise ValueError("canonicalization_version cannot contain outer whitespace")
        return value


def canonical_json_bytes(value: BaseModel | Any) -> bytes:
    """Serialize NFC JSON while excluding unstable floating-point spellings."""

    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    normalized = _normalize_json(value)
    return (
        json.dumps(
            normalized,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def projection_text_bytes(text: str) -> bytes:
    normalized = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return normalized.encode("utf-8")


def hash_content(
    payload: bytes,
    *,
    domain: HashDomain,
    canonicalization_version: str,
) -> ContentHash:
    if not canonicalization_version.strip():
        raise ValueError("canonicalization_version must be non-empty")
    prefix = (
        f"super-rag-content-v1\0{domain.value}\0{canonicalization_version}\0"
    ).encode()
    digest = hashlib.sha256(prefix + payload).hexdigest()
    return ContentHash(
        domain=domain,
        canonicalization_version=canonicalization_version,
        digest=f"sha256:{digest}",
        size_bytes=len(payload),
    )


def verify_content(payload: bytes, identity: ContentHash) -> None:
    actual = hash_content(
        payload,
        domain=identity.domain,
        canonicalization_version=identity.canonicalization_version,
    )
    if actual != identity:
        raise ValueError(
            f"content digest mismatch: expected {identity.digest}, got {actual.digest}"
        )


def _normalize_json(value: Any) -> Any:
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        raise ValueError(
            "canonical corpus JSON cannot contain floating-point values; "
            "use an explicit decimal string or binary vector domain"
        )
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, list | tuple):
        return [_normalize_json(item) for item in value]
    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("canonical JSON object keys must be strings")
            normalized_key = unicodedata.normalize("NFC", key)
            if normalized_key in normalized:
                raise ValueError("canonical JSON keys collide after NFC normalization")
            normalized[normalized_key] = _normalize_json(item)
        return normalized
    raise TypeError(f"unsupported canonical JSON value: {type(value).__name__}")


__all__ = [
    "CANONICAL_JSON_VERSION",
    "PROJECTION_TEXT_VERSION",
    "ContentHash",
    "HashDomain",
    "canonical_json_bytes",
    "hash_content",
    "projection_text_bytes",
    "verify_content",
]
