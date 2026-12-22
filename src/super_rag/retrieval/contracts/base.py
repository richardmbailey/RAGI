"""Shared schema version and deterministic serialization for canonical contracts."""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Mapping
from itertools import islice
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

CANONICAL_SCHEMA_VERSION = "super-rag.v1"
SHA256_PATTERN = r"^sha256:[0-9a-f]{64}$"


class CanonicalContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["super-rag.v1"] = "super-rag.v1"

    @model_validator(mode="after")
    def _normalize_text_and_validate_identifier_lists(self) -> CanonicalContract:
        for field_name in type(self).model_fields:
            value = getattr(self, field_name)
            if isinstance(value, str):
                cleaned = value.strip()
                if not cleaned:
                    raise ValueError(f"{field_name} must be non-empty")
                if cleaned != value:
                    object.__setattr__(self, field_name, cleaned)
            if field_name.endswith("_ids") and isinstance(value, list):
                cleaned_ids = [item.strip() for item in value]
                if any(not item for item in cleaned_ids):
                    raise ValueError(f"{field_name} cannot contain empty identifiers")
                if len(cleaned_ids) != len(set(cleaned_ids)):
                    raise ValueError(f"{field_name} cannot contain duplicate identifiers")
                if cleaned_ids != value:
                    object.__setattr__(self, field_name, cleaned_ids)
            elif isinstance(value, list) and value and all(type(item) is str for item in value):
                cleaned_items = [item.strip() for item in value]
                if any(not item for item in cleaned_items):
                    raise ValueError(f"{field_name} cannot contain empty strings")
                if len(cleaned_items) != len(set(cleaned_items)):
                    raise ValueError(f"{field_name} cannot contain duplicate strings")
                if cleaned_items != value:
                    object.__setattr__(self, field_name, cleaned_items)
        return self


def canonical_json_bytes(value: BaseModel | Mapping[str, Any] | list[Any]) -> bytes:
    raw: Any = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    normalized = _normalize(raw)
    return (
        json.dumps(
            normalized,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def canonical_digest(value: BaseModel | Mapping[str, Any] | list[Any]) -> str:
    return f"sha256:{hashlib.sha256(canonical_json_bytes(value)).hexdigest()}"


def text_digest(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text).encode("utf-8")
    return f"sha256:{hashlib.sha256(normalized).hexdigest()}"


def _normalize(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("canonical JSON does not permit non-finite numbers")
        return value
    if type(value) is list:
        normalized_list: list[Any] | None = None
        for index, item in enumerate(value):
            normalized_item = _normalize(item)
            if normalized_list is None and normalized_item is item:
                continue
            if normalized_list is None:
                normalized_list = value[:index]
            normalized_list.append(normalized_item)
        return value if normalized_list is None else normalized_list
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    if isinstance(value, Mapping):
        if type(value) is dict:
            normalized_dict: dict[str, Any] | None = None
            for index, (raw_key, raw_value) in enumerate(value.items()):
                if not isinstance(raw_key, str):
                    raise TypeError("canonical JSON object keys must be strings")
                key = unicodedata.normalize("NFC", raw_key)
                if normalized_dict is None:
                    if key != raw_key:
                        normalized_dict = dict(islice(value.items(), index))
                    else:
                        normalized_value = _normalize(raw_value)
                        if normalized_value is raw_value:
                            continue
                        normalized_dict = dict(islice(value.items(), index))
                        normalized_dict[key] = normalized_value
                        continue
                if key in normalized_dict:
                    raise ValueError(
                        f"canonical Unicode normalization collides at key {key!r}"
                    )
                normalized_value = _normalize(raw_value)
                normalized_dict[key] = normalized_value
            return value if normalized_dict is None else normalized_dict
        normalized: dict[str, Any] = {}
        for raw_key, raw_value in value.items():
            if not isinstance(raw_key, str):
                raise TypeError("canonical JSON object keys must be strings")
            key = unicodedata.normalize("NFC", raw_key)
            if key in normalized:
                raise ValueError(f"canonical Unicode normalization collides at key {key!r}")
            normalized[key] = _normalize(raw_value)
        return normalized
    raise TypeError(f"unsupported canonical JSON value: {type(value).__name__}")


__all__ = [
    "CANONICAL_SCHEMA_VERSION",
    "SHA256_PATTERN",
    "CanonicalContract",
    "canonical_digest",
    "canonical_json_bytes",
    "text_digest",
]
