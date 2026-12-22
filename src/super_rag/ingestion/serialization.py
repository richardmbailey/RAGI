"""Deterministic reconstruction JSON with explicit decimal-string geometry."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel

from super_rag.corpus.canonical import canonical_json_bytes

RECONSTRUCTION_JSON_VERSION = "reconstruction-json-decimal6-nfc-v1"


def reconstruction_json_bytes(value: BaseModel | Any) -> bytes:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return canonical_json_bytes(_decimalize(value))


def _decimalize(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("reconstruction JSON cannot contain non-finite values")
        if value == 0:
            return "0"
        rendered = f"{value:.6f}".rstrip("0").rstrip(".")
        return rendered
    if isinstance(value, list):
        return [_decimalize(item) for item in value]
    if isinstance(value, tuple):
        return [_decimalize(item) for item in value]
    if isinstance(value, dict):
        return {key: _decimalize(item) for key, item in value.items()}
    return value


__all__ = ["RECONSTRUCTION_JSON_VERSION", "reconstruction_json_bytes"]
