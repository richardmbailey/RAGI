"""Exact binary canonicalization for embedding vectors."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class VectorDType(StrEnum):
    float32 = "float32"
    float64 = "float64"
    int8 = "int8"


class ByteOrder(StrEnum):
    little = "little"
    big = "big"
    not_applicable = "not_applicable"


class VectorNormalization(StrEnum):
    none = "none"
    l2 = "l2"


class VectorQuantization(StrEnum):
    none = "none"
    int8_symmetric = "int8_symmetric"


class VectorSerializer(StrEnum):
    ieee754_v1 = "ieee754-v1"
    twos_complement_v1 = "twos-complement-v1"


class VectorSpecification(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dtype: VectorDType
    byte_order: ByteOrder
    dimension: int = Field(ge=1, le=1_000_000)
    model_id: str = Field(min_length=1, max_length=500)
    normalization: VectorNormalization
    quantization: VectorQuantization
    serializer: VectorSerializer
    quantization_scale_decimal: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def _coherent_binary_format(self) -> VectorSpecification:
        if self.dtype in {VectorDType.float32, VectorDType.float64}:
            if self.byte_order == ByteOrder.not_applicable:
                raise ValueError("floating-point vectors require an exact byte order")
            if self.serializer != VectorSerializer.ieee754_v1:
                raise ValueError("floating-point vectors require the IEEE-754 serializer")
            if self.quantization != VectorQuantization.none:
                raise ValueError("floating-point vectors cannot declare integer quantization")
            if self.quantization_scale_decimal is not None:
                raise ValueError("unquantized vectors cannot declare a quantization scale")
        else:
            if self.byte_order != ByteOrder.not_applicable:
                raise ValueError("int8 vectors use not_applicable byte order")
            if self.serializer != VectorSerializer.twos_complement_v1:
                raise ValueError("int8 vectors require the two's-complement serializer")
            if self.quantization != VectorQuantization.int8_symmetric:
                raise ValueError("int8 vectors require symmetric int8 quantization")
            _quantization_scale(self.quantization_scale_decimal)
        return self

    @property
    def expected_size_bytes(self) -> int:
        item_size = {
            VectorDType.float32: 4,
            VectorDType.float64: 8,
            VectorDType.int8: 1,
        }[self.dtype]
        return self.dimension * item_size


def canonicalize_vector(
    values: Sequence[float | int],
    specification: VectorSpecification,
) -> bytes:
    if len(values) != specification.dimension:
        raise ValueError(
            f"vector length {len(values)} does not match dimension {specification.dimension}"
        )
    numeric = [float(value) for value in values]
    if any(not math.isfinite(value) for value in numeric):
        raise ValueError("vector values must be finite")
    if specification.normalization == VectorNormalization.l2:
        norm = 0.0
        for value in numeric:
            norm = math.hypot(norm, value)
        if norm == 0.0:
            raise ValueError("a zero vector cannot be L2-normalized")
        numeric = [value / norm for value in numeric]
    if specification.dtype == VectorDType.int8:
        scale = _quantization_scale(specification.quantization_scale_decimal)
        quantized = [
            int(
                (
                    Decimal.from_float(value) / scale
                ).to_integral_value(rounding=ROUND_HALF_EVEN)
            )
            for value in numeric
        ]
        if any(value < -127 or value > 127 for value in quantized):
            raise ValueError("vector value exceeds symmetric int8 quantization range")
        return struct.pack(f"{len(quantized)}b", *quantized)
    prefix = "<" if specification.byte_order == ByteOrder.little else ">"
    code = "f" if specification.dtype == VectorDType.float32 else "d"
    try:
        return struct.pack(f"{prefix}{specification.dimension}{code}", *numeric)
    except OverflowError as exc:
        raise ValueError("vector value exceeds the declared floating-point dtype") from exc


def validate_vector_bytes(payload: bytes, specification: VectorSpecification) -> None:
    if payload.lstrip().startswith((b"[", b"{")):
        raise ValueError("decimal JSON vectors are not a canonical vector-byte format")
    if len(payload) != specification.expected_size_bytes:
        raise ValueError(
            f"vector byte length {len(payload)} does not match expected "
            f"length {specification.expected_size_bytes}"
        )
    if specification.dtype == VectorDType.int8:
        values = struct.unpack(f"{specification.dimension}b", payload)
        if -128 in values:
            raise ValueError("symmetric int8 vectors cannot contain the reserved -128 value")
        return
    prefix = "<" if specification.byte_order == ByteOrder.little else ">"
    code = "f" if specification.dtype == VectorDType.float32 else "d"
    values = struct.unpack(f"{prefix}{specification.dimension}{code}", payload)
    if any(not math.isfinite(value) for value in values):
        raise ValueError("vector bytes decode to non-finite values")


def _quantization_scale(value: str | None) -> Decimal:
    if value is None:
        raise ValueError("int8 quantization requires an exact decimal scale")
    try:
        scale = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("quantization scale must be an exact decimal string") from exc
    if not scale.is_finite() or scale <= 0:
        raise ValueError("quantization scale must be finite and positive")
    return scale


__all__ = [
    "ByteOrder",
    "VectorDType",
    "VectorNormalization",
    "VectorQuantization",
    "VectorSerializer",
    "VectorSpecification",
    "canonicalize_vector",
    "validate_vector_bytes",
]
