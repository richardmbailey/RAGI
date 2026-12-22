"""Versioned identities shared across canonical contract families."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, field_validator

from super_rag.retrieval.contracts.base import SHA256_PATTERN, CanonicalContract


class IdentifierKind(StrEnum):
    generation = "generation"
    request = "request"
    hop = "hop"
    source_leaf = "source_leaf"
    representation = "representation"
    candidate = "candidate"
    admitted_evidence = "admitted_evidence"
    atomic_claim = "atomic_claim"
    answer_plan_item = "answer_plan_item"
    context_bundle_item = "context_bundle_item"
    answer_sentence = "answer_sentence"
    audit_finding = "audit_finding"


class CanonicalIdentifier(CanonicalContract):
    kind: IdentifierKind
    version: int = Field(default=1, ge=1)
    value: str = Field(min_length=1, max_length=300)

    @field_validator("value")
    @classmethod
    def _clean_value(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("identifier value must be non-empty")
        return cleaned

    @property
    def external_id(self) -> str:
        return f"{self.kind.value}:v{self.version}:{self.value}"

    @classmethod
    def parse_external_id(cls, external_id: str) -> CanonicalIdentifier:
        parts = external_id.strip().split(":", maxsplit=2)
        if len(parts) != 3 or not parts[1].startswith("v"):
            raise ValueError(f"invalid canonical identifier: {external_id!r}")
        kind_text, version_text, value = parts
        try:
            kind = IdentifierKind(kind_text)
            version = int(version_text.removeprefix("v"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid canonical identifier: {external_id!r}") from exc
        return cls(kind=kind, version=version, value=value)


class GenerationRef(CanonicalContract):
    generation_id: str = Field(min_length=1, max_length=200)
    manifest_digest: str = Field(pattern=SHA256_PATTERN)
    corpus_root_digest: str = Field(pattern=SHA256_PATTERN)
    activation_sequence: int = Field(ge=0)

    @field_validator("generation_id")
    @classmethod
    def _clean_generation_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("generation_id must be non-empty")
        return cleaned


__all__ = ["CanonicalIdentifier", "GenerationRef", "IdentifierKind"]
