"""Strict benchmark admission and published-comparator registries."""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AdmissionStatus(StrEnum):
    admitted = "admitted"
    protected = "protected"
    blocked = "blocked"


class SuiteTier(StrEnum):
    mandatory = "mandatory"
    extended = "extended"
    optional = "optional"


class ComparisonStatus(StrEnum):
    official_comparable = "official-comparable"
    reference_only = "reference-only"


class SourceIdentity(_FrozenModel):
    kind: Literal["git", "huggingface", "published-files", "repository-local"]
    url: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    paper_url: str = Field(pattern=r"^https://")
    expected_release_shape: str = Field(min_length=1)


class LicenceRecord(_FrozenModel):
    spdx_id: str = Field(min_length=1)
    source_url: str = Field(pattern=r"^https://|^repository:")
    redistribution: Literal["allowed", "restricted", "not-redistributed", "unknown"]
    commercial_use: Literal["allowed", "restricted", "unknown"]
    notes: str = Field(min_length=1)


class AdmissionRecord(_FrozenModel):
    status: AdmissionStatus
    blocking_reason: str | None = None
    operator_action: str | None = None

    @model_validator(mode="after")
    def _blocked_has_reason(self) -> AdmissionRecord:
        if self.status == AdmissionStatus.blocked and not self.blocking_reason:
            raise ValueError("blocked benchmark requires a blocking reason")
        return self


class SplitPolicy(_FrozenModel):
    development: str = Field(min_length=1)
    calibration: str = Field(min_length=1)
    confirmation: str = Field(min_length=1)
    gold_firewall: bool
    contamination_notes: str = Field(min_length=1)


class BenchmarkRecord(_FrozenModel):
    benchmark_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]+$")
    title: str = Field(min_length=1)
    tier: SuiteTier
    stages: list[int] = Field(min_length=1)
    modes: list[str] = Field(min_length=1)
    source: SourceIdentity
    licence: LicenceRecord
    admission: AdmissionRecord
    approximate_size: str = Field(min_length=1)
    modalities: list[str] = Field(min_length=1)
    languages: list[str] = Field(min_length=1)
    official_scorer: str = Field(min_length=1)
    official_metrics: list[str] = Field(min_length=1)
    paired_run_policy: Literal["cold-warm", "wiki-not-applicable"]
    split_policy: SplitPolicy

    @model_validator(mode="after")
    def _licence_is_fail_closed(self) -> BenchmarkRecord:
        if (
            self.licence.spdx_id == "NOASSERTION"
            and self.admission.status != AdmissionStatus.blocked
        ):
            raise ValueError("an unknown licence cannot be admitted")
        if self.paired_run_policy == "wiki-not-applicable" and "end-to-end" in self.modes:
            raise ValueError("answer-producing end-to-end tasks require cold-warm runs")
        return self


class BenchmarkRegistry(_FrozenModel):
    schema_version: Literal["ragi-benchmark-registry.v1"]
    frozen_at: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T")
    benchmarks: list[BenchmarkRecord] = Field(min_length=1)

    @model_validator(mode="after")
    def _identifiers_are_unique(self) -> BenchmarkRegistry:
        identifiers = [item.benchmark_id for item in self.benchmarks]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("benchmark identifiers must be unique")
        return self


class ComparatorRecord(_FrozenModel):
    comparator_id: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]+$")
    benchmark_id: str = Field(min_length=1)
    system_name: str = Field(min_length=1)
    task: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    value: float
    corpus_and_split: str = Field(min_length=1)
    budget: str = Field(min_length=1)
    primary_source_url: str = Field(pattern=r"^https://")
    source_locator: str = Field(min_length=1)
    transcribed_by: str = Field(min_length=1)
    independently_checked_by: str = Field(min_length=1)
    protocol_match: bool
    status: ComparisonStatus
    mismatch_notes: str | None = None

    @model_validator(mode="after")
    def _comparison_status_matches_protocol(self) -> ComparatorRecord:
        if not self.protocol_match and self.status != ComparisonStatus.reference_only:
            raise ValueError("protocol mismatches are reference-only")
        if not self.protocol_match and not self.mismatch_notes:
            raise ValueError("reference-only comparator requires mismatch notes")
        return self


class ComparatorRegistry(_FrozenModel):
    schema_version: Literal["ragi-comparator-registry.v1"]
    snapshot_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    reviewers: list[str] = Field(min_length=2)
    comparators: list[ComparatorRecord] = Field(min_length=1)


def _load_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_benchmark_registry(path: Path) -> BenchmarkRegistry:
    return BenchmarkRegistry.model_validate(_load_json(path))


def load_comparator_registry(path: Path) -> ComparatorRegistry:
    return ComparatorRegistry.model_validate(_load_json(path))
