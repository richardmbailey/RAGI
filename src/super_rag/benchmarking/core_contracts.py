"""Shared contracts for secure and reproducible benchmark execution."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts.base import SHA256_PATTERN


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AcquisitionFileProvenance(_FrozenModel):
    git_blob_sha1: str | None = None
    http_etag: str | None = None
    http_last_modified: str | None = None


class AcquisitionProvenance(_FrozenModel):
    downloaded_at: str
    publisher_checksums_available: bool
    local_sha256_is_acquisition_identity: bool
    note: str = Field(min_length=1)


class AcquisitionFile(_FrozenModel):
    relative_path: str = Field(pattern=r"^[^/\\][^\\]*$")
    url: str = Field(pattern=r"^https://")
    sha256: str = Field(pattern=SHA256_PATTERN)
    size_bytes: int = Field(gt=0)
    media_type: str = "application/octet-stream"
    provenance: AcquisitionFileProvenance | None = None

    @model_validator(mode="after")
    def _path_is_safe(self) -> AcquisitionFile:
        parts = self.relative_path.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise ValueError("acquisition file path contains unsafe components")
        return self


class AcquisitionManifest(_FrozenModel):
    schema_version: Literal["ragi-acquisition-manifest.v1"] = (
        "ragi-acquisition-manifest.v1"
    )
    benchmark_id: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    licence_spdx: str = Field(min_length=1)
    official_repository_url: str | None = Field(default=None, pattern=r"^https://")
    data_licence_spdx: str | None = Field(default=None, min_length=1)
    code_licence_spdx: str | None = Field(default=None, min_length=1)
    acquisition_provenance: AcquisitionProvenance | None = None
    payment_required: bool
    files: list[AcquisitionFile] = Field(min_length=1, max_length=100_000)

    @model_validator(mode="after")
    def _files_are_unique(self) -> AcquisitionManifest:
        paths = [item.relative_path for item in self.files]
        if len(paths) != len(set(paths)):
            raise ValueError("acquisition manifest paths must be unique")
        if self.data_licence_spdx is not None and self.data_licence_spdx != self.licence_spdx:
            raise ValueError("data licence must agree with the acquisition licence")
        return self


class AcquisitionReport(_FrozenModel):
    benchmark_id: str
    downloaded: int = Field(ge=0)
    reused: int = Field(ge=0)
    bytes_written: int = Field(ge=0)


class VerificationReport(_FrozenModel):
    benchmark_id: str
    valid: bool
    verified_files: int = Field(ge=0)
    errors: list[str]


class ResumeIdentity(_FrozenModel):
    schema_version: Literal["ragi-resume-identity.v1"] = "ragi-resume-identity.v1"
    source_digest: str = Field(pattern=SHA256_PATTERN)
    dataset_digest: str = Field(pattern=SHA256_PATTERN)
    candidate_digest: str = Field(pattern=SHA256_PATTERN)
    prompt_digest: str = Field(pattern=SHA256_PATTERN)
    budget_digest: str = Field(pattern=SHA256_PATTERN)
    model_digest: str = Field(pattern=SHA256_PATTERN)
    pair_digest: str = Field(pattern=SHA256_PATTERN)


class EnvironmentIdentity(_FrozenModel):
    schema_version: Literal["ragi-environment-identity.v1"] = (
        "ragi-environment-identity.v1"
    )
    source_revision: str
    dirty_tree_digest: str = Field(pattern=SHA256_PATTERN)
    package_lock_digest: str = Field(pattern=SHA256_PATTERN)
    python_version: str
    platform: str
    architecture: str
    processor: str
    hardware_summary: str


class PreparedDatasetManifest(_FrozenModel):
    schema_version: Literal["ragi-prepared-dataset.v1"] = "ragi-prepared-dataset.v1"
    benchmark_id: str
    adapter_version: str
    source_revision: str
    source_digest: str = Field(pattern=SHA256_PATTERN)
    case_count: int = Field(ge=0)
    corpus_count: int = Field(ge=0)
    split_counts: dict[str, int]
    file_digests: dict[str, str]


class CandidateIdentity(_FrozenModel):
    candidate_id: str
    implementation: str
    configuration_digest: str = Field(pattern=SHA256_PATTERN)
    model_digests: list[str]
    prompt_digest: str = Field(pattern=SHA256_PATTERN)


class BenchmarkBudget(_FrozenModel):
    context_tokens: int = Field(gt=0)
    retrieval_calls: int = Field(ge=0)
    model_calls: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: int = Field(gt=0)
    memory_bytes: int = Field(gt=0)


class MetricDefinition(_FrozenModel):
    metric_id: str
    implementation_version: str
    higher_is_better: bool
    deterministic: bool


class JudgeIdentity(_FrozenModel):
    judge_id: str
    model_digest: str = Field(pattern=SHA256_PATTERN)
    prompt_digest: str = Field(pattern=SHA256_PATTERN)
    local_only: bool = True
    candidate_model_inequality_required: bool = True


class ReviewRecord(_FrozenModel):
    packet_id: str
    blinded_system_label: str
    reviewer_ids: list[str] = Field(min_length=2)
    adjudicator_id: str | None = None
    agreement: float | None = Field(default=None, ge=-1, le=1)


class ReportManifest(_FrozenModel):
    report_id: str
    pair_digest: str = Field(pattern=SHA256_PATTERN)
    case_record_digest: str = Field(pattern=SHA256_PATTERN)
    aggregate_digest: str = Field(pattern=SHA256_PATTERN)
    artifact_digests: dict[str, str]
