"""Content-free progress exchange for contained document reconstruction."""

from __future__ import annotations

import os
import stat
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from threading import Condition, Thread
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.corpus.canonical import canonical_json_bytes
from super_rag.ingestion.contracts import WorkerOperation

MAXIMUM_RECONSTRUCTION_PROGRESS_BYTES = 4_096


class DocumentPreparationStage(StrEnum):
    starting_marker = "starting_marker"
    extracting_document = "extracting_document"
    checking_document = "checking_document"
    reading_pages = "reading_pages"
    validating_document = "validating_document"
    publishing_corpus = "publishing_corpus"
    saving_original = "saving_original"
    recording_ingestion = "recording_ingestion"
    finalizing_ingestion = "finalizing_ingestion"
    # Retained so progress written by earlier application versions remains readable.
    adding_to_corpus = "adding_to_corpus"


class DocumentPreparationUnit(StrEnum):
    steps = "steps"
    pages = "pages"


class DocumentPreparationUpdate(BaseModel):
    """A bounded status update with no document-derived text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1, max_length=500)
    operation: WorkerOperation = WorkerOperation.reconstruct
    stage: DocumentPreparationStage
    completed_units: int = Field(ge=0, le=100_000)
    total_units: int | None = Field(default=None, ge=1, le=100_000)
    unit: DocumentPreparationUnit

    @model_validator(mode="after")
    def _units_are_consistent(self) -> DocumentPreparationUpdate:
        if self.total_units is None and self.completed_units != 0:
            raise ValueError("indeterminate preparation progress must start at zero")
        if self.total_units is not None and self.completed_units > self.total_units:
            raise ValueError("completed preparation units exceed the trusted total")
        if self.stage == DocumentPreparationStage.reading_pages:
            if self.unit != DocumentPreparationUnit.pages or self.total_units is None:
                raise ValueError("page reading requires a trusted page total")
        elif self.unit != DocumentPreparationUnit.steps:
            raise ValueError("non-page preparation stages use bounded steps")
        return self


class ReconstructionWorkerProgressSnapshot(DocumentPreparationUpdate):
    schema_version: Literal["super-rag-reconstruction-progress.v1"] = (
        "super-rag-reconstruction-progress.v1"
    )
    revision: int = Field(ge=1, le=1_000_000)


class AtomicReconstructionProgressWriter:
    """Publish one latest worker snapshot using replace-on-complete writes."""

    def __init__(
        self,
        path: Path,
        *,
        run_id: str,
        operation: WorkerOperation,
    ) -> None:
        self.path = path
        self.run_id = run_id
        self.operation = operation
        self._revision = 0

    def report(
        self,
        stage: DocumentPreparationStage,
        completed_units: int,
        total_units: int | None,
        unit: DocumentPreparationUnit,
    ) -> ReconstructionWorkerProgressSnapshot:
        self._revision += 1
        snapshot = ReconstructionWorkerProgressSnapshot(
            run_id=self.run_id,
            operation=self.operation,
            stage=stage,
            completed_units=completed_units,
            total_units=total_units,
            unit=unit,
            revision=self._revision,
        )
        payload = canonical_json_bytes(snapshot)
        if len(payload) > MAXIMUM_RECONSTRUCTION_PROGRESS_BYTES:
            raise ValueError("reconstruction progress exceeds its byte ceiling")
        temporary = self.path.with_name(f"{self.path.name}.tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(temporary, flags, 0o600)
        try:
            with os.fdopen(descriptor, "wb", closefd=False) as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            os.close(descriptor)
        os.replace(temporary, self.path)
        self.path.chmod(0o600)
        return snapshot


def read_reconstruction_progress(
    path: Path,
) -> ReconstructionWorkerProgressSnapshot | None:
    """Read one complete bounded snapshot, rejecting unsafe or partial files."""

    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(metadata.st_mode) or path.is_symlink():
        raise ValueError("reconstruction progress must be a regular non-symlink file")
    if metadata.st_size < 1 or metadata.st_size > MAXIMUM_RECONSTRUCTION_PROGRESS_BYTES:
        raise ValueError("reconstruction progress has an invalid byte size")
    return ReconstructionWorkerProgressSnapshot.model_validate_json(path.read_bytes())


ProgressValue = TypeVar("ProgressValue")


class LatestValueProgressRelay(Generic[ProgressValue]):
    """Relay the latest progress value without blocking the producing worker."""

    def __init__(
        self,
        sink: Callable[[ProgressValue], None],
        *,
        thread_name: str,
    ) -> None:
        self._sink = sink
        self._condition = Condition()
        self._pending: ProgressValue | None = None
        self._closing = False
        self._closed = False
        self._coalesced_count = 0
        self._last_error: Exception | None = None
        self._thread = Thread(target=self._record, name=thread_name, daemon=True)
        self._thread.start()

    @property
    def coalesced_count(self) -> int:
        with self._condition:
            return self._coalesced_count

    @property
    def last_error(self) -> Exception | None:
        with self._condition:
            return self._last_error

    def publish(self, value: ProgressValue) -> bool:
        with self._condition:
            if self._closing or self._closed:
                return False
            if self._pending is not None:
                self._coalesced_count += 1
            self._pending = value
            self._condition.notify()
        return True

    def close(self, *, timeout: float) -> None:
        if timeout <= 0:
            raise ValueError("progress relay close timeout must be positive")
        with self._condition:
            self._closing = True
            self._condition.notify()
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            raise TimeoutError("progress recorder did not close within its timeout")
        with self._condition:
            self._closed = True

    def _record(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None or self._closing)
                if self._pending is None:
                    self._closed = True
                    return
                value = self._pending
                self._pending = None
            try:
                self._sink(value)
            except Exception as error:  # Progress must not interrupt authoritative work.
                with self._condition:
                    self._last_error = error


__all__ = [
    "MAXIMUM_RECONSTRUCTION_PROGRESS_BYTES",
    "AtomicReconstructionProgressWriter",
    "DocumentPreparationStage",
    "DocumentPreparationUnit",
    "DocumentPreparationUpdate",
    "LatestValueProgressRelay",
    "ReconstructionWorkerProgressSnapshot",
    "read_reconstruction_progress",
]
