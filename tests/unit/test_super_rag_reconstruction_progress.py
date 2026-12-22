"""Bounded reconstruction progress exchange tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from super_rag.ingestion.contracts import WorkerOperation, WorkerRequest
from super_rag.ingestion.isolation import _relay_worker_progress
from super_rag.ingestion.progress import (
    MAXIMUM_RECONSTRUCTION_PROGRESS_BYTES,
    AtomicReconstructionProgressWriter,
    DocumentPreparationStage,
    DocumentPreparationUnit,
    LatestValueProgressRelay,
    ReconstructionWorkerProgressSnapshot,
    read_reconstruction_progress,
)


def _request() -> WorkerRequest:
    return WorkerRequest(
        operation=WorkerOperation.reconstruct,
        run_id="progress-run",
        document_id="document:progress",
        document_version="raw:v1",
        input_relative_path="input/source.pdf",
        output_relative_path="outputs",
        components=[],
    )


def test_atomic_progress_writer_publishes_bounded_content_free_snapshots(
    tmp_path: Path,
) -> None:
    path = tmp_path / "progress.json"
    writer = AtomicReconstructionProgressWriter(
        path,
        run_id="progress-run",
        operation=WorkerOperation.reconstruct,
    )

    first = writer.report(
        DocumentPreparationStage.checking_document,
        0,
        None,
        DocumentPreparationUnit.steps,
    )
    second = writer.report(
        DocumentPreparationStage.reading_pages,
        2,
        4,
        DocumentPreparationUnit.pages,
    )

    assert first.revision == 1
    assert second.revision == 2
    assert read_reconstruction_progress(path) == second
    assert path.stat().st_size <= MAXIMUM_RECONSTRUCTION_PROGRESS_BYTES
    assert "document text must never appear" not in path.read_text(encoding="utf-8")
    assert not path.with_name("progress.json.tmp").exists()


def test_progress_contract_rejects_invalid_page_totals_and_extra_content() -> None:
    valid = {
        "run_id": "progress-run",
        "operation": "reconstruct",
        "stage": "reading_pages",
        "completed_units": 2,
        "total_units": 4,
        "unit": "pages",
        "revision": 1,
    }

    with pytest.raises(ValidationError):
        ReconstructionWorkerProgressSnapshot.model_validate(
            {**valid, "completed_units": 5}
        )
    with pytest.raises(ValidationError):
        ReconstructionWorkerProgressSnapshot.model_validate(
            {**valid, "source_text": "private paragraph"}
        )


def test_progress_reader_rejects_partial_oversized_and_symlink_files(
    tmp_path: Path,
) -> None:
    path = tmp_path / "progress.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValidationError):
        read_reconstruction_progress(path)

    path.write_bytes(b"x" * (MAXIMUM_RECONSTRUCTION_PROGRESS_BYTES + 1))
    with pytest.raises(ValueError, match="byte size"):
        read_reconstruction_progress(path)

    target = tmp_path / "target.json"
    target.write_text("{}", encoding="utf-8")
    path.unlink()
    path.symlink_to(target)
    with pytest.raises(ValueError, match="non-symlink"):
        read_reconstruction_progress(path)


def test_coordinator_reader_ignores_stale_regressive_and_wrong_identity_updates(
    tmp_path: Path,
) -> None:
    path = tmp_path / "progress.json"
    recorded: list[ReconstructionWorkerProgressSnapshot] = []
    relay = LatestValueProgressRelay(recorded.append, thread_name="progress-reader-test")
    request = _request()
    latest = None

    valid = ReconstructionWorkerProgressSnapshot(
        run_id=request.run_id,
        operation=request.operation,
        stage=DocumentPreparationStage.reading_pages,
        completed_units=2,
        total_units=4,
        unit=DocumentPreparationUnit.pages,
        revision=2,
    )
    path.write_text(valid.model_dump_json(), encoding="utf-8")
    latest = _relay_worker_progress(path, request=request, latest=latest, relay=relay)
    assert latest == valid

    regressive = valid.model_copy(update={"completed_units": 1, "revision": 3})
    path.write_text(regressive.model_dump_json(), encoding="utf-8")
    assert _relay_worker_progress(
        path, request=request, latest=latest, relay=relay
    ) == latest

    wrong = valid.model_copy(update={"run_id": "another-run", "revision": 4})
    path.write_text(wrong.model_dump_json(), encoding="utf-8")
    assert _relay_worker_progress(
        path, request=request, latest=latest, relay=relay
    ) == latest
    relay.close(timeout=2)

    assert recorded == [valid]
