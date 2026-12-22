"""Streaming upload admission tests for RAGI."""

from __future__ import annotations

from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import pytest

from super_rag.corpus.canonical import HashDomain, hash_content
from super_rag.ragi.contracts import JobState, UploadState
from super_rag.ragi.database import IdempotencyConflictError, RagiDatabase
from super_rag.ragi.uploads import UploadManager, UploadRejectedError


def _manager(tmp_path: Path, *, maximum_bytes: int = 1_000_000) -> UploadManager:
    root = tmp_path / "library"
    return UploadManager(
        root,
        RagiDatabase(root),
        maximum_bytes=maximum_bytes,
        now=lambda: datetime(2026, 7, 28, 12, 0, tzinfo=UTC),
        identity=lambda: "fixed-identity",
    )


def test_valid_pdf_is_streamed_then_atomically_admitted_and_queued(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    payload = b"%PDF-1.4\nfixture bytes\n%%EOF\n"

    result = manager.admit_stream(
        "../../paper.pdf",
        BytesIO(payload),
        idempotency_key="upload-request:one",
    )

    assert result.upload.state == UploadState.admitted
    assert result.upload.original_name == "paper.pdf"
    assert result.upload.byte_size == len(payload)
    assert result.upload.raw_digest == hash_content(
        payload,
        domain=HashDomain.raw_bytes,
        canonicalization_version="raw-bytes.v1",
    ).digest
    assert result.job.state == JobState.queued
    assert result.job.upload_id == result.upload.upload_id
    target = manager.library_root / result.upload.admitted_relative_path
    assert target.read_bytes() == payload
    assert not (manager.library_root / ".scratch/uploads/fixed-identity.part").exists()


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        (b"", "empty_upload"),
        (b"not a PDF", "invalid_pdf_magic"),
        (b"%PDF-1.4\nway too long", "upload_too_large"),
    ],
)
def test_invalid_upload_is_abandoned_without_queueing(
    tmp_path: Path,
    payload: bytes,
    code: str,
) -> None:
    manager = _manager(tmp_path, maximum_bytes=12)

    with pytest.raises(UploadRejectedError, match=code) as raised:
        manager.admit_stream("paper.pdf", BytesIO(payload), idempotency_key="request:invalid")

    assert raised.value.upload.state == UploadState.abandoned
    assert raised.value.upload.reason_code == code
    assert not tuple((manager.library_root / "inbox").iterdir())
    assert not tuple((manager.library_root / ".scratch/uploads").iterdir())
    assert manager.database.events_after(0) == ()


def test_repeated_idempotency_key_returns_original_admission(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    payload = b"%PDF-1.4\nfixture bytes\n%%EOF\n"
    first = manager.admit_stream(
        "paper.pdf",
        BytesIO(payload),
        idempotency_key="upload-request:replay",
    )

    replay = manager.admit_stream(
        "paper.pdf",
        BytesIO(b"not read"),
        idempotency_key="upload-request:replay",
    )

    assert replay == first
    assert len(tuple((manager.library_root / "inbox").iterdir())) == 1
    assert len(manager.database.events_after(0)) == 1

    with pytest.raises(IdempotencyConflictError, match="different filename"):
        manager.admit_stream(
            "other.pdf",
            BytesIO(payload),
            idempotency_key="upload-request:replay",
        )


def test_filename_must_be_a_clean_pdf_display_name(tmp_path: Path) -> None:
    manager = _manager(tmp_path)

    with pytest.raises(ValueError, match="PDF filename"):
        manager.admit_stream("notes.txt", BytesIO(b"%PDF-1.4"), idempotency_key="bad-name")
    with pytest.raises(ValueError, match="control characters"):
        manager.admit_stream("bad\x00.pdf", BytesIO(b"%PDF-1.4"), idempotency_key="bad-control")


def test_full_disk_failure_removes_partial_bytes_and_records_safe_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _manager(tmp_path)
    import super_rag.ragi.uploads as uploads_module

    def disk_full(_descriptor: int, _payload: object) -> int:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(uploads_module.os, "write", disk_full)

    with pytest.raises(OSError, match="No space"):
        manager.admit_stream(
            "paper.pdf",
            BytesIO(b"%PDF-1.4\nfixture\n%%EOF"),
            idempotency_key="disk-full",
        )

    upload = manager.database.list_uploads()[0]
    assert upload.state == UploadState.abandoned
    assert upload.reason_code == "local_storage_unavailable"
    assert not tuple((manager.library_root / ".scratch/uploads").iterdir())
    assert manager.database.list_jobs() == ()


def _recovery_fixture(manager, token="old", reason="reconstruction_failed:TimeoutError:temporary failure", *, report_only=False):
    from super_rag.library.contracts import InboxRunReport, IngestReceipt, IngestStatus
    from super_rag.ragi.contracts import IngestionOutcome, JobKind
    from super_rag.retrieval.contracts import canonical_json_bytes
    manager.store.initialize()
    manager.identity = lambda: token
    admitted = manager.admit_stream("paper.pdf", BytesIO(b"%PDF-1.4\noriginal fixture\n"), idempotency_key=f"original:{token}")
    job = manager.database.claim_next_job(JobKind.ingestion, owner="fixture", now="2026-10-15T10:00:00Z", lease_expires_at="2026-10-15T11:00:00Z")
    running = job.model_copy(update={"state": JobState.running})
    manager.database.replace_job(running, expected_state=JobState.leased, event_type="running")
    receipt_id = f"receipt:{token}"
    relative = manager.store.quarantine_input(manager.library_root / admitted.upload.admitted_relative_path, receipt_id=receipt_id)
    receipt = IngestReceipt(receipt_id=receipt_id, source_name="paper.pdf", raw_digest=admitted.upload.raw_digest, status=IngestStatus.quarantined,
        processed_at="2026-10-15T10:01:00Z", archived_relative_path=relative.as_posix(), reason=reason)
    completed = running.model_copy(update={"state": JobState.completed, "ingestion_outcome": IngestionOutcome.quarantined, "result_id": receipt_id,
        "updated_at": receipt.processed_at, "lease_owner": None, "lease_expires_at": None})
    manager.database.replace_job(completed, expected_state=JobState.running, event_type="completed")
    if report_only:
        run_id = f"ragi-run:{completed.job_id}:{completed.attempt_count}"
        report = InboxRunReport(run_id=run_id, started_at=completed.created_at, completed_at=completed.updated_at, receipts=(receipt,))
        manager.store.write_inbox_report(run_id, canonical_json_bytes(report))
    else:
        manager.store.write_receipt(receipt_id, canonical_json_bytes(receipt))
    return admitted.upload, completed, manager.store.application_root / relative


def test_document_recovery_retries_authentic_archived_reason_without_rewriting_original(tmp_path):
    from super_rag.ragi.recovery import DocumentRecovery
    from super_rag.ragi.repository import RepositoryReader
    manager = _manager(tmp_path)
    upload, job, source = _recovery_fixture(manager, report_only=True)
    reader = RepositoryReader(manager.library_root, manager.database)
    original = (manager.database.get_upload(upload.upload_id).model_dump_json(), manager.database.get_job(job.job_id).model_dump_json(), source.read_bytes())
    page = reader.unprocessed_documents()
    assert page.total_count == 1 and page.items[0].retry_available
    assert "temporary timeout or connection failure" in page.items[0].reason
    manager.identity = lambda: "retry"
    recovery = DocumentRecovery(manager.store, manager.database)
    attempt = recovery.admit(upload.upload_id, manager, active_binding=None, idempotency_key="recover:one")
    assert attempt.upload.recovery_of_upload_id == upload.upload_id
    assert attempt.upload.raw_digest == upload.raw_digest
    assert attempt.job.state == JobState.queued
    assert recovery.admit(upload.upload_id, manager, active_binding=None, idempotency_key="recover:one") == attempt
    assert len(manager.database.list_uploads()) == 2
    assert reader.unprocessed_documents().total_count == 0
    assert (manager.database.get_upload(upload.upload_id).model_dump_json(), manager.database.get_job(job.job_id).model_dump_json(), source.read_bytes()) == original


@pytest.mark.parametrize("damage", ["hash", "symlink", "parent_symlink", "missing"])
def test_document_recovery_original_access_fails_closed(tmp_path, damage):
    from super_rag.ragi.database import StateConflictError
    from super_rag.ragi.recovery import DocumentRecovery
    manager = _manager(tmp_path)
    upload, _job, source = _recovery_fixture(manager)
    if damage == "hash":
        source.write_bytes(source.read_bytes().replace(b"original", b"modified"))
    elif damage == "missing":
        source.unlink()
    else:
        target = tmp_path / "outside.pdf"
        target.write_bytes(source.read_bytes())
        source.unlink()
        if damage == "symlink":
            source.symlink_to(target)
        else:
            source.parent.rmdir()
            source.parent.symlink_to(tmp_path, target_is_directory=True)
    manager.identity = lambda: "retry"
    with pytest.raises((StateConflictError, OSError, ValueError)):
        DocumentRecovery(manager.store, manager.database).admit(upload.upload_id, manager, active_binding=None, idempotency_key="recover:unsafe")
    assert len(manager.database.list_uploads()) == 1


def test_document_recovery_prior_safety_failure_blocks_later_temporary_failure(tmp_path):
    from super_rag.ragi.repository import RepositoryReader
    manager = _manager(tmp_path)
    _recovery_fixture(manager, "blocked", reason="reconstruction_failed:ValueError:PDF reconstruction did not complete: preflight_quarantine (javascript: recorded prohibited marker)")
    _recovery_fixture(manager, "temporary")
    _recovery_fixture(manager, "latest-size", reason="reconstruction_failed:ReconstructionSourceDenialError:file_size")
    reader = RepositoryReader(manager.library_root, manager.database)
    page = reader.unprocessed_documents()
    assert page.total_count == 1
    assert page.items[0].retry_available is False
    assert page.items[0].reason_code == "recorded_javascript"


def test_upload_recovery_lineage_is_part_of_idempotency_identity(tmp_path):
    manager = _manager(tmp_path)
    manager.admit_stream("paper.pdf", BytesIO(b"%PDF-1.4 fixture"), idempotency_key="same", recovery_of_upload_id="upload:old", recovery_action="replacement")
    with pytest.raises(IdempotencyConflictError):
        manager.admit_stream("paper.pdf", BytesIO(b"unused"), idempotency_key="same", recovery_of_upload_id="upload:other", recovery_action="replacement")


def test_recovery_copy_digest_mismatch_never_queues_processing(tmp_path):
    manager = _manager(tmp_path)
    with pytest.raises(UploadRejectedError, match="recovery_original_changed"):
        manager.admit_stream("paper.pdf", BytesIO(b"%PDF-1.4 changed"), idempotency_key="changed-source",
            recovery_of_upload_id="upload:original", recovery_action="retry", expected_raw_digest="sha256:" + "a" * 64)
    assert manager.database.list_jobs() == ()
    assert manager.database.list_uploads()[0].state == UploadState.abandoned


def test_extractor_selection_is_durable_and_replay_does_not_read_new_default(
    tmp_path: Path,
) -> None:
    manager = _manager(tmp_path)
    policy = tmp_path / "policy.json"
    policy.write_text('{"schema_version":"ragi-marker-local-ocr.v1"}')
    manager.marker_policy = policy
    first = manager.admit_stream(
        "paper.pdf", BytesIO(b"%PDF-1.4 fixture"), idempotency_key="selected", extractor="marker"
    )
    assert first.upload.preparation.extractor == "marker"
    manager.default_extractor = "original"
    policy.unlink()
    reopened = RagiDatabase(manager.library_root).get_upload(first.upload.upload_id)
    assert reopened.preparation == first.upload.preparation
    assert (
        manager.admit_stream("paper.pdf", BytesIO(b"unread"), idempotency_key="selected") == first
    )
    with pytest.raises(IdempotencyConflictError):
        manager.admit_stream(
            "paper.pdf", BytesIO(b"unread"), idempotency_key="selected", extractor="original"
        )


def test_missing_marker_policy_does_not_admit_or_fall_back(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.marker_policy = tmp_path / "missing.json"
    with pytest.raises(ValueError, match="policy"):
        manager.admit_stream(
            "paper.pdf", BytesIO(b"%PDF-1.4 fixture"), idempotency_key="missing", extractor="marker"
        )
    assert not manager.database.list_jobs()
    assert not tuple(manager.store.inbox.iterdir())
