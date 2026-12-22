"""Generation-bound document and metric projection tests."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from super_rag.library.store import DocumentLibraryStore
from super_rag.library.workflow import DocumentLibraryApplication
from super_rag.ragi.contracts import (
    IngestionOutcome,
    JobKind,
    JobRecord,
    JobState,
    UploadRecord,
    UploadState,
)
from super_rag.ragi.database import RagiDatabase
from super_rag.ragi.repository import CursorError, RepositoryReader
from tests.unit.test_super_rag_document_library import (
    SOURCE,
    _Clock,
    _FixtureReconstructor,
)


def _populated_reader(tmp_path: Path) -> tuple[DocumentLibraryStore, RepositoryReader]:
    store = DocumentLibraryStore(tmp_path / "library")
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
    )
    application.initialize()
    shutil.copyfile(SOURCE, store.inbox / "first.pdf")
    (store.inbox / "second.pdf").write_bytes(SOURCE.read_bytes() + b"\n% distinct\n")
    application.process_inbox(run_id="repository:two-documents")
    return store, RepositoryReader(store.root, RagiDatabase(store.root))


def test_document_pages_are_stable_and_generation_bound(tmp_path: Path) -> None:
    _store, reader = _populated_reader(tmp_path)

    first = reader.documents(limit=1)
    second = reader.documents(limit=1, cursor=first.next_cursor)

    assert len(first.items) == 1 and first.next_cursor is not None
    assert len(second.items) == 1 and second.next_cursor is None
    assert first.generation_id == second.generation_id
    assert {first.items[0].original_name, second.items[0].original_name} == {
        "first.pdf",
        "second.pdf",
    }
    assert first.items[0].source_leaf_count == 5


def test_gui_reads_use_the_bounded_runtime_catalogue_without_loading_a_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, reader = _populated_reader(tmp_path)

    def reject_snapshot_load(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("a GUI read materialised the complete corpus")

    monkeypatch.setattr(reader.store, "active_snapshot", reject_snapshot_load)
    monkeypatch.setattr(reader.store, "_read_legacy_active_metadata", reject_snapshot_load)

    summary = reader.summary()
    page = reader.documents()
    repeated = reader.summary()

    assert summary.active_corpus_generation_id == page.generation_id
    assert repeated.active_corpus_generation_id == page.generation_id
    assert summary.document_count == 2
    assert summary.source_leaf_count == 10


@pytest.mark.parametrize("quarantined", [False, True])
def test_failed_ingestion_for_active_digest_is_projected_as_superseded(
    tmp_path: Path,
    quarantined: bool,
) -> None:
    _store, reader = _populated_reader(tmp_path)
    active_digest = reader.documents().items[0].raw_digest
    upload = UploadRecord(
        upload_id="upload:superseded",
        original_name="first.pdf",
        byte_size=123,
        state=UploadState.admitted,
        received_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:00:00Z",
        admitted_relative_path="inbox/superseded--first.pdf",
        raw_digest=active_digest,
        idempotency_key="upload:superseded",
    )
    job = JobRecord(
        job_id="job:ingestion:superseded",
        kind=JobKind.ingestion,
        state=JobState.completed if quarantined else JobState.terminal_failure,
        created_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:05:00Z",
        attempt_count=1,
        upload_id=upload.upload_id,
        idempotency_key="upload:superseded",
        error_code=None if quarantined else "worker_execution_failed",
        ingestion_outcome=IngestionOutcome.quarantined if quarantined else None,
        result_id="receipt:quarantined" if quarantined else None,
    )
    reader.database.create_upload(upload)
    reader.database.create_job(job)

    queue = reader.ingestion_queue()
    summary = reader.summary()

    assert len(queue) == 1
    assert queue[0].superseded_by_active_document is True
    assert queue[0].acknowledged is False
    assert summary.attention_ingestion_count == 0


def test_cursor_from_previous_generation_is_rejected(tmp_path: Path) -> None:
    store, reader = _populated_reader(tmp_path)
    old_page = reader.documents(limit=1)
    assert old_page.next_cursor is not None
    (store.inbox / "third.pdf").write_bytes(SOURCE.read_bytes() + b"\n% third\n")
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
    )
    application.process_inbox(run_id="repository:third-document")

    with pytest.raises(CursorError, match="generation"):
        reader.documents(limit=1, cursor=old_page.next_cursor)


@pytest.mark.parametrize("cursor", ["not-base64", "e30", "eyJvZmZzZXQiOi0xfQ"])
def test_malformed_document_cursor_fails_closed(tmp_path: Path, cursor: str) -> None:
    _store, reader = _populated_reader(tmp_path)

    with pytest.raises(CursorError):
        reader.documents(limit=10, cursor=cursor)


def test_corrupt_active_pointer_is_reported_as_degraded_not_empty_success(
    tmp_path: Path,
) -> None:
    store, reader = _populated_reader(tmp_path)
    store.active_corpus_path.write_text('{"generation_id":"wrong"}\n', encoding="utf-8")

    summary = reader.summary()

    assert summary.active_corpus_generation_id is None
    assert summary.degraded_reasons == ("invalid_active_corpus",)
    with pytest.raises(RuntimeError, match="unavailable"):
        reader.documents()


def test_unprocessed_count_tracks_distinct_missing_files_not_attempts(tmp_path: Path) -> None:
    _store, reader = _populated_reader(tmp_path)
    assert reader.summary().attention_ingestion_count == 0

    reader.now = lambda: datetime(2026, 7, 28, 12, tzinfo=UTC)

    def add_attempt(
        key: str, digest: str, state: JobState, *, lease_expires_at: str | None = None
    ) -> JobRecord:
        upload = UploadRecord(
            upload_id=f"upload:{key}",
            original_name="same-name.pdf",
            byte_size=123,
            state=UploadState.admitted,
            received_at="2026-07-28T12:00:00Z",
            updated_at="2026-07-28T12:00:00Z",
            admitted_relative_path=f"inbox/{key}--same-name.pdf",
            raw_digest=digest,
            idempotency_key=key,
        )
        job = JobRecord(
            job_id=f"job:ingestion:{key}",
            kind=JobKind.ingestion,
            state=state,
            created_at="2026-07-28T12:00:00Z",
            updated_at="2026-07-28T12:05:00Z",
            attempt_count=0 if state == JobState.queued else 1,
            lease_owner="test" if lease_expires_at else None,
            lease_expires_at=lease_expires_at,
            upload_id=upload.upload_id,
            idempotency_key=key,
            error_code="worker_execution_failed" if state == JobState.terminal_failure else None,
            ingestion_outcome=IngestionOutcome.quarantined if state == JobState.completed else None,
            result_id=f"receipt:{key}" if state == JobState.completed else None,
        )
        reader.database.create_upload(upload)
        reader.database.create_job(job)
        return job

    first_digest = "sha256:" + "a" * 64
    first = add_attempt("failed-first", first_digest, JobState.terminal_failure)
    second = add_attempt("quarantined-repeat", first_digest, JobState.completed)
    assert reader.summary().attention_ingestion_count == 1
    assert len(reader.ingestion_queue()) == 2  # Both audit records survive deduplication.

    for job in (first, second):
        reader.database.acknowledge_job(
            job.job_id, acknowledged_at="2026-07-28T12:06:00Z", actor="test"
        )
    assert reader.summary().attention_ingestion_count == 1  # Dismissing a warning is not success.

    add_attempt("different-content-same-name", "sha256:" + "b" * 64, JobState.completed)
    assert reader.summary().attention_ingestion_count == 2

    add_attempt(
        "stale-retry", first_digest, JobState.leased, lease_expires_at="2026-07-28T11:59:00Z"
    )
    assert reader.summary().attention_ingestion_count == 2
    assert reader.summary().processing_ingestion_count == 0
    stale_item = next(item for item in reader.unprocessed_documents().items if item.upload_id == first.upload_id)
    assert stale_item.action_pending and not stale_item.retry_available

    add_attempt(
        "live-retry", first_digest, JobState.running, lease_expires_at="2026-07-28T12:01:00Z"
    )
    assert reader.summary().attention_ingestion_count == 1
    assert reader.summary().processing_ingestion_count == 1

    add_attempt("retry-first", first_digest, JobState.queued)
    assert reader.summary().attention_ingestion_count == 1  # The retry belongs under Waiting.
    assert reader.summary().waiting_ingestion_count == 1
    assert len(reader.ingestion_queue()) == 6


def test_unprocessed_replacement_stays_missing_until_successful_active_content(tmp_path):
    from io import BytesIO

    from super_rag.ragi.recovery import DocumentRecovery
    from super_rag.ragi.uploads import UploadManager
    from tests.unit.test_super_rag_ragi_uploads import _recovery_fixture
    store, reader = _populated_reader(tmp_path)
    manager = UploadManager(store.root, reader.database)
    upload, original_job, _source = _recovery_fixture(manager, reason="reconstruction_failed:ValueError:PDF reconstruction did not complete: preflight_quarantine (javascript_structural: recorded prohibited marker)")
    reader.database.acknowledge_job(original_job.job_id, acknowledged_at="2026-10-15T12:00:00Z", actor="fixture")
    recovery = DocumentRecovery(store, reader.database)
    manager.identity = lambda: "replacement"
    replacement = recovery.admit(upload.upload_id, manager, active_binding=None, idempotency_key="replacement", replacement=BytesIO(SOURCE.read_bytes()), original_name="replacement.pdf")
    assert reader.unprocessed_documents().total_count == reader.summary().attention_ingestion_count == 1
    assert reader.unprocessed_documents().items[0].action_pending
    original = reader.database.get_job(original_job.job_id).model_dump_json()
    from super_rag.ragi.database import StateConflictError
    with pytest.raises(StateConflictError):
        recovery.admit(upload.upload_id, manager, active_binding=None, idempotency_key="duplicate-click", replacement=BytesIO(SOURCE.read_bytes()), original_name="replacement.pdf")
    failed = replacement.job.model_copy(update={"state": JobState.terminal_failure, "error_code": "reconstruction_environment_unavailable", "updated_at": "2099-01-01T00:00:00Z"})
    reader.database.replace_job(failed, expected_state=JobState.queued, event_type="failed")
    page = reader.unprocessed_documents()
    assert page.total_count == 1 and not page.items[0].action_pending
    assert page.items[0].last_attempt_at == "2099-01-01T00:00:00Z"
    assert page.items[0].reason_code == "reconstruction_environment_unavailable"
    assert page.items[0].reason.startswith("Latest replacement (replacement.pdf): ")
    assert page.items[0].retry_available
    # Even an active same-content document cannot resolve a FAILED different-content replacement.
    assert reader.summary().attention_ingestion_count == 1
    manager.identity = lambda: "successful-replacement"
    next_attempt = recovery.admit(upload.upload_id, manager, active_binding=None, idempotency_key="retry-replacement")
    assert next_attempt.upload.raw_digest == replacement.upload.raw_digest != upload.raw_digest
    assert next_attempt.upload.original_name == "replacement.pdf"
    assert next_attempt.upload.recovery_of_upload_id == upload.upload_id
    assert next_attempt.upload.recovery_action == "retry"
    assert recovery.admit(upload.upload_id, manager, active_binding=None, idempotency_key="retry-replacement") == next_attempt
    claimed = reader.database.claim_next_job(JobKind.ingestion, owner="fixture", now="2026-10-15T12:00:00Z", lease_expires_at="2026-10-15T13:00:00Z")
    running = claimed.model_copy(update={"state": JobState.running})
    reader.database.replace_job(running, expected_state=JobState.leased, event_type="running")
    completed = running.model_copy(update={"state": JobState.completed, "ingestion_outcome": IngestionOutcome.duplicate, "result_id": "receipt:replacement-success", "lease_owner": None, "lease_expires_at": None})
    reader.database.replace_job(completed, expected_state=JobState.running, event_type="completed")
    assert completed.upload_id == next_attempt.upload.upload_id
    assert reader.unprocessed_documents().total_count == reader.summary().attention_ingestion_count == 0
    assert reader.database.get_job(original_job.job_id).model_dump_json() == original
    assert reader.database.acknowledged_job_ids((original_job.job_id,)) == frozenset({original_job.job_id})
    # Replaying a retry does not acquire the filename of a later failed replacement.
    advanced = next_attempt.upload.model_copy(update={
        "upload_id": "upload:advanced-candidate", "original_name": "later-replacement.pdf",
        "raw_digest": "sha256:" + "f" * 64, "idempotency_key": "advanced-candidate",
        "recovery_action": "replacement", "updated_at": "2100-01-01T00:00:00Z",
    })
    reader.database.create_upload(advanced)
    reader.database.create_job(JobRecord(
        job_id="job:advanced-candidate", kind=JobKind.ingestion, state=JobState.terminal_failure,
        created_at="2100-01-01T00:00:00Z", updated_at="2100-01-01T00:01:00Z", attempt_count=1,
        upload_id=advanced.upload_id, error_code="reconstruction_environment_unavailable",
    ))
    replay = recovery.admit(upload.upload_id, manager, active_binding=None, idempotency_key="retry-replacement")
    assert replay.upload == next_attempt.upload and replay.job == completed
