"""Crash-point and startup reconciliation tests for RAGI."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from super_rag.library.contracts import InboxRunReport, IngestReceipt, IngestStatus
from super_rag.library.store import DocumentLibraryStore
from super_rag.library.workflow import _receipt_id
from super_rag.ragi.contracts import JobKind, JobRecord, JobState, UploadRecord, UploadState
from super_rag.ragi.database import RagiDatabase
from super_rag.ragi.knowledge_body import (
    KnowledgeBodyStore,
    build_active_body_closure,
    make_active_pointer,
    new_body_id,
    new_body_instance_id,
)
from super_rag.ragi.reconcile import RagiReconciler
from super_rag.ragi.uploads import UploadManager, inspect_pdf_file
from super_rag.retrieval.contracts import canonical_json_bytes

NOW = datetime(2026, 7, 28, 15, 0, tzinfo=UTC)
PDF = b"%PDF-1.4\nreconciliation fixture\n%%EOF\n"


def _components(tmp_path: Path) -> tuple[Path, RagiDatabase, UploadManager]:
    root = tmp_path / "library"
    bodies = KnowledgeBodyStore(root)
    bodies.active_body_root.mkdir(parents=True)
    DocumentLibraryStore(bodies.active_body_root).initialize()
    closure = build_active_body_closure(bodies.active_body_root)
    bodies.bootstrap_active_pointer(
        make_active_pointer(
            body_id=new_body_id(),
            working_instance_id=new_body_instance_id(),
            active_epoch=1,
            mutation_sequence=0,
            component_roots=closure.component_roots,
            body_root_digest=closure.root_digest,
            activated_at="2026-07-28T13:00:00Z",
        )
    )
    database = RagiDatabase(root)
    manager = UploadManager(
        root,
        database,
        now=lambda: NOW,
        identity=lambda: "reconcile-upload",
    )
    return root, database, manager


def _reconcile(root: Path, database: RagiDatabase, manager: UploadManager):
    return RagiReconciler(root, database, manager, now=NOW).run()


def _validated_upload(root: Path, database: RagiDatabase) -> UploadRecord:
    staging = root / ".scratch/uploads/validated.part"
    staging.parent.mkdir(parents=True, exist_ok=True)
    staging.write_bytes(PDF)
    size, digest = inspect_pdf_file(staging, maximum_bytes=1_000_000)
    record = UploadRecord(
        upload_id="upload:validated",
        original_name="validated.pdf",
        byte_size=size,
        state=UploadState.validated,
        received_at="2026-07-28T14:00:00Z",
        updated_at="2026-07-28T14:00:01Z",
        staging_relative_path=".scratch/uploads/validated.part",
        raw_digest=digest,
        idempotency_key="validated:one",
    )
    database.create_upload(record)
    return record


def test_stale_partial_upload_is_abandoned_and_private_bytes_removed(tmp_path: Path) -> None:
    root, database, manager = _components(tmp_path)
    partial = root / ".scratch/uploads/partial.part"
    partial.write_bytes(b"%PDF-partial")
    database.create_upload(
        UploadRecord(
            upload_id="upload:partial",
            original_name="partial.pdf",
            byte_size=0,
            state=UploadState.receiving,
            received_at="2026-07-28T12:00:00Z",
            updated_at="2026-07-28T12:00:00Z",
            staging_relative_path=".scratch/uploads/partial.part",
        )
    )

    report = _reconcile(root, database, manager)

    assert report.abandoned_receiving == 1
    assert database.get_upload("upload:partial").reason_code == "receiving_upload_expired"
    assert not partial.exists()


def test_old_unregistered_staging_files_are_removed_with_a_bounded_scan(
    tmp_path: Path,
) -> None:
    root, database, manager = _components(tmp_path)
    orphan = root / ".scratch/uploads/orphan.part"
    orphan.write_bytes(b"partial private bytes")
    old = datetime(2026, 7, 28, 12, 0, tzinfo=UTC).timestamp()
    os.utime(orphan, (old, old))

    report = _reconcile(root, database, manager)

    assert report.removed_orphan_staging == 1
    assert not orphan.exists()


def test_validated_staging_or_already_placed_file_finishes_admission_once(
    tmp_path: Path,
) -> None:
    root, database, manager = _components(tmp_path)
    validated = _validated_upload(root, database)

    first = _reconcile(root, database, manager)
    second = _reconcile(root, database, manager)

    assert first.resumed_validated == 1
    assert second.resumed_validated == 0
    admitted = database.get_upload(validated.upload_id)
    assert admitted.state == UploadState.admitted
    assert admitted.admitted_relative_path is not None
    assert len(database.list_jobs(kind=JobKind.ingestion)) == 1

    other_root = tmp_path / "other-library"
    other_database = RagiDatabase(other_root)
    other_manager = UploadManager(other_root, other_database, now=lambda: NOW)
    other = _validated_upload(other_root, other_database)
    target = other_root / "inbox/validated--validated.pdf"
    os.replace(other_root / other.staging_relative_path, target)

    placed = _reconcile(other_root, other_database, other_manager)

    assert placed.resumed_validated == 1
    assert other_database.get_upload(other.upload_id).admitted_relative_path == (
        "inbox/validated--validated.pdf"
    )


def test_direct_inbox_drop_is_discovered_and_queued_exactly_once(tmp_path: Path) -> None:
    root, database, manager = _components(tmp_path)
    direct = root / "inbox/direct.pdf"
    direct.write_bytes(PDF)

    first = _reconcile(root, database, manager)
    second = _reconcile(root, database, manager)

    assert first.discovered_inbox == 1
    assert second.discovered_inbox == 0
    assert len(database.list_uploads()) == 1
    assert len(database.list_jobs(kind=JobKind.ingestion)) == 1


def test_unsafe_and_invalid_direct_drops_are_quarantined_without_following_links(
    tmp_path: Path,
) -> None:
    root, database, manager = _components(tmp_path)
    invalid = root / "inbox/invalid.pdf"
    invalid.write_bytes(b"not a PDF")
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(PDF)
    link = root / "inbox/link.pdf"
    link.symlink_to(outside)

    report = _reconcile(root, database, manager)

    assert report.quarantined_direct == 2
    assert outside.read_bytes() == PDF
    assert not invalid.exists() and not link.exists()
    assert {upload.reason_code for upload in database.list_uploads()} == {
        "direct_drop_invalid_pdf",
        "direct_drop_unsafe",
    }
    assert database.list_jobs(kind=JobKind.ingestion) == ()


def test_expired_live_lease_closes_attempt_and_requeues_job(tmp_path: Path) -> None:
    root, database, manager = _components(tmp_path)
    admission = manager.admit_stream(
        "leased.pdf",
        BytesIO(PDF),
        idempotency_key="leased:one",
    )
    leased = database.claim_next_job(
        JobKind.ingestion,
        owner="dead-worker",
        now="2026-07-28T13:00:00Z",
        lease_expires_at="2026-07-28T13:05:00Z",
    )
    assert leased is not None
    running = JobRecord.model_validate(
        leased.model_copy(
            update={"state": JobState.running, "updated_at": "2026-07-28T13:00:01Z"}
        ).model_dump()
    )
    database.replace_job(running, expected_state=JobState.leased, event_type="running")

    report = _reconcile(root, database, manager)

    assert report.recovered_leases == 1
    assert database.get_job(admission.job.job_id).state == JobState.queued
    attempt = database.get_attempt(admission.job.job_id, 1)
    assert attempt.state == JobState.retryable_failure
    assert attempt.error_code == "lease_expired"


def test_existing_terminal_receipt_repairs_interrupted_job_update(tmp_path: Path) -> None:
    root, database, manager = _components(tmp_path)
    admission = manager.admit_stream(
        "receipt.pdf",
        BytesIO(PDF),
        idempotency_key="receipt:one",
    )
    leased = database.claim_next_job(
        JobKind.ingestion,
        owner="worker",
        now="2026-07-28T14:00:00Z",
        lease_expires_at="2026-07-28T15:30:00Z",
    )
    assert leased is not None
    running = JobRecord.model_validate(
        leased.model_copy(
            update={"state": JobState.running, "updated_at": "2026-07-28T14:00:01Z"}
        ).model_dump()
    )
    database.replace_job(running, expected_state=JobState.leased, event_type="running")
    run_id = f"ragi-run:{running.job_id}:1"
    receipt = IngestReceipt(
        receipt_id="receipt:recovered",
        source_name="receipt.pdf",
        raw_digest=admission.upload.raw_digest,
        status=IngestStatus.ingested,
        processed_at="2026-07-28T14:05:00Z",
        archived_relative_path="filestore/originals/accepted/recovered.pdf",
        document_id="document:recovered",
        corpus_generation_id="corpus:recovered",
    )
    store = DocumentLibraryStore(KnowledgeBodyStore(root).active_body_root)
    store.write_inbox_report(
        run_id,
        canonical_json_bytes(
            InboxRunReport(
                run_id=run_id,
                started_at="2026-07-28T14:00:00Z",
                completed_at="2026-07-28T14:05:00Z",
                receipts=(receipt,),
                active_generation_id="corpus:recovered",
            )
        ),
    )

    report = _reconcile(root, database, manager)

    repaired = database.get_job(running.job_id)
    assert report.repaired_receipts == 1
    assert repaired.state == JobState.completed
    assert repaired.result_id == receipt.receipt_id


@pytest.mark.parametrize("failure_recorded,exact_receipt", [
    (False, False), (True, True), (True, False),
])
def test_durable_document_and_receipt_repair_missing_archived_source(
    tmp_path: Path, failure_recorded: bool, exact_receipt: bool,
) -> None:
    root, database, manager = _components(tmp_path)
    admission = manager.admit_stream(
        "published.pdf",
        BytesIO(PDF),
        idempotency_key="published:one",
    )
    leased = database.claim_next_job(
        JobKind.ingestion,
        owner="worker",
        now="2026-07-28T14:00:00Z",
        lease_expires_at="2026-07-28T14:05:00Z",
    )
    assert leased is not None
    running = JobRecord.model_validate(
        leased.model_copy(
            update={"state": JobState.running, "updated_at": "2026-07-28T14:00:01Z"}
        ).model_dump()
    )
    database.replace_job(running, expected_state=JobState.leased, event_type="running")
    if failure_recorded:
        failed = JobRecord.model_validate(running.model_copy(update={
            "state": JobState.retryable_failure,
            "lease_owner": None,
            "lease_expires_at": None,
            "retryable": True,
            "error_code": "worker_execution_failed",
        }).model_dump())
        database.replace_job(failed, expected_state=JobState.running, event_type="retryable_failure")
    digest = admission.upload.raw_digest
    assert digest is not None
    receipt_id = "receipt:published"
    if exact_receipt:
        receipt_id = _receipt_id(f"ragi-run:{running.job_id}:1:0:published.pdf", digest, IngestStatus.ingested)
    store = DocumentLibraryStore(KnowledgeBodyStore(root).active_body_root)
    assert admission.upload.admitted_relative_path is not None
    source = root / admission.upload.admitted_relative_path
    archived = store.archive_original(source, raw_digest=digest, receipt_id=receipt_id, duplicate=False)
    receipt = IngestReceipt(
        receipt_id=receipt_id,
        source_name="published.pdf",
        raw_digest=admission.upload.raw_digest,
        status=IngestStatus.ingested,
        processed_at="2026-07-28T14:05:00Z",
        archived_relative_path=archived.as_posix(),
        document_id="document:published",
        corpus_generation_id="corpus:published",
    )
    store.write_receipt(receipt.receipt_id, canonical_json_bytes(receipt))
    reconciler = RagiReconciler(root, database, manager, now=NOW)
    reconciler.store.contains_raw_digest = lambda raw_digest: (  # type: ignore[method-assign]
        raw_digest == admission.upload.raw_digest
    )

    reconciler.store.active_generation_metadata = lambda: SimpleNamespace(  # type: ignore[method-assign]
        documents=(SimpleNamespace(document_id=receipt.document_id, raw_digest=digest),),
    )

    report = reconciler.run()

    repaired = database.get_job(running.job_id)
    if failure_recorded and not exact_receipt:
        assert report.repaired_receipts == 0
        assert repaired.result_id is None
        return
    assert report.repaired_receipts == 1
    assert report.terminal_missing_files == 0
    assert repaired.state == JobState.completed
    assert repaired.result_id == receipt.receipt_id
    assert [event.event_type for event in database.events_for_job(running.job_id)][-1] == (
        "repaired_from_durable_receipt"
    )
    assert repaired.attempt_count == 1
    if failure_recorded:
        assert any(
            event.event_type == "retryable_failure" for event in database.events_for_job(running.job_id)
        )


def test_missing_admitted_file_without_receipt_becomes_terminal_failure(
    tmp_path: Path,
) -> None:
    root, database, manager = _components(tmp_path)
    admission = manager.admit_stream(
        "missing.pdf",
        BytesIO(PDF),
        idempotency_key="missing:one",
    )
    assert admission.upload.admitted_relative_path is not None
    (root / admission.upload.admitted_relative_path).unlink()

    report = _reconcile(root, database, manager)

    failed = database.get_job(admission.job.job_id)
    assert report.terminal_missing_files == 1
    assert failed.state == JobState.terminal_failure
    assert failed.error_code == "admitted_source_missing"
