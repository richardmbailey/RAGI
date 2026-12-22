"""Read-only operational health and explicit SQLite backup operations."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from super_rag.ingestion.preparation import DEFAULT_MARKER_POLICY, PdfExtractor
from super_rag.library.contracts import InboxRunReport, IngestReceipt
from super_rag.library.services import DocumentLibraryServices
from super_rag.library.workflow import ContainedPdfReconstructor, DocumentLibraryApplication
from super_rag.ragi.contracts import (
    JobKind,
    JobState,
    OperationsHealthView,
)
from super_rag.ragi.database import RagiDatabase
from super_rag.ragi.reconcile import RagiReconciler
from super_rag.ragi.runtime import RagiRuntime
from super_rag.ragi.uploads import UploadManager
from super_rag.retrieval.contracts import canonical_json_bytes


def process_inbox_through_queue(
    application: DocumentLibraryApplication,
    *,
    run_id: str | None = None,
    pdf_extractor: PdfExtractor = "original",
    marker_policy: Path | None = None,
) -> InboxRunReport:
    """Discover and drain the durable ingestion queue for CLI compatibility."""

    application.initialize()
    started = application.now()
    selected_run_id = run_id or (
        "inbox-run:ragi-queue:"
        + started.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        + f":{uuid4().hex[:12]}"
    )
    database = RagiDatabase(application.store.root)
    uploads = UploadManager(
        application.store.root,
        database,
        now=application.now,
        default_extractor=pdf_extractor,
        marker_policy=marker_policy or DEFAULT_MARKER_POLICY,
        registry_profile=(
            application.reconstructor.coordinator.component_registry_profile
            if isinstance(application.reconstructor, ContainedPdfReconstructor)
            else "reference.v1"
        ),
        reconstruction_limits=(
            application.reconstructor.limits
            if isinstance(application.reconstructor, ContainedPdfReconstructor)
            else None
        ),
        allow_http_link_annotations=(
            application.reconstructor.allow_http_link_annotations
            if isinstance(application.reconstructor, ContainedPdfReconstructor)
            else True
        ),
        native_layout_cross_check=(
            application.reconstructor.native_layout_cross_check
            if isinstance(application.reconstructor, ContainedPdfReconstructor)
            else True
        ),
    )
    runtime = RagiRuntime(
        application.store.root,
        database,
        DocumentLibraryServices(application),
        now=application.now,
        document_store=application.store,
    )
    RagiReconciler(
        application.store.root,
        database,
        uploads,
        now=started,
        runtime=runtime,
        document_store=application.store,
    ).run()
    selected_jobs = {
        job.job_id
        for job in database.list_jobs(kind=JobKind.ingestion)
        if job.state
        in {JobState.queued, JobState.leased, JobState.running, JobState.retryable_failure}
    }
    while True:
        processed = runtime.process_one(JobKind.ingestion)
        if processed is None:
            break
        if processed.state == JobState.retryable_failure:
            if processed.attempt_count >= 3:
                raise RuntimeError(f"ingestion retry limit was exhausted for {processed.job_id}")
            runtime.retry_job(processed.job_id)

    jobs = {job.job_id: job for job in database.list_jobs(kind=JobKind.ingestion)}
    incomplete = sorted(
        job_id
        for job_id in selected_jobs
        if job_id not in jobs or jobs[job_id].state != JobState.completed
    )
    if incomplete:
        raise RuntimeError("durable inbox queue did not complete: " + ", ".join(incomplete))
    receipt_ids: set[str] = set()
    for job_id in selected_jobs:
        result_id = jobs[job_id].result_id
        if result_id is not None:
            receipt_ids.add(result_id)
    receipts_by_id: dict[str, IngestReceipt] = {}
    for path in application.store.receipts.glob("*.json"):
        receipt = IngestReceipt.model_validate_json(path.read_bytes())
        if receipt.receipt_id in receipt_ids:
            receipts_by_id[receipt.receipt_id] = receipt
    missing_receipts = sorted(receipt_ids - set(receipts_by_id))
    if missing_receipts:
        raise RuntimeError(
            "completed ingestion jobs have no immutable receipts: " + ", ".join(missing_receipts)
        )
    receipts = tuple(
        sorted(
            receipts_by_id.values(),
            key=lambda receipt: (receipt.source_name.casefold(), receipt.receipt_id),
        )
    )
    snapshot = application.store.active_snapshot()
    report = InboxRunReport(
        run_id=selected_run_id,
        started_at=_timestamp(started),
        completed_at=_timestamp(application.now()),
        receipts=receipts,
        active_generation_id=(snapshot.generation.generation_id if snapshot else None),
    )
    application.store.write_inbox_report(selected_run_id, canonical_json_bytes(report))
    return report


class RagiOperations:
    def __init__(self, library_root: Path, database: RagiDatabase) -> None:
        self.root = library_root.expanduser().absolute().resolve()
        self.database = database
        self.database.initialize()

    def health(
        self,
        *,
        now: datetime | None = None,
        ingestion_worker_ready: bool,
        query_worker_ready: bool,
    ) -> OperationsHealthView:
        selected_now = (now or datetime.now(UTC)).astimezone(UTC)
        counts = self.database.operational_counts(now=_timestamp(selected_now))
        integrity = self.database.integrity_ok()
        reasons: list[str] = []
        if not integrity:
            reasons.append("database_integrity_failed")
        if counts.stale_leases:
            reasons.append("stale_worker_lease")
        if not ingestion_worker_ready:
            reasons.append("ingestion_worker_not_ready")
        if not query_worker_ready:
            reasons.append("query_worker_not_ready")
        status: Literal["ready", "busy", "degraded", "unavailable"] = (
            "degraded"
            if reasons
            else ("busy" if counts.queued or counts.active_leases else "ready")
        )
        return OperationsHealthView(
            status=status,
            database_integrity="ok" if integrity else "failed",
            ingestion_worker_ready=ingestion_worker_ready,
            query_worker_ready=query_worker_ready,
            queued_job_count=counts.queued,
            active_lease_count=counts.active_leases,
            stale_lease_count=counts.stale_leases,
            retryable_failure_count=counts.retryable_failures,
            terminal_failure_count=counts.terminal_failures,
            receiving_upload_count=counts.receiving_uploads,
            oldest_queued_seconds=_age(counts.oldest_queued_at, selected_now),
            oldest_receiving_seconds=_age(counts.oldest_receiving_at, selected_now),
            latest_event_id=self.database.latest_event_id(),
            database_bytes=self.database.path.stat().st_size,
            filesystem_free_bytes=shutil.disk_usage(self.root).free,
            reasons=tuple(reasons),
        )

    def backup(self, target: Path) -> Path:
        return self.database.online_backup(target)

    def restore(self, source: Path) -> Path:
        return self.database.restore_online_backup(source)


def _age(timestamp: str | None, now: datetime) -> float | None:
    if timestamp is None:
        return None
    return max(0.0, (now - _parse_time(timestamp)).total_seconds())


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("RAGI operation clock must be timezone aware")
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


__all__ = ["RagiOperations", "process_inbox_through_queue"]
