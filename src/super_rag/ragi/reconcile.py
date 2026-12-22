"""Bounded startup repair for uploads, inbox files, leases, and terminal receipts."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from super_rag.library.contracts import (
    InboxRunReport,
    IngestReceipt,
    IngestStatus,
    QuestionRunReport,
)
from super_rag.library.store import DocumentLibraryStore
from super_rag.library.workflow import _receipt_id
from super_rag.ragi.contracts import (
    IngestionOutcome,
    JobKind,
    JobRecord,
    JobState,
    UploadRecord,
    UploadState,
)
from super_rag.ragi.database import INDEX_JOB_KINDS, RagiDatabase
from super_rag.ragi.knowledge_body import KnowledgeBodyStore
from super_rag.ragi.runtime import RagiRuntime
from super_rag.ragi.uploads import UploadManager, inspect_pdf_file
from super_rag.retrieval.contracts import canonical_digest
from super_rag.semantic.durability import DurableQuestionExecutionState

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class ReconciliationReport:
    removed_orphan_staging: int = 0
    abandoned_receiving: int = 0
    resumed_validated: int = 0
    queued_admitted: int = 0
    discovered_inbox: int = 0
    quarantined_direct: int = 0
    recovered_leases: int = 0
    repaired_receipts: int = 0
    terminal_missing_files: int = 0
    indeterminate_external_executions: int = 0
    removed_orphan_semantic_payloads: int = 0
    suppressed_duplicate_index_jobs: int = 0


class RagiReconciler:
    def __init__(
        self,
        library_root: Path,
        database: RagiDatabase,
        upload_manager: UploadManager,
        *,
        now: datetime,
        runtime: RagiRuntime | None = None,
        document_store: DocumentLibraryStore | None = None,
        receiving_ttl: timedelta = timedelta(hours=1),
    ) -> None:
        if now.tzinfo is None:
            raise ValueError("reconciliation time must be timezone aware")
        body_store = KnowledgeBodyStore(library_root)
        active_pointer = body_store.read_active_pointer()
        selected_root = (
            body_store.active_body_root
            if active_pointer is not None
            else body_store.state_root / "uninitialized-body"
        )
        if document_store is not None:
            resolved_store_root = document_store.root.resolve()
            if active_pointer is not None and resolved_store_root != selected_root.resolve():
                raise ValueError("reconciler document store is not the active knowledge body")
            if active_pointer is None and resolved_store_root not in {
                body_store.root,
                selected_root.resolve(),
            }:
                raise ValueError("reconciler document store is outside the selected body layout")
            self.store = document_store
        else:
            self.store = DocumentLibraryStore(selected_root)
        self.store.initialize()
        # Upload admission is deliberately operational state, outside the
        # swappable body.  Keep its inbox and quarantine paths separate from
        # corpus run evidence, which belongs to the selected active body.
        self.operational_store = upload_manager.store
        self.database = database
        self.database.initialize()
        self.upload_manager = upload_manager
        self.runtime = runtime
        self.now = now.astimezone(UTC)
        self.receiving_ttl = receiving_ttl
        self.pending_index_leases: dict[JobKind, list[tuple[datetime, JobRecord]]] = {}

    def run(self) -> ReconciliationReport:
        self.pending_index_leases.clear()
        counters = {field: 0 for field in ReconciliationReport.__dataclass_fields__}
        self._cleanup_orphan_staging(counters)
        self._repair_uploads(counters)
        self._discover_inbox(counters)
        self._repair_jobs(counters)
        if self.runtime is not None:
            self.runtime.recover_chat_memory()
            counters["removed_orphan_semantic_payloads"] = (
                self.runtime.garbage_collect_protected_artifacts()
            )
        return ReconciliationReport(**counters)

    def _cleanup_orphan_staging(self, counters: dict[str, int]) -> None:
        staging_root = self.upload_manager.upload_staging.resolve()
        known = {
            (self.upload_manager.library_root / upload.staging_relative_path).absolute()
            for upload in self.database.list_uploads()
            if upload.staging_relative_path is not None
        }
        cutoff = self.now - self.receiving_ttl
        for path in tuple(sorted(staging_root.iterdir(), key=lambda item: item.name))[:1_000]:
            if path.absolute() in known or path.suffix != ".part":
                continue
            if path.is_dir() and not path.is_symlink():
                continue
            modified = datetime.fromtimestamp(path.lstat().st_mtime, tz=UTC)
            if modified <= cutoff:
                path.unlink()
                counters["removed_orphan_staging"] += 1

    def _repair_uploads(self, counters: dict[str, int]) -> None:
        jobs_by_upload = {
            job.upload_id: job
            for job in self.database.list_jobs(kind=JobKind.ingestion)
            if job.upload_id is not None
        }
        for upload in self.database.list_uploads():
            if upload.state == UploadState.receiving:
                if _parse_time(upload.updated_at) + self.receiving_ttl <= self.now:
                    self._remove_private_staging(upload)
                    self._abandon(upload, "receiving_upload_expired")
                    counters["abandoned_receiving"] += 1
            elif upload.state == UploadState.validated:
                try:
                    self.upload_manager.finish_validated_upload(upload)
                except FileNotFoundError:
                    self._abandon(upload, "validated_upload_missing")
                except ValueError:
                    self._quarantine_staging(upload)
                    self._abandon(upload, "validated_upload_changed")
                else:
                    counters["resumed_validated"] += 1
            elif upload.state == UploadState.admitted and upload.upload_id not in jobs_by_upload:
                path = self._admitted_path(upload)
                if path is not None and path.is_file() and not path.is_symlink():
                    self.upload_manager.queue_admitted_upload(upload)
                    counters["queued_admitted"] += 1

    def _discover_inbox(self, counters: dict[str, int]) -> None:
        known = {
            upload.admitted_relative_path
            for upload in self.database.list_uploads()
            if upload.admitted_relative_path is not None
        }
        for source in self.operational_store.inbox_pdfs():
            relative = source.relative_to(self.upload_manager.library_root).as_posix()
            if relative in known:
                continue
            if source.is_symlink() or not source.is_file():
                self._abandon_direct_source(source, reason="direct_drop_unsafe")
                counters["quarantined_direct"] += 1
                continue
            try:
                byte_size, raw_digest = inspect_pdf_file(
                    source,
                    maximum_bytes=self.upload_manager.maximum_bytes,
                )
            except ValueError:
                self._abandon_direct_source(source, reason="direct_drop_invalid_pdf")
                counters["quarantined_direct"] += 1
                continue
            stat = source.stat()
            discovery = canonical_digest(
                {
                    "raw_digest": raw_digest,
                    "name": source.name,
                    "device": stat.st_dev,
                    "inode": stat.st_ino,
                }
            ).removeprefix("sha256:")[:40]
            timestamp = _timestamp(datetime.fromtimestamp(stat.st_mtime, tz=UTC))
            upload = UploadRecord(
                preparation=self.upload_manager.bind_preparation(),
                upload_id=f"upload:direct:{discovery}",
                original_name=source.name,
                byte_size=byte_size,
                state=UploadState.admitted,
                received_at=timestamp,
                updated_at=_timestamp(self.now),
                admitted_relative_path=relative,
                raw_digest=raw_digest,
                idempotency_key=f"direct-drop:{discovery}",
            )
            self.database.create_upload(upload)
            self.upload_manager.queue_admitted_upload(upload)
            counters["discovered_inbox"] += 1

    def _abandon_direct_source(self, source: Path, *, reason: str) -> None:
        stat = source.lstat()
        identity = canonical_digest(
            {
                "reason": reason,
                "name": source.name,
                "device": stat.st_dev,
                "inode": stat.st_ino,
            }
        ).removeprefix("sha256:")[:40]
        upload_id = f"upload:direct-rejected:{identity}"
        directory = self.operational_store.quarantine / _safe_name(upload_id)
        directory.mkdir(parents=True, exist_ok=False)
        os.replace(source, directory / _safe_name(source.name))
        timestamp = _timestamp(self.now)
        self.database.create_upload(
            UploadRecord(
                upload_id=upload_id,
                original_name=source.name,
                byte_size=max(stat.st_size, 0),
                state=UploadState.abandoned,
                received_at=timestamp,
                updated_at=timestamp,
                reason_code=reason,
            )
        )

    def _repair_jobs(self, counters: dict[str, int]) -> None:
        reports = self._ingestion_reports()
        for job in self.database.list_jobs(kind=JobKind.ingestion):
            if job.state in {JobState.completed, JobState.terminal_failure}:
                continue
            report = reports.get(_run_id(job)) if job.attempt_count else None
            if report is not None and len(report.receipts) == 1 and job.state == JobState.running:
                receipt = report.receipts[0]
                completed = JobRecord.model_validate(
                    job.model_copy(
                        update={
                            "state": JobState.completed,
                            "updated_at": report.completed_at,
                            "lease_owner": None,
                            "lease_expires_at": None,
                            "ingestion_outcome": IngestionOutcome(receipt.status.value),
                            "result_id": receipt.receipt_id,
                        }
                    ).model_dump()
                )
                self.database.replace_job(
                    completed,
                    expected_state=JobState.running,
                    event_type="repaired_from_receipt",
                )
                counters["repaired_receipts"] += 1
                continue
            upload = self.database.get_upload(job.upload_id or "")
            durable_receipt = None
            if job.state == JobState.running:
                durable_receipt = self._ingestion_receipt_for_raw_digest(upload.raw_digest)
            elif job.state == JobState.retryable_failure:
                durable_receipt = self._published_receipt_for_failed_attempt(job, upload)
            if (
                durable_receipt is not None
                and durable_receipt.status in {IngestStatus.ingested, IngestStatus.duplicate}
                and upload.raw_digest is not None
                and self.store.contains_raw_digest(upload.raw_digest)
            ):
                completed = JobRecord.model_validate(
                    job.model_copy(
                        update={
                            "state": JobState.completed,
                            "updated_at": _timestamp(self.now),
                            "lease_owner": None,
                            "lease_expires_at": None,
                            "ingestion_outcome": IngestionOutcome(
                                durable_receipt.status.value
                            ),
                            "result_id": durable_receipt.receipt_id,
                            "error_code": None,
                            "retryable": False,
                        }
                    ).model_dump()
                )
                self.database.replace_job(
                    completed,
                    expected_state=job.state,
                    event_type="repaired_from_durable_receipt",
                    recovered_ingestion_receipt=durable_receipt,
                )
                counters["repaired_receipts"] += 1
                continue
            source = self._admitted_path(upload)
            if source is None or not source.exists() or source.is_symlink():
                failed = JobRecord.model_validate(
                    job.model_copy(
                        update={
                            "state": JobState.terminal_failure,
                            "updated_at": _timestamp(self.now),
                            "lease_owner": None,
                            "lease_expires_at": None,
                            "error_code": "admitted_source_missing",
                            "retryable": False,
                        }
                    ).model_dump()
                )
                self.database.replace_job(
                    failed,
                    expected_state=job.state,
                    event_type="terminal_failure",
                    safe_message="The admitted PDF is missing and no terminal receipt exists.",
                )
                counters["terminal_missing_files"] += 1
                continue
            if (
                job.state in {JobState.leased, JobState.running}
                and job.lease_expires_at is not None
                and _parse_time(job.lease_expires_at) <= self.now
            ):
                retryable = JobRecord.model_validate(
                    job.model_copy(
                        update={
                            "state": JobState.retryable_failure,
                            "updated_at": _timestamp(self.now),
                            "lease_owner": None,
                            "lease_expires_at": None,
                            "error_code": "lease_expired",
                            "retryable": True,
                        }
                    ).model_dump()
                )
                self.database.replace_job(
                    retryable,
                    expected_state=job.state,
                    event_type="lease_expired",
                    safe_message="The previous worker stopped before completing this attempt.",
                )
                self.database.requeue_retryable_job(job.job_id, now=_timestamp(self.now))
                counters["recovered_leases"] += 1
            elif job.state == JobState.retryable_failure:
                if job.attempt_count >= 3:
                    terminal = JobRecord.model_validate(
                        job.model_copy(
                            update={
                                "state": JobState.terminal_failure,
                                "updated_at": _timestamp(self.now),
                                "error_code": "retry_limit_exhausted",
                                "retryable": False,
                            }
                        ).model_dump()
                    )
                    self.database.replace_job(
                        terminal,
                        expected_state=JobState.retryable_failure,
                        event_type="terminal_failure",
                    )
                else:
                    self.database.requeue_retryable_job(
                        job.job_id,
                        now=_timestamp(self.now),
                    )
                    counters["recovered_leases"] += 1
        for kind in INDEX_JOB_KINDS:
            active_jobs = [
                job
                for job in self.database.list_jobs(kind=kind)
                if job.state in {JobState.queued, JobState.leased, JobState.running}
            ]
            jobs_by_subject: dict[tuple[str, str], list[JobRecord]] = {}
            for job in active_jobs:
                if job.generation_id is None or job.component_profile_digest is None:
                    continue
                jobs_by_subject.setdefault(
                    (job.generation_id, job.component_profile_digest), []
                ).append(job)
            for subject_jobs in jobs_by_subject.values():
                if len(subject_jobs) < 2:
                    continue
                ordered_jobs = sorted(
                    subject_jobs,
                    key=lambda item: (item.created_at, item.job_id),
                )
                for duplicate in ordered_jobs[1:]:
                    terminal = JobRecord.model_validate(
                        duplicate.model_copy(
                            update={
                                "state": JobState.terminal_failure,
                                "updated_at": _timestamp(self.now),
                                "lease_owner": None,
                                "lease_expires_at": None,
                                "error_code": "duplicate_index_job_superseded",
                                "retryable": False,
                            }
                        ).model_dump()
                    )
                    self.database.replace_job(
                        terminal,
                        expected_state=duplicate.state,
                        event_type="duplicate_suppressed",
                        safe_message=(
                            "A duplicate active index job was superseded during "
                            "restart reconciliation."
                        ),
                    )
                    counters["suppressed_duplicate_index_jobs"] += 1
            for job in self.database.list_jobs(kind=kind):
                if job.state in {JobState.completed, JobState.terminal_failure}:
                    continue
                if self.database.has_job_event(job.job_id, "cancellation_requested"):
                    cancelled = JobRecord.model_validate(
                        job.model_copy(
                            update={
                                "state": JobState.terminal_failure,
                                "updated_at": _timestamp(self.now),
                                "lease_owner": None,
                                "lease_expires_at": None,
                                "error_code": "cancelled",
                                "retryable": False,
                            }
                        ).model_dump()
                    )
                    self.database.replace_job(
                        cancelled,
                        expected_state=job.state,
                        event_type="cancelled",
                        safe_message="The index job was cancelled before restart recovery.",
                    )
                    continue
                if job.state in {JobState.leased, JobState.running} and job.lease_expires_at:
                    expiry = _parse_time(job.lease_expires_at)
                    if expiry > self.now:
                        self.pending_index_leases.setdefault(kind, []).append((expiry, job))
                    elif self.database.recover_expired_index_lease(job, now=_timestamp(self.now)):
                        counters["recovered_leases"] += 1
                elif job.state == JobState.retryable_failure:
                    if job.attempt_count >= 3:
                        terminal = JobRecord.model_validate(
                            job.model_copy(
                                update={
                                    "state": JobState.terminal_failure,
                                    "updated_at": _timestamp(self.now),
                                    "error_code": "retry_limit_exhausted",
                                    "retryable": False,
                                }
                            ).model_dump()
                        )
                        self.database.replace_job(
                            terminal,
                            expected_state=JobState.retryable_failure,
                            event_type="terminal_failure",
                        )
                    else:
                        self.database.requeue_retryable_job(
                            job.job_id,
                            now=_timestamp(self.now),
                        )
                        counters["recovered_leases"] += 1
        if self.runtime is not None:
            self.runtime.invocation_ledger.recover_running_invocations(
                occurred_at=_timestamp(self.now),
            )
            question_reports = self._question_reports()
            for job in self.database.list_jobs(kind=JobKind.chat):
                if job.state == JobState.completed:
                    self.runtime.complete_durable_chat_publication(job)
                    continue
                if job.state == JobState.terminal_failure:
                    self.runtime.retire_source_failure(job)
                    continue
                if self.database.has_job_event(job.job_id, "cancellation_requested"):
                    self.runtime.complete_cancelled_chat_after_restart(job)
                    continue
                durable_execution = self.runtime.invocation_ledger.question_execution_for_job(
                    job.job_id
                )
                durable_execution_state = (
                    durable_execution.state
                    if durable_execution is not None
                    else self.runtime.invocation_ledger.question_execution_state_for_job(job.job_id)
                )
                chat_report = question_reports.get(_run_id(job)) if job.attempt_count else None
                if (
                    durable_execution is None
                    and chat_report is not None
                    and job.state == JobState.running
                ):
                    repaired = self.runtime.complete_chat_from_report(
                        job,
                        chat_report,
                        event_type="repaired_legacy_from_receipt",
                    )
                    self.runtime.complete_durable_chat_publication(repaired)
                    counters["repaired_receipts"] += 1
                    continue
                if (
                    durable_execution_state
                    == DurableQuestionExecutionState.external_execution_indeterminate
                ):
                    self.runtime.complete_indeterminate_chat(
                        job,
                        event_type="recovered_external_execution_indeterminate",
                    )
                    counters["indeterminate_external_executions"] += 1
                    continue
                if self.runtime.recover_saved_chat_publication(job) is not None:
                    counters["repaired_receipts"] += 1
                    continue
                if chat_report is not None and job.state == JobState.running:
                    self.runtime.prepare_durable_chat_publication(job, chat_report)
                    repaired = self.runtime.complete_chat_from_report(
                        job,
                        chat_report,
                        event_type="repaired_from_receipt",
                    )
                    self.runtime.complete_durable_chat_publication(repaired)
                    counters["repaired_receipts"] += 1
                elif (
                    job.state in {JobState.leased, JobState.running}
                    and job.lease_expires_at is not None
                    and _parse_time(job.lease_expires_at) <= self.now
                ):
                    retryable = JobRecord.model_validate(
                        job.model_copy(
                            update={
                                "state": JobState.retryable_failure,
                                "updated_at": _timestamp(self.now),
                                "lease_owner": None,
                                "lease_expires_at": None,
                                "error_code": "lease_expired",
                                "retryable": True,
                            }
                        ).model_dump()
                    )
                    self.database.replace_job(
                        retryable,
                        expected_state=job.state,
                        event_type="lease_expired",
                    )
                    self.database.requeue_retryable_job(
                        job.job_id,
                        now=_timestamp(self.now),
                    )
                    counters["recovered_leases"] += 1
                elif job.state == JobState.retryable_failure:
                    if job.attempt_count < 3:
                        self.database.requeue_retryable_job(
                            job.job_id,
                            now=_timestamp(self.now),
                        )
                        counters["recovered_leases"] += 1

    def _ingestion_reports(self) -> dict[str, InboxRunReport]:
        reports: dict[str, InboxRunReport] = {}
        for path in self.store.inbox_runs.glob("*.json"):
            try:
                report = InboxRunReport.model_validate_json(path.read_bytes())
            except (OSError, ValueError):
                continue
            reports[report.run_id] = report
        return reports

    def _published_receipt_for_failed_attempt(
        self, job: JobRecord, upload: UploadRecord,
    ) -> IngestReceipt | None:
        if not upload.raw_digest or not job.attempt_count:
            return None
        source = self._admitted_path(upload)
        if source is None or source.exists() or source.is_symlink():
            return None
        prefix = f"{_run_id(job)}:0:{upload.original_name}"
        receipt_id = _receipt_id(prefix, upload.raw_digest, IngestStatus.ingested)
        try:
            receipt = self.store.read_receipt(receipt_id)
            if (
                receipt.receipt_id != receipt_id
                or receipt.status != IngestStatus.ingested
                or receipt.source_name != upload.original_name
                or receipt.declared_language != upload.declared_language
                or receipt.raw_digest != upload.raw_digest
                or not receipt.archived_relative_path
            ):
                return None
            archive = self.store.root / receipt.archived_relative_path
            expected_dir = self.store.originals / "accepted" / upload.raw_digest.removeprefix("sha256:")
            if archive.parent != expected_dir or archive.resolve(strict=True) != archive:
                return None
            size, observed = inspect_pdf_file(archive, maximum_bytes=self.upload_manager.maximum_bytes)
            if size != upload.byte_size or observed != upload.raw_digest:
                return None
        except (ValueError, OSError):
            return None
        corpus = self.store.active_generation_metadata()
        if corpus is None or not any(
            document.document_id == receipt.document_id and document.raw_digest == receipt.raw_digest
            for document in corpus.documents
        ):
            return None
        return receipt

    def _ingestion_receipt_for_raw_digest(
        self,
        raw_digest: str | None,
    ) -> IngestReceipt | None:
        if raw_digest is None:
            return None
        matches: list[IngestReceipt] = []
        for path in self.store.receipts.glob("*.json"):
            try:
                receipt = IngestReceipt.model_validate_json(path.read_bytes())
            except (OSError, ValueError):
                continue
            if receipt.raw_digest == raw_digest:
                matches.append(receipt)
        if not matches:
            return None
        return max(
            matches,
            key=lambda item: (
                item.status.value == "ingested",
                item.processed_at,
                item.receipt_id,
            ),
        )

    def _question_reports(self) -> dict[str, QuestionRunReport]:
        reports: dict[str, QuestionRunReport] = {}
        for path in self.store.question_runs.glob("*.json"):
            try:
                report = QuestionRunReport.model_validate_json(path.read_bytes())
            except (OSError, ValueError):
                continue
            reports[report.run_id] = report
        return reports

    def _remove_private_staging(self, upload: UploadRecord) -> None:
        if upload.staging_relative_path is None:
            return
        path = self.upload_manager.library_root / upload.staging_relative_path
        if path.parent.resolve() != self.upload_manager.upload_staging.resolve():
            raise ValueError("receiving upload staging path escaped its private directory")
        if path.is_symlink():
            raise ValueError("receiving upload staging file cannot be a symbolic link")
        path.unlink(missing_ok=True)

    def _quarantine_staging(self, upload: UploadRecord) -> None:
        if upload.staging_relative_path is None:
            return
        source = self.upload_manager.library_root / upload.staging_relative_path
        if not source.exists() or source.is_symlink():
            return
        directory = self.operational_store.quarantine / _safe_name(
            f"upload-recovery:{upload.upload_id}"
        )
        directory.mkdir(parents=True, exist_ok=True)
        os.replace(source, directory / "changed-upload.part")

    def _abandon(self, upload: UploadRecord, reason: str) -> None:
        abandoned = UploadRecord.model_validate(
            upload.model_copy(
                update={
                    "state": UploadState.abandoned,
                    "updated_at": _timestamp(self.now),
                    "staging_relative_path": None,
                    "reason_code": reason,
                }
            ).model_dump()
        )
        self.database.replace_upload(abandoned, expected_state=upload.state)

    def _admitted_path(self, upload: UploadRecord) -> Path | None:
        if upload.admitted_relative_path is None:
            return None
        path = self.upload_manager.library_root / upload.admitted_relative_path
        if path.parent.resolve() != self.operational_store.inbox.resolve():
            raise ValueError("admitted upload path escaped the raw inbox")
        return path


def _run_id(job: JobRecord) -> str:
    return f"ragi-run:{job.job_id}:{job.attempt_count}"


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("stored RAGI timestamps must be timezone aware")
    return parsed.astimezone(UTC)


def _timestamp(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _safe_name(value: str) -> str:
    return _SAFE.sub("-", value).strip("-.")


__all__ = ["RagiReconciler", "ReconciliationReport"]
