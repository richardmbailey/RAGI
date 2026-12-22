"""Read stored ingestion failures and admit explicit, lineage-preserving recovery attempts."""
from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, Literal

from super_rag.library.contracts import InboxRunReport, IngestReceipt
from super_rag.library.store import ActiveCorpusMetadata, DocumentLibraryStore, _safe_name
from super_rag.ragi.contracts import (
    IngestionOutcome,
    JobKind,
    JobRecord,
    JobState,
    UnprocessedDocumentView,
    UploadRecord,
    UploadState,
)
from super_rag.ragi.database import IdempotencyConflictError, RagiDatabase, StateConflictError
from super_rag.ragi.knowledge_body import KnowledgeBodyBinding
from super_rag.ragi.uploads import _RAW_HASH_PREFIX, UploadAdmission, UploadManager

_TRANSIENT_RECEIPT_ERRORS = frozenset({"TimeoutError", "ConnectionError", "ConnectionResetError", "BrokenPipeError"})
_ACTIVE_STATES = frozenset({JobState.queued, JobState.leased, JobState.running, JobState.retryable_failure})


def _failed(job: JobRecord) -> bool:
    return job.state == JobState.terminal_failure or (
        job.state == JobState.completed and job.ingestion_outcome == IngestionOutcome.quarantined
    )


def _pending(job: JobRecord, now: datetime) -> bool:
    if job.state in {JobState.queued, JobState.retryable_failure}:
        return True
    if job.state not in {JobState.leased, JobState.running}:
        return False
    try:
        expiry = datetime.fromisoformat(job.lease_expires_at or "")
        return expiry.replace(tzinfo=expiry.tzinfo or UTC) > now
    except ValueError:
        return False


@dataclass(frozen=True)
class RecoveryGroup:
    original: UploadRecord
    uploads: tuple[UploadRecord, ...]
    jobs: tuple[JobRecord, ...]
    resolved: bool
    visible: bool
    pending: bool


def recovery_groups(
    database: RagiDatabase, metadata: ActiveCorpusMetadata | None, *,
    now: datetime, active_binding: KnowledgeBodyBinding | None = None,
) -> tuple[RecoveryGroup, ...]:
    allowed = None
    if active_binding is not None:
        with database.connect() as connection:
            allowed = {row[0] for row in connection.execute(
                "SELECT record_id FROM operational_body_bindings WHERE record_kind='upload' AND body_id=? AND legacy_view_only=0",
                (active_binding.body_id,),
            )}
    uploads = {upload.upload_id: upload for upload in database.list_uploads()
               if allowed is None or upload.upload_id in allowed}
    parents = {key: key for key in uploads}
    def root(key: str) -> str:
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key
    def join(left: str, right: str) -> None:
        parents[root(left)] = root(right)
    digests: dict[str, str] = {}
    for upload in uploads.values():
        if upload.raw_digest:
            prior = digests.setdefault(upload.raw_digest, upload.upload_id)
            join(upload.upload_id, prior)
        if upload.recovery_of_upload_id in uploads:
            join(upload.upload_id, upload.recovery_of_upload_id)
    grouped_uploads: dict[str, list[UploadRecord]] = {}
    grouped_jobs: dict[str, list[JobRecord]] = {}
    for upload in uploads.values():
        grouped_uploads.setdefault(root(upload.upload_id), []).append(upload)
    for job in database.list_jobs(kind=JobKind.ingestion):
        if job.upload_id in uploads:
            grouped_jobs.setdefault(root(job.upload_id), []).append(job)
    active = {document.raw_digest for document in metadata.documents} if metadata else set()
    result = []
    for key, members in grouped_uploads.items():
        jobs = grouped_jobs.get(key, [])
        failures = [job for job in jobs if _failed(job)]
        if not failures:
            continue
        original_candidates = [uploads[job.upload_id] for job in failures if job.upload_id is not None]
        original = min(original_candidates, key=lambda item: (item.recovery_of_upload_id is not None, item.received_at, item.upload_id))
        resolved = original.raw_digest in active or any(
            job.state == JobState.completed
            and job.ingestion_outcome in {IngestionOutcome.ingested, IngestionOutcome.duplicate}
            and uploads[job.upload_id].raw_digest in active
            for job in jobs if job.upload_id is not None
        )
        job_uploads = {job.upload_id for job in jobs}
        pending = any(_pending(job, now) for job in jobs) or any(
            item.upload_id not in job_uploads and item.state in {UploadState.receiving, UploadState.validated, UploadState.admitted}
            for item in members
        )
        changed_content = any(item.recovery_of_upload_id and item.raw_digest != original.raw_digest for item in members)
        result.append(RecoveryGroup(
            original=original, uploads=tuple(members), jobs=tuple(jobs), resolved=resolved,
            visible=not resolved and (not pending or changed_content),
            pending=pending,
        ))
    return tuple(sorted(result, key=lambda group: group.original.upload_id))


@contextmanager
def _confined_file(path: Path, root: Path) -> Iterator[BinaryIO]:
    """Open every descendant without following a symbolic link, retaining one descriptor."""
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise ValueError("confined recovery access is unavailable on this host")
    relative = path.relative_to(root)
    if not relative.parts or ".." in relative.parts:
        raise ValueError("unconfined recovery source")
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in relative.parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        descriptor = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("recovery source is not a regular file")
            yield stream
    finally:
        os.close(directory)


class DocumentRecovery:
    def __init__(self, store: DocumentLibraryStore, database: RagiDatabase) -> None:
        self.store = store
        self.database = database

    def receipt(self, job: JobRecord, upload: UploadRecord) -> IngestReceipt | None:
        if job.result_id is None:
            return None
        def matching(receipt: IngestReceipt) -> bool:
            return (receipt.receipt_id == job.result_id and receipt.raw_digest == upload.raw_digest
                    and receipt.status.value == job.ingestion_outcome)
        try:
            path = self.store.receipts / f"{_safe_name(job.result_id)}.json"
            with _confined_file(path, self.store.root) as source:
                receipt = IngestReceipt.model_validate_json(source.read(1_000_001))
            if matching(receipt):
                return receipt
        except (OSError, ValueError):
            pass
        run_id = f"ragi-run:{job.job_id}:{job.attempt_count}"
        try:
            path = self.store.inbox_runs / f"{_safe_name(run_id)}.json"
            with _confined_file(path, self.store.application_root) as source:
                report = InboxRunReport.model_validate_json(source.read(1_000_001))
            if report.run_id == run_id:
                return next((item for item in report.receipts if matching(item)), None)
        except (OSError, ValueError):
            pass
        return None

    def _recorded_reason(self, job: JobRecord, upload: UploadRecord) -> tuple[str, str, bool]:
        receipt = self.receipt(job, upload)
        if receipt is not None and receipt.reason:
            # Parse the producer's stable diagnostic wrapper; do not classify words in paths or prose.
            pieces = receipt.reason.split(":", 2)
            codes: set[str] = set()
            if len(pieces) == 3 and pieces[0] == "reconstruction_failed":
                detail = pieces[2].removeprefix("PDF reconstruction did not complete: ")
                if detail != pieces[2] and " (" in detail and detail.endswith(")"):
                    findings = detail.partition(" (")[2][:-1]
                    codes = {entry.partition(":")[0].strip() for entry in findings.split(";") if ":" in entry}
            for known, code, description in (
                ({"recursive_container", "embedded_files", "embedded_files_structural"}, "recorded_embedded_content", "embedded files or a nested PDF container"),
                ({"javascript_structural", "javascript", "javascript_raw_marker"}, "recorded_javascript", "JavaScript-related content"),
                ({"file_size", "file_size_limit"}, "recorded_file_size_limit", "a file-size limit"),
            ):
                if codes & known:
                    return f"A retained processing record reports {description}. This may reflect an earlier processing policy. Choose a replacement PDF.", code, False
            if len(pieces) == 3 and pieces[1] == "ReconstructionSourceDenialError":
                return "A retained processing record reports a source-admission restriction. This may reflect an earlier processing policy. Choose a replacement PDF.", "recorded_source_denial", False
            pieces = receipt.reason.split(":", 2)
            transient = len(pieces) >= 2 and pieces[0] == "reconstruction_failed" and pieces[1] in _TRANSIENT_RECEIPT_ERRORS
            if transient:
                return "The recorded attempt stopped because of a temporary timeout or connection failure.", "temporary_processing_failure", True
            return "A retained record reports that PDF processing did not complete. Choose a replacement PDF.", "recorded_processing_failure", False
        if job.error_code == "reconstruction_environment_unavailable":
            return "The processing environment was unavailable for this attempt.", job.error_code, True
        return "The detailed failure reason is unavailable in the retained records. Choose a replacement PDF.", "failure_reason_unavailable", False

    def _source_candidates(self, upload: UploadRecord, jobs: tuple[JobRecord, ...]) -> Iterator[Path]:
        if upload.admitted_relative_path:
            yield self.store.application_root / upload.admitted_relative_path
            for job in jobs:
                if job.upload_id == upload.upload_id and job.result_id:
                    yield self.store.quarantine / _safe_name(job.result_id) / _safe_name(Path(upload.admitted_relative_path).name)

    def _source(self, upload: UploadRecord, jobs: tuple[JobRecord, ...]) -> Path | None:
        for path in self._source_candidates(upload, jobs):
            try:
                with _confined_file(path, self.store.application_root) as source:
                    if os.fstat(source.fileno()).st_size == upload.byte_size:
                        return path
            except (OSError, ValueError):
                continue
        return None

    @staticmethod
    def _retry_candidate(group: RecoveryGroup) -> tuple[UploadRecord, tuple[JobRecord, ...]]:
        by_id = {item.upload_id: item for item in group.uploads}
        failures = sorted((job for job in group.jobs if _failed(job)), key=lambda job: (job.updated_at, job.job_id), reverse=True)
        latest = failures[0]
        assert latest.upload_id is not None
        candidate = by_id[latest.upload_id]
        same_content = tuple(job for job in failures if job.upload_id is not None
                             and by_id[job.upload_id].raw_digest == candidate.raw_digest)
        return candidate, same_content

    def view(self, group: RecoveryGroup) -> UnprocessedDocumentView:
        by_id = {item.upload_id: item for item in group.uploads}
        candidate, failures = self._retry_candidate(group)
        reasons = [self._recorded_reason(job, by_id[job.upload_id]) for job in failures if job.upload_id is not None]
        def priority(item: tuple[str, str, bool]) -> int:
            if item[1] in {"recorded_embedded_content", "recorded_javascript"}:
                return 0
            if item[1] in {"recorded_file_size_limit", "recorded_source_denial"}:
                return 1
            if item[1] == "recorded_processing_failure":
                return 2
            return 3 if item[2] else 4
        reason, code, _ = min(reasons, key=priority)
        if candidate.raw_digest != group.original.raw_digest:
            reason = f"Latest replacement ({candidate.original_name}): " + reason
        retry_safe = bool(failures) and all(self._recorded_reason(job, by_id[job.upload_id or ""])[2] for job in failures)
        action_pending = group.pending or any(job.state in _ACTIVE_STATES for job in group.jobs)
        return UnprocessedDocumentView(
            upload_id=group.original.upload_id, original_name=group.original.original_name,
            reason=reason, reason_code=code, retry_available=(not action_pending and retry_safe and self._source(candidate, group.jobs) is not None),
            action_pending=action_pending, last_attempt_at=max([job.updated_at for job in group.jobs] + [item.updated_at for item in group.uploads]),
        )

    def admit(
        self, upload_id: str, manager: UploadManager, *, active_binding: KnowledgeBodyBinding | None,
        idempotency_key: str, replacement: BinaryIO | None = None, original_name: str | None = None,
    ) -> UploadAdmission:
        groups = recovery_groups(self.database, self.store.active_generation_metadata(), now=datetime.now(UTC), active_binding=active_binding)
        group = next((item for item in groups if item.original.upload_id == upload_id), None)
        if group is None:
            raise KeyError(upload_id)
        candidate, _failures = self._retry_candidate(group)
        action: Literal["retry", "replacement"] = "replacement" if replacement is not None else "retry"
        replay = self.database.get_job_by_idempotency(JobKind.ingestion, idempotency_key)
        if replay is not None:
            upload = self.database.get_upload(replay.upload_id or "")
            if upload.recovery_of_upload_id != upload_id or upload.recovery_action != action:
                raise IdempotencyConflictError("recovery request key belongs to another upload")
            if replacement is not None:
                if upload.original_name != (original_name or "document.pdf"):
                    raise IdempotencyConflictError("replacement request key was reused for another filename")
                digest = hashlib.sha256(_RAW_HASH_PREFIX)
                size = 0
                while chunk := replacement.read(manager.chunk_bytes):
                    size += len(chunk)
                    if size > manager.maximum_bytes:
                        raise IdempotencyConflictError("replacement replay exceeds the upload limit")
                    digest.update(chunk)
                if size != upload.byte_size or f"sha256:{digest.hexdigest()}" != upload.raw_digest:
                    raise IdempotencyConflictError("replacement request key was reused for different bytes")
            return UploadAdmission(upload=upload, job=replay)
        if group.resolved or group.pending or any(job.state in _ACTIVE_STATES for job in group.jobs):
            raise StateConflictError("document recovery is already active or resolved")
        preparation = candidate.preparation or manager.bind_preparation("original")
        if replacement is not None:
            return manager.admit_stream(original_name or "document.pdf", replacement, idempotency_key=idempotency_key, recovery_of_upload_id=upload_id, recovery_action=action, preparation=preparation)
        if not self.view(group).retry_available:
            raise StateConflictError("the retained original is not eligible for retry")
        path = self._source(candidate, group.jobs)
        if path is None:
            raise StateConflictError("the retained original is unavailable")
        with _confined_file(path, self.store.application_root) as source:
            digest = hashlib.sha256(_RAW_HASH_PREFIX)
            size = 0
            while chunk := source.read(manager.chunk_bytes):
                size += len(chunk)
                if size > manager.maximum_bytes:
                    raise StateConflictError("retained original exceeds the upload limit")
                digest.update(chunk)
            if size != candidate.byte_size or f"sha256:{digest.hexdigest()}" != candidate.raw_digest:
                raise StateConflictError("retained original differs from its recorded digest")
            source.seek(0)
            return manager.admit_stream(candidate.original_name, source, idempotency_key=idempotency_key,
                                        declared_language=candidate.declared_language, recovery_of_upload_id=upload_id, recovery_action=action, expected_raw_digest=candidate.raw_digest, preparation=preparation)
