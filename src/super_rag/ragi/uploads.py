"""Crash-conscious streaming admission from a browser into the raw PDF inbox."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, Literal
from uuid import uuid4

from super_rag.ingestion.components import (
    RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE,
    ReconstructionRegistryProfile,
)
from super_rag.ingestion.contracts import ReconstructionLimits
from super_rag.ingestion.preparation import (
    DEFAULT_MARKER_POLICY,
    PdfExtractor,
    PdfPreparationPolicy,
    bind_pdf_preparation,
)
from super_rag.library.store import DocumentLibraryStore
from super_rag.ragi.contracts import JobKind, JobRecord, JobState, UploadRecord, UploadState
from super_rag.ragi.database import IdempotencyConflictError, RagiDatabase

_RAW_HASH_PREFIX = b"super-rag-content-v1\0raw_bytes\0raw-bytes.v1\0"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class UploadAdmission:
    upload: UploadRecord
    job: JobRecord


class UploadRejectedError(ValueError):
    def __init__(self, upload: UploadRecord) -> None:
        self.upload = upload
        super().__init__(upload.reason_code or "upload_rejected")


class _UploadValidationError(ValueError):
    def __init__(self, reason_code: str) -> None:
        self.reason_code = reason_code
        super().__init__(reason_code)


class UploadManager:
    def __init__(
        self,
        library_root: Path,
        database: RagiDatabase,
        *,
        default_extractor: PdfExtractor = "original",
        marker_policy: Path = DEFAULT_MARKER_POLICY,
        registry_profile: ReconstructionRegistryProfile = "reference.v1",
        reconstruction_limits: ReconstructionLimits | None = None,
        allow_http_link_annotations: bool = True,
        native_layout_cross_check: bool = True,
        marker_original_fallback: bool = False,
        maximum_bytes: int = 250 * 1024 * 1024,
        chunk_bytes: int = 1024 * 1024,
        now: Callable[[], datetime] | None = None,
        identity: Callable[[], str] | None = None,
    ) -> None:
        if maximum_bytes < 5:
            raise ValueError("maximum upload size must permit a PDF signature")
        if chunk_bytes < 1:
            raise ValueError("upload chunk size must be positive")
        self.store = DocumentLibraryStore(library_root)
        for operational_path in (self.store.inbox, self.store.scratch):
            operational_path.mkdir(parents=True, exist_ok=True)
            if operational_path.is_symlink() or not operational_path.is_dir():
                raise ValueError("upload operational directory is unsafe")
        self.library_root = self.store.root
        self.database = database
        self.database.initialize()
        self.default_extractor = default_extractor
        self.marker_policy = marker_policy
        self.registry_profile = registry_profile
        self.reconstruction_limits = reconstruction_limits
        self.allow_http_link_annotations = allow_http_link_annotations
        self.native_layout_cross_check = native_layout_cross_check
        self.marker_original_fallback = marker_original_fallback
        self.maximum_bytes = maximum_bytes
        self.chunk_bytes = chunk_bytes
        self.now = now or (lambda: datetime.now(UTC))
        self.identity = identity or (lambda: uuid4().hex)
        self.upload_staging = self.store.scratch / "uploads"
        self.upload_staging.mkdir(mode=0o700, exist_ok=True)
        if self.upload_staging.is_symlink():
            raise ValueError("upload staging directory cannot be a symbolic link")

    def bind_preparation(self, extractor: PdfExtractor | None = None) -> PdfPreparationPolicy:
        extractor = extractor or self.default_extractor
        return bind_pdf_preparation(
            extractor,
            marker_policy=self.marker_policy,
            registry_profile=(
                RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE
                if extractor == "marker"
                else self.registry_profile
            ),
            limits=self.reconstruction_limits,
            allow_http_link_annotations=self.allow_http_link_annotations,
            native_layout_cross_check=self.native_layout_cross_check,
            marker_original_fallback=(extractor == "marker" and self.marker_original_fallback),
        )

    def admit_stream(
        self,
        original_name: str,
        stream: BinaryIO,
        *,
        idempotency_key: str,
        declared_language: str | None = None,
        recovery_of_upload_id: str | None = None,
        recovery_action: Literal["retry", "replacement"] | None = None,
        expected_raw_digest: str | None = None,
        extractor: PdfExtractor | None = None,
        preparation: PdfPreparationPolicy | None = None,
    ) -> UploadAdmission:
        display_name = _display_name(original_name)
        replay = self.database.get_job_by_idempotency(JobKind.ingestion, idempotency_key)
        if replay is not None:
            assert replay.upload_id is not None
            upload = self.database.get_upload(replay.upload_id)
            if (
                (
                    extractor is not None
                    and extractor
                    != (upload.preparation.extractor if upload.preparation else "original")
                )
                or (preparation is not None and upload.preparation != preparation)
                or upload.original_name != display_name
                or upload.declared_language != declared_language
                or upload.recovery_of_upload_id != recovery_of_upload_id
                or upload.recovery_action != recovery_action
                or (expected_raw_digest is not None and upload.raw_digest != expected_raw_digest)
            ):
                raise IdempotencyConflictError(
                    "upload idempotency key was reused for a different filename"
                )
            return UploadAdmission(
                upload=upload,
                job=replay,
            )

        if preparation is not None and extractor is not None and preparation.extractor != extractor:
            raise ValueError("explicit extractor differs from retained preparation")
        preparation = preparation or self.bind_preparation(extractor)
        token = _identity_token(self.identity())
        upload_id = f"upload:{token}"
        relative_staging = Path(".scratch") / "uploads" / f"{token}.part"
        staging = self.library_root / relative_staging
        timestamp = _timestamp(self.now())
        receiving = UploadRecord(
            preparation=preparation,
            upload_id=upload_id,
            original_name=display_name,
            byte_size=0,
            state=UploadState.receiving,
            received_at=timestamp,
            updated_at=timestamp,
            staging_relative_path=relative_staging.as_posix(),
            idempotency_key=idempotency_key,
            declared_language=declared_language,
            recovery_of_upload_id=recovery_of_upload_id,
            recovery_action=recovery_action,
        )
        self.database.create_upload(receiving)

        try:
            byte_size, raw_digest = self._write_validated_stream(stream, staging)
            if expected_raw_digest is not None and raw_digest != expected_raw_digest:
                raise _UploadValidationError("recovery_original_changed")
        except _UploadValidationError as exc:
            staging.unlink(missing_ok=True)
            abandoned = receiving.model_copy(
                update={
                    "state": UploadState.abandoned,
                    "updated_at": _timestamp(self.now()),
                    "staging_relative_path": None,
                    "reason_code": exc.reason_code,
                }
            )
            abandoned = UploadRecord.model_validate(abandoned.model_dump())
            self.database.replace_upload(abandoned, expected_state=UploadState.receiving)
            raise UploadRejectedError(abandoned) from exc
        except OSError:
            staging.unlink(missing_ok=True)
            abandoned = UploadRecord.model_validate(
                receiving.model_copy(
                    update={
                        "state": UploadState.abandoned,
                        "updated_at": _timestamp(self.now()),
                        "staging_relative_path": None,
                        "reason_code": "local_storage_unavailable",
                    }
                ).model_dump()
            )
            try:
                self.database.replace_upload(
                    abandoned,
                    expected_state=UploadState.receiving,
                )
            except OSError:
                pass
            raise

        validated = UploadRecord.model_validate(
            receiving.model_copy(
                update={
                    "state": UploadState.validated,
                    "byte_size": byte_size,
                    "raw_digest": raw_digest,
                    "updated_at": _timestamp(self.now()),
                }
            ).model_dump()
        )
        self.database.replace_upload(validated, expected_state=UploadState.receiving)

        return self.finish_validated_upload(validated)

    def finish_validated_upload(self, validated: UploadRecord) -> UploadAdmission:
        if validated.state != UploadState.validated or validated.staging_relative_path is None:
            raise ValueError("only a validated staged upload can be admitted")
        token = validated.upload_id.removeprefix("upload:")
        staging = self.library_root / validated.staging_relative_path
        if staging.parent.resolve() != self.upload_staging.resolve() or staging.is_symlink():
            raise ValueError("validated upload staging path escaped its private directory")
        target_name = f"{token}--{_safe_storage_name(validated.original_name)}"
        target = self.store.inbox / target_name
        if staging.exists():
            size, digest = inspect_pdf_file(staging, maximum_bytes=self.maximum_bytes)
            if size != validated.byte_size or digest != validated.raw_digest:
                raise ValueError("validated staged upload no longer matches its record")
            if target.exists() or target.is_symlink():
                raise RuntimeError("generated upload target already exists")
            os.replace(staging, target)
            _sync_directory(self.store.inbox)
        elif target.exists() and not target.is_symlink():
            size, digest = inspect_pdf_file(target, maximum_bytes=self.maximum_bytes)
            if size != validated.byte_size or digest != validated.raw_digest:
                raise ValueError("admitted inbox file no longer matches its validated record")
        else:
            raise FileNotFoundError("validated upload has no staged or admitted PDF")
        admitted = UploadRecord.model_validate(
            validated.model_copy(
                update={
                    "state": UploadState.admitted,
                    "updated_at": _timestamp(self.now()),
                    "staging_relative_path": None,
                    "admitted_relative_path": target.relative_to(self.library_root).as_posix(),
                }
            ).model_dump()
        )
        self.database.replace_upload(admitted, expected_state=UploadState.validated)
        return UploadAdmission(upload=admitted, job=self.queue_admitted_upload(admitted))

    def queue_admitted_upload(self, admitted: UploadRecord) -> JobRecord:
        if admitted.state != UploadState.admitted:
            raise ValueError("only admitted uploads can enter the ingestion queue")
        token = admitted.upload_id.removeprefix("upload:")
        return self.database.create_job(
            JobRecord(
                job_id=f"job:ingestion:{token}",
                kind=JobKind.ingestion,
                state=JobState.queued,
                created_at=admitted.updated_at,
                updated_at=admitted.updated_at,
                attempt_count=0,
                upload_id=admitted.upload_id,
                idempotency_key=(
                    admitted.idempotency_key or f"reconciled-upload:{admitted.upload_id}"
                ),
            )
        )

    def _write_validated_stream(self, stream: BinaryIO, staging: Path) -> tuple[int, str]:
        digest = hashlib.sha256(_RAW_HASH_PREFIX)
        byte_size = 0
        signature = bytearray()
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(staging, flags, 0o600)
        try:
            while True:
                chunk = stream.read(self.chunk_bytes)
                if not chunk:
                    break
                if not isinstance(chunk, bytes):
                    raise TypeError("upload stream must return bytes")
                byte_size += len(chunk)
                if byte_size > self.maximum_bytes:
                    raise _UploadValidationError("upload_too_large")
                if len(signature) < 5:
                    signature.extend(chunk[: 5 - len(signature)])
                digest.update(chunk)
                view = memoryview(chunk)
                while view:
                    written = os.write(descriptor, view)
                    view = view[written:]
            if byte_size == 0:
                raise _UploadValidationError("empty_upload")
            if bytes(signature) != b"%PDF-":
                raise _UploadValidationError("invalid_pdf_magic")
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return byte_size, f"sha256:{digest.hexdigest()}"


def _display_name(value: str) -> str:
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise ValueError("upload filename cannot contain control characters")
    selected = value.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not selected or len(selected) > 500 or Path(selected).suffix.casefold() != ".pdf":
        raise ValueError("upload requires a PDF filename")
    return selected


def _identity_token(value: str) -> str:
    token = _SAFE_NAME.sub("-", value).strip("-.")
    if not token or len(token) > 120:
        raise ValueError("upload identity generator returned an unsafe value")
    return token


def _safe_storage_name(value: str) -> str:
    stem = _SAFE_NAME.sub("-", value).strip("-.")
    return (stem or "document.pdf")[:180]


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("upload clock must return timezone-aware values")
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def inspect_pdf_file(path: Path, *, maximum_bytes: int) -> tuple[int, str]:
    original = path.absolute()
    if original.is_symlink() or not original.is_file():
        raise ValueError("PDF input must be a regular non-symbolic-link file")
    digest = hashlib.sha256(_RAW_HASH_PREFIX)
    size = 0
    signature = bytearray()
    with original.open("rb") as source:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > maximum_bytes:
                raise ValueError("upload_too_large")
            if len(signature) < 5:
                signature.extend(chunk[: 5 - len(signature)])
            digest.update(chunk)
    if not size:
        raise ValueError("empty_upload")
    if bytes(signature) != b"%PDF-":
        raise ValueError("invalid_pdf_magic")
    return size, f"sha256:{digest.hexdigest()}"


__all__ = [
    "UploadAdmission",
    "UploadManager",
    "UploadRejectedError",
    "inspect_pdf_file",
]
