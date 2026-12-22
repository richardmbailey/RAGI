"""Typed recoverable recycle-bin boundary with no permanent-delete operation."""

from __future__ import annotations

import ctypes
import os
import stat
import sys
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import canonical_digest


class RecycleBinOutcome(StrEnum):
    committed = "committed"
    refused = "refused"
    unavailable = "unavailable"
    cancelled = "cancelled"
    ambiguous = "ambiguous"


class RecycleBinReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi-recycle-bin-receipt.v1"] = (
        "ragi-recycle-bin-receipt.v1"
    )
    transaction_id: str = Field(min_length=1, max_length=300)
    outcome: RecycleBinOutcome
    source_path_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    source_identity: str = Field(min_length=1, max_length=500)
    submitted_at: str = Field(min_length=1, max_length=100)
    platform: str = Field(min_length=1, max_length=100)
    resulting_path_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    reason_code: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def _outcome_payload_is_closed(self) -> RecycleBinReceipt:
        if self.outcome == RecycleBinOutcome.committed:
            if self.resulting_path_digest is None or self.reason_code is not None:
                raise ValueError("committed recycle-bin receipts require only a result digest")
        elif self.resulting_path_digest is not None or self.reason_code is None:
            raise ValueError("uncommitted recycle-bin receipts require only a reason code")
        return self


class RecycleBinAdapter(Protocol):
    def submit(
        self,
        path: Path,
        *,
        transaction_id: str,
        submitted_at: str,
    ) -> RecycleBinReceipt: ...


class FakeRecycleBinAdapter:
    """Deterministic portable adapter which retains committed targets under a test root."""

    def __init__(
        self,
        recycle_root: Path,
        *,
        outcome: RecycleBinOutcome = RecycleBinOutcome.committed,
    ) -> None:
        self.recycle_root = recycle_root.absolute()
        self.outcome = outcome
        self.calls: list[Path] = []

    def submit(
        self,
        path: Path,
        *,
        transaction_id: str,
        submitted_at: str,
    ) -> RecycleBinReceipt:
        source, identity, source_digest = _validated_source(path)
        self.calls.append(source)
        if self.outcome != RecycleBinOutcome.committed:
            return RecycleBinReceipt(
                transaction_id=transaction_id,
                outcome=self.outcome,
                source_path_digest=source_digest,
                source_identity=identity,
                submitted_at=submitted_at,
                platform="portable-fake",
                reason_code=f"fake_{self.outcome.value}",
            )
        self.recycle_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.recycle_root.is_symlink() or not self.recycle_root.is_dir():
            raise ValueError("fake recycle-bin root is unsafe")
        target = self.recycle_root / f"{transaction_id.replace(':', '_')}--{source.name}"
        if target.exists() or target.is_symlink():
            return RecycleBinReceipt(
                transaction_id=transaction_id,
                outcome=RecycleBinOutcome.refused,
                source_path_digest=source_digest,
                source_identity=identity,
                submitted_at=submitted_at,
                platform="portable-fake",
                reason_code="fake_target_conflict",
            )
        os.replace(source, target)
        _sync_directory(source.parent)
        _sync_directory(target.parent)
        return RecycleBinReceipt(
            transaction_id=transaction_id,
            outcome=RecycleBinOutcome.committed,
            source_path_digest=source_digest,
            source_identity=identity,
            submitted_at=submitted_at,
            platform="portable-fake",
            resulting_path_digest=_path_digest(target),
        )


class _MacOSTrashBackend(Protocol):
    def move_to_trash(self, path: bytes) -> tuple[int, bytes | None]: ...


class _CoreServicesTrashBackend:
    """Call the native macOS File Manager trash API through CoreServices."""

    class _FSRef(ctypes.Structure):
        _fields_ = [("hidden", ctypes.c_uint8 * 80)]

    def __init__(self) -> None:
        framework = ctypes.CDLL(
            "/System/Library/Frameworks/CoreServices.framework/CoreServices"
        )
        self._path_to_ref = framework.FSPathMakeRef
        self._path_to_ref.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(self._FSRef),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self._path_to_ref.restype = ctypes.c_int32
        self._trash = framework.FSMoveObjectToTrashSync
        self._trash.argtypes = [
            ctypes.POINTER(self._FSRef),
            ctypes.POINTER(self._FSRef),
            ctypes.c_uint32,
        ]
        self._trash.restype = ctypes.c_int32
        self._ref_to_path = framework.FSRefMakePath
        self._ref_to_path.argtypes = [
            ctypes.POINTER(self._FSRef),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        self._ref_to_path.restype = ctypes.c_int32

    def move_to_trash(self, path: bytes) -> tuple[int, bytes | None]:
        source = self._FSRef()
        is_directory = ctypes.c_uint8()
        status = int(self._path_to_ref(path, ctypes.byref(source), ctypes.byref(is_directory)))
        if status != 0:
            return status, None
        result = self._FSRef()
        status = int(self._trash(ctypes.byref(source), ctypes.byref(result), 0))
        if status != 0:
            return status, None
        buffer = (ctypes.c_uint8 * 4096)()
        path_status = int(self._ref_to_path(ctypes.byref(result), buffer, len(buffer)))
        if path_status != 0:
            return path_status, None
        return 0, bytes(buffer).split(b"\0", 1)[0]


class MacOSRecycleBinAdapter:
    """Submit a regular file or directory through the native macOS recycle-bin API."""

    def __init__(self, *, backend: _MacOSTrashBackend | None = None) -> None:
        self._backend = backend

    def submit(
        self,
        path: Path,
        *,
        transaction_id: str,
        submitted_at: str,
    ) -> RecycleBinReceipt:
        source, identity, source_digest = _validated_source(path)
        if sys.platform != "darwin" and self._backend is None:
            return RecycleBinReceipt(
                transaction_id=transaction_id,
                outcome=RecycleBinOutcome.unavailable,
                source_path_digest=source_digest,
                source_identity=identity,
                submitted_at=submitted_at,
                platform=sys.platform,
                reason_code="native_macos_trash_unavailable",
            )
        try:
            backend = self._backend or _CoreServicesTrashBackend()
        except (AttributeError, OSError):
            return RecycleBinReceipt(
                transaction_id=transaction_id,
                outcome=RecycleBinOutcome.unavailable,
                source_path_digest=source_digest,
                source_identity=identity,
                submitted_at=submitted_at,
                platform="macos",
                reason_code="native_trash_api_unavailable",
            )
        status, returned = backend.move_to_trash(os.fsencode(source))
        if status != 0:
            if not source.exists():
                return RecycleBinReceipt(
                    transaction_id=transaction_id,
                    outcome=RecycleBinOutcome.ambiguous,
                    source_path_digest=source_digest,
                    source_identity=identity,
                    submitted_at=submitted_at,
                    platform="macos",
                    reason_code="native_trash_status_after_source_moved",
                )
            return RecycleBinReceipt(
                transaction_id=transaction_id,
                outcome=RecycleBinOutcome.refused,
                source_path_digest=source_digest,
                source_identity=identity,
                submitted_at=submitted_at,
                platform="macos",
                reason_code=f"native_trash_status_{status}",
            )
        if returned is None or source.exists():
            return RecycleBinReceipt(
                transaction_id=transaction_id,
                outcome=RecycleBinOutcome.ambiguous,
                source_path_digest=source_digest,
                source_identity=identity,
                submitted_at=submitted_at,
                platform="macos",
                reason_code="native_trash_result_ambiguous",
            )
        result = Path(os.fsdecode(returned))
        if (
            not result.is_absolute()
            or result == source
            or result.is_symlink()
            or not result.exists()
        ):
            return RecycleBinReceipt(
                transaction_id=transaction_id,
                outcome=RecycleBinOutcome.ambiguous,
                source_path_digest=source_digest,
                source_identity=identity,
                submitted_at=submitted_at,
                platform="macos",
                reason_code="native_trash_returned_invalid_location",
            )
        return RecycleBinReceipt(
            transaction_id=transaction_id,
            outcome=RecycleBinOutcome.committed,
            source_path_digest=source_digest,
            source_identity=identity,
            submitted_at=submitted_at,
            platform="macos",
            resulting_path_digest=_path_digest(result),
        )


def _validated_source(path: Path) -> tuple[Path, str, str]:
    source = path.expanduser().absolute()
    if source == Path(source.anchor):
        raise ValueError("filesystem root cannot be submitted to the recycle bin")
    metadata = source.lstat()
    if source.is_symlink() or not (
        stat.S_ISDIR(metadata.st_mode) or stat.S_ISREG(metadata.st_mode)
    ):
        raise ValueError("recycle-bin source must be one regular file or directory")
    identity = source.name
    return source, identity, _path_digest(source)


def _path_digest(path: Path) -> str:
    return canonical_digest({"absolute_path": os.fsencode(path).hex()})


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = [
    "FakeRecycleBinAdapter",
    "MacOSRecycleBinAdapter",
    "RecycleBinAdapter",
    "RecycleBinOutcome",
    "RecycleBinReceipt",
]
