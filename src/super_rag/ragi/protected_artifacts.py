"""Private authenticated storage for source-bearing semantic payloads."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from uuid import uuid4

from super_rag.semantic.durability import DurableArtifactReference

_ALLOWED_CATEGORIES = frozenset(
    {
        "semantic-outbox",
        "semantic-results",
        "question-execution-results",
    }
)
_MAXIMUM_ARTIFACT_BYTES = 1_000_000_000


class ProtectedArtifactConflictError(RuntimeError):
    """A protected artifact identity is already bound to different bytes."""


class ProtectedArtifactStore:
    """Write private payloads atomically while keeping only identities in SQLite."""

    def __init__(self, library_root: Path) -> None:
        original = library_root.expanduser().absolute()
        if original.exists() and original.is_symlink():
            raise ValueError("RAGI library root cannot be a symbolic link")
        self.library_root = original.resolve()
        self.state_root = self.library_root / "state"

    def write(
        self,
        *,
        category: str,
        artifact_id: str,
        payload: bytes,
        schema_id: str,
    ) -> DurableArtifactReference:
        directory = self._category_directory(category)
        if not artifact_id or len(artifact_id) > 2_000:
            raise ValueError("protected artifact identity is invalid")
        if not schema_id or len(schema_id) > 200:
            raise ValueError("protected artifact schema identity is invalid")
        if len(payload) > _MAXIMUM_ARTIFACT_BYTES:
            raise ValueError("protected artifact exceeds its byte limit")
        name_digest = hashlib.sha256(
            f"ragi-protected-artifact.v1\0{category}\0{artifact_id}".encode()
        ).hexdigest()
        final_path = directory / f"{name_digest}.payload"
        content_digest = _digest_bytes(payload)
        reference = DurableArtifactReference(
            relative_path=final_path.relative_to(self.library_root).as_posix(),
            content_digest=content_digest,
            byte_count=len(payload),
            schema_id=schema_id,
        )
        if final_path.exists() or final_path.is_symlink():
            existing = self._read_path(final_path, maximum_bytes=len(payload) + 1)
            if existing != payload:
                raise ProtectedArtifactConflictError(
                    "protected artifact identity is already bound to different bytes"
                )
            return reference

        temporary = directory / f".{name_digest}.{uuid4().hex}.partial"
        descriptor = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        try:
            view = memoryview(payload)
            while view:
                written = os.write(descriptor, view)
                if written <= 0:
                    raise OSError("protected artifact write made no progress")
                view = view[written:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        try:
            try:
                os.link(temporary, final_path, follow_symlinks=False)
            except FileExistsError:
                existing = self._read_path(final_path, maximum_bytes=len(payload) + 1)
                if existing != payload:
                    raise ProtectedArtifactConflictError(
                        "protected artifact identity is already bound to different bytes"
                    ) from None
            _fsync_directory(directory)
        finally:
            temporary.unlink(missing_ok=True)
        os.chmod(final_path, 0o600, follow_symlinks=False)
        if self._read_path(final_path, maximum_bytes=len(payload) + 1) != payload:
            raise RuntimeError("protected artifact publication verification failed")
        return reference

    def read(self, reference: DurableArtifactReference) -> bytes:
        path = self.resolve(reference)
        payload = self._read_path(path, maximum_bytes=reference.byte_count + 1)
        if len(payload) != reference.byte_count:
            raise ValueError("protected artifact byte count differs")
        if _digest_bytes(payload) != reference.content_digest:
            raise ValueError("protected artifact digest differs")
        return payload

    def delete(self, reference: DurableArtifactReference) -> None:
        path = self.resolve(reference)
        self.read(reference)
        path.unlink()
        _fsync_directory(path.parent)

    def resolve(self, reference: DurableArtifactReference) -> Path:
        relative = Path(reference.relative_path)
        parts = relative.parts
        if len(parts) != 3 or parts[0] != "state" or parts[1] not in _ALLOWED_CATEGORIES:
            raise ValueError("protected artifact reference is outside an allowed category")
        path = self.library_root / relative
        if path.parent.resolve() != (self.state_root / parts[1]).resolve():
            raise ValueError("protected artifact path escapes its category")
        return path

    def garbage_collect_unreferenced(
        self,
        *,
        referenced_relative_paths: frozenset[str],
        older_than_epoch: float,
    ) -> int:
        """Remove only old, regular payloads that no durable record references."""

        removed = 0
        for category in sorted(_ALLOWED_CATEGORIES):
            directory = self._category_directory(category)
            changed = False
            for path in sorted(directory.iterdir(), key=lambda item: item.name):
                relative = path.relative_to(self.library_root).as_posix()
                if relative in referenced_relative_paths:
                    continue
                metadata = path.lstat()
                if (
                    path.is_symlink()
                    or not stat.S_ISREG(metadata.st_mode)
                    or metadata.st_mtime > older_than_epoch
                ):
                    continue
                if not (path.name.endswith(".payload") or path.name.endswith(".partial")):
                    continue
                path.unlink()
                removed += 1
                changed = True
            if changed:
                _fsync_directory(directory)
        return removed

    def _category_directory(self, category: str) -> Path:
        if category not in _ALLOWED_CATEGORIES:
            raise ValueError("protected artifact category is not allowed")
        self.state_root.mkdir(parents=True, exist_ok=True)
        if self.state_root.is_symlink():
            raise ValueError("RAGI state directory cannot be a symbolic link")
        directory = self.state_root / category
        directory.mkdir(mode=0o700, exist_ok=True)
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("protected artifact category cannot be a symbolic link")
        os.chmod(directory, 0o700, follow_symlinks=False)
        return directory

    @staticmethod
    def _read_path(path: Path, *, maximum_bytes: int) -> bytes:
        if path.is_symlink():
            raise ValueError("protected artifact cannot be a symbolic link")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(path, flags)
        except OSError as exc:
            raise ValueError("protected artifact could not be opened safely") from exc
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("protected artifact is not a regular file")
            if before.st_size > maximum_bytes:
                raise ValueError("protected artifact byte count differs")
            chunks: list[bytes] = []
            remaining = maximum_bytes
            while remaining > 0:
                chunk = os.read(descriptor, min(1024 * 1024, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            after = os.fstat(descriptor)
            if (
                before.st_dev,
                before.st_ino,
                before.st_size,
                before.st_mtime_ns,
                before.st_ctime_ns,
            ) != (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
            ):
                raise ValueError("protected artifact changed while it was read")
            return b"".join(chunks)
        finally:
            os.close(descriptor)


def _digest_bytes(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = ["ProtectedArtifactConflictError", "ProtectedArtifactStore"]
