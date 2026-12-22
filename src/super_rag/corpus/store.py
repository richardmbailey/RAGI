"""Verified content-addressed stores and atomic mutable-state backends."""

from __future__ import annotations

import fcntl
import hashlib
import os
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Protocol

from super_rag.corpus.canonical import ContentHash, HashDomain, hash_content, verify_content


class ArtifactNotFoundError(FileNotFoundError):
    """Raised when an immutable blob is absent."""


class ArtifactIntegrityError(ValueError):
    """Raised when stored bytes do not match their content identity."""


class ArtifactStore(Protocol):
    def put(
        self,
        payload: bytes,
        *,
        domain: HashDomain,
        canonicalization_version: str,
    ) -> ContentHash: ...

    def get(self, identity: ContentHash) -> bytes: ...

    def exists(self, identity: ContentHash) -> bool: ...


class AtomicStateBackend(Protocol):
    def get(self, key: str) -> bytes | None: ...

    def put_if_absent(self, key: str, value: bytes) -> bool: ...

    def compare_and_swap(
        self,
        key: str,
        expected: bytes | None,
        value: bytes,
    ) -> bool: ...

    def list_keys(self, prefix: str = "") -> list[str]: ...


class LocalArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        if self.root == Path(self.root.anchor):
            raise ValueError("artifact-store root cannot be a filesystem root")
        self.blob_root = self.root / "blobs/sha256"
        self.blob_root.mkdir(parents=True, exist_ok=True)

    def put(
        self,
        payload: bytes,
        *,
        domain: HashDomain,
        canonicalization_version: str,
    ) -> ContentHash:
        identity = hash_content(
            payload,
            domain=domain,
            canonicalization_version=canonicalization_version,
        )
        destination = self.path_for(identity)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            self._verified_read(destination, identity)
            return identity
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=".blob-",
            dir=destination.parent,
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(file_descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary_path, destination)
                _fsync_directory(destination.parent)
            except FileExistsError:
                self._verified_read(destination, identity)
        finally:
            temporary_path.unlink(missing_ok=True)
        return identity

    def get(self, identity: ContentHash) -> bytes:
        path = self.path_for(identity)
        if not path.is_file():
            raise ArtifactNotFoundError(f"artifact {identity.digest} was not found")
        return self._verified_read(path, identity)

    def exists(self, identity: ContentHash) -> bool:
        try:
            self.get(identity)
        except ArtifactNotFoundError:
            return False
        return True

    def path_for(self, identity: ContentHash) -> Path:
        hexadecimal = identity.digest.removeprefix("sha256:")
        path = (self.blob_root / hexadecimal[:2] / hexadecimal).resolve()
        if self.blob_root.resolve() not in path.parents:
            raise ValueError("artifact path escaped its content-addressed store")
        return path

    @staticmethod
    def _verified_read(path: Path, identity: ContentHash) -> bytes:
        payload = path.read_bytes()
        try:
            verify_content(payload, identity)
        except ValueError as exc:
            raise ArtifactIntegrityError(str(exc)) from exc
        return payload


class ObjectStoreArtifactStore:
    """A complete immutable-blob adapter over an injected object backend."""

    def __init__(self, backend: AtomicStateBackend, *, prefix: str) -> None:
        self.backend = backend
        self.prefix = _confined_key(prefix).rstrip("/")

    def put(
        self,
        payload: bytes,
        *,
        domain: HashDomain,
        canonicalization_version: str,
    ) -> ContentHash:
        identity = hash_content(
            payload,
            domain=domain,
            canonicalization_version=canonicalization_version,
        )
        key = self.key_for(identity)
        if not self.backend.put_if_absent(key, payload):
            existing = self.backend.get(key)
            if existing is None:
                raise ArtifactIntegrityError(
                    f"object {key!r} disappeared after an immutable put conflict"
                )
            self._verify(existing, identity)
        return identity

    def get(self, identity: ContentHash) -> bytes:
        payload = self.backend.get(self.key_for(identity))
        if payload is None:
            raise ArtifactNotFoundError(f"artifact {identity.digest} was not found")
        self._verify(payload, identity)
        return payload

    def exists(self, identity: ContentHash) -> bool:
        try:
            self.get(identity)
        except ArtifactNotFoundError:
            return False
        return True

    def key_for(self, identity: ContentHash) -> str:
        hexadecimal = identity.digest.removeprefix("sha256:")
        return f"{self.prefix}/blobs/sha256/{hexadecimal[:2]}/{hexadecimal}"

    @staticmethod
    def _verify(payload: bytes, identity: ContentHash) -> None:
        try:
            verify_content(payload, identity)
        except ValueError as exc:
            raise ArtifactIntegrityError(str(exc)) from exc


class InMemoryObjectBackend:
    """Thread-safe free object backend with exact conditional-write semantics."""

    def __init__(self) -> None:
        self._values: dict[str, bytes] = {}
        self._lock = threading.RLock()

    def get(self, key: str) -> bytes | None:
        normalized = _confined_key(key)
        with self._lock:
            value = self._values.get(normalized)
            return bytes(value) if value is not None else None

    def put_if_absent(self, key: str, value: bytes) -> bool:
        normalized = _confined_key(key)
        with self._lock:
            if normalized in self._values:
                return False
            self._values[normalized] = bytes(value)
            return True

    def compare_and_swap(
        self,
        key: str,
        expected: bytes | None,
        value: bytes,
    ) -> bool:
        normalized = _confined_key(key)
        with self._lock:
            current = self._values.get(normalized)
            if current != expected:
                return False
            self._values[normalized] = bytes(value)
            return True

    def list_keys(self, prefix: str = "") -> list[str]:
        normalized_prefix = _confined_prefix(prefix)
        with self._lock:
            return sorted(key for key in self._values if key.startswith(normalized_prefix))

    def unsafe_replace_for_test(self, key: str, value: bytes) -> None:
        """Test-only corruption hook; production callers have no overwrite method."""

        normalized = _confined_key(key)
        with self._lock:
            if normalized not in self._values:
                raise KeyError(normalized)
            self._values[normalized] = bytes(value)


class LocalAtomicStateBackend:
    """Locked, fsynced, same-filesystem atomic state for the local reference path."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        if self.root == Path(self.root.anchor):
            raise ValueError("state-backend root cannot be a filesystem root")
        self.lock_root = self.root / ".locks"
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock_root.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> bytes | None:
        path = self._path(key)
        return path.read_bytes() if path.is_file() else None

    def put_if_absent(self, key: str, value: bytes) -> bool:
        normalized = _confined_key(key)
        with self._lock_for(normalized):
            path = self._path(normalized)
            if path.exists():
                return False
            self._replace(path, value)
            return True

    def compare_and_swap(
        self,
        key: str,
        expected: bytes | None,
        value: bytes,
    ) -> bool:
        normalized = _confined_key(key)
        with self._lock_for(normalized):
            path = self._path(normalized)
            current = path.read_bytes() if path.is_file() else None
            if current != expected:
                return False
            self._replace(path, value)
            return True

    def list_keys(self, prefix: str = "") -> list[str]:
        normalized_prefix = _confined_prefix(prefix)
        keys = [
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
            if path.is_file() and self.lock_root not in path.parents
        ]
        return sorted(key for key in keys if key.startswith(normalized_prefix))

    def _path(self, key: str) -> Path:
        normalized = _confined_key(key)
        path = (self.root / normalized).resolve()
        if self.root not in path.parents:
            raise ValueError("state key must remain confined to its backend root")
        return path

    @contextmanager
    def _lock_for(self, key: str) -> Iterator[None]:
        digest = hashlib.sha256(key.encode()).hexdigest()
        lock_path = self.lock_root / f"{digest}.lock"
        with lock_path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _replace(path: Path, value: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=".state-",
            dir=path.parent,
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(file_descriptor, "wb") as handle:
                handle.write(value)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, path)
            _fsync_directory(path.parent)
        finally:
            temporary_path.unlink(missing_ok=True)


def _confined_key(key: str) -> str:
    if not key or key.endswith("/"):
        raise ValueError("object and state keys must be non-empty file keys")
    path = PurePosixPath(key)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("object and state keys must be confined relative paths")
    return path.as_posix()


def _confined_prefix(prefix: str) -> str:
    if prefix == "":
        return ""
    normalized = _confined_key(prefix.rstrip("/"))
    return normalized + ("/" if prefix.endswith("/") else "")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = [
    "ArtifactIntegrityError",
    "ArtifactNotFoundError",
    "ArtifactStore",
    "AtomicStateBackend",
    "InMemoryObjectBackend",
    "LocalArtifactStore",
    "LocalAtomicStateBackend",
    "ObjectStoreArtifactStore",
]
