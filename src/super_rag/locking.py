"""Advisory mutation locks that the operating system releases on process death."""

from __future__ import annotations

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock, local
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from super_rag.library.store import DocumentLibraryStore

_REENTRANT_GUARD = RLock()
_REENTRANT_PATH_LOCKS: dict[Path, RLock] = {}
_REENTRANT_LOCAL = local()


class BodyComponentMutation:
    """Report whether a locked operation changed the authenticated active body.

    Callers may suppress pointer republication only after proving every committed
    path is covered by the knowledge body's declared exclusions.
    """

    def __init__(self) -> None:
        self._excluded_only = False
        self._incremental_document_append = False
        self._incremental_components: frozenset[str] = frozenset()

    @property
    def excluded_only(self) -> bool:
        return self._excluded_only

    def mark_excluded_only(self) -> None:
        if self._incremental_document_append or self._incremental_components:
            raise RuntimeError(
                "excluded-only mutation cannot also update authenticated components"
            )
        self._excluded_only = True

    @property
    def incremental_document_append(self) -> bool:
        return self._incremental_document_append

    def mark_incremental_document_append(self) -> None:
        if self._excluded_only or self._incremental_components:
            raise RuntimeError(
                "document append cannot also be excluded or refresh other components"
            )
        self._incremental_document_append = True

    @property
    def incremental_components(self) -> frozenset[str]:
        return self._incremental_components

    def mark_incremental_components(self, *components: str) -> None:
        """Authenticate only the named body components after a local mutation."""

        selected = frozenset(components)
        if not selected:
            raise ValueError("incremental component mutation requires a component")
        if self._excluded_only or self._incremental_document_append:
            raise RuntimeError(
                "component refresh cannot also be excluded or append a document"
            )
        self._incremental_components = selected


@contextmanager
def operating_system_lock(
    path: Path,
    *,
    metadata: bytes,
    busy_message: str,
) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("mutation lock path cannot be a symbolic link")
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    locked = False
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError as exc:
            raise RuntimeError(busy_message) from exc
        os.ftruncate(descriptor, 0)
        os.write(descriptor, metadata)
        os.fsync(descriptor)
        yield
    finally:
        if locked:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


@contextmanager
def operating_system_advisory_lock(
    path: Path,
    *,
    shared: bool,
    blocking: bool,
    metadata: bytes | None = None,
    busy_message: str,
) -> Iterator[None]:
    """Hold one shared or exclusive advisory lock on a stable external path."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("advisory lock path cannot be a symbolic link")
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    operation = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    if not blocking:
        operation |= fcntl.LOCK_NB
    locked = False
    try:
        try:
            fcntl.flock(descriptor, operation)
            locked = True
        except BlockingIOError as exc:
            raise RuntimeError(busy_message) from exc
        if not shared and metadata is not None:
            os.ftruncate(descriptor, 0)
            os.write(descriptor, metadata)
            os.fsync(descriptor)
        yield
    finally:
        if locked:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


@contextmanager
def operating_system_reentrant_lock(
    path: Path,
    *,
    metadata: bytes,
    busy_message: str,
    blocking: bool = False,
) -> Iterator[None]:
    """Provide thread-reentrant use of one cross-process exclusive file lock."""

    normalized = path.absolute()
    with _REENTRANT_GUARD:
        thread_lock = _REENTRANT_PATH_LOCKS.setdefault(normalized, RLock())
    acquired = thread_lock.acquire(blocking=blocking)
    if not acquired:
        raise RuntimeError(busy_message)
    depths = getattr(_REENTRANT_LOCAL, "depths", None)
    if depths is None:
        depths = {}
        _REENTRANT_LOCAL.depths = depths
    depth = int(depths.get(normalized, 0))
    entered = False
    try:
        if depth == 0:
            context = operating_system_advisory_lock(
                normalized,
                shared=False,
                blocking=blocking,
                metadata=metadata,
                busy_message=busy_message,
            )
            context.__enter__()
            entered = True
            contexts = getattr(_REENTRANT_LOCAL, "contexts", None)
            if contexts is None:
                contexts = {}
                _REENTRANT_LOCAL.contexts = contexts
            contexts[normalized] = context
        depths[normalized] = depth + 1
        yield
    finally:
        if depth == 0 and not entered:
            thread_lock.release()
        else:
            remaining = int(depths.get(normalized, 1)) - 1
            if remaining == 0:
                depths.pop(normalized, None)
                contexts = _REENTRANT_LOCAL.contexts
                context = contexts.pop(normalized)
                context.__exit__(None, None, None)
            else:
                depths[normalized] = remaining
            thread_lock.release()


def body_application_root(path: Path) -> Path | None:
    """Resolve the application root only for the new stable ``bodies/active`` layout."""

    absolute = path.expanduser().absolute()
    for candidate in (absolute, *absolute.parents):
        if candidate.name == "active" and candidate.parent.name == "bodies":
            return candidate.parent.parent
    return None


@contextmanager
def body_component_mutation_lock(
    body_path: Path,
    local_lock_path: Path,
    *,
    actor: str,
    local_busy_message: str,
    document_store: DocumentLibraryStore | None = None,
) -> Iterator[BodyComponentMutation]:
    """Join a body mutation to the stable access and global mutation boundaries."""

    mutation = BodyComponentMutation()
    payload = (
        b'{"actor":"'
        + actor.encode("utf-8", errors="replace")[:1_000]
        + b'","pid":'
        + str(os.getpid()).encode("ascii")
        + b"}"
    )
    application_root = body_application_root(body_path)
    if application_root is None:
        with operating_system_lock(
            local_lock_path,
            metadata=payload,
            busy_message=local_busy_message,
        ):
            yield mutation
        return

    coordination = application_root / "state" / "knowledge-bodies"
    with operating_system_advisory_lock(
        coordination / "body-access.lock",
        shared=True,
        blocking=True,
        busy_message="knowledge-body access is in maintenance",
    ):
        with operating_system_reentrant_lock(
            coordination / "global-mutation.lock",
            metadata=payload,
            busy_message="another knowledge-body mutation holds the global lock",
            blocking=True,
        ):
            with operating_system_lock(
                local_lock_path,
                metadata=payload,
                busy_message=local_busy_message,
            ):
                yield mutation
            if mutation.excluded_only:
                return
            from super_rag.ragi.knowledge_body import KnowledgeBodyStore

            body_store = KnowledgeBodyStore(application_root)
            pointer = body_store.read_active_pointer()
            if pointer is not None:
                body_store.record_active_mutation(
                    expected_binding=pointer.binding,
                    updated_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    document_store=document_store,
                    incremental_document_append=mutation.incremental_document_append,
                    incremental_components=mutation.incremental_components,
                )


__all__ = [
    "BodyComponentMutation",
    "body_application_root",
    "body_component_mutation_lock",
    "operating_system_advisory_lock",
    "operating_system_lock",
    "operating_system_reentrant_lock",
]
