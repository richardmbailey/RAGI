"""Check a recognized PDF tool update on known documents before using it on an upload."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from super_rag.ingestion.components import (
    ComponentAdmissionError,
    load_ragi_v042_component_registry,
    registry_identity,
    validate_component,
)
from super_rag.ingestion.contracts import (
    ComponentCandidate,
    ComponentDecision,
    DocumentPreflightRecord,
    WorkerOperation,
    WorkerStatus,
)
from super_rag.ingestion.isolation import DocumentReconstructionCoordinator

_FIXTURES = Path(__file__).parent / "runtime_manifests/pdf_checks"
# Identify the inputs before allowing a candidate tool to process even a test file.
_FIXTURE_HASHES = {
    "born-digital-simple": "edeee510003f98875099406ac776c87cfa67dd161ca1b16b677b309cb1dd6d14",
    "rotated-table-formula": "f960e372d479eddff4848ead7eaaf89c7136b50970b574daaf528a3765b88dbd",
    "scan-image-only": "345bdc53f8608fc3fbf1aa111709eeb745d7aba779bbfdf7a8b9234d53d7c47f",
    "encrypted": "872370e765b90105313a0eea3893133b52de7c7b11c19a0cd59e5e29dee43f4d",
}


class _ProbeCoordinator(DocumentReconstructionCoordinator):
    """The private compatibility probe supplies the registry; normal workers re-resolve it."""

    def __init__(self, registry: list[ComponentCandidate], scratch: Path) -> None:
        super().__init__(scratch_root=scratch)
        self._registry = registry

    def _admitted_registry(self) -> list[ComponentCandidate]:
        return self._registry


def _probe(registry: list[ComponentCandidate], *, full: bool) -> None:
    checks = [
        ("born-digital-simple", 1, "Synthetic source entry"),
        ("scan-image-only", 1, "SYNTHETIC SCAN TEXT"),
    ]
    if full:
        checks.extend(
            [
                ("rotated-table-formula", 2, "SECOND-PAGE-A"),
                ("encrypted", 0, ""),
            ]
        )
    with tempfile.TemporaryDirectory(prefix="ragi-pdf-check-") as scratch:
        coordinator = _ProbeCoordinator(registry, Path(scratch))
        for name, pages, expected_text in checks:
            source = _FIXTURES / f"{name}.pdf"
            if hashlib.sha256(source.read_bytes()).hexdigest() != _FIXTURE_HASHES[name]:
                raise ComponentAdmissionError(f"PDF compatibility test input changed: {name}")
            outcome = coordinator.run(
                source,
                operation=WorkerOperation.reconstruct if pages else WorkerOperation.preflight,
                run_id=f"pdf-check-{name}",
                document_id=f"document:pdf-check-{name}",
                document_version="v1",
            )
            preflight = DocumentPreflightRecord.model_validate_json(
                outcome.artifact_payloads["preflight"]
            )
            if pages:
                markdown = outcome.artifact_payloads.get("markdown", b"").decode("utf-8")
                passed = (
                    outcome.result.status == WorkerStatus.completed
                    and preflight.page_count == pages
                    and expected_text in markdown
                )
            else:
                passed = outcome.result.status == WorkerStatus.quarantined and preflight.encrypted
            if not passed:
                raise ComponentAdmissionError(f"The PDF compatibility check failed on {name}.")


@lru_cache(maxsize=12)
def _quick_check(frozen_registry: tuple[str, ...]) -> None:
    # Cache successful probes only, keyed by the complete freshly measured registry.
    # A stored UI status never authorizes an executable.
    _probe([ComponentCandidate.model_validate_json(item) for item in frozen_registry], full=False)


class _State(StrEnum):
    untested = "untested"
    tested = "tested"
    compatible = "compatible"
    unavailable = "unavailable"


class _Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    state: _State = _State.untested
    messages: tuple[str, ...] = ()
    tested_available: bool = False
    use_tested: bool = False
    notice_id: str | None = None
    full_test_passed: bool = False
    registry_digest: str | None = None
    failed_registry_digests: frozenset[str] = frozenset()

    def public(self) -> dict:
        return self.model_dump(mode="json", exclude={"registry_digest", "failed_registry_digests"})


def _validate_tested(registry: list[ComponentCandidate]) -> None:
    for item in registry:
        if item.decision == ComponentDecision.approved:
            validate_component(item, audit_linkage=True)


def _tested_available(registry: list[ComponentCandidate]) -> bool:
    try:
        _validate_tested(registry)
    except (ComponentAdmissionError, OSError, ValueError):
        return False
    return True


def _notice_id(*parts: str) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


class PdfToolCompatibility:
    def __init__(self, root: Path):
        self._path = root / "state" / "pdf-tool-compatibility.json"

    def _read(self) -> _Observation:
        if self._path.is_symlink():
            raise ComponentAdmissionError("The PDF tool settings file must be a regular file.")
        try:
            return _Observation.model_validate_json(self._path.read_bytes())
        except FileNotFoundError:
            return _Observation()

    def _write(self, value: _Observation) -> None:
        fd, filename = tempfile.mkstemp(dir=self._path.parent)
        pending = Path(filename)
        try:
            with os.fdopen(fd, "w") as f:
                f.write(value.model_dump_json(indent=2) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(pending, self._path)
        finally:
            pending.unlink(missing_ok=True)

    @contextmanager
    def _lock(self):
        # Cross-process serialization also covers a settings change during an import.
        # The job keeps the registry it measured when it started.
        import fcntl

        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self._path.with_suffix(".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def status(self) -> dict:
        return self._read().public()

    def check(self, *, full: bool) -> dict:
        with self._lock():
            prior = self._read()
            _, result = self._resolve(prior, full=full)
            if prior != result:
                self._write(result)
            return result.public()

    def select_tested(self, *, enabled: bool) -> dict:
        with self._lock():
            previous = self._read()
            if enabled:
                try:
                    _validate_tested(load_ragi_v042_component_registry())
                except (ComponentAdmissionError, OSError, ValueError) as exc:
                    raise ComponentAdmissionError(
                        "The previously tested PDF tools are unavailable."
                    ) from exc
            updated = previous.model_copy(update={"use_tested": enabled})
            registry, result = self._resolve(updated, full=False)
            if registry is None and result.registry_digest in previous.failed_registry_digests:
                registry, result = self._resolve(updated, full=True)
            if registry is None:
                # A failed switch must leave the working choice intact.
                raise ComponentAdmissionError(" ".join(result.messages))
            self._write(result)
            return result.public()

    def registry_for_import(self) -> list[ComponentCandidate]:
        with self._lock():
            prior = self._read()
            registry, result = self._resolve(prior, full=False)
            if result != prior:
                self._write(result)
            if registry is None:
                raise ComponentAdmissionError(" ".join(result.messages))
            return registry

    def _resolve(
        self,
        prior: _Observation,
        *,
        full: bool,
    ) -> tuple[list[ComponentCandidate] | None, _Observation]:
        from super_rag.ingestion.pdf_tool_update import discover_verified_update

        reviewed: list[ComponentCandidate] = []
        changes: list[str] = []
        digest = None
        failed = set(prior.failed_registry_digests)
        try:
            reviewed = load_ragi_v042_component_registry()
            if prior.use_tested:
                _validate_tested(reviewed)
                candidate = reviewed
            else:
                candidate, changes = discover_verified_update(reviewed)
            digest = registry_identity(candidate).digest
            same = prior.registry_digest == digest
            if digest in failed and not full:
                raise ComponentAdmissionError(
                    "The full PDF compatibility check failed. Run it again in Settings."
                )
            if full:
                failed.add(digest)
                _probe(candidate, full=True)
                failed.discard(digest)
            elif changes:
                _quick_check(tuple(item.model_dump_json() for item in candidate))
            full_pass = full or (same and prior.full_test_passed)
            messages = list(changes)
            if changes:
                messages.append(
                    "The updated tools gave the expected results on all four sample PDFs."
                    if full_pass
                    else "The updated tools read a text PDF and a scan correctly. To check a rotated document and an encrypted PDF too, choose Test with sample PDFs in Settings."
                )
            result = _Observation(
                state=_State.compatible if changes else _State.tested,
                messages=tuple(messages),
                tested_available=_tested_available(reviewed) if changes else True,
                use_tested=prior.use_tested,
                notice_id=_notice_id(digest) if changes else None,
                full_test_passed=full_pass,
                registry_digest=digest,
                failed_registry_digests=frozenset(failed),
            )
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            candidate = None
            reason = str(exc) or type(exc).__name__
            result = _Observation(
                state=_State.unavailable,
                messages=(*changes, reason),
                tested_available=bool(reviewed) and _tested_available(reviewed),
                use_tested=prior.use_tested,
                registry_digest=digest,
                failed_registry_digests=frozenset(failed),
                notice_id=_notice_id("unavailable", digest or reason),
            )
        return candidate, result
