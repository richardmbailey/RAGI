"""Trusted coordinator for disposable, sandboxed reconstruction workers."""

from __future__ import annotations

import os
import resource
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from ctypes import CDLL, POINTER, Structure, byref, c_int, c_int32, c_uint64, c_void_p, sizeof
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from super_rag.corpus.canonical import (
    ContentHash,
    verify_content,
)
from super_rag.corpus.store import ArtifactStore
from super_rag.ingestion.components import (
    RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE,
    ReconstructionRegistryProfile,
    load_admitted_component_registry,
    load_ragi_v042_component_registry,
    registry_identity,
    validate_component,
)
from super_rag.ingestion.contracts import (
    ComponentCandidate,
    ContainmentReport,
    DocumentPreflightRecord,
    ReconstructionBundleManifest,
    ReconstructionLimits,
    ResourceProbeKind,
    SourceAdmissionDenial,
    SourceDenialCode,
    WorkerOperation,
    WorkerRequest,
    WorkerResult,
)
from super_rag.ingestion.progress import (
    DocumentPreparationStage,
    DocumentPreparationUpdate,
    LatestValueProgressRelay,
    ReconstructionWorkerProgressSnapshot,
    read_reconstruction_progress,
)
from super_rag.ingestion.serialization import reconstruction_json_bytes


class ReconstructionContainmentError(RuntimeError):
    """Raised when a worker cannot be contained or returns an invalid result."""


class ReconstructionContainmentCleanupError(ReconstructionContainmentError):
    """Raised when complete worker process-group termination cannot be proved."""


class ReconstructionEnvironmentUnavailableError(ReconstructionContainmentError):
    """Raised when the host cannot apply the mandatory reconstruction sandbox."""


class ReconstructionWorkerTimeoutError(ReconstructionContainmentError):
    """Raised when the parent terminates a worker at its wall-clock limit."""


class ReconstructionWorkerMemoryError(ReconstructionContainmentError):
    """Raised when the parent terminates a worker at its memory limit."""


class ReconstructionWorkerCpuError(ReconstructionContainmentError):
    """Raised when the OS CPU quota terminates a resource self-test."""


class ReconstructionWorkerCancelledError(ReconstructionContainmentError):
    """Raised after an explicit cancellation terminates the complete process group."""


class ReconstructionWorkerOutputError(ReconstructionContainmentError):
    """Raised when writable worker storage exceeds its aggregate quota."""


def _maximum_worker_result_bytes(limits: ReconstructionLimits) -> int:
    """Bound a typed result manifest within the aggregate worker-output allowance."""

    return min(limits.max_output_bytes, 64_000_000)


def _retry_transient_permission_error(
    operation: Callable[[], Any],
    *,
    label: str,
    attempts: int = 3,
) -> Any:
    """Retry a read-only filesystem check after a transient macOS EPERM."""

    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except PermissionError as exc:
            if attempt == attempts:
                raise ReconstructionContainmentError(
                    f"{label} remained unavailable after {attempts} attempts: {exc}"
                ) from exc
            time.sleep(0.01 * attempt)
    raise AssertionError("permission retry loop did not return")


class ReconstructionSourceDenialError(ReconstructionContainmentError):
    """Typed trusted-boundary denial raised before untrusted parsing starts."""

    def __init__(self, denial: SourceAdmissionDenial) -> None:
        super().__init__(denial.detail)
        self.denial = denial


@dataclass(frozen=True)
class ContainedWorkerOutcome:
    result: WorkerResult
    containment: ContainmentReport
    artifact_payloads: dict[str, bytes]
    imported_artifacts: dict[str, ContentHash]
    bundle: ReconstructionBundleManifest | None


class DocumentReconstructionCoordinator:
    """Coordinator limited to bounded magic/size checks and trusted artifact import."""

    def __init__(
        self,
        *,
        artifact_store: ArtifactStore | None = None,
        scratch_root: Path = Path("/tmp/super-rag-reconstruction"),
        python_executable: Path | None = None,
        source_root: Path | None = None,
        component_registry_profile: ReconstructionRegistryProfile = "reference.v1",
        pdf_tool_library_root: Path | None = None,
    ) -> None:
        if component_registry_profile not in {
            "reference.v1", RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE,
        }:
            raise ValueError("unknown reconstruction component registry profile")
        self.pdf_tool_library_root = pdf_tool_library_root
        self.component_registry_profile = component_registry_profile
        self.artifact_store = artifact_store
        scratch_original = scratch_root.absolute()
        if scratch_original.is_symlink():
            raise ValueError("reconstruction scratch root cannot be a symlink")
        self.scratch_root = scratch_original.resolve()
        if self.scratch_root == Path(self.scratch_root.anchor):
            raise ValueError("reconstruction scratch root cannot be a filesystem root")
        self.scratch_root.mkdir(parents=True, exist_ok=True)
        self.python_executable = (python_executable or Path(sys.executable)).absolute()
        self.python_real_executable = self.python_executable.resolve()
        self.source_root = (source_root or Path(__file__).resolve().parents[2]).resolve()
        sandbox_executable = shutil.which("sandbox-exec")
        if sandbox_executable is None:
            raise ReconstructionEnvironmentUnavailableError(
                "macOS sandbox-exec is required for the contained reference worker"
            )
        self.sandbox_executable = sandbox_executable

    def _admitted_registry(self) -> list[ComponentCandidate]:
        if self.component_registry_profile == RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE:
            if self.pdf_tool_library_root is not None:
                from super_rag.ingestion.pdf_tool_compatibility import PdfToolCompatibility

                return PdfToolCompatibility(self.pdf_tool_library_root).registry_for_import()
            return load_ragi_v042_component_registry()
        return load_admitted_component_registry()

    def run(
        self,
        source: Path,
        *,
        operation: WorkerOperation,
        run_id: str,
        document_id: str,
        document_version: str,
        limits: ReconstructionLimits | None = None,
        components: list[ComponentCandidate] | None = None,
        allow_http_link_annotations: bool = False,
        native_layout_cross_check: bool = False,
        probe_forbidden_path: Path | None = None,
        resource_probe_kind: ResourceProbeKind | None = None,
        cancel_requested: Callable[[], bool] | None = None,
        progress: Callable[[DocumentPreparationUpdate], None] | None = None,
    ) -> ContainedWorkerOutcome:
        limits = limits or ReconstructionLimits()
        source = source.absolute()
        if source.is_symlink():
            raise ReconstructionSourceDenialError(
                SourceAdmissionDenial(
                    run_id=run_id,
                    code=SourceDenialCode.non_regular_or_symlink,
                    detail="source must be a regular non-symlink file",
                )
            )
        source = source.resolve(strict=True)
        source_stat = source.lstat()
        if not stat.S_ISREG(source_stat.st_mode):
            raise ReconstructionSourceDenialError(
                SourceAdmissionDenial(
                    run_id=run_id,
                    code=SourceDenialCode.non_regular_or_symlink,
                    byte_size=source_stat.st_size,
                    detail="source must be a regular non-symlink file",
                )
            )
        if source_stat.st_size < 5 or source_stat.st_size > limits.max_file_bytes:
            raise ReconstructionSourceDenialError(
                SourceAdmissionDenial(
                    run_id=run_id,
                    code=SourceDenialCode.file_size,
                    byte_size=source_stat.st_size,
                    maximum_bytes=limits.max_file_bytes,
                    detail="source fails the bounded file-size check",
                )
            )
        with source.open("rb") as handle:
            magic = handle.read(8)
        if not magic.startswith(b"%PDF-"):
            raise ReconstructionSourceDenialError(
                SourceAdmissionDenial(
                    run_id=run_id,
                    code=SourceDenialCode.wrong_magic,
                    byte_size=source_stat.st_size,
                    maximum_bytes=limits.max_file_bytes,
                    detail="source fails the bounded PDF magic check",
                )
            )
        _require_sandbox_capability(self.sandbox_executable)
        admitted_registry = self._admitted_registry()
        if components is not None and registry_identity(components) != registry_identity(
            admitted_registry
        ):
            raise ReconstructionContainmentError(
                "caller-supplied component registry differs from the locally admitted registry"
            )
        registry = components or admitted_registry
        for component in registry:
            if component.decision.value == "approved":
                validate_component(component, audit_linkage=True)
        job_root = Path(tempfile.mkdtemp(prefix="job-", dir=self.scratch_root)).resolve()
        retain_job_evidence = False
        try:
            input_directory = job_root / "input"
            output_directory = job_root / "outputs"
            temporary_directory = job_root / "tmp"
            input_directory.mkdir(mode=0o700)
            output_directory.mkdir(mode=0o700)
            temporary_directory.mkdir(mode=0o700)
            input_path = input_directory / "source.pdf"
            _copy_bounded(
                source,
                input_path,
                limits.max_file_bytes,
                expected_source=(
                    source_stat.st_dev,
                    source_stat.st_ino,
                    source_stat.st_size,
                    source_stat.st_mtime_ns,
                ),
            )
            input_path.chmod(0o400)
            input_directory.chmod(0o500)
            request = WorkerRequest(
                operation=operation,
                run_id=run_id,
                document_id=document_id,
                document_version=document_version,
                input_relative_path="input/source.pdf",
                output_relative_path="outputs",
                limits=limits,
                components=registry,
                allow_http_link_annotations=allow_http_link_annotations,
                native_layout_cross_check=native_layout_cross_check,
                probe_forbidden_path=(
                    str(probe_forbidden_path.resolve()) if probe_forbidden_path else None
                ),
                resource_probe_kind=resource_probe_kind,
            )
            request_path = job_root / "request.json"
            result_path = job_root / "result.json"
            progress_path = job_root / "progress.json"
            request_path.write_bytes(reconstruction_json_bytes(request))
            request_path.chmod(0o400)
            profile_path = job_root / "sandbox.sb"
            profile_path.write_text(
                self._sandbox_profile(
                    job_root=job_root,
                    input_path=input_path,
                    result_path=result_path,
                    progress_path=progress_path,
                    components=registry,
                    probe_forbidden_path=probe_forbidden_path,
                ),
                encoding="utf-8",
            )
            profile_path.chmod(0o400)
            environment = self._scrubbed_environment(
                temporary_directory=temporary_directory,
                components=registry,
            )
            log_path = job_root / "worker.log"
            with log_path.open("wb") as log:
                process = subprocess.Popen(
                    [
                        self.sandbox_executable,
                        "-f",
                        str(profile_path),
                        str(self.python_executable),
                        "-m",
                        "super_rag.ingestion.worker",
                        str(request_path),
                        str(result_path),
                        str(job_root),
                        str(progress_path),
                    ],
                    cwd=job_root,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    preexec_fn=lambda: _apply_resource_limits(limits),
                )
                retain_job_evidence = True
                deadline = time.monotonic() + limits.max_wall_seconds
                progress_relay = None
                latest_progress: ReconstructionWorkerProgressSnapshot | None = None
                try:
                    if progress is not None:
                        progress_relay = LatestValueProgressRelay(
                            progress,
                            thread_name=f"reconstruction-progress:{run_id}",
                        )
                    while not _worker_leader_exited_without_reaping(process.pid):
                        if cancel_requested is not None and cancel_requested():
                            raise ReconstructionWorkerCancelledError(
                                "worker was cancelled and its process group was terminated"
                            )
                        if time.monotonic() >= deadline:
                            raise ReconstructionWorkerTimeoutError(
                                f"worker exceeded {limits.max_wall_seconds} wall-clock seconds"
                            )
                        resident_bytes = _process_tree_resident_bytes(process.pid)
                        if resident_bytes > limits.max_memory_bytes:
                            raise ReconstructionWorkerMemoryError(
                                f"worker exceeded {limits.max_memory_bytes} resident bytes"
                            )
                        output_bytes, output_files = _retry_transient_permission_error(
                            lambda: _directory_usage(
                                [output_directory, temporary_directory],
                                maximum_files=limits.max_output_files,
                            ),
                            label="worker output quota scan",
                        )
                        output_bytes += _regular_file_size(log_path)
                        output_bytes += _regular_file_size(result_path)
                        if (
                            output_bytes > limits.max_output_bytes
                            or output_files > limits.max_output_files
                        ):
                            raise ReconstructionWorkerOutputError(
                                "worker exceeded its aggregate writable-output quota "
                                f"(bytes {output_bytes}/{limits.max_output_bytes}; "
                                f"files {output_files}/{limits.max_output_files})"
                            )
                        latest_progress = _relay_worker_progress(
                            progress_path,
                            request=request,
                            latest=latest_progress,
                            relay=progress_relay,
                        )
                        time.sleep(0.05)
                    _kill_process_group(process)
                    retain_job_evidence = False
                except BaseException as trigger:
                    if isinstance(trigger, ReconstructionContainmentCleanupError):
                        raise ReconstructionContainmentCleanupError(
                            f"{trigger}; job evidence retained at {job_root}"
                        ) from trigger
                    try:
                        _kill_process_group(process)
                    except BaseException as cleanup_error:
                        raise ReconstructionContainmentCleanupError(
                            f"{cleanup_error}; job evidence retained at {job_root}"
                        ) from trigger
                    retain_job_evidence = False
                    raise
                finally:
                    latest_progress = _relay_worker_progress(
                        progress_path,
                        request=request,
                        latest=latest_progress,
                        relay=progress_relay,
                    )
                    if progress_relay is not None:
                        try:
                            progress_relay.close(timeout=0.5)
                        except TimeoutError:
                            pass
            if result_path.is_symlink() or not result_path.is_file():
                diagnostic = _bounded_log(log_path)
                if (
                    operation == WorkerOperation.resource_probe
                    and request.resource_probe_kind == ResourceProbeKind.cpu
                ):
                    raise ReconstructionWorkerCpuError(
                        "worker CPU self-test was terminated by its CPU quota"
                    )
                if process.returncode == 71 and "sandbox_apply:" in diagnostic:
                    raise ReconstructionEnvironmentUnavailableError(
                        "macOS sandbox-exec could not apply the mandatory worker profile: "
                        + diagnostic
                    )
                raise ReconstructionContainmentError(
                    f"worker returned no typed result (exit {process.returncode}): {diagnostic}"
                )
            result_payload = _retry_transient_permission_error(
                result_path.read_bytes,
                label=f"worker result read {result_path}",
            )
            if len(result_payload) > _maximum_worker_result_bytes(limits):
                raise ReconstructionContainmentError("worker result exceeded its byte limit")
            result = WorkerResult.model_validate_json(result_payload)
            if result.run_id != run_id or result.operation != operation:
                raise ReconstructionContainmentError(
                    "worker result identity does not match request"
                )
            payloads, imported = self._import_artifacts(
                job_root=job_root,
                output_directory=output_directory,
                result=result,
                limits=limits,
            )
            containment = ContainmentReport(
                sandbox_implementation="macOS sandbox-exec deny-default profile v1",
                network_denied=True,
                credentials_scrubbed=True,
                input_write_denied=True,
                filesystem_confined=True,
                cpu_limit_applied=True,
                memory_limit_applied=True,
                file_size_limit_applied=True,
                open_file_limit_applied=True,
                subprocess_limit_applied=True,
                wall_timeout_applied=True,
            )
            bundle = self._bundle(
                result=result,
                containment=containment,
                payloads=payloads,
                imported=imported,
            )
            outcome = ContainedWorkerOutcome(
                result=result,
                containment=containment,
                artifact_payloads=payloads,
                imported_artifacts=imported,
                bundle=bundle,
            )
            return outcome
        finally:
            if not retain_job_evidence:
                _destroy_job(job_root)

    def _import_artifacts(
        self,
        *,
        job_root: Path,
        output_directory: Path,
        result: WorkerResult,
        limits: ReconstructionLimits,
    ) -> tuple[dict[str, bytes], dict[str, ContentHash]]:
        payloads: dict[str, bytes] = {}
        imported: dict[str, ContentHash] = {}
        total = 0
        resolved_output_directory = output_directory.resolve()
        for artifact in result.artifacts:
            unresolved_path = job_root / artifact.relative_path
            if unresolved_path.is_symlink():
                raise ReconstructionContainmentError("worker artifact escaped its output directory")
            path = unresolved_path.resolve()
            if resolved_output_directory not in path.parents:
                raise ReconstructionContainmentError("worker artifact escaped its output directory")
            if not path.is_file():
                raise ReconstructionContainmentError(
                    f"worker artifact is missing: {artifact.name!r}"
                )
            payload = _retry_transient_permission_error(
                path.read_bytes,
                label=f"worker artifact read {path}",
            )
            total += len(payload)
            if len(payload) != artifact.byte_size:
                raise ReconstructionContainmentError(
                    "worker artifact size does not match descriptor"
                )
            if total > limits.max_output_bytes:
                raise ReconstructionContainmentError("worker artifacts exceed total output limit")
            try:
                verify_content(payload, artifact.identity)
            except ValueError as exc:
                raise ReconstructionContainmentError(str(exc)) from exc
            identity = artifact.identity
            if self.artifact_store is not None:
                actual = self.artifact_store.put(
                    payload,
                    domain=identity.domain,
                    canonicalization_version=identity.canonicalization_version,
                )
                if actual != identity:
                    raise ReconstructionContainmentError(
                        "trusted artifact store returned a different identity"
                    )
            payloads[artifact.name] = payload
            imported[artifact.name] = identity
        return payloads, imported

    @staticmethod
    def _bundle(
        *,
        result: WorkerResult,
        containment: ContainmentReport,
        payloads: dict[str, bytes],
        imported: dict[str, ContentHash],
    ) -> ReconstructionBundleManifest | None:
        if "preflight" not in payloads or "reconstruction" not in payloads:
            return None
        if "component-registry" not in imported:
            raise ReconstructionContainmentError(
                "reconstruction result omitted its component registry"
            )
        preflight = DocumentPreflightRecord.model_validate_json(payloads["preflight"])
        classification_hashes = [
            identity
            for name, identity in sorted(imported.items())
            if name.startswith("classification-")
        ]
        observation_hashes = [
            identity
            for name, identity in sorted(imported.items())
            if name.startswith("observation-")
        ]
        return ReconstructionBundleManifest(
            run_id=result.run_id,
            containment=containment,
            raw_file_hash=preflight.raw_file_hash,
            preflight_artifact=imported["preflight"],
            page_classification_artifacts=classification_hashes,
            observation_artifacts=observation_hashes,
            document_ir_artifact=imported.get("document-ir"),
            markdown_artifact=imported.get("markdown"),
            projection_artifact=imported.get("projection"),
            reconstruction_artifact=imported["reconstruction"],
            component_registry_artifact=imported["component-registry"],
            imported_worker_artifacts=list(imported.values()),
        )

    def _sandbox_profile(
        self,
        *,
        job_root: Path,
        input_path: Path,
        result_path: Path,
        progress_path: Path,
        components: list[ComponentCandidate],
        probe_forbidden_path: Path | None,
    ) -> str:
        executable_paths = [
            Path(item.executable_path).resolve()
            for item in components
            if item.decision.value == "approved" and item.executable_path
        ]
        dependency_paths: set[Path] = set()
        for component in components:
            if component.decision.value != "approved":
                continue
            for dependency in component.dependency_inventory:
                dependency_path = Path(dependency.dependency_path)
                if dependency.file_hash is None or not dependency_path.is_absolute():
                    continue
                dependency_paths.update(_symlink_resolution_paths(dependency_path))
        readable_roots = {
            Path("/System"),
            Path("/Library/Fonts"),
            Path("/usr/share/locale"),
            Path("/private/var/db/timezone"),
            Path("/opt/homebrew/share/tessdata"),
            Path("/opt/homebrew/etc/fonts"),
            self.source_root,
            self.python_executable.parent.parent,
            self.python_real_executable.parent.parent,
            job_root,
        }
        for executable in executable_paths:
            if executable.name != "tesseract":
                continue
            tessdata = executable.parent.parent / "share/tessdata"
            if tessdata.is_dir():
                readable_roots.add(tessdata.resolve())
        readable_literals = {
            Path("/dev/null"),
            Path("/dev/urandom"),
            Path("/private/etc/localtime"),
        }
        if probe_forbidden_path is not None:
            readable_roots = {
                root
                for root in readable_roots
                if probe_forbidden_path.resolve() != root
                and root not in probe_forbidden_path.resolve().parents
            }
        lines = [
            "(version 1)",
            '(import "system.sb")',
            "(deny default)",
            "(allow sysctl-read)",
            "(allow mach-lookup)",
            "(allow ipc-posix*)",
            "(allow process-fork)",
            "(allow process-info*)",
            "(allow signal)",
            "(deny network*)",
        ]
        for path in sorted(readable_roots, key=str):
            lines.append(
                "(allow file-read-metadata file-test-existence "
                f'(path-ancestors "{_escape_profile(path)}"))'
            )
            lines.append(f'(allow file-read* (subpath "{_escape_profile(path)}"))')
        for path in sorted(dependency_paths, key=str):
            lines.append(
                "(allow file-read-metadata file-test-existence "
                f'(path-ancestors "{_escape_profile(path)}"))'
            )
            lines.append(f'(allow file-read* (literal "{_escape_profile(path)}"))')
            lines.append(
                f'(allow file-map-executable (literal "{_escape_profile(path)}"))'
            )
        for path in sorted(readable_literals, key=str):
            lines.append(
                "(allow file-read-metadata file-test-existence "
                f'(path-ancestors "{_escape_profile(path)}"))'
            )
            lines.append(f'(allow file-read* (literal "{_escape_profile(path)}"))')
        python_executables = [self.python_executable, self.python_real_executable]
        python_app_executable = (
            self.python_real_executable.parent.parent / "Resources/Python.app/Contents/MacOS/Python"
        )
        if python_app_executable.is_file():
            python_executables.append(python_app_executable)
        for executable in [*python_executables, *executable_paths]:
            lines.append(f'(allow process-exec (literal "{_escape_profile(executable)}"))')
        for path in (job_root / "outputs", job_root / "tmp"):
            lines.append(f'(allow file-write* (subpath "{_escape_profile(path)}"))')
        lines.append(f'(allow file-write* (literal "{_escape_profile(result_path)}"))')
        lines.append(f'(allow file-write* (literal "{_escape_profile(progress_path)}"))')
        lines.append(
            f'(allow file-write* (literal "{_escape_profile(progress_path)}.tmp"))'
        )
        lines.append(f'(deny file-write* (literal "{_escape_profile(input_path)}"))')
        return "\n".join(lines) + "\n"

    def _scrubbed_environment(
        self,
        *,
        temporary_directory: Path,
        components: list[ComponentCandidate],
    ) -> dict[str, str]:
        component_directories = sorted(
            {
                str(Path(item.executable_path).resolve().parent)
                for item in components
                if item.decision.value == "approved" and item.executable_path
            }
        )
        environment = {
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PATH": ":".join([*component_directories, "/usr/bin", "/bin"]),
            "PYTHONPATH": str(self.source_root),
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": str(temporary_directory),
        }
        prohibited_fragments = (
            "KEY",
            "TOKEN",
            "SECRET",
            "PASSWORD",
            "CREDENTIAL",
            "AUTH",
            "DATABASE",
            "PINECONE",
            "LLAMA",
            "OPENAI",
            "ANTHROPIC",
            "AWS",
            "AZURE",
            "GOOGLE",
        )
        if any(
            any(fragment in key.upper() for fragment in prohibited_fragments) for key in environment
        ):
            raise ReconstructionContainmentError("scrubbed worker environment contains credentials")
        return environment


_PREPARATION_STAGE_ORDER = {
    DocumentPreparationStage.checking_document: 0,
    DocumentPreparationStage.reading_pages: 1,
    DocumentPreparationStage.validating_document: 2,
    DocumentPreparationStage.publishing_corpus: 3,
    DocumentPreparationStage.adding_to_corpus: 3,
    DocumentPreparationStage.saving_original: 4,
    DocumentPreparationStage.recording_ingestion: 5,
    DocumentPreparationStage.finalizing_ingestion: 6,
}


def _relay_worker_progress(
    path: Path,
    *,
    request: WorkerRequest,
    latest: ReconstructionWorkerProgressSnapshot | None,
    relay: LatestValueProgressRelay[DocumentPreparationUpdate] | None,
) -> ReconstructionWorkerProgressSnapshot | None:
    if relay is None:
        return latest
    try:
        candidate = read_reconstruction_progress(path)
    except (OSError, ValueError):
        return latest
    if candidate is None:
        return latest
    if candidate.run_id != request.run_id or candidate.operation != request.operation:
        return latest
    if latest is not None:
        if candidate.revision <= latest.revision:
            return latest
        if _PREPARATION_STAGE_ORDER[candidate.stage] < _PREPARATION_STAGE_ORDER[latest.stage]:
            return latest
        if candidate.stage == latest.stage and (
            candidate.completed_units < latest.completed_units
            or candidate.total_units != latest.total_units
        ):
            return latest
    relay.publish(candidate)
    return candidate


def _apply_resource_limits(
    limits: ReconstructionLimits,
) -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (limits.max_cpu_seconds, limits.max_cpu_seconds))
    resource.setrlimit(
        resource.RLIMIT_FSIZE,
        (limits.max_output_bytes, limits.max_output_bytes),
    )
    resource.setrlimit(
        resource.RLIMIT_NOFILE,
        (limits.max_open_files, limits.max_open_files),
    )


def _copy_bounded(
    source: Path,
    destination: Path,
    maximum_bytes: int,
    *,
    expected_source: tuple[int, int, int, int],
) -> None:
    source_descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        source_stat = os.fstat(source_descriptor)
        observed_source = (
            source_stat.st_dev,
            source_stat.st_ino,
            source_stat.st_size,
            source_stat.st_mtime_ns,
        )
        if (
            not stat.S_ISREG(source_stat.st_mode)
            or source_stat.st_size > maximum_bytes
            or observed_source != expected_source
        ):
            raise ReconstructionContainmentError("source changed during bounded copy")
        destination_descriptor = os.open(
            destination,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        try:
            copied = 0
            while True:
                chunk = os.read(source_descriptor, min(1_048_576, maximum_bytes + 1 - copied))
                if not chunk:
                    break
                copied += len(chunk)
                if copied > maximum_bytes:
                    raise ReconstructionContainmentError("source exceeded limit during copy")
                view = memoryview(chunk)
                while view:
                    written = os.write(destination_descriptor, view)
                    if written <= 0:
                        raise ReconstructionContainmentError("source copy made no forward progress")
                    view = view[written:]
            os.fsync(destination_descriptor)
            final_source = os.fstat(source_descriptor)
            final_identity = (
                final_source.st_dev,
                final_source.st_ino,
                final_source.st_size,
                final_source.st_mtime_ns,
            )
            if copied != expected_source[2] or final_identity != expected_source:
                raise ReconstructionContainmentError("source changed during bounded copy")
            if os.pread(source_descriptor, 8, 0)[:5] != b"%PDF-":
                raise ReconstructionContainmentError(
                    "copied source no longer has the admitted PDF magic"
                )
        finally:
            os.close(destination_descriptor)
    finally:
        os.close(source_descriptor)


def _directory_usage(
    roots: list[Path],
    *,
    maximum_files: int,
) -> tuple[int, int]:
    total_bytes = 0
    file_count = 0
    pending = list(roots)
    while pending:
        current = pending.pop()
        try:
            entries = list(os.scandir(current))
        except FileNotFoundError:
            continue
        for entry in entries:
            try:
                metadata = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(metadata.st_mode):
                    file_count += 1
                    continue
                if stat.S_ISDIR(metadata.st_mode):
                    pending.append(Path(entry.path))
                    continue
                if stat.S_ISREG(metadata.st_mode):
                    file_count += 1
                    total_bytes += metadata.st_size
            except FileNotFoundError:
                continue
            if file_count > maximum_files:
                return total_bytes, file_count
    return total_bytes, file_count


def _regular_file_size(path: Path) -> int:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return 0
    return metadata.st_size if stat.S_ISREG(metadata.st_mode) else 0


def _destroy_job(job_root: Path) -> None:
    """Restore owner permissions inside one resolved job root and remove it."""

    if not job_root.is_absolute() or job_root == Path(job_root.anchor):
        raise ReconstructionContainmentError("refusing to clean an unsafe job path")
    for directory, child_directories, files in os.walk(job_root, topdown=True):
        directory_path = Path(directory)
        directory_path.chmod(0o700)
        for child in child_directories:
            child_path = directory_path / child
            if not child_path.is_symlink():
                child_path.chmod(0o700)
        for filename in files:
            file_path = directory_path / filename
            if not file_path.is_symlink():
                file_path.chmod(0o600)
    shutil.rmtree(job_root)


def _escape_profile(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def _symlink_resolution_paths(path: Path) -> set[Path]:
    """Return every concrete path macOS may check while resolving symlinks."""

    absolute = path.absolute()
    parts = absolute.parts
    current = Path(parts[0])
    paths = {absolute}
    for index, part in enumerate(parts[1:], start=1):
        candidate = current / part
        if candidate.is_symlink():
            target = Path(os.readlink(candidate))
            current = target if target.is_absolute() else candidate.parent / target
            current = Path(os.path.normpath(current))
            remaining = parts[index + 1 :]
            paths.add(current.joinpath(*remaining))
        else:
            current = candidate
    paths.add(absolute.resolve())
    return paths


def _bounded_log(path: Path) -> str:
    if not path.is_file():
        return "no worker log"
    return " ".join(path.read_text(encoding="utf-8", errors="replace").split())[:2_000]


class _ProcTaskInfo(Structure):
    _fields_ = [
        ("virtual_size", c_uint64),
        ("resident_size", c_uint64),
        ("total_user", c_uint64),
        ("total_system", c_uint64),
        ("threads_user", c_uint64),
        ("threads_system", c_uint64),
        ("policy", c_int32),
        ("faults", c_int32),
        ("pageins", c_int32),
        ("copy_on_write_faults", c_int32),
        ("messages_sent", c_int32),
        ("messages_received", c_int32),
        ("mach_syscalls", c_int32),
        ("unix_syscalls", c_int32),
        ("context_switches", c_int32),
        ("thread_count", c_int32),
        ("running_thread_count", c_int32),
        ("priority", c_int32),
    ]


_LIBPROC: Any | None = None
if sys.platform == "darwin":
    _LIBPROC = CDLL("/usr/lib/libproc.dylib")
    _LIBPROC.proc_pidinfo.argtypes = [c_int, c_int, c_uint64, c_void_p, c_int]
    _LIBPROC.proc_pidinfo.restype = c_int
    _LIBPROC.proc_listchildpids.argtypes = [c_int, POINTER(c_int), c_int]
    _LIBPROC.proc_listchildpids.restype = c_int
_PROC_PIDTASKINFO = 4


def _process_tree_resident_bytes(root_pid: int) -> int:
    if _LIBPROC is None:
        raise ReconstructionContainmentError(
            "resident-memory enforcement is unavailable on this platform"
        )
    pending = [root_pid]
    seen: set[int] = set()
    total = 0
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        info = _ProcTaskInfo()
        returned = _LIBPROC.proc_pidinfo(
            pid,
            _PROC_PIDTASKINFO,
            0,
            byref(info),
            sizeof(info),
        )
        if returned == sizeof(info):
            total += int(info.resident_size)
        children = (c_int * 256)()
        child_bytes = _LIBPROC.proc_listchildpids(pid, children, sizeof(children))
        if child_bytes > 0:
            pending.extend(int(children[index]) for index in range(child_bytes // sizeof(c_int)))
    return total


_GROUP_CLEANUP_TIMEOUT_SECONDS = 5.0


def _worker_leader_exited_without_reaping(pid: int) -> bool:
    """Observe an owned child while keeping its PID and process-group ID reserved."""

    waitid = getattr(os, "waitid", None)
    if waitid is None:
        raise ReconstructionContainmentCleanupError(
            "non-reaping worker leader observation is unavailable"
        )
    try:
        status = waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except (ChildProcessError, OSError) as exc:
        raise ReconstructionContainmentCleanupError(
            f"worker leader identity {pid} is not pinned: {exc}"
        ) from exc
    return status is not None


def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
    """Reap the leader and verify that its complete process group is absent."""

    _worker_leader_exited_without_reaping(process.pid)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            os.kill(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError as exc:
            raise ReconstructionContainmentCleanupError(
                f"cannot kill worker leader {process.pid} after group signal denial: {exc}"
            ) from exc
    except OSError as exc:
        raise ReconstructionContainmentCleanupError(
            f"cannot kill worker process group {process.pid}: {exc}"
        ) from exc
    try:
        process.wait(timeout=_GROUP_CLEANUP_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ReconstructionContainmentCleanupError(
            f"cannot reap worker leader {process.pid}: {exc}"
        ) from exc

    deadline = time.monotonic() + _GROUP_CLEANUP_TIMEOUT_SECONDS
    while True:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        except OSError as exc:
            raise ReconstructionContainmentCleanupError(
                f"cannot verify worker process group {process.pid} is absent: {exc}"
            ) from exc
        if time.monotonic() >= deadline:
            raise ReconstructionContainmentCleanupError(
                f"worker process group {process.pid} remained after SIGKILL"
            )
        time.sleep(0.05)


def _require_sandbox_capability(sandbox_executable: str) -> None:
    """Fail before staging input when the host cannot create a sandbox."""

    executable = Path(sandbox_executable).resolve(strict=True)
    metadata = executable.stat()
    _probe_sandbox_capability(
        str(executable),
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
    )


@lru_cache(maxsize=8)
def _probe_sandbox_capability(
    sandbox_executable: str,
    device: int,
    inode: int,
    size: int,
    modified_ns: int,
) -> None:
    """Cache a probe against an immutable identity of the sandbox executable."""

    del device, inode, size, modified_ns
    try:
        completed = subprocess.run(
            [
                sandbox_executable,
                "-p",
                "(version 1) (allow default)",
                "/usr/bin/true",
            ],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env={"LANG": "C", "LC_ALL": "C", "PATH": "/usr/bin:/bin"},
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ReconstructionEnvironmentUnavailableError(
            f"macOS sandbox-exec capability probe failed: {type(exc).__name__}: {exc}"
        ) from exc
    if completed.returncode != 0:
        diagnostic = completed.stderr.decode("utf-8", errors="replace")[:1_000].strip()
        raise ReconstructionEnvironmentUnavailableError(
            "macOS sandbox-exec capability probe was denied "
            f"(exit {completed.returncode}): {diagnostic or 'no diagnostic'}"
        )


__all__ = [
    "ContainedWorkerOutcome",
    "DocumentReconstructionCoordinator",
    "ReconstructionContainmentError",
    "ReconstructionEnvironmentUnavailableError",
    "ReconstructionSourceDenialError",
    "ReconstructionWorkerCancelledError",
    "ReconstructionWorkerCpuError",
    "ReconstructionWorkerMemoryError",
    "ReconstructionWorkerOutputError",
    "ReconstructionWorkerTimeoutError",
]
