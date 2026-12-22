"""Run a pinned local Marker installation against one preflighted PDF.

Marker's fast layout client talks to a local model service. The converter is
contained by a deny-default macOS profile that permits only that loopback port,
the admitted runtime and source, and its disposable output directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from super_rag.corpus.canonical import ContentHash, verify_content
from super_rag.ingestion.components import ReconstructionRegistryProfile
from super_rag.ingestion.contracts import (
    DocumentPreflightRecord,
    ReconstructionLimits,
    WorkerOperation,
    WorkerStatus,
)
from super_rag.ingestion.isolation import (
    DocumentReconstructionCoordinator,
    ReconstructionWorkerCancelledError,
    _apply_resource_limits,
    _process_tree_resident_bytes,
)
from super_rag.ingestion.progress import (
    DocumentPreparationStage,
    DocumentPreparationUnit,
    DocumentPreparationUpdate,
)

_MARKER_VERSION = "2.0.0"
_LAYOUT_MODEL = "hf://datalab-to/surya_layout2"
_HEX_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_MAX_MARKER_JSON_BYTES = 128 * 1024 * 1024


class MarkerRuntimeError(RuntimeError):
    """A Marker conversion or its contained environment failed closed."""


class MarkerConversionTimeoutError(MarkerRuntimeError):
    """Marker exceeded its own conversion deadline after PDF admission."""


@dataclass(frozen=True)
class MarkerLocalOcrConfig:
    """Explicit offline service endpoints supplied by an owned ingestion batch."""

    service_state: Path
    quality_service_state: Path
    asset_root: Path
    policy_sha256: str
    policy_payload: bytes | None = None


@dataclass(frozen=True)
class MarkerRuntimeConfig:
    executable: Path
    executable_sha256: str
    layout_service_state: Path
    scratch_root: Path
    limits: ReconstructionLimits
    cancel_requested: Callable[[], bool] | None = None
    progress: Callable[..., None] | None = None
    allow_inert_link_annotations: bool = True
    local_ocr: MarkerLocalOcrConfig | None = None
    layout_model: str = _LAYOUT_MODEL
    resource_observer: Callable[[int], None] | None = None
    component_registry_profile: ReconstructionRegistryProfile = "reference.v1"
    table_recognition: Literal["native", "local_ocr"] = "native"
    cache_pdftext_pages: bool = True
    page_batch_size: int | None = None
    pdftext_workers: int = 4
    pdf_tool_library_root: Path | None = None


if TYPE_CHECKING:
    from super_rag.ingestion.marker_provider_payload import MarkerMetadataContext


@dataclass(frozen=True)
class ContainedMarkerResult:
    native_json: bytes
    marker_meta_json: bytes
    preflight: DocumentPreflightRecord
    preflight_payload: bytes
    component_registry_payload: bytes
    source_sha256: str
    source_preflight_hash: ContentHash
    executable_sha256: str
    layout_model: str
    layout_port: int
    elapsed_seconds: float
    ocr_policy_sha256: str | None = None
    ocr_policy_payload: bytes | None = None
    table_recognition: Literal["native", "local_ocr"] = "native"
    cache_pdftext_pages: bool = True
    page_batch_size: int | None = None
    pdftext_workers: int = 4
    driver_sha256: str | None = None
    provider_records_json: bytes | None = None

    @cached_property
    def metadata_context(self) -> MarkerMetadataContext:
        from super_rag.ingestion.marker_provider_payload import hydrate_marker_metadata
        return hydrate_marker_metadata(self.marker_meta_json, self.provider_records_json,
            source_sha256=self.source_sha256, driver_sha256=self.driver_sha256,
            page_indexes=list(range(self.preflight.page_count)))


def _table_recognition_options(config: MarkerRuntimeConfig) -> dict[str, float | bool]:
    if type(config.pdftext_workers) is not int or config.pdftext_workers not in {1, 4}:
        raise MarkerRuntimeError("invalid PDF text worker count")
    if config.page_batch_size is not None and (
        type(config.page_batch_size) is not int or not 1 <= config.page_batch_size <= 16
    ):
        raise MarkerRuntimeError("invalid Marker page batch size")
    if type(config.cache_pdftext_pages) is not bool:
        raise MarkerRuntimeError("table cache setting must be a boolean")
    if config.table_recognition == "native":
        if (
            not config.cache_pdftext_pages
            or config.page_batch_size is not None
            or config.pdftext_workers != 4
        ):
            raise MarkerRuntimeError("native table policy cannot change the character cache")
        return {}
    if config.table_recognition != "local_ocr" or config.local_ocr is None:
        raise MarkerRuntimeError("table recognition requires local OCR services")
    # The pinned upstream reconstruction score is bounded by one. Use the
    # documented fallback for table crops while preserving native prose.
    return {
        "min_recon_score": 1.01,
        **({"cache_pdftext_pages": False} if not config.cache_pdftext_pages else {}),
        **({"pdftext_workers": 1} if config.pdftext_workers == 1 else {}),
    }


def run_marker_contained(
    source: Path,
    *,
    config: MarkerRuntimeConfig,
    run_id: str,
    document_id: str,
    document_version: str,
) -> ContainedMarkerResult:
    """Preflight one source, then convert it with the local offline layout model."""

    table_options = _table_recognition_options(config)
    executable, runtime_root, python_binary = _admit_executable(config)
    port = _admit_local_layout_service(config.layout_service_state, config.layout_model)
    ocr_ports: tuple[int, ...] = ()
    if config.local_ocr is not None:
        if not _HEX_DIGEST.fullmatch(config.local_ocr.policy_sha256):
            raise MarkerRuntimeError("local OCR policy digest is invalid")
        ocr_ports = (
            _admit_local_layout_service(config.local_ocr.service_state, "datalab-to/surya-ocr-2"),
            _admit_local_layout_service(
                config.local_ocr.quality_service_state,
                str(config.local_ocr.asset_root / "ocr-error"),
            ),
        )
    coordinator = DocumentReconstructionCoordinator(
        scratch_root=config.scratch_root / "preflight",
        component_registry_profile=config.component_registry_profile,
        pdf_tool_library_root=config.pdf_tool_library_root,
    )
    if config.progress is not None:
        config.progress(
            DocumentPreparationUpdate(
                run_id=run_id,
                stage=DocumentPreparationStage.checking_document,
                completed_units=0,
                unit=DocumentPreparationUnit.steps,
            )
        )
    preflight_outcome = coordinator.run(
        source,
        operation=WorkerOperation.preflight,
        run_id=run_id,
        document_id=document_id,
        document_version=document_version,
        limits=config.limits,
        allow_http_link_annotations=config.allow_inert_link_annotations,
        cancel_requested=config.cancel_requested,
    )
    if preflight_outcome.result.status != WorkerStatus.completed:
        raise MarkerRuntimeError("PDF preflight did not admit this source")
    preflight_payload = preflight_outcome.artifact_payloads["preflight"]
    preflight = DocumentPreflightRecord.model_validate_json(preflight_payload)
    registry_payload = preflight_outcome.artifact_payloads["component-registry"]
    if config.progress is not None:
        config.progress(
            DocumentPreparationUpdate(
                run_id=run_id,
                stage=DocumentPreparationStage.extracting_document,
                completed_units=0,
                unit=DocumentPreparationUnit.steps,
            )
        )
    if config.scratch_root.is_symlink() or config.scratch_root == Path(config.scratch_root.anchor):
        raise MarkerRuntimeError("Marker scratch root is unsafe")
    config.scratch_root.mkdir(parents=True, exist_ok=True)
    job_root = Path(tempfile.mkdtemp(prefix="marker-job-", dir=config.scratch_root)).resolve()
    start = time.monotonic()
    try:
        input_dir = job_root / "input"
        output_dir = job_root / "output"
        tmp_dir = job_root / "tmp"
        for directory in (input_dir, output_dir, tmp_dir):
            directory.mkdir(mode=0o700)
        staged = input_dir / "source.pdf"
        _copy_source(source, staged, preflight.raw_file_hash, config.limits.max_file_bytes)
        input_dir.chmod(0o500)
        profile = job_root / "sandbox.sb"
        profile.write_text(
            _marker_sandbox_profile(
                job_root=job_root,
                executable=executable,
                runtime_root=runtime_root,
                python_binary=python_binary,
                port=port,
                extra_ports=ocr_ports,
                asset_root=config.local_ocr.asset_root if config.local_ocr else None,
            ),
            encoding="utf-8",
        )
        profile.chmod(0o400)
        environment = _marker_environment(runtime_root, tmp_dir, port)
        if config.local_ocr is not None:
            environment.update(_local_ocr_environment(config.local_ocr, ocr_ports))
        command = [
            "/usr/bin/sandbox-exec",
            "-f",
            str(profile),
            str(executable),
            str(staged),
            "--mode",
            "fast",
            "--output_format",
            "json",
            "--output_dir",
            str(output_dir),
            "--disable_tqdm",
        ]
        driver_digest = None
        if table_options:
            options_file = job_root / "conversion-config.json"
            effective_options = dict(table_options)
            if config.page_batch_size is not None:
                effective_options.update(
                    ragi_page_count=preflight.page_count,
                    ragi_page_batch_size=config.page_batch_size,
                    ragi_max_rendered_pixels_per_page=preflight.limits.max_rendered_pixels_per_page,
                )
            options_file.write_text(json.dumps(effective_options), encoding="utf-8")
            options_file.chmod(0o400)
            command.extend(["--config_json", str(options_file)])
            if config.page_batch_size is not None:
                driver_source = Path(__file__).with_name("marker_page_driver.py")
                if driver_source.is_symlink() or driver_source.stat().st_size > 100_000:
                    raise MarkerRuntimeError("Marker page driver is unsafe")
                driver_payload = driver_source.read_bytes()
                driver_digest = hashlib.sha256(driver_payload).hexdigest()
                driver = job_root / "marker_page_driver.py"
                driver.write_bytes(driver_payload)
                driver.chmod(0o400)
                command = [
                    "/usr/bin/sandbox-exec",
                    "-f",
                    str(profile),
                    str(runtime_root / "bin/python3.11"),
                    str(driver),
                    str(staged),
                    str(output_dir),
                    str(options_file),
                ]
        if config.local_ocr is None:
            command.append("--disable_ocr")
        log = job_root / "marker.log"
        with log.open("wb") as stream:
            process = subprocess.Popen(
                command,
                cwd=job_root,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=lambda: _apply_resource_limits(config.limits),
            )
            try:
                _wait_for_marker(
                    process,
                    start=start,
                    limits=config.limits,
                    output_dir=output_dir,
                    tmp_dir=tmp_dir,
                    log=log,
                    resource_observer=config.resource_observer,
                    cancel_requested=config.cancel_requested,
                )
            except BaseException:
                _kill_group(process)
                raise
        if process.returncode != 0:
            diagnostic = log.read_text(encoding="utf-8", errors="replace")[-2_000:]
            raise MarkerRuntimeError(
                f"contained Marker exited with status {process.returncode}: {diagnostic}"
            )
        _check_output_quota(output_dir, tmp_dir, log, config.limits)
        json_file, meta_file = _admit_marker_outputs(output_dir)
        native_json = _read_bounded_regular(json_file, _MAX_MARKER_JSON_BYTES)
        meta_json = _read_bounded_regular(meta_file, 2 * 1024 * 1024)
        try:
            metadata = json.loads(meta_json)
        except json.JSONDecodeError as exc:
            raise MarkerRuntimeError("Marker metadata is not JSON") from exc
        if not isinstance(metadata, dict):
            raise MarkerRuntimeError("Marker metadata must be an object")
        from super_rag.ingestion.marker_provider_payload import (
            MAX_PROVIDER_BYTES,
            PROVIDER_FILENAME,
        )
        provider_path = meta_file.parent / PROVIDER_FILENAME
        provider_payload = (
            _read_bounded_regular(provider_path, MAX_PROVIDER_BYTES)
            if provider_path.exists() else None
        )
        source_payload = _read_bounded_regular(staged, config.limits.max_file_bytes)
        verify_content(source_payload, preflight.raw_file_hash)
        result = ContainedMarkerResult(
            provider_records_json=provider_payload,
            native_json=native_json,
            marker_meta_json=meta_json,
            preflight=preflight,
            preflight_payload=preflight_payload,
            component_registry_payload=registry_payload,
            source_sha256=hashlib.sha256(source_payload).hexdigest(),
            source_preflight_hash=preflight.raw_file_hash,
            executable_sha256=config.executable_sha256,
            layout_model=config.layout_model,
            layout_port=port,
            elapsed_seconds=time.monotonic() - start,
            ocr_policy_sha256=config.local_ocr.policy_sha256 if config.local_ocr else None,
            ocr_policy_payload=config.local_ocr.policy_payload if config.local_ocr else None,
            table_recognition=config.table_recognition,
            cache_pdftext_pages=config.cache_pdftext_pages,
            page_batch_size=config.page_batch_size,
            pdftext_workers=config.pdftext_workers,
            driver_sha256=driver_digest,
        )
        _ = result.metadata_context
        return result
    finally:
        staged_input_dir = job_root / "input"
        if staged_input_dir.is_dir() and not staged_input_dir.is_symlink():
            staged_input_dir.chmod(0o700)
        shutil.rmtree(job_root)


def _admit_executable(config: MarkerRuntimeConfig) -> tuple[Path, Path, Path]:
    if not _HEX_DIGEST.fullmatch(config.executable_sha256):
        raise MarkerRuntimeError("Marker executable SHA-256 must be a lowercase digest")
    executable = config.executable.absolute()
    if executable.is_symlink() or not executable.is_file() or not os.access(executable, os.X_OK):
        raise MarkerRuntimeError("Marker executable is unavailable or unsafe")
    if _sha256_file(executable) != config.executable_sha256:
        raise MarkerRuntimeError("Marker executable differs from its pinned SHA-256")
    runtime_root = executable.parent.parent.resolve()
    if executable.parent != runtime_root / "bin" or executable.name != "marker_single":
        raise MarkerRuntimeError("Marker executable must be inside its own virtual environment")
    distribution = list(
        (runtime_root / "lib").glob(
            f"python*/site-packages/marker_pdf-{_MARKER_VERSION}.dist-info/METADATA"
        )
    )
    if len(distribution) != 1 or distribution[0].is_symlink():
        raise MarkerRuntimeError(f"Marker {_MARKER_VERSION} package metadata is unavailable")
    metadata = distribution[0].read_text(encoding="utf-8", errors="replace")
    if f"Name: marker-pdf\nVersion: {_MARKER_VERSION}\n" not in metadata:
        raise MarkerRuntimeError("Marker package identity differs from the admitted version")
    python_binary = (runtime_root / "bin/python3.11").resolve(strict=True)
    if not python_binary.is_file():
        raise MarkerRuntimeError("Marker Python executable is unavailable")
    return executable, runtime_root, python_binary


def _admit_local_layout_service(state_path: Path, expected_model: str = _LAYOUT_MODEL) -> int:
    state = state_path.absolute()
    if state.is_symlink() or not state.is_file() or state.stat().st_size > 4_096:
        raise MarkerRuntimeError("local layout service state is unavailable or unsafe")
    try:
        payload = json.loads(state.read_bytes())
        port = payload["port"]
        pid = payload["pid"]
        model = payload["model"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise MarkerRuntimeError("local layout service state is invalid") from exc
    if (
        isinstance(port, bool)
        or not isinstance(port, int)
        or not 1 <= port <= 65_535
        or isinstance(pid, bool)
        or not isinstance(pid, int)
        or pid <= 0
        or model != expected_model
    ):
        raise MarkerRuntimeError("local layout service identity does not match Marker")
    try:
        os.kill(pid, 0)
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models")
        with urllib.request.urlopen(request, timeout=2) as response:
            body = response.read(8_193)
        if len(body) > 8_192:
            raise MarkerRuntimeError("local layout service response is oversized")
        models = json.loads(body)["data"]
    except (OSError, urllib.error.URLError, ValueError, KeyError, TypeError) as exc:
        raise MarkerRuntimeError("local layout service did not pass its health check") from exc
    if not isinstance(models, list) or expected_model not in {
        item.get("id") for item in models if isinstance(item, dict)
    }:
        raise MarkerRuntimeError("local layout service reports another model")
    return port


def _copy_source(
    source: Path, target: Path, expected_identity: ContentHash, maximum_bytes: int
) -> None:
    if source.is_symlink() or not source.is_file():
        raise MarkerRuntimeError("preflighted source changed before Marker staging")
    if source.stat().st_size > maximum_bytes:
        raise MarkerRuntimeError("preflighted source now exceeds its byte limit")
    with source.open("rb") as stream, target.open("xb") as staged:
        copied = 0
        while block := stream.read(1024 * 1024):
            copied += len(block)
            if copied > maximum_bytes:
                raise MarkerRuntimeError("preflighted source grew while being staged")
            staged.write(block)
    target.chmod(0o400)
    try:
        verify_content(target.read_bytes(), expected_identity)
    except ValueError as exc:
        raise MarkerRuntimeError("preflighted source changed before Marker staging") from exc
    if source.stat().st_size != copied:
        raise MarkerRuntimeError("preflighted source changed before Marker staging")


def _marker_sandbox_profile(
    *,
    job_root: Path,
    executable: Path,
    runtime_root: Path,
    python_binary: Path,
    port: int,
    extra_ports: tuple[int, ...] = (),
    asset_root: Path | None = None,
) -> str:
    python_app = python_binary.parent.parent / "Resources/Python.app/Contents/MacOS/Python"
    read_roots: tuple[Path, ...] = (
        Path("/System"),
        Path("/Library/Frameworks/Python.framework"),
        Path("/Library/Fonts"),
        Path("/usr/share"),
        Path("/private/etc/ssl"),
        runtime_root,
        job_root,
    )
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
        f'(allow network-outbound (remote ip "localhost:{port}"))',
    ]
    for extra in extra_ports:
        if isinstance(extra, bool) or not isinstance(extra, int) or not 1 <= extra <= 65535:
            raise MarkerRuntimeError("local OCR port is invalid")
        lines.append(f'(allow network-outbound (remote ip "localhost:{extra}"))')
    if asset_root is not None:
        read_roots += (asset_root,)
    for root in read_roots:
        escaped = _escape_profile_path(root)
        lines.extend(
            (
                f'(allow file-read-metadata file-test-existence (path-ancestors "{escaped}"))',
                f'(allow file-read* (subpath "{escaped}"))',
            )
        )
    for literal in (Path("/dev/null"), Path("/dev/urandom"), Path("/private/etc/localtime")):
        lines.append(f'(allow file-read* (literal "{_escape_profile_path(literal)}"))')
    for allowed in (executable, python_binary, python_app):
        if allowed.is_file():
            lines.append(f'(allow process-exec (literal "{_escape_profile_path(allowed)}"))')
    for writable in (job_root / "output", job_root / "tmp"):
        lines.append(f'(allow file-write* (subpath "{_escape_profile_path(writable)}"))')
    lines.append(
        f'(deny file-write* (literal "{_escape_profile_path(job_root / "input/source.pdf")}"))'
    )
    return "\n".join(lines) + "\n"


def _marker_environment(runtime_root: Path, tmp_dir: Path, port: int) -> dict[str, str]:
    return {
        "PATH": f"{runtime_root / 'bin'}:/usr/bin:/bin",
        "HOME": str(tmp_dir),
        "TMPDIR": str(tmp_dir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "S3_BASE_URL": "",
        "FAST_LAYOUT_SERVER_URL": f"http://127.0.0.1:{port}",
        "FAST_LAYOUT_SERVER_AUTOSTART": "false",
        "SURYA_INFERENCE_AUTOSTART": "false",
        "OCR_ERROR_SERVER_AUTOSTART": "false",
        "DETECTOR_SERVER_AUTOSTART": "false",
    }


def _local_ocr_environment(config: MarkerLocalOcrConfig, ports: tuple[int, ...]) -> dict[str, str]:
    return {
        "FONT_PATH": str(config.asset_root / "fonts/GoNotoCurrent-Regular.ttf"),
        "ARTIFACT_URL": "",
        "SURYA_INFERENCE_BACKEND": "llamacpp",
        "SURYA_INFERENCE_URL": f"http://127.0.0.1:{ports[0]}/v1",
        "SURYA_INFERENCE_PARALLEL": "1",
        "OCR_ERROR_SERVER_URL": f"http://127.0.0.1:{ports[1]}",
        "OCR_ERROR_MODEL_CHECKPOINT": str(config.asset_root / "ocr-error"),
        "FAST_LAYOUT_MODEL_CHECKPOINT": str(config.asset_root / "layout"),
        "FAST_ORDER_MODEL_CHECKPOINT": str(config.asset_root / "layout/order"),
    }


def _wait_for_marker(
    process: subprocess.Popen[bytes],
    *,
    start: float,
    limits: ReconstructionLimits,
    output_dir: Path,
    tmp_dir: Path,
    log: Path,
    resource_observer: Callable[[int], None] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
) -> None:
    while process.poll() is None:
        if cancel_requested is not None and cancel_requested():
            raise ReconstructionWorkerCancelledError("Marker conversion cancelled")
        if resource_observer is not None:
            resource_observer(process.pid)
        if _process_tree_resident_bytes(process.pid) > limits.max_memory_bytes:
            raise MarkerRuntimeError("contained Marker exceeded its memory limit")
        _check_output_quota(output_dir, tmp_dir, log, limits)
        if time.monotonic() - start > limits.max_wall_seconds:
            raise MarkerConversionTimeoutError("contained Marker exceeded its wall-clock limit")
        time.sleep(0.1)


def _check_output_quota(output_dir: Path, tmp_dir: Path, log: Path,
                        limits: ReconstructionLimits) -> None:
    output_bytes, output_files = _directory_usage(output_dir, tmp_dir)
    output_bytes += log.stat().st_size
    if output_bytes > limits.max_output_bytes or output_files > limits.max_output_files:
        raise MarkerRuntimeError("contained Marker exceeded its output quota")


def _directory_usage(*roots: Path) -> tuple[int, int]:
    total_bytes = 0
    count = 0
    for root in roots:
        for directory, names, files in os.walk(root, followlinks=False):
            if any((Path(directory) / name).is_symlink() for name in names):
                raise MarkerRuntimeError("contained Marker produced a symbolic-link directory")
            for name in files:
                path = Path(directory) / name
                st = path.lstat()
                if not stat.S_ISREG(st.st_mode):
                    raise MarkerRuntimeError("contained Marker produced a non-regular file")
                total_bytes += st.st_size
                count += 1
    return total_bytes, count


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def _admit_marker_outputs(output_dir: Path) -> tuple[Path, Path]:
    _directory_usage(output_dir)
    files = sorted(path for path in output_dir.rglob("*") if path.is_file())
    provider_files = [path for path in files if path.name == "provider-records.json"]
    files = [path for path in files if path.name != "provider-records.json"]
    if len(provider_files) > 1:
        raise MarkerRuntimeError("duplicate provider output")
    if len(files) != 2:
        raise MarkerRuntimeError("Marker did not produce exactly one JSON and metadata file")
    json_files = [
        path for path in files if path.suffix == ".json" and not path.name.endswith("_meta.json")
    ]
    meta_files = [path for path in files if path.name.endswith("_meta.json")]
    if len(json_files) != 1 or len(meta_files) != 1 or json_files[0].parent != meta_files[0].parent:
        raise MarkerRuntimeError("Marker output layout is unsupported")
    if json_files[0].is_symlink() or meta_files[0].is_symlink():
        raise MarkerRuntimeError("Marker output cannot be a symbolic link")
    try:
        metadata = json.loads(_read_bounded_regular(meta_files[0], 2 * 1024 * 1024))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise MarkerRuntimeError("Marker metadata is not JSON") from exc
    if not isinstance(metadata, dict):
        raise MarkerRuntimeError("Marker metadata must be an object")
    descriptor = metadata.get("ragi_provider_records")
    if bool(provider_files) != ("ragi_provider_records" in metadata):
        raise MarkerRuntimeError("missing or orphan provider output")
    if provider_files and (
        provider_files[0].parent != meta_files[0].parent or provider_files[0].is_symlink()
        or not isinstance(descriptor, dict)
        or descriptor.get("filename") != "provider-records.json"
    ):
        raise MarkerRuntimeError("invalid provider output path")
    return json_files[0], meta_files[0]


def _read_bounded_regular(path: Path, maximum: int) -> bytes:
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_size > maximum:
        raise MarkerRuntimeError("Marker output is not a bounded regular file")
    with path.open("rb") as stream:
        data = stream.read(maximum + 1)
    if len(data) > maximum or len(data) != st.st_size:
        raise MarkerRuntimeError("Marker output changed while being read")
    return data


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _escape_profile_path(path: Path) -> str:
    text = str(path)
    if not path.is_absolute() or any(character in text for character in ('"', "\\", "\n", "\r")):
        raise MarkerRuntimeError("Marker sandbox path is unsafe")
    return text
