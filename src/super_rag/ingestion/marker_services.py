"""Explicitly owned, offline Marker service batch; importing this module starts nothing."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from super_rag.ingestion.components import RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE
from super_rag.ingestion.contracts import ReconstructionLimits
from super_rag.ingestion.isolation import (
    ReconstructionWorkerCancelledError,
    _process_tree_resident_bytes,
)
from super_rag.ingestion.marker_runtime import (
    MarkerLocalOcrConfig,
    MarkerRuntimeConfig,
    MarkerRuntimeError,
    _admit_local_layout_service,
    _escape_profile_path,
    _kill_group,
    _marker_environment,
    _sha256_file,
)


def _policy_table_recognition(payload: dict[str, Any]) -> Literal["native", "local_ocr"]:
    schema = payload.get("schema_version")
    if (
        schema == "ragi-marker-local-ocr.v1"
        and "table_recognition" not in payload
        and "cache_pdftext_pages" not in payload
    ):
        return "native"
    if (
        schema in {"ragi-marker-local-ocr.v2", "ragi-marker-local-ocr.v3"}
        and payload.get("table_recognition") == "local_ocr"
    ):
        return "local_ocr"
    raise MarkerRuntimeError("unsupported local Marker policy or table recognition")


class MarkerServiceBatch:
    """Share only this batch's services, serialize leases, and reap them on exit.

    There is no global service discovery or takeover. An unrelated listener is
    never adopted or killed. A job releases its lease without stopping services
    needed by the next job; exiting the batch waits for the current lease.
    """

    def __init__(
        self,
        policy: Path,
        *,
        scratch_root: Path,
        expected_policy_sha256: str | None = None,
        cancel_requested: Callable[[], bool] | None = None,
    ):
        self.expected_policy_sha256 = expected_policy_sha256
        self.cancel_requested = cancel_requested
        self.policy = policy
        self.scratch_root = scratch_root
        self._lock = threading.RLock()
        self._processes: list[subprocess.Popen[bytes]] = []
        self._states: list[Path] = []
        self._active = False
        self._leased = False
        self._stop = threading.Event()
        self._monitor: threading.Thread | None = None
        self._failure: str | None = None
        self.peak_service_resident_bytes = 0
        self.peak_combined_resident_bytes = 0
        self._child_pid: int | None = None
        self._sample_lock = threading.Lock()
        self._sample_started = time.monotonic()
        self._sample_count = 0
        self._sampled_role_peak_bytes: dict[str, int] = {}
        self._sampled_converter_peak_bytes = 0
        self._first_service_memory_violation: dict[str, Any] | None = None
        self._spawn_argv: list[list[str]] = []
        self._diagnostic_attempted = False
        self.diagnostic_write_error: str | None = None

    def __enter__(self) -> MarkerServiceBatch:
        with self._lock:
            if self._active or self._processes or self._stop.is_set():
                raise MarkerRuntimeError("Marker batch cannot be entered twice")
            self._check_cancel()
            policy_bytes = self.policy.read_bytes()
            if self.policy.is_symlink() or len(policy_bytes) > 8 * 1024**2:
                raise MarkerRuntimeError("Marker policy is unsafe")
            if (
                self.expected_policy_sha256 is not None
                and hashlib.sha256(policy_bytes).hexdigest() != self.expected_policy_sha256
            ):
                raise MarkerRuntimeError("queued Marker policy has changed")
            payload = json.loads(policy_bytes)
            table_recognition = _policy_table_recognition(payload)
            cache_pdftext_pages = payload.get("cache_pdftext_pages", True)
            page_batch_size = payload.get("page_batch_size")
            pdftext_workers = payload.get("pdftext_workers", 4)
            if payload.get("schema_version") == "ragi-marker-local-ocr.v3":
                if (
                    type(page_batch_size) is not int
                    or not 1 <= page_batch_size <= 16
                    or cache_pdftext_pages is not False
                    or type(pdftext_workers) is not int
                    or pdftext_workers != 1
                ):
                    raise MarkerRuntimeError("invalid bounded Marker policy")
            elif page_batch_size is not None or pdftext_workers != 4:
                raise MarkerRuntimeError("legacy Marker policy cannot select page batching")
            if type(cache_pdftext_pages) is not bool:
                raise MarkerRuntimeError("cache_pdftext_pages must be an explicit boolean")
            self.root = Path(payload["runtime_root"])
            if not self.root.is_absolute() or self.root.resolve() != self.root:
                raise MarkerRuntimeError("Marker runtime root must be an absolute canonical path")
            self.assets = self.root / "assets"
            required = {
                "venv/bin/marker_single",
                "requirements.lock",
                "llama-b11429/llama-server",
                "assets/layout/rfdetr_layout.pth",
                "assets/layout/config.json",
                "assets/layout/order/order_ar.pt",
                "assets/layout/order/config.json",
                "assets/ocr/surya-2.gguf",
                "assets/ocr/surya-2-mmproj.gguf",
                "assets/ocr-error/model.safetensors",
                "assets/ocr-error/config.json",
                "assets/ocr-error/tokenizer.json",
                "assets/fonts/GoNotoCurrent-Regular.ttf",
            }
            if not required.issubset(payload["files"]):
                raise MarkerRuntimeError(
                    "Marker prerequisite missing or changed: incomplete inventory"
                )
            actual = {"requirements.lock"}
            for base in ("assets", "llama-b11429", "venv"):
                for directory, names, files in os.walk(self.root / base):
                    if any((Path(directory) / n).is_symlink() for n in names):
                        raise MarkerRuntimeError(
                            "Marker runtime contains a symbolic-link directory"
                        )
                    names[:] = [n for n in names if n not in {".cache", "__pycache__"}]
                    for name in files:
                        path = Path(directory) / name
                        if not path.is_symlink() and path.is_file():
                            actual.add(str(path.relative_to(self.root)))
            if actual != set(payload["files"]):
                raise MarkerRuntimeError(
                    "Marker prerequisite missing or changed: inventory differs"
                )
            python_binary = (self.root / "venv/bin/python3.11").resolve(strict=True)
            if _sha256_file(python_binary) != payload.get("python_sha256"):
                raise MarkerRuntimeError("Marker Python executable differs from policy")
            self.policy_digest = hashlib.sha256(policy_bytes).hexdigest()
            self.maximum_service_bytes = payload["max_service_resident_bytes"]
            if (
                not isinstance(self.maximum_service_bytes, int)
                or not 1 <= self.maximum_service_bytes <= 8 * 1024**3
            ):
                raise MarkerRuntimeError("invalid Marker service memory bound")
            # The setup inventory pins the complete environment and assets, not
            # just an entry-point script whose imports could have changed.
            for relative, digest in payload["files"].items():
                self._check_cancel()
                path = self.root / relative
                if (
                    not path.is_relative_to(self.root)
                    or ".." in Path(relative).parts
                    or path.is_symlink()
                    or not path.is_file()
                    or _sha256_file(path) != digest
                ):
                    raise MarkerRuntimeError(f"Marker prerequisite missing or changed: {relative}")
            executable = self.root / "venv/bin/marker_single"
            if (
                payload["packages"].get("marker-pdf") != "2.0.0"
                or payload["packages"].get("surya-ocr") != "0.22.1"
            ):
                raise MarkerRuntimeError("local Marker package versions differ from policy")
            self.scratch_root.mkdir(parents=True, exist_ok=True)
            self.work = Path(
                tempfile.mkdtemp(prefix="marker-batch-", dir=self.scratch_root)
            ).resolve()
            environment = _marker_environment(self.root / "venv", self.work, 1)
            environment.update(
                {
                    "TORCH_DEVICE": "cpu",
                    "FAST_DETECTOR_DEVICE": "cpu",
                    "OMP_NUM_THREADS": "2",
                    "MKL_NUM_THREADS": "2",
                    "FAST_LAYOUT_NUM_THREADS": "2",
                    "FAST_LAYOUT_SERVER_MAX_BATCH": "1",
                    "OCR_ERROR_SERVER_MAX_BATCH": "1",
                    "FAST_LAYOUT_MODEL_CHECKPOINT": str(self.assets / "layout"),
                    "FAST_ORDER_MODEL_CHECKPOINT": str(self.assets / "layout/order"),
                    "OCR_ERROR_MODEL_CHECKPOINT": str(self.assets / "ocr-error"),
                }
            )
            python = self.root / "venv/bin/python3.11"
            self._models = [
                str(self.assets / "layout"),
                str(self.assets / "ocr-error"),
                "datalab-to/surya-ocr-2",
            ]
            try:
                for index, model in enumerate(self._models):
                    self._check_cancel()
                    with socket.socket() as reservation:
                        reservation.bind(("127.0.0.1", 0))
                        port = reservation.getsockname()[1]
                    if index < 2:
                        module = (
                            "surya.fast_layout.server" if index == 0 else "surya.ocr_error.server"
                        )
                        command = [
                            str(python),
                            "-B",
                            "-m",
                            module,
                            "--host",
                            "127.0.0.1",
                            "--port",
                            str(port),
                        ]
                    else:
                        command = [
                            str(self.root / "llama-b11429/llama-server"),
                            "-m",
                            str(self.assets / "ocr/surya-2.gguf"),
                            "--mmproj",
                            str(self.assets / "ocr/surya-2-mmproj.gguf"),
                            "--host",
                            "127.0.0.1",
                            "--port",
                            str(port),
                            "--parallel",
                            "1",
                            "--ctx-size",
                            "16384",
                            "--cache-ram",
                            "0",
                            "--threads",
                            "2",
                            "-ngl",
                            "99",
                            "--alias",
                            model,
                            "--jinja",
                            "--offline",
                            "--verbosity",
                            "3",
                        ]
                    profile = self.work / f"service-{index}.sb"
                    profile.write_text(
                        _service_sandbox(
                            self.root, self.work, port, python.resolve(), Path(command[0])
                        )
                    )
                    spawn_argv = ["/usr/bin/sandbox-exec", "-f", str(profile), *command]
                    with (self.work / f"service-{index}.log").open("wb") as log:
                        process = subprocess.Popen(
                            spawn_argv,
                            cwd=self.work,
                            env=environment,
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    self._processes.append(process)
                    self._spawn_argv.append(spawn_argv)
                    state = self.work / f"service-{index}.json"
                    state.write_text(
                        json.dumps(
                            {"pid": process.pid, "port": port, "model": model, "argv": spawn_argv}
                        )
                    )
                    self._states.append(state)
                    deadline = time.monotonic() + 120
                    while True:
                        self._check_cancel()
                        self._sample()
                        if process.poll() is not None:
                            raise MarkerRuntimeError(
                                f"Marker service {index} exited; see {self.work}"
                            )
                        if self._failure or time.monotonic() > deadline:
                            raise MarkerRuntimeError(
                                self._failure or "Marker service startup timed out"
                            )
                        try:
                            _admit_local_layout_service(state, model)
                            break
                        except MarkerRuntimeError:
                            time.sleep(0.2)
                self._config = MarkerRuntimeConfig(
                    executable=executable,
                    executable_sha256=_sha256_file(executable),
                    layout_service_state=self._states[0],
                    scratch_root=self.work / "conversions",
                    limits=ReconstructionLimits(),
                    layout_model=self._models[0],
                    local_ocr=MarkerLocalOcrConfig(
                        service_state=self._states[2],
                        quality_service_state=self._states[1],
                        asset_root=self.assets,
                        policy_sha256=self.policy_digest,
                        policy_payload=policy_bytes,
                    ),
                    table_recognition=table_recognition,
                    cache_pdftext_pages=cache_pdftext_pages,
                    page_batch_size=page_batch_size,
                    pdftext_workers=pdftext_workers,
                    resource_observer=self.observe_conversion,
                    component_registry_profile=RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE,
                )
                self._active = True
                self._monitor = threading.Thread(target=self._watch, daemon=True)
                self._monitor.start()
                return self
            except BaseException:
                self._cleanup()
                raise

    def _check_cancel(self) -> None:
        if self.cancel_requested is not None and self.cancel_requested():
            raise ReconstructionWorkerCancelledError("Marker preparation cancelled")

    @contextmanager
    def lease(self) -> Iterator[MarkerRuntimeConfig]:
        with self._lock:
            if not self._active or self._failure or self._leased:
                raise MarkerRuntimeError(
                    self._failure or "Marker batch is unavailable or already leased"
                )
            self._leased = True
            try:
                yield self._config
                if self._failure:
                    raise MarkerRuntimeError(self._failure)
            finally:
                self._child_pid = None
                self._leased = False

    def observe_conversion(self, pid: int) -> None:
        self._child_pid = pid
        self._sample()
        if self._failure:
            raise MarkerRuntimeError(self._failure)

    def _sample(self) -> None:
        # The lease lock spans conversion; use a separate lock so the watcher
        # continues enforcement while the conversion observer also samples.
        with self._sample_lock:
            roles = ("layout", "ocr_error", "ocr")
            samples = [
                (roles[index], process.pid, _process_tree_resident_bytes(process.pid))
                for index, process in enumerate(self._processes)
                if process.poll() is None
            ]
            current = sum(resident for _, _, resident in samples)
            child_pid = self._child_pid
            child = _process_tree_resident_bytes(child_pid) if child_pid else 0
            self._sample_count += 1
            for role, _, resident in samples:
                self._sampled_role_peak_bytes[role] = max(
                    self._sampled_role_peak_bytes.get(role, 0), resident
                )
            self._sampled_converter_peak_bytes = max(self._sampled_converter_peak_bytes, child)
            self.peak_service_resident_bytes = max(self.peak_service_resident_bytes, current)
            self.peak_combined_resident_bytes = max(
                self.peak_combined_resident_bytes, current + child
            )
            if sum(p.stat().st_size for p in self.work.glob("*.log")) > 64_000_000:
                self._failure = "Marker service logs exceeded their output bound"
            if current > self.maximum_service_bytes:
                if self._first_service_memory_violation is None:
                    self._first_service_memory_violation = {
                        "sample_index": self._sample_count,
                        "elapsed_seconds": time.monotonic() - self._sample_started,
                        "service_bound_bytes": self.maximum_service_bytes,
                        "service_resident_bytes": current,
                        "services": [
                            {"role": role, "pid": pid, "resident_bytes": resident}
                            for role, pid, resident in samples
                        ],
                        "converter_pid": child_pid,
                        "converter_resident_bytes": child,
                    }
                self._failure = "Marker services exceeded their separate aggregate memory bound"

    def _write_service_diagnostics(self) -> None:
        if not hasattr(self, "work"):
            return
        with self._sample_lock:
            if self._diagnostic_attempted:
                return
            self._diagnostic_attempted = True
            payload = json.dumps(
                {
                    "schema_version": "ragi-marker-service-resources.v1",
                    "measurement": "sampled_process_tree_resident_bytes_lower_bound_not_continuous_or_gpu_peak",
                    "policy_sha256": getattr(self, "policy_digest", None),
                    "service_bound_bytes": self.maximum_service_bytes,
                    "sample_count": self._sample_count,
                    "sampled_role_peak_bytes": dict(self._sampled_role_peak_bytes),
                    "sampled_converter_peak_bytes": self._sampled_converter_peak_bytes,
                    "sampled_service_peak_bytes": self.peak_service_resident_bytes,
                    "sampled_combined_peak_bytes": self.peak_combined_resident_bytes,
                    "first_service_memory_violation": self._first_service_memory_violation,
                    "spawn_argv": self._spawn_argv,
                    "failure": self._failure,
                },
                sort_keys=True,
                allow_nan=False,
            ).encode("utf-8")
        if len(payload) > 16_384:
            self.diagnostic_write_error = "service resource diagnostic exceeds its byte bound"
            return
        # Diagnostics are secondary to containment. Never follow/overwrite a
        # child-created path, and never replace the conversion/cleanup exception.
        try:
            descriptor = os.open(
                self.work / "service-resources.json",
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
        except OSError as exc:
            self.diagnostic_write_error = str(exc)[:1_000]

    def _watch(self) -> None:
        while not self._stop.wait(0.1):
            self._sample()
            if not self._failure and any(p.poll() is not None for p in self._processes):
                self._failure = "an owned Marker service stopped unexpectedly"
            if self._failure:
                for process in self._processes:
                    _kill_group(process)
                return

    def _cleanup(self) -> None:
        self._stop.set()
        if self._monitor:
            self._monitor.join(timeout=5)
        try:
            for process in reversed(self._processes):
                _kill_group(process)
        finally:
            self._active = False
            self._write_service_diagnostics()

    def __exit__(self, *args: object) -> None:
        with self._lock:
            if self._leased:
                raise MarkerRuntimeError("cannot close a batch inside its active lease")
            self._cleanup()


def _service_sandbox(root: Path, work: Path, port: int, python: Path, executable: Path) -> str:
    lines = [
        "(version 1)",
        '(import "system.sb")',
        "(deny default)",
        "(allow sysctl-read mach-lookup ipc-posix* process-info* signal iokit-open)",
        "(deny network*)",
        f'(allow network-bind network-inbound (local ip "localhost:{port}"))',
    ]
    for path in (
        Path("/System"),
        Path("/usr/share"),
        Path("/Library/Frameworks/Python.framework"),
        root,
        work,
    ):
        escaped = _escape_profile_path(path)
        lines += [
            f'(allow file-read-metadata file-test-existence (path-ancestors "{escaped}"))',
            f'(allow file-read* (subpath "{escaped}"))',
        ]
    for path in (
        executable,
        python,
        python.parent.parent / "Resources/Python.app/Contents/MacOS/Python",
    ):
        lines.append(f'(allow process-exec (literal "{_escape_profile_path(path)}"))')
    for literal in ("/dev/null", "/dev/urandom", "/private/etc/localtime"):
        lines.append(f'(allow file-read* (literal "{literal}"))')
    lines += [
        f'(allow file-write* (subpath "{_escape_profile_path(work)}"))',
        '(allow file-write* (literal "/dev/null"))',
    ]
    return "\n".join(lines) + "\n"
