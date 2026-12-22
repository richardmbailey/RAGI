"""Manage the optional, pinned local passage reranker for the shared launcher."""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import urlsplit

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, StrictBool

from super_rag.ragi.knowledge_body import _atomic_replace_file
from super_rag.ragi.reranker_server import model_manifest_digest
from super_rag.retrieval.learned_profiles import QWEN3_RERANKER_4B_CLEAN_MODEL as MODEL
from super_rag.retrieval.local_reranker import LocalRerankerError, LoopbackRerankerProvider

RERANKER_PATH = "/api/v1/settings/reranker"
LOGGER = logging.getLogger(__name__)


class RerankerUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: StrictBool
    consent_to_install: StrictBool = False


class RerankerSetup:
    def __init__(self, root: Path) -> None:
        self.preference = root / "state" / "use-local-reranker"
        self.directory = root / "models" / "qwen3-reranker-4b"
        self.weights = self.directory / MODEL.model_revision
        # Executables belong to the local app installation, outside imported libraries.
        self.python = Path(sys.prefix) / "reranker-runtime" / "bin" / "python"
        self.provider = LoopbackRerankerProvider(MODEL)
        self.process: subprocess.Popen | None = None
        self.lock = Lock()
        self.error: str | None = None

    def requested(self) -> bool:
        return self.preference.is_file() and self.preference.read_bytes() == b"on\n"

    def save(self, enabled: bool) -> None:
        _atomic_replace_file(self.preference, b"on\n" if enabled else b"off\n", mode=0o600)

    def ready(self) -> bool:
        try:
            return self.provider.readiness(timeout_seconds=1)
        except (LocalRerankerError, OSError):
            return False

    def installed(self) -> bool:
        return self.python.is_file() and self.weights.is_dir()

    def install(self) -> None:
        project = Path(__file__).resolve().parents[3]
        uv = shutil.which("uv")
        if not uv or not (project / "uv.lock").is_file():
            raise HTTPException(503, detail="reranker_launcher_required")
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "setup.log").open("ab") as log:
            subprocess.run(
                [
                    uv,
                    "sync",
                    "--frozen",
                    "--extra",
                    "nli",
                    "--no-install-project",
                    "--python",
                    sys.executable,
                ],
                cwd=project,
                env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(self.python.parents[1])},
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=1800,
            )
            if self.weights.is_dir():
                try:
                    if model_manifest_digest(self.weights) == MODEL.model_manifest_digest:
                        return
                except ValueError:
                    # Retain an incomplete or unverified installation until its replacement passes.
                    pass
            with TemporaryDirectory(prefix=".download-", dir=self.directory) as temp:
                stage = Path(temp) / "weights"
                subprocess.run(
                    [
                        str(self.python.with_name("hf")),
                        "download",
                        MODEL.model_id,
                        "--revision",
                        MODEL.model_revision,
                        "--local-dir",
                        str(stage),
                    ],
                    cwd=project,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=7200,
                )
                # hf writes download bookkeeping alongside the official files.
                cache = stage / ".cache"
                if cache.is_dir():
                    shutil.rmtree(cache)
                if model_manifest_digest(stage) != MODEL.model_manifest_digest:
                    raise HTTPException(503, detail="reranker_download_verification_failed")
                backup = self.directory / f"unverified-{time.time_ns()}"
                if self.weights.exists():
                    self.weights.rename(backup)
                try:
                    stage.rename(self.weights)
                except OSError:
                    if backup.exists():
                        backup.rename(self.weights)
                    raise

    def ensure_ready(self, *, consent: bool) -> None:
        if self.ready():
            return
        if not self.installed() or (consent and self.error):
            if not consent:
                raise HTTPException(409, detail="reranker_install_consent_required")
            try:
                self.install()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                LOGGER.warning("Local reranker installation failed: %s", exc)
                raise HTTPException(503, detail="reranker_install_failed") from exc
        self.start()

    def start(self) -> None:
        self.close()
        with (self.directory / "service.log").open("ab") as log:
            self.process = subprocess.Popen(
                [
                    str(self.python),
                    str(Path(__file__).with_name("reranker_server.py")),
                    "--model-root",
                    str(self.weights),
                    "--model-revision",
                    MODEL.model_revision,
                    "--expected-manifest-digest",
                    MODEL.model_manifest_digest,
                    "--port",
                    str(urlsplit(self.provider.profile.endpoint).port),
                    "--device",
                    "mps" if sys.platform == "darwin" and platform.machine() == "arm64" else "cpu",
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        deadline = time.monotonic() + 180
        while self.process.poll() is None and time.monotonic() < deadline:
            if self.ready():
                return
            time.sleep(0.5)
        self.close()
        raise HTTPException(503, detail="reranker_start_failed")

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process = None
