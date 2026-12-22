"""Process-group cleanup must be proved before reconstruction evidence is removed."""

from __future__ import annotations

import os
import signal
from pathlib import Path

import pytest

from super_rag.ingestion import isolation
from super_rag.ingestion.contracts import WorkerOperation


class FakeProcess:
    def __init__(self, *, pid: int = 34567, returncode: int | None = None) -> None:
        self.pid = pid
        self.returncode = returncode
        self.direct_kills = 0
        self.waits = 0

    def poll(self) -> int | None:
        raise AssertionError("poll would reap the worker before group cleanup")

    def kill(self) -> None:
        raise AssertionError("Popen.kill may poll and reap the leader")

    def wait(self, *, timeout: float) -> int:
        assert timeout > 0
        self.waits += 1
        self.returncode = self.returncode if self.returncode is not None else -signal.SIGKILL
        return self.returncode


def _pin_process(
    monkeypatch: pytest.MonkeyPatch,
    process: FakeProcess,
    *,
    exited: bool = False,
) -> None:
    def observe(id_type: int, pid: int, options: int) -> object | None:
        assert id_type == os.P_PID
        assert pid == process.pid
        assert options == os.WEXITED | os.WNOHANG | os.WNOWAIT
        return object() if exited else None

    monkeypatch.setattr(isolation.os, "waitid", observe)


def test_group_signal_eperm_falls_back_to_direct_leader_kill_and_proves_absence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = FakeProcess()
    signals: list[int] = []
    _pin_process(monkeypatch, process)

    def denied_group_kill(pid: int, sent_signal: int) -> None:
        assert pid == process.pid
        signals.append(sent_signal)
        if sent_signal == signal.SIGKILL:
            raise PermissionError(1, "Operation not permitted")
        assert sent_signal == 0
        raise ProcessLookupError(3, "No such process")

    monkeypatch.setattr(isolation.os, "killpg", denied_group_kill)

    def direct_kill(pid: int, sent_signal: int) -> None:
        assert pid == process.pid
        assert sent_signal == signal.SIGKILL
        process.direct_kills += 1
        process.returncode = -signal.SIGKILL

    monkeypatch.setattr(isolation.os, "kill", direct_kill)

    isolation._kill_process_group(process)  # type: ignore[arg-type]

    assert signals == [signal.SIGKILL, 0]
    assert process.direct_kills == process.waits == 1


def test_leader_exit_does_not_prove_surviving_group_was_cleaned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = FakeProcess(returncode=0)
    signals: list[int] = []
    _pin_process(monkeypatch, process, exited=True)

    def surviving_group(pid: int, sent_signal: int) -> None:
        assert pid == process.pid
        signals.append(sent_signal)

    monkeypatch.setattr(isolation.os, "killpg", surviving_group)
    monkeypatch.setattr(isolation, "_GROUP_CLEANUP_TIMEOUT_SECONDS", 0.0001)

    with pytest.raises(isolation.ReconstructionContainmentCleanupError, match="process group"):
        isolation._kill_process_group(process)  # type: ignore[arg-type]

    assert signals[0] == signal.SIGKILL
    assert signals[1:] and all(sent_signal == 0 for sent_signal in signals[1:])
    assert process.waits == 1


def test_group_disappearance_race_is_success_after_leader_reap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = FakeProcess(returncode=0)
    signals: list[int] = []
    _pin_process(monkeypatch, process, exited=True)

    def absent_group(pid: int, sent_signal: int) -> None:
        assert pid == process.pid
        signals.append(sent_signal)
        raise ProcessLookupError(3, "No such process")

    monkeypatch.setattr(isolation.os, "killpg", absent_group)

    isolation._kill_process_group(process)  # type: ignore[arg-type]

    assert signals == [signal.SIGKILL, 0]
    assert process.waits == 1


def test_group_probe_permission_denial_is_fatal_after_direct_leader_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = FakeProcess()
    _pin_process(monkeypatch, process)

    def denied_group_signal(_pid: int, _sent_signal: int) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(isolation.os, "killpg", denied_group_signal)

    def direct_kill(pid: int, sent_signal: int) -> None:
        assert pid == process.pid
        assert sent_signal == signal.SIGKILL
        process.direct_kills += 1
        process.returncode = -signal.SIGKILL

    monkeypatch.setattr(isolation.os, "kill", direct_kill)

    with pytest.raises(
        isolation.ReconstructionContainmentCleanupError,
        match="cannot verify worker process group",
    ):
        isolation._kill_process_group(process)  # type: ignore[arg-type]

    assert process.direct_kills == process.waits == 1


def test_group_signal_precedes_leader_reap_and_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class OrderedProcess(FakeProcess):
        def wait(self, *, timeout: float) -> int:
            events.append("reap")
            return super().wait(timeout=timeout)

    process = OrderedProcess(returncode=0)

    def pinned_waitid(id_type: int, pid: int, options: int) -> object:
        assert (id_type, pid, options) == (
            os.P_PID,
            process.pid,
            os.WEXITED | os.WNOHANG | os.WNOWAIT,
        )
        events.append("pinned")
        return object()

    def group_signal(pid: int, sent_signal: int) -> None:
        assert pid == process.pid
        if sent_signal == signal.SIGKILL:
            events.append("group-kill")
            return
        events.append("group-probe")
        raise ProcessLookupError(3, "No such process")

    monkeypatch.setattr(isolation.os, "waitid", pinned_waitid)
    monkeypatch.setattr(isolation.os, "killpg", group_signal)

    isolation._kill_process_group(process)  # type: ignore[arg-type]

    assert events == ["pinned", "group-kill", "reap", "group-probe"]


def test_lost_child_identity_never_signals_a_possibly_reused_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = FakeProcess(returncode=0)

    def no_longer_owned(_id_type: int, _pid: int, _options: int) -> None:
        raise ChildProcessError("leader was already reaped")

    def forbidden_signal(_pid: int, _sent_signal: int) -> None:
        pytest.fail("a possibly reused process group was signalled")

    monkeypatch.setattr(isolation.os, "waitid", no_longer_owned)
    monkeypatch.setattr(isolation.os, "killpg", forbidden_signal)

    with pytest.raises(
        isolation.ReconstructionContainmentCleanupError,
        match="leader identity",
    ):
        isolation._kill_process_group(process)  # type: ignore[arg-type]

    assert process.waits == 0


def test_persistent_cleanup_failure_retains_job_and_chains_cancellation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    scratch = tmp_path / "scratch"
    process = FakeProcess()
    _pin_process(monkeypatch, process)

    monkeypatch.setattr(isolation.shutil, "which", lambda _name: "/usr/bin/sandbox-exec")
    monkeypatch.setattr(isolation, "_require_sandbox_capability", lambda _path: None)
    monkeypatch.setattr(isolation, "load_admitted_component_registry", lambda: [])
    monkeypatch.setattr(isolation.subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(
        isolation,
        "_kill_process_group",
        lambda _process: (_ for _ in ()).throw(
            isolation.ReconstructionContainmentCleanupError("process group remains active")
        ),
    )
    coordinator = isolation.DocumentReconstructionCoordinator(scratch_root=scratch)

    with pytest.raises(
        isolation.ReconstructionContainmentCleanupError,
        match="job evidence retained",
    ) as failure:
        coordinator.run(
            source,
            operation=WorkerOperation.preflight,
            run_id="cleanup-failure",
            document_id="document:cleanup-failure",
            document_version="raw:v1",
            cancel_requested=lambda: True,
        )

    assert isinstance(failure.value.__cause__, isolation.ReconstructionWorkerCancelledError)
    retained_jobs = list(scratch.iterdir())
    assert len(retained_jobs) == 1
    assert (retained_jobs[0] / "request.json").is_file()
    assert (retained_jobs[0] / "worker.log").is_file()


def test_coordinator_retains_evidence_when_leader_exits_but_group_survives(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    scratch = tmp_path / "scratch"
    process = FakeProcess(returncode=0)
    _pin_process(monkeypatch, process, exited=True)
    group_signals: list[int] = []

    def surviving_group(_pid: int, sent_signal: int) -> None:
        group_signals.append(sent_signal)

    monkeypatch.setattr(isolation.shutil, "which", lambda _name: "/usr/bin/sandbox-exec")
    monkeypatch.setattr(isolation, "_require_sandbox_capability", lambda _path: None)
    monkeypatch.setattr(isolation, "load_admitted_component_registry", lambda: [])
    monkeypatch.setattr(isolation.subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(isolation.os, "killpg", surviving_group)
    monkeypatch.setattr(isolation, "_GROUP_CLEANUP_TIMEOUT_SECONDS", 0.0001)
    coordinator = isolation.DocumentReconstructionCoordinator(scratch_root=scratch)

    with pytest.raises(
        isolation.ReconstructionContainmentCleanupError,
        match="job evidence retained",
    ):
        coordinator.run(
            source,
            operation=WorkerOperation.preflight,
            run_id="leader-exited-group-survives",
            document_id="document:leader-exited-group-survives",
            document_version="raw:v1",
        )

    assert group_signals[0] == signal.SIGKILL
    assert 0 in group_signals[1:]
    retained_jobs = list(scratch.iterdir())
    assert len(retained_jobs) == 1
    assert (retained_jobs[0] / "request.json").is_file()
