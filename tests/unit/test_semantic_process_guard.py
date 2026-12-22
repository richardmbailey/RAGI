"""Subprocess proof that parent-pipe loss reaps semantic provider work."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def test_parent_pipe_close_terminates_and_reaps_provider_child(tmp_path: Path) -> None:
    child_pid_path = tmp_path / "child.pid"
    spec = tmp_path / "guard.json"
    spec.write_text(
        json.dumps(
            {
                "command": [
                    sys.executable,
                    "-c",
                    (
                        "import os,time,pathlib; "
                        f"pathlib.Path({str(child_pid_path)!r}).write_text(str(os.getpid())); "
                        "time.sleep(60)"
                    ),
                ],
                "cwd": str(tmp_path),
            }
        ),
        encoding="utf-8",
    )
    os.chmod(spec, 0o600)
    read_fd, write_fd = os.pipe()
    guard = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "super_rag.semantic.process_guard",
            "--spec",
            str(spec),
            "--parent-fd",
            str(read_fd),
        ],
        pass_fds=(read_fd,),
        start_new_session=True,
    )
    os.close(read_fd)
    deadline = time.monotonic() + 5
    while not child_pid_path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    child_pid = int(child_pid_path.read_text(encoding="utf-8"))

    os.close(write_fd)

    assert guard.wait(timeout=5) == 125
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.01)
    else:
        raise AssertionError("provider child remained live after parent-pipe closure")


def test_parent_pipe_close_terminates_provider_descendant_group(tmp_path: Path) -> None:
    child_pid_path = tmp_path / "child.pid"
    descendant_pid_path = tmp_path / "descendant.pid"
    spec = tmp_path / "guard-descendant.json"
    child_program = (
        "import os,pathlib,subprocess,sys,time; "
        f"pathlib.Path({str(child_pid_path)!r}).write_text(str(os.getpid())); "
        "subprocess.Popen([sys.executable, '-c', "
        f"\"import os,pathlib,time; pathlib.Path({str(descendant_pid_path)!r}).write_text(str(os.getpid())); time.sleep(60)\"]); "
        "time.sleep(60)"
    )
    spec.write_text(
        json.dumps(
            {
                "command": [sys.executable, "-c", child_program],
                "cwd": str(tmp_path),
            }
        ),
        encoding="utf-8",
    )
    os.chmod(spec, 0o600)
    read_fd, write_fd = os.pipe()
    guard = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "super_rag.semantic.process_guard",
            "--spec",
            str(spec),
            "--parent-fd",
            str(read_fd),
        ],
        pass_fds=(read_fd,),
        start_new_session=True,
    )
    os.close(read_fd)
    deadline = time.monotonic() + 5
    while (
        (not child_pid_path.exists() or not descendant_pid_path.exists())
        and time.monotonic() < deadline
    ):
        time.sleep(0.01)
    child_pid = int(child_pid_path.read_text(encoding="utf-8"))
    descendant_pid = int(descendant_pid_path.read_text(encoding="utf-8"))

    os.close(write_fd)

    assert guard.wait(timeout=5) == 125
    for process_id in (child_pid, descendant_pid):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                os.kill(process_id, 0)
            except ProcessLookupError:
                break
            time.sleep(0.01)
        else:
            raise AssertionError(
                f"provider process {process_id} remained live after parent-pipe closure"
            )


def test_outer_termination_is_forwarded_to_provider_descendant_group(
    tmp_path: Path,
) -> None:
    child_pid_path = tmp_path / "cancel-child.pid"
    descendant_pid_path = tmp_path / "cancel-descendant.pid"
    spec = tmp_path / "guard-cancel.json"
    child_program = (
        "import os,pathlib,subprocess,sys,time; "
        f"pathlib.Path({str(child_pid_path)!r}).write_text(str(os.getpid())); "
        "subprocess.Popen([sys.executable, '-c', "
        f"\"import os,pathlib,time; pathlib.Path({str(descendant_pid_path)!r}).write_text(str(os.getpid())); time.sleep(60)\"]); "
        "time.sleep(60)"
    )
    spec.write_text(
        json.dumps(
            {
                "command": [sys.executable, "-c", child_program],
                "cwd": str(tmp_path),
            }
        ),
        encoding="utf-8",
    )
    os.chmod(spec, 0o600)
    read_fd, write_fd = os.pipe()
    guard = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "super_rag.semantic.process_guard",
            "--spec",
            str(spec),
            "--parent-fd",
            str(read_fd),
        ],
        pass_fds=(read_fd,),
        start_new_session=True,
    )
    os.close(read_fd)
    deadline = time.monotonic() + 5
    while (
        (not child_pid_path.exists() or not descendant_pid_path.exists())
        and time.monotonic() < deadline
    ):
        time.sleep(0.01)
    child_pid = int(child_pid_path.read_text(encoding="utf-8"))
    descendant_pid = int(descendant_pid_path.read_text(encoding="utf-8"))

    os.killpg(guard.pid, signal.SIGTERM)

    assert guard.wait(timeout=5) == 128 + signal.SIGTERM
    os.close(write_fd)
    for process_id in (child_pid, descendant_pid):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                os.kill(process_id, 0)
            except ProcessLookupError:
                break
            time.sleep(0.01)
        else:
            raise AssertionError(
                f"provider process {process_id} remained live after outer termination"
            )
