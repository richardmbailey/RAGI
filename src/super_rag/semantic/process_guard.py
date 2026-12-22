"""Parent-liveness guard for one semantic provider process group."""

from __future__ import annotations

import argparse
import json
import os
import select
import signal
import subprocess
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--parent-fd", type=int, required=True)
    args = parser.parse_args(argv)
    payload = json.loads(args.spec.read_text(encoding="utf-8"))
    args.spec.unlink(missing_ok=True)
    command = payload.get("command")
    cwd = payload.get("cwd")
    if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
        return 126
    if not isinstance(cwd, str):
        return 126
    termination_signal: int | None = None

    def request_termination(signum: int, _frame: object) -> None:
        nonlocal termination_signal
        termination_signal = signum

    signal.signal(signal.SIGTERM, request_termination)
    signal.signal(signal.SIGINT, request_termination)
    child = subprocess.Popen(
        command,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=None,
        stderr=None,
        text=True,
        start_new_session=True,
    )
    try:
        while child.poll() is None:
            if termination_signal is not None:
                _terminate(child)
                return 128 + termination_signal
            readable, _, _ = select.select([args.parent_fd], [], [], 0.02)
            if readable and os.read(args.parent_fd, 1) == b"":
                _terminate(child)
                return 125
        return int(child.returncode or 0)
    finally:
        if child.poll() is None:
            _terminate(child)
        os.close(args.parent_fd)


def _terminate(process: subprocess.Popen[str]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 1.0
    while _process_group_exists(process.pid) and time.monotonic() < deadline:
        process.poll()
        time.sleep(0.01)
    if _process_group_exists(process.pid):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass


def _process_group_exists(process_group_id: int) -> bool:
    try:
        os.killpg(process_group_id, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
