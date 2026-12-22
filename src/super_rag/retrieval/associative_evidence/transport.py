"""Opt in only under the disposable study's command and receipt observer."""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from super_rag.semantic import codex_cli
from super_rag.semantic.codex_cli import CodexCliSemanticProvider as CliProvider

_Check = Callable[[], None]
_active: ContextVar[_Check | None] = ContextVar("associative_study_observer", default=None)
_unobserved = (CliProvider._invoke, CliProvider.recover_durable_output, subprocess.Popen)


def current_transport() -> _Check:
    check = _active.get()
    if check is None:
        raise ValueError("the experimental reader requires an active study observer")
    check()
    return check


@contextmanager
def controlled_transport(invoke: object, recover: object, launch: object) -> Iterator[None]:
    """Bind the live handlers before joining the worker. Reject stale copies on other threads."""
    opened = True
    expected = (invoke, recover, launch)

    def check() -> None:
        if (
            not opened
            or any(new is old for new, old in zip(expected, _unobserved, strict=True))
            or (CliProvider._invoke, CliProvider.recover_durable_output, subprocess.Popen)
            != expected
            or any(
                codex_cli._WORKER_CONTEXT_FEATURES.get(k) is not False
                for k in (
                    "shell_tool",
                    "multi_agent",
                    "plugins",
                    "apps",
                    "memories",
                    "shell_snapshot",
                )
            )
        ):
            raise ValueError("the controlled study transport is absent or changed")

    check()
    token = _active.set(check)
    try:
        yield
    finally:
        opened = False
        _active.reset(token)


def check_chat_transport() -> None:
    """Main Chat uses the hardened CLI directly, never the study's patched transport."""
    if (
        _active.get() is not None
        or (CliProvider._invoke, CliProvider.recover_durable_output, subprocess.Popen) != _unobserved
        or any(
            codex_cli._WORKER_CONTEXT_FEATURES.get(key) is not False
            for key in ("shell_tool", "multi_agent", "plugins", "apps", "memories", "shell_snapshot")
        )
        or "mcp_servers={}" not in codex_cli._INPUT_ONLY
        or codex_cli._SEMANTIC_ITEMS != frozenset({"agent_message", "reasoning"})
    ):
        raise ValueError("the application reader's isolated command changed")
