from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from super_rag.answer_trace import AnswerTrace, use_trace
from super_rag.semantic.codex_cli import CodexCliSemanticProvider
from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticDisclosureClass,
    SemanticLocality,
    SemanticProviderKind,
    SemanticTaskBinding,
    SemanticTaskKind,
)
from super_rag.semantic.ollama import OllamaSemanticProvider
from super_rag.semantic.providers import (
    SemanticProviderCancelledError,
    SemanticProviderTimeoutError,
    SemanticProviderUnavailableError,
)


def _binding() -> SemanticTaskBinding:
    return SemanticTaskBinding(
        task_kind=SemanticTaskKind.answer_draft,
        task_contract_version="answer.test.v1",
        prompt_version="answer-prompt.test.v1",
        output_schema_version="answer-schema.test.v1",
        maximum_input_chars=1_000,
        maximum_output_chars=1_000,
        timeout_seconds=2,
        disclosure_class=SemanticDisclosureClass.synthetic_test,
    )


_WORKER_CONTEXT_FEATURE_ROWS = (
    "skip_host_skill_discovery under development false",
    "plugins stable true",
    "memories stable true",
    "apps stable true",
    "shell_snapshot stable true",
    "shell_tool stable true",
    "multi_agent deprecated true",
)


def _feature_listing_script(rows: tuple[str, ...] = _WORKER_CONTEXT_FEATURE_ROWS) -> str:
    return "".join(f"  printf '%s\\n' '{row}'\n" for row in rows)


def _write_fake_codex(path: Path) -> tuple[str, str]:
    revision = "codex-cli 99.1-test"
    path.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        f"  printf '%s\\n' '{revision}'\n"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "features" ] && [ "$2" = "list" ]; then\n'
        f"{_feature_listing_script()}"
        "  exit 0\n"
        "fi\n"
        'printf \'%s\\n\' \'{"type":"item.completed","item":{"type":"agent_message","text":"{\\"answer\\":\\"ok\\"}"}}\'\n'
        'printf \'%s\\n\' \'{"type":"turn.completed","usage":{"input_tokens":12,"cached_input_tokens":3,"output_tokens":4}}\'\n',
        encoding="utf-8",
    )
    path.chmod(0o755)
    digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    return revision, digest


def _write_image_fake_codex(
    path: Path,
    *,
    arguments_path: Path,
    dispatch_marker: Path,
    captured_image_path: Path,
) -> tuple[str, str]:
    revision = "codex-cli 99.8-image-test"
    arguments_target = shlex.quote(str(arguments_path))
    dispatch_target = shlex.quote(str(dispatch_marker))
    image_target = shlex.quote(str(captured_image_path))
    path.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        f"  printf '%s\\n' '{revision}'\n"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "features" ] && [ "$2" = "list" ]; then\n'
        f"{_feature_listing_script()}"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "exec" ]; then\n'
        f"  : > {dispatch_target}\n"
        f'  printf "%s\\n" "$@" > {arguments_target}\n'
        "  previous=''\n"
        '  for argument in "$@"; do\n'
        '    if [ "$previous" = "--image" ]; then\n'
        f'      cp "$argument" {image_target}\n'
        "      break\n"
        "    fi\n"
        '    previous="$argument"\n'
        "  done\n"
        '  printf \'%s\\n\' \'{"type":"item.completed","item":{"type":"agent_message","text":"{\\"answer\\":\\"ok\\"}"}}\'\n'
        '  printf \'%s\\n\' \'{"type":"turn.completed","usage":{"input_tokens":1,"output_tokens":1}}\'\n'
        "  exit 0\n"
        "fi\n"
        "exit 64\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return revision, "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _write_test_image(path: Path, *, image_format: str, size: tuple[int, int] = (2, 1)) -> bytes:
    from PIL import Image

    Image.new("RGB", size, color=(13, 57, 101)).save(path, format=image_format)
    return path.read_bytes()


def _write_slow_fake_codex(path: Path) -> tuple[str, str]:
    revision = "codex-cli 99.2-slow-test"
    path.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        f"  printf '%s\\n' '{revision}'\n"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "features" ] && [ "$2" = "list" ]; then\n'
        f"{_feature_listing_script()}"
        "  exit 0\n"
        "fi\n"
        "sleep 5\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return revision, "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _write_compatible_fake_codex(path: Path, *, revision: str) -> str:
    path.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        f"  printf '%s\\n' '{revision}'\n"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "features" ] && [ "$2" = "list" ]; then\n'
        f"{_feature_listing_script()}"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "exec" ] && [ "$2" = "--help" ]; then\n'
        "  printf '%s\\n' '--ephemeral --json --sandbox --ignore-user-config --ignore-rules --skip-git-repo-check --model --output-schema --config'\n"
        "  exit 0\n"
        "fi\n"
        'printf \'%s\\n\' \'{"type":"item.completed","item":{"type":"agent_message","text":"{\\"answer\\":\\"ok\\"}"}}\'\n'
        'printf \'%s\\n\' \'{"type":"turn.completed","usage":{"input_tokens":12,"cached_input_tokens":3,"output_tokens":4}}\'\n',
        encoding="utf-8",
    )
    path.chmod(0o755)
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _write_feature_probe_fake_codex(
    path: Path,
    *,
    feature_rows: tuple[str, ...] = _WORKER_CONTEXT_FEATURE_ROWS,
    feature_exit_code: int = 0,
    feature_delay_seconds: str = "0",
    log_path: Path | None = None,
    probe_started_path: Path | None = None,
    probe_release_path: Path | None = None,
    schema_capture_path: Path | None = None,
) -> tuple[str, str]:
    revision = "codex-cli 99.6-worker-context-test"
    log_script = ""
    if log_path is not None:
        log_script = (
            f"  printf 'features:%s\\n' \"$@\" >> '{log_path}'\n"
            "  "
        )
    marker_script = ""
    if probe_started_path is not None:
        marker_script = f"  : > '{probe_started_path}'\n"
    release_script = ""
    if probe_release_path is not None:
        release_script = (
            f"  while [ ! -e '{probe_release_path}' ]; do sleep 0.005; done\n"
        )
    exec_log_script = ""
    if log_path is not None:
        exec_log_script = f"  printf 'exec:%s\\n' \"$@\" >> '{log_path}'\n"
    schema_capture_script = ""
    if schema_capture_path is not None:
        schema_capture_script = (
            "  schema_path=''\n"
            "  previous=''\n"
            "  for argument in \"$@\"; do\n"
            "    if [ \"$previous\" = \"--output-schema\" ]; then\n"
            "      schema_path=\"$argument\"\n"
            "    fi\n"
            "    previous=\"$argument\"\n"
            "  done\n"
            f"  cat \"$schema_path\" > '{schema_capture_path}'\n"
        )
    path.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        f"  printf '%s\\n' '{revision}'\n"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "features" ] && [ "$2" = "list" ]; then\n'
        f"{log_script}"
        f"{marker_script}"
        f"  sleep {feature_delay_seconds}\n"
        f"{release_script}"
        f"{_feature_listing_script(feature_rows)}"
        f"  exit {feature_exit_code}\n"
        "fi\n"
        'if [ "$1" = "exec" ]; then\n'
        f"{exec_log_script}"
        f"{schema_capture_script}"
        '  printf \'%s\\n\' \'{"type":"item.completed","item":{"type":"agent_message","text":"{\\"answer\\":\\"ok\\"}"}}\'\n'
        '  printf \'%s\\n\' \'{"type":"turn.completed","usage":{"input_tokens":1,"output_tokens":1}}\'\n'
        "  exit 0\n"
        "fi\n"
        "exit 64\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return revision, "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def test_codex_login_probe_is_bounded_private_and_uses_the_admitted_binary(tmp_path, monkeypatch):
    binary = tmp_path / "codex"
    revision, digest = _write_fake_codex(binary)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision=revision,
            client_digest=digest,
            reasoning_effort="high",
            service_tier="priority",
        ),
        binary_path=binary,
    )
    assert provider.preflight().ready
    monkeypatch.setenv("CODEX_MCP_CONNECTION", "unrelated")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "isolated"))
    calls = []
    results = [
        (1, b"Not logged in\n"), (0, b"Logged in using a private account"),
        (1, b"Could not read credentials"), (2, b"failure"), OSError(),
        subprocess.TimeoutExpired("codex", 3),
    ]

    def run(command, **kwargs):
        calls.append(command)
        assert command == [str(binary.resolve()), "login", "status"]
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert 0 < kwargs["timeout"] <= 5
        assert "CODEX_MCP_CONNECTION" not in kwargs["env"]
        assert kwargs["env"]["CODEX_HOME"] == str(tmp_path / "isolated")
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return subprocess.CompletedProcess(command, result[0], b"", result[1])

    monkeypatch.setattr(subprocess, "run", run)
    assert provider.login_failure(False) == "codex_sign_in_required"
    assert provider.login_failure(False) == "codex_sign_in_required"
    assert len(calls) == 1
    assert provider.login_failure(True) is None
    for _ in range(4):
        assert provider.login_failure(True) == "codex_sign_in_unknown"
    assert not results


def test_codex_provider_admits_exact_binary_and_parses_jsonl(tmp_path: Path) -> None:
    binary = tmp_path / "codex"
    revision, digest = _write_fake_codex(binary)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision=revision,
            client_digest=digest,
            reasoning_effort="high",
            service_tier="priority",
        ),
        binary_path=binary,
    )

    assert provider.preflight().ready is True
    response = provider.invoke(
        prompt="return the schema",
        output_schema={"type": "object"},
        binding=_binding(),
        cancellation=threading.Event(),
    )

    assert json.loads(response.output_json) == {"answer": "ok"}
    assert response.usage.input_tokens == 12
    assert response.usage.cached_input_tokens == 3
    assert response.usage.output_tokens == 4


def test_codex_provider_refuses_unadmitted_prompt_before_dispatch(tmp_path: Path) -> None:
    binary = tmp_path / "codex"
    revision, digest = _write_fake_codex(binary)
    observed: list[tuple[str, dict[str, object], SemanticTaskKind]] = []

    def reject(prompt: str, schema: dict[str, object], binding: SemanticTaskBinding) -> bool:
        observed.append((prompt, schema, binding.task_kind))
        return False

    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision=revision,
            client_digest=digest,
        ),
        binary_path=binary,
        prompt_admission=reject,
    )

    with pytest.raises(SemanticProviderUnavailableError, match="prompt_not_admitted"):
        provider.invoke(
            prompt="private source text",
            output_schema={"type": "object"},
            binding=_binding(),
            cancellation=threading.Event(),
        )
    assert observed == [("private source text", {"type": "object"}, SemanticTaskKind.answer_draft)]


@pytest.mark.parametrize("event", ["item.started", "item.updated", "item.completed"])
@pytest.mark.parametrize("tool", ["web_search", "tool_call", "command_execution", "mcp_tool_call"])
def test_codex_rejects_tool_use_even_with_valid_final_answer(event: str, tool: str) -> None:
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision="codex-cli fixture",
            client_digest="sha256:" + "0" * 64,
        )
    )
    payload = b"\n".join(
        json.dumps(record).encode()
        for record in [
            {"type": "turn.started"},
            {"type": event, "item": {"type": tool, "query": "fixture"}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "{}"}},
            {"type": "turn.completed"},
        ]
    )
    with pytest.raises(SemanticProviderUnavailableError, match=f"codex_disallowed_item_type:{tool}"):
        provider.recover_durable_output(payload=payload, exit_code=0)
    # A caller's filter can only further restrict the shared policy.
    provider.item_type_allowlist = frozenset({tool, "agent_message"})
    with pytest.raises(SemanticProviderUnavailableError, match=f"codex_disallowed_item_type:{tool}"):
        provider.recover_durable_output(payload=payload, exit_code=0)


@pytest.mark.parametrize(
    "unexpected",
    [
        {"type": "item.failed", "item": {"type": "web_search"}},
        {"type": "turn.started", "item": {"type": "tool_call"}},
        {"type": "web_search"},
        {"type": "item.delta", "item": {"type": "reasoning"}},
    ],
)
def test_codex_rejects_unrecognised_event_layouts(
    tmp_path: Path, unexpected: dict[str, object]
) -> None:
    binary = tmp_path / "codex"
    provider = _codex_provider_for_binary(binary, *_write_fake_codex(binary))
    payload = json.dumps(unexpected).encode() + (
        b'\n{"type":"item.completed","item":{"type":"agent_message","text":"{}"}}\n'
    )
    with pytest.raises(SemanticProviderUnavailableError, match="codex_unrecognised_event"):
        provider.recover_durable_output(payload=payload, exit_code=0)


def test_codex_provider_item_allowlist_rejects_tool_events() -> None:
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision="codex-cli fixture",
            client_digest="sha256:" + "0" * 64,
        ),
        item_type_allowlist=frozenset({"reasoning", "agent_message"}),
    )
    payload = (
        b'{"type":"item.completed","item":{"type":"command_execution"}}\n'
        b'{"type":"item.completed","item":{"type":"agent_message","text":"{}"}}\n'
    )

    with pytest.raises(
        SemanticProviderUnavailableError,
        match="codex_disallowed_item_type:command_execution",
    ):
        provider.recover_durable_output(payload=payload, exit_code=0)


def test_codex_provider_reports_error_item_message_before_allowlist_failure() -> None:
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision="codex-cli fixture",
            client_digest="sha256:" + "0" * 64,
        ),
        item_type_allowlist=frozenset({"reasoning", "agent_message"}),
    )
    payload = (
        b'{"type":"item.completed","item":{"type":"error",'
        b'"message":"model temporarily unavailable"}}\n'
    )

    with pytest.raises(
        SemanticProviderUnavailableError,
        match="codex_error_item:model temporarily unavailable",
    ):
        provider.recover_durable_output(payload=payload, exit_code=0)


def test_codex_provider_allows_warning_item_when_agent_response_completes() -> None:
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision="codex-cli fixture",
            client_digest="sha256:" + "0" * 64,
        ),
        item_type_allowlist=frozenset({"reasoning", "agent_message", "error"}),
    )
    payload = (
        b'{"type":"item.completed","item":{"type":"error",'
        b'"message":"context warning"}}\n'
        b'{"type":"item.completed","item":{"type":"agent_message",'
        b'"text":"{\\"answer\\":\\"ok\\"}"}}\n'
    )

    response = provider.recover_durable_output(payload=payload, exit_code=0)

    assert response.output_json == '{"answer":"ok"}'


def test_codex_provider_concurrent_calls_use_isolated_processes_and_directories(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    started = tmp_path / "started"
    started.mkdir()
    release = tmp_path / "release"
    started_target = shlex.quote(str(started))
    release_target = shlex.quote(str(release))
    revision = "codex-cli 99.4-concurrency-test"
    binary.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        f"  printf '%s\\n' '{revision}'\n"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "features" ] && [ "$2" = "list" ]; then\n'
        f"{_feature_listing_script()}"
        "  exit 0\n"
        "fi\n"
        f'ready={started_target}/"$$"\n'
        'printf \'%s\\n\' "$$" "$PWD" > "$ready.pending"\n'
        'mv "$ready.pending" "$ready"\n'
        f"while [ ! -e {release_target} ]; do sleep 0.005; done\n"
        'printf \'%s\\n\' \'{"type":"item.completed","item":{"type":"agent_message","text":"{\\"answer\\":\\"ok\\"}"}}\'\n'
        'printf \'%s\\n\' \'{"type":"turn.completed","usage":{"input_tokens":1,"output_tokens":1}}\'\n',
        encoding="utf-8",
    )
    binary.chmod(0o755)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision=revision,
            client_digest="sha256:" + hashlib.sha256(binary.read_bytes()).hexdigest(),
        ),
        binary_path=binary,
    )

    cancellation = threading.Event()
    # This test deliberately holds both fake CLI children at a rendezvous.
    # Its allowance includes guard startup; deadline behaviour has separate tests.
    binding = _binding().model_copy(update={"timeout_seconds": 10})

    def invoke(index: int) -> str:
        return provider.invoke(
            prompt=f"synthetic call {index}",
            output_schema={"type": "object"},
            binding=binding,
            cancellation=cancellation,
        ).output_json

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(invoke, index) for index in (1, 2)]
        try:
            deadline = time.monotonic() + binding.timeout_seconds - 2
            records: list[Path] = []
            while time.monotonic() < deadline:
                records = [path for path in started.iterdir() if path.name.isdecimal()]
                if len(records) == 2 and provider.active_process_count == 2:
                    break
                time.sleep(0.005)
            assert len(records) == 2
            readiness = [path.read_text(encoding="utf-8").splitlines() for path in records]
            assert all(len(record) == 2 for record in readiness)
            pids = [int(record[0]) for record in readiness]
            directories = [record[1] for record in readiness]
            assert len(set(pids)) == 2
            assert len(set(directories)) == 2
            for pid in pids:
                os.kill(pid, 0)
            assert provider.active_process_count == 2
            release.touch()
            # The observer must cover the provider budget and bounded termination,
            # rather than fail earlier than the provider's own deadline.
            assert [future.result(timeout=binding.timeout_seconds + 4) for future in futures] == [
                '{"answer":"ok"}',
                '{"answer":"ok"}',
            ]
        finally:
            # Run before executor shutdown, including when readiness assertions fail.
            release.touch()
            cancellation.set()

    assert len(directories) == 2
    assert len(set(directories)) == 2
    assert provider.active_process_count == 0
    assert all(not Path(directory).exists() for directory in directories)


def test_codex_provider_reaps_process_after_unexpected_polling_error(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    pid_path = tmp_path / "codex.pid"
    revision = "codex-cli 99.5-unexpected-error-test"
    binary.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        f"  printf '%s\\n' '{revision}'\n"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "features" ] && [ "$2" = "list" ]; then\n'
        f"{_feature_listing_script()}"
        "  exit 0\n"
        "fi\n"
        f"printf '%s\\n' \"$$\" > '{pid_path}'\n"
        "sleep 10\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision=revision,
            client_digest="sha256:" + hashlib.sha256(binary.read_bytes()).hexdigest(),
        ),
        binary_path=binary,
    )

    class _UnexpectedCancellationProbe(threading.Event):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def is_set(self) -> bool:
            self.calls += 1
            if provider.active_process_count:
                deadline = time.monotonic() + 5
                while not pid_path.exists() and time.monotonic() < deadline:
                    time.sleep(0.005)
                raise RuntimeError("unexpected polling failure")
            return False

    with pytest.raises(RuntimeError, match="unexpected polling failure"):
        provider.invoke(
            prompt="synthetic call",
            output_schema={"type": "object"},
            binding=_binding(),
            cancellation=_UnexpectedCancellationProbe(),
        )

    pid = int(pid_path.read_text(encoding="utf-8"))
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert provider.active_process_count == 0


def test_codex_provider_binary_verification_is_single_flight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binary = tmp_path / "codex"
    revision, digest = _write_fake_codex(binary)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision=revision,
            client_digest=digest,
        ),
        binary_path=binary,
    )
    calls = 0
    original = hashlib.sha256

    def counted_digest(path: Path) -> str:
        nonlocal calls
        calls += 1
        time.sleep(0.01)
        return "sha256:" + original(path.read_bytes()).hexdigest()

    monkeypatch.setattr("super_rag.semantic.codex_cli._file_digest", counted_digest)
    with ThreadPoolExecutor(max_workers=4) as pool:
        readiness = [pool.submit(provider.preflight) for _ in range(4)]
        assert all(future.result(timeout=1).ready for future in readiness)
    assert calls == 1


def test_codex_provider_uses_task_reasoning_effort_override(tmp_path: Path) -> None:
    binary = tmp_path / "codex"
    arguments = tmp_path / "arguments.txt"
    revision = "codex-cli 99.3-task-policy-test"
    binary.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        f"  printf '%s\\n' '{revision}'\n"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "features" ] && [ "$2" = "list" ]; then\n'
        f"{_feature_listing_script()}"
        "  exit 0\n"
        "fi\n"
        f"printf '%s\\n' \"$@\" > '{arguments}'\n"
        'printf \'%s\\n\' \'{"type":"item.completed","item":{"type":"agent_message","text":"{\\"answer\\":\\"ok\\"}"}}\'\n'
        'printf \'%s\\n\' \'{"type":"turn.completed","usage":{"input_tokens":1,"output_tokens":1}}\'\n',
        encoding="utf-8",
    )
    binary.chmod(0o755)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision=revision,
            client_digest="sha256:" + hashlib.sha256(binary.read_bytes()).hexdigest(),
            reasoning_effort="high",
        ),
        binary_path=binary,
    )

    provider.invoke(
        prompt="return the schema",
        output_schema={"type": "object"},
        binding=_binding().model_copy(update={"reasoning_effort": "medium"}),
        cancellation=threading.Event(),
    )

    assert 'model_reasoning_effort="medium"' in arguments.read_text(encoding="utf-8")
    assert 'model_reasoning_effort="high"' not in arguments.read_text(encoding="utf-8")


def test_codex_provider_discovers_verified_desktop_binary_without_path_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binary = tmp_path / "ChatGPT.app" / "Contents" / "Resources" / "codex"
    binary.parent.mkdir(parents=True)
    revision, digest = _write_fake_codex(binary)
    configured_revision = revision.removeprefix("codex-cli ")
    monkeypatch.setattr("super_rag.semantic.codex_cli.shutil.which", lambda _name: None)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision=configured_revision,
            client_digest=digest,
        ),
        desktop_binary_paths=(binary,),
    )

    assert provider.identity.client_revision == configured_revision
    readiness = provider.preflight()

    assert readiness.ready is True
    assert readiness.observed_client_revision == revision
    assert readiness.observed_client_digest == digest
    assert readiness.execution_identity.client_revision == configured_revision
    assert readiness.execution_identity.client_digest == digest
    assert provider.identity.client_revision == configured_revision
    assert provider.identity.client_digest == digest


def test_codex_provider_reports_not_installed_without_any_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("super_rag.semantic.codex_cli.shutil.which", lambda _name: None)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision="codex-cli unavailable-test",
            client_digest="sha256:" + "0" * 64,
        ),
        desktop_binary_paths=(),
    )

    readiness = provider.preflight()

    assert readiness.ready is False
    assert readiness.failure_code == "codex_client_not_installed"


def test_codex_provider_reports_digest_mismatch_without_execution(tmp_path: Path) -> None:
    binary = tmp_path / "codex"
    revision, _digest = _write_fake_codex(binary)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision=revision,
            client_digest="sha256:" + "0" * 64,
        ),
        binary_path=binary,
    )

    readiness = provider.preflight()
    assert readiness.ready is False
    assert readiness.failure_code == "codex_client_digest_mismatch"


def test_codex_provider_admits_compatible_revision_and_records_observed_digest(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    revision, digest = _write_fake_codex(binary)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision=revision,
            client_digest="sha256:" + "0" * 64,
        ),
        binary_path=binary,
        client_admission_policy="compatible-revision",
    )

    readiness = provider.preflight()

    assert readiness.ready is True
    assert readiness.observed_client_revision == revision
    assert readiness.observed_client_digest == digest
    assert readiness.execution_identity.client_digest == digest
    assert provider.identity.client_digest == digest
    response = provider.invoke(
        prompt="return the schema",
        output_schema={"type": "object"},
        binding=_binding(),
        cancellation=threading.Event(),
    )
    assert json.loads(response.output_json) == {"answer": "ok"}


def test_codex_provider_admits_newer_capability_compatible_revision(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    observed_revision = "codex-cli 0.148.0-alpha.9"
    digest = _write_compatible_fake_codex(binary, revision=observed_revision)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision="0.147.0-alpha.6.5",
            client_digest="sha256:" + "0" * 64,
        ),
        binary_path=binary,
        client_admission_policy="compatible-revision",
    )

    readiness = provider.preflight()

    assert readiness.ready is True
    assert readiness.observed_client_revision == observed_revision
    assert readiness.observed_client_digest == digest
    assert readiness.execution_identity.client_revision == observed_revision
    assert readiness.execution_identity.client_digest == digest
    assert provider.identity.client_revision == observed_revision
    assert provider.identity.client_digest == digest


def test_codex_provider_admits_newer_compatible_prerelease(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    observed_revision = "codex-cli 0.147.0-alpha.7"
    _write_compatible_fake_codex(binary, revision=observed_revision)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision="0.147.0-alpha.6.5",
            client_digest="sha256:" + "0" * 64,
        ),
        binary_path=binary,
        client_admission_policy="compatible-revision",
    )

    readiness = provider.preflight()

    assert readiness.ready is True
    assert readiness.execution_identity.client_revision == observed_revision


def test_codex_provider_rejects_newer_revision_without_required_capabilities(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    binary.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        "  printf '%s\\n' 'codex-cli 0.148.0-alpha.9'\n"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "exec" ] && [ "$2" = "--help" ]; then\n'
        "  printf '%s\\n' '--json --model'\n"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "features" ] && [ "$2" = "list" ]; then\n'
        f"{_feature_listing_script()}"
        "  exit 0\n"
        "fi\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision="0.147.0-alpha.6.5",
            client_digest="sha256:" + "0" * 64,
        ),
        binary_path=binary,
        client_admission_policy="compatible-revision",
    )

    readiness = provider.preflight()

    assert readiness.ready is False
    assert readiness.failure_code == "codex_client_capability_mismatch"


def test_codex_provider_reports_newer_revision_capability_probe_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binary = tmp_path / "codex"
    binary.write_text("candidate", encoding="utf-8")
    binary.chmod(0o755)

    def run_probe(
        command: list[str],
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        if command[1:] == ["--version"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout="codex-cli 0.148.0-alpha.9\n",
                stderr="",
            )
        if command[1:] == ["exec", "--help"]:
            raise subprocess.TimeoutExpired(command, timeout=30)
        raise AssertionError(f"unexpected command: {command}")

    monkeypatch.setattr(
        "super_rag.semantic.codex_cli.subprocess.run",
        run_probe,
    )
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision="0.147.0-alpha.6.5",
            client_digest="sha256:" + "0" * 64,
        ),
        binary_path=binary,
        client_admission_policy="compatible-revision",
    )

    readiness = provider.preflight()

    assert readiness.ready is False
    assert readiness.failure_code == "codex_client_capability_check_failed"


@pytest.mark.parametrize(
    "observed_revision",
    (
        "codex-cli 0.146.9",
        "codex-cli 0.147.0-alpha.6.4",
        "codex-cli 1.0.0",
    ),
)
def test_codex_provider_rejects_downgrade_or_new_major_revision(
    tmp_path: Path,
    observed_revision: str,
) -> None:
    binary = tmp_path / "codex"
    _write_compatible_fake_codex(binary, revision=observed_revision)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision="0.147.0-alpha.6.5",
            client_digest="sha256:" + "0" * 64,
        ),
        binary_path=binary,
        client_admission_policy="compatible-revision",
    )

    readiness = provider.preflight()

    assert readiness.ready is False
    assert readiness.failure_code == "codex_client_revision_mismatch"


def test_codex_provider_compatible_revision_still_rejects_wrong_revision(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    _revision, _digest = _write_fake_codex(binary)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision="codex-cli another-revision",
            client_digest="sha256:" + "0" * 64,
        ),
        binary_path=binary,
        client_admission_policy="compatible-revision",
    )

    readiness = provider.preflight()

    assert readiness.ready is False
    assert readiness.failure_code == "codex_client_revision_mismatch"


def test_codex_provider_compatible_revision_rejects_prefix_near_match(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    observed_revision, _digest = _write_fake_codex(binary)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision=observed_revision.removesuffix("test"),
            client_digest="sha256:" + "0" * 64,
        ),
        binary_path=binary,
        client_admission_policy="compatible-revision",
    )

    readiness = provider.preflight()

    assert readiness.ready is False
    assert readiness.failure_code == "codex_client_revision_mismatch"


def _codex_provider_for_binary(
    binary: Path,
    revision: str,
    digest: str,
    *,
    poll_interval_seconds: float = 0.02,
) -> CodexCliSemanticProvider:
    return CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision=revision,
            client_digest=digest,
        ),
        binary_path=binary,
        poll_interval_seconds=poll_interval_seconds,
    )


@pytest.mark.parametrize("image_format", ("PNG", "JPEG"))
@pytest.mark.parametrize("digest_prefix", ("", "sha256:"))
def test_codex_provider_attaches_digest_pinned_image(
    tmp_path: Path,
    image_format: str,
    digest_prefix: str,
) -> None:
    binary = tmp_path / "codex"
    arguments_path = tmp_path / "arguments.txt"
    dispatch_marker = tmp_path / "dispatched"
    captured_image_path = tmp_path / "captured-image"
    revision, digest = _write_image_fake_codex(
        binary,
        arguments_path=arguments_path,
        dispatch_marker=dispatch_marker,
        captured_image_path=captured_image_path,
    )
    provider = _codex_provider_for_binary(binary, revision, digest)
    image_path = tmp_path / f"source.{image_format.lower()}"
    image_payload = _write_test_image(image_path, image_format=image_format)

    response = provider.invoke_with_image(
        prompt="Read the attached chart.",
        output_schema={"type": "object"},
        binding=_binding(),
        cancellation=threading.Event(),
        image_path=image_path,
        image_sha256=digest_prefix + hashlib.sha256(image_payload).hexdigest(),
    )

    arguments = arguments_path.read_text(encoding="utf-8").splitlines()
    image_index = arguments.index("--image")
    assert json.loads(response.output_json) == {"answer": "ok"}
    assert arguments.count("--image") == 1
    assert arguments[image_index - 2 : image_index] == ["--config", 'web_search="disabled"']
    assert "--output-schema" in arguments
    assert arguments[-2] == "--"
    assert arguments[-1] == "Read the attached chart."
    assert Path(arguments[image_index + 1]) != image_path
    assert captured_image_path.read_bytes() == image_payload
    assert dispatch_marker.is_file()


def test_codex_provider_image_dispatch_keeps_durable_lifecycle(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    arguments_path = tmp_path / "arguments.txt"
    dispatch_marker = tmp_path / "dispatched"
    captured_image_path = tmp_path / "captured-image"
    revision, digest = _write_image_fake_codex(
        binary,
        arguments_path=arguments_path,
        dispatch_marker=dispatch_marker,
        captured_image_path=captured_image_path,
    )
    provider = _codex_provider_for_binary(binary, revision, digest)
    image_path = tmp_path / "chart.png"
    image_payload = _write_test_image(image_path, image_format="PNG")
    lifecycle_calls: list[object] = []

    class Lifecycle:
        def before_dispatch(self) -> None:
            lifecycle_calls.append("before")

        def output_received(self, payload: bytes, *, exit_code: int) -> None:
            lifecycle_calls.append((payload, exit_code))

    response = provider.invoke_durable_with_image(
        prompt="Read this image.",
        output_schema={"type": "object"},
        binding=_binding(),
        cancellation=threading.Event(),
        lifecycle=Lifecycle(),
        image_path=image_path,
        image_sha256=hashlib.sha256(image_payload).hexdigest(),
    )

    assert json.loads(response.output_json) == {"answer": "ok"}
    assert lifecycle_calls[0] == "before"
    assert isinstance(lifecycle_calls[1], tuple)
    assert lifecycle_calls[1][1] == 0


@pytest.mark.parametrize(
    ("image_state", "error_match"),
    (
        ("missing", "codex_image_missing"),
        ("malformed", "codex_image_malformed"),
        ("tampered", "codex_image_sha256_mismatch"),
        ("symlink", "codex_image_not_regular"),
        ("byte_limit", "codex_image_byte_limit_exceeded"),
        ("pixel_limit", "codex_image_pixel_limit_exceeded"),
    ),
)
def test_codex_provider_rejects_invalid_image_before_dispatch(
    tmp_path: Path,
    image_state: str,
    error_match: str,
) -> None:
    binary = tmp_path / "codex"
    arguments_path = tmp_path / "arguments.txt"
    dispatch_marker = tmp_path / "dispatched"
    captured_image_path = tmp_path / "captured-image"
    revision, digest = _write_image_fake_codex(
        binary,
        arguments_path=arguments_path,
        dispatch_marker=dispatch_marker,
        captured_image_path=captured_image_path,
    )
    provider = _codex_provider_for_binary(binary, revision, digest)
    source_path = tmp_path / "source.png"
    image_payload = _write_test_image(source_path, image_format="PNG")
    requested_path = source_path
    requested_digest = hashlib.sha256(image_payload).hexdigest()
    options: dict[str, int] = {}

    if image_state == "missing":
        requested_path = tmp_path / "missing.png"
    elif image_state == "malformed":
        source_path.write_bytes(b"\x89PNG\r\n\x1a\nnot a PNG")
        requested_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    elif image_state == "tampered":
        source_path.write_bytes(image_payload + b"tampered")
    elif image_state == "symlink":
        requested_path = tmp_path / "source-link.png"
        requested_path.symlink_to(source_path)
    elif image_state == "byte_limit":
        options["image_max_bytes"] = len(image_payload) - 1
    elif image_state == "pixel_limit":
        options["image_max_pixels"] = 1

    with pytest.raises(SemanticProviderUnavailableError, match=error_match):
        provider.invoke_with_image(
            prompt="Read this image.",
            output_schema={"type": "object"},
            binding=_binding(),
            cancellation=threading.Event(),
            image_path=requested_path,
            image_sha256=requested_digest,
            **options,
        )

    assert not dispatch_marker.exists()
    assert not arguments_path.exists()


def test_codex_provider_text_invocation_does_not_add_image_argument(tmp_path: Path) -> None:
    binary = tmp_path / "codex"
    arguments_path = tmp_path / "arguments.txt"
    dispatch_marker = tmp_path / "dispatched"
    captured_image_path = tmp_path / "captured-image"
    revision, digest = _write_image_fake_codex(
        binary,
        arguments_path=arguments_path,
        dispatch_marker=dispatch_marker,
        captured_image_path=captured_image_path,
    )
    provider = _codex_provider_for_binary(binary, revision, digest)

    response = provider.invoke(
        prompt="Text only.",
        output_schema={"type": "object"},
        binding=_binding(),
        cancellation=threading.Event(),
    )

    assert json.loads(response.output_json) == {"answer": "ok"}
    arguments = arguments_path.read_text(encoding="utf-8").splitlines()
    assert "--image" not in arguments
    assert arguments[-1] == "Text only."


def _logged_arguments(log_path: Path, prefix: str) -> list[str]:
    return [
        line.removeprefix(prefix)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.startswith(prefix)
    ]


def test_codex_provider_dispatches_invocation_local_worker_context_flags(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    log_path = tmp_path / "codex-commands.log"
    revision, digest = _write_feature_probe_fake_codex(binary, log_path=log_path)
    provider = _codex_provider_for_binary(binary, revision, digest)

    for prompt in ("first synthetic call", "second synthetic call"):
        response = provider.invoke(
            prompt=prompt,
            output_schema={"type": "object"},
            binding=_binding(),
            cancellation=threading.Event(),
        )
        assert response.output_json == '{"answer":"ok"}'

    feature_calls = _logged_arguments(log_path, "features:")
    exec_args = _logged_arguments(log_path, "exec:")
    assert feature_calls == ["features", "list"]
    assert exec_args.count("exec") == 2
    command_prefix = [
        "exec",
        "--ephemeral",
        "--json",
        "--sandbox",
        "read-only",
        "--ignore-user-config",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--model",
        "service-model",
        "--output-schema",
    ]
    command_starts = [
        index for index, argument in enumerate(exec_args) if argument == "exec"
    ]
    assert [
        exec_args[index : index + len(command_prefix)] for index in command_starts
    ] == [command_prefix, command_prefix]
    assert exec_args.count("--enable") == 2
    assert exec_args.count("--disable") == 12
    for start, stop in zip(command_starts, [command_starts[1], len(exec_args)], strict=True):
        args = exec_args[start:stop]
        assert args[-4:-1] == ["--config", 'web_search="disabled"', "--"]
        assert "--search" not in args
        assert [arg for arg in args if arg.startswith("web_search=")] == ['web_search="disabled"']
    assert exec_args[exec_args.index("--enable") + 1] == "skip_host_skill_discovery"
    assert [
        exec_args[index + 1]
        for index, argument in enumerate(exec_args)
        if argument == "--disable"
    ] == ["plugins", "memories", "apps", "shell_snapshot", "shell_tool", "multi_agent"] * 2


@pytest.mark.parametrize(
    ("feature_rows", "feature_exit_code", "expected_failure"),
    (
        (
            tuple(
                row
                for row in _WORKER_CONTEXT_FEATURE_ROWS
                if not row.startswith("apps ")
            ),
            0,
            "codex_client_feature_unavailable:apps=missing",
        ),
        (
            tuple(
                "apps removed false" if row.startswith("apps ") else row
                for row in _WORKER_CONTEXT_FEATURE_ROWS
            ),
            0,
            "codex_client_feature_unavailable:apps=removed",
        ),
        (
            (*_WORKER_CONTEXT_FEATURE_ROWS, "apps stable true"),
            0,
            "codex_client_feature_unavailable:apps=malformed",
        ),
        (
            tuple(
                "apps stable maybe" if row.startswith("apps ") else row
                for row in _WORKER_CONTEXT_FEATURE_ROWS
            ),
            0,
            "codex_client_feature_unavailable:apps=malformed",
        ),
        (
            _WORKER_CONTEXT_FEATURE_ROWS,
            7,
            "codex_client_feature_check_failed",
        ),
    ),
)
def test_codex_provider_rejects_invalid_worker_context_feature_listing(
    tmp_path: Path,
    feature_rows: tuple[str, ...],
    feature_exit_code: int,
    expected_failure: str,
) -> None:
    binary = tmp_path / "codex"
    log_path = tmp_path / "codex-commands.log"
    revision, digest = _write_feature_probe_fake_codex(
        binary,
        feature_rows=feature_rows,
        feature_exit_code=feature_exit_code,
        log_path=log_path,
    )
    provider = _codex_provider_for_binary(binary, revision, digest)

    readiness = provider.preflight()

    assert readiness.ready is False
    assert readiness.failure_code == expected_failure

    with pytest.raises(SemanticProviderUnavailableError) as exc_info:
        provider.invoke(
            prompt="invalid worker context must not dispatch",
            output_schema={"type": "object"},
            binding=_binding(),
            cancellation=threading.Event(),
        )

    assert str(exc_info.value) == expected_failure
    assert not any(
        argument.startswith("exec:")
        for argument in log_path.read_text(encoding="utf-8").splitlines()
    )


def test_codex_provider_exact_digest_path_still_checks_worker_context_features(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    feature_rows = tuple(
        "shell_snapshot removed false" if row.startswith("shell_snapshot ") else row
        for row in _WORKER_CONTEXT_FEATURE_ROWS
    )
    revision, digest = _write_feature_probe_fake_codex(
        binary,
        feature_rows=feature_rows,
    )
    provider = _codex_provider_for_binary(binary, revision, digest)

    readiness = provider.preflight()

    assert readiness.ready is False
    assert readiness.failure_code == (
        "codex_client_feature_unavailable:shell_snapshot=removed"
    )


def test_codex_provider_preflight_feature_probe_has_bounded_local_ceiling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from super_rag.semantic import codex_cli

    binary = tmp_path / "codex"
    started_path = tmp_path / "feature-probe-started"
    revision, digest = _write_feature_probe_fake_codex(
        binary,
        feature_delay_seconds="5",
        probe_started_path=started_path,
    )
    provider = _codex_provider_for_binary(binary, revision, digest)
    assert provider._verify_binary()[0] == binary
    monkeypatch.setattr(codex_cli, "_WORKER_CONTEXT_PROBE_SECONDS", 0.05)
    began = time.monotonic()

    readiness = provider.preflight()

    assert time.monotonic() - began < 1
    assert started_path.exists()
    assert readiness.ready is False
    assert readiness.failure_code == "codex_client_feature_check_failed"


def test_codex_provider_keeps_sorted_output_schema_serialization(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    schema_capture_path = tmp_path / "schema.json"
    revision, digest = _write_feature_probe_fake_codex(
        binary,
        schema_capture_path=schema_capture_path,
    )
    provider = _codex_provider_for_binary(binary, revision, digest)

    provider.invoke(
        prompt="schema order",
        output_schema={"z": 1, "a": {"d": 4, "b": 2}},
        binding=_binding(),
        cancellation=threading.Event(),
    )

    assert schema_capture_path.read_text(encoding="utf-8") == (
        '{"a":{"b":2,"d":4},"z":1}'
    )


def test_codex_provider_worker_context_probe_is_single_flight(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    log_path = tmp_path / "codex-commands.log"
    revision, digest = _write_feature_probe_fake_codex(
        binary,
        feature_delay_seconds="0.05",
        log_path=log_path,
    )
    provider = _codex_provider_for_binary(binary, revision, digest)

    with ThreadPoolExecutor(max_workers=4) as pool:
        readiness = [pool.submit(provider.preflight) for _ in range(4)]
        assert all(future.result(timeout=1).ready for future in readiness)

    assert _logged_arguments(log_path, "features:") == ["features", "list"]


def test_codex_provider_worker_context_lock_wait_consumes_short_call_deadline(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    started_path = tmp_path / "feature-probe-started"
    release_path = tmp_path / "release-feature-probe"
    revision, digest = _write_feature_probe_fake_codex(
        binary,
        probe_started_path=started_path,
        probe_release_path=release_path,
    )
    provider = _codex_provider_for_binary(binary, revision, digest)
    first_outcome: list[BaseException | str] = []

    def first_call() -> None:
        try:
            first_outcome.append(
                provider.invoke(
                    prompt="first call owns feature probe",
                    output_schema={"type": "object"},
                    binding=_binding(),
                    cancellation=threading.Event(),
                ).output_json
            )
        except BaseException as exc:
            first_outcome.append(exc)

    first = threading.Thread(target=first_call)
    first.start()
    deadline = time.monotonic() + 1
    while not started_path.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert started_path.exists()

    second_outcome: list[BaseException | str] = []

    def second_call() -> None:
        try:
            second_outcome.append(
                provider.invoke(
                    prompt="second call with short allowance",
                    output_schema={"type": "object"},
                    binding=_binding().model_copy(update={"timeout_seconds": 0.05}),
                    cancellation=threading.Event(),
                ).output_json
            )
        except BaseException as exc:
            second_outcome.append(exc)

    second = threading.Thread(target=second_call)
    second.start()
    try:
        second.join(timeout=0.5)
        assert not second.is_alive()
        assert len(second_outcome) == 1
        assert isinstance(second_outcome[0], SemanticProviderTimeoutError)
        assert not release_path.exists()
    finally:
        release_path.touch()
        first.join(timeout=1)

    assert not first.is_alive()
    assert first_outcome == ['{"answer":"ok"}']


def test_codex_provider_cancelled_before_worker_context_probe_does_not_launch(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    started_path = tmp_path / "feature-probe-started"
    revision, digest = _write_feature_probe_fake_codex(
        binary,
        probe_started_path=started_path,
    )
    provider = _codex_provider_for_binary(binary, revision, digest)
    cancellation = threading.Event()
    cancellation.set()

    with pytest.raises(SemanticProviderCancelledError):
        provider.invoke(
            prompt="already cancelled",
            output_schema={"type": "object"},
            binding=_binding(),
            cancellation=cancellation,
        )

    assert not started_path.exists()


def test_codex_provider_feature_probe_timeout_consumes_call_deadline(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    log_path = tmp_path / "codex-commands.log"
    started_path = tmp_path / "feature-probe-started"
    revision, digest = _write_feature_probe_fake_codex(
        binary,
        feature_delay_seconds="5",
        log_path=log_path,
        probe_started_path=started_path,
    )
    provider = _codex_provider_for_binary(binary, revision, digest)
    # Warm binary admission so this boundary isolates the feature-probe allowance.
    assert provider._verify_binary()[0] == binary
    began = time.monotonic()

    with pytest.raises(SemanticProviderTimeoutError):
        provider.invoke(
            prompt="short deadline",
            output_schema={"type": "object"},
            binding=_binding().model_copy(update={"timeout_seconds": 0.5}),
            cancellation=threading.Event(),
        )

    assert time.monotonic() - began < 1
    assert started_path.exists()
    assert not any(argument.startswith("exec:") for argument in log_path.read_text().splitlines())


def test_codex_provider_feature_probe_honours_cancellation_while_waiting(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "codex"
    log_path = tmp_path / "codex-commands.log"
    started_path = tmp_path / "feature-probe-started"
    revision, digest = _write_feature_probe_fake_codex(
        binary,
        feature_delay_seconds="5",
        log_path=log_path,
        probe_started_path=started_path,
    )
    provider = _codex_provider_for_binary(binary, revision, digest)
    cancellation = threading.Event()
    outcome: list[BaseException] = []

    def invoke() -> None:
        try:
            provider.invoke(
                prompt="cancel while probing",
                output_schema={"type": "object"},
                binding=_binding(),
                cancellation=cancellation,
            )
        except BaseException as exc:
            outcome.append(exc)

    worker = threading.Thread(target=invoke)
    worker.start()
    deadline = time.monotonic() + 1
    while not started_path.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert started_path.exists()
    cancellation.set()
    worker.join(timeout=1)

    assert not worker.is_alive()
    assert len(outcome) == 1
    assert isinstance(outcome[0], SemanticProviderCancelledError)
    assert not any(argument.startswith("exec:") for argument in log_path.read_text().splitlines())


def test_codex_provider_terminates_on_timeout_and_cancellation(tmp_path: Path) -> None:
    binary = tmp_path / "codex"
    revision, digest = _write_slow_fake_codex(binary)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli,
            requested_model_id="service-model",
            locality=SemanticLocality.service_backed,
            client_name="codex",
            client_revision=revision,
            client_digest=digest,
        ),
        binary_path=binary,
        poll_interval_seconds=0.005,
    )
    timeout_binding = _binding().model_copy(update={"timeout_seconds": 0.03})
    with pytest.raises(SemanticProviderTimeoutError):
        provider.invoke(
            prompt="wait",
            output_schema={"type": "object"},
            binding=timeout_binding,
            cancellation=threading.Event(),
        )

    cancellation = threading.Event()
    timer = threading.Timer(0.03, cancellation.set)
    timer.start()
    try:
        with pytest.raises(SemanticProviderCancelledError):
            provider.invoke(
                prompt="wait",
                output_schema={"type": "object"},
                binding=_binding(),
                cancellation=cancellation,
            )
    finally:
        timer.cancel()


def _ollama_identity(*, endpoint: str = "http://127.0.0.1:11434") -> ModelExecutionIdentity:
    return ModelExecutionIdentity(
        provider=SemanticProviderKind.ollama,
        requested_model_id="local-model",
        locality=SemanticLocality.loopback_local,
        client_name="ollama-http",
        client_revision="api.v1",
        client_digest="sha256:" + "1" * 64,
        local_model_digest="sha256:" + "2" * 64,
        endpoint=endpoint,
    )


def test_ollama_provider_preflight_and_structured_generation() -> None:
    requests: list[tuple[str, dict[str, object] | None]] = []

    def transport(url: str, payload: dict[str, object] | None, timeout: float):
        assert timeout > 0
        requests.append((url, payload))
        if url.endswith("/api/tags"):
            return {
                "models": [
                    {
                        "name": "local-model",
                        "digest": "2" * 64,
                        "modified_at": "today",
                    }
                ]
            }
        return {
            "model": "local-model",
            "response": '{"answer":"local"}',
            "prompt_eval_count": 20,
            "eval_count": 5,
        }

    provider = OllamaSemanticProvider(_ollama_identity(), transport=transport)
    assert provider.preflight().ready is True
    response = provider.invoke(
        prompt="bounded prompt",
        output_schema={"type": "object"},
        binding=_binding(),
        cancellation=threading.Event(),
    )

    assert response.output_json == '{"answer":"local"}'
    assert response.usage.input_tokens == 20
    assert requests[1][1]["format"] == {"type": "object"}  # type: ignore[index]


def test_ollama_provider_refuses_non_loopback_endpoint() -> None:
    with pytest.raises(ValueError, match="loopback"):
        OllamaSemanticProvider(_ollama_identity(endpoint="http://example.com:11434"))


def test_ollama_provider_reports_model_digest_mismatch() -> None:
    provider = OllamaSemanticProvider(
        _ollama_identity(),
        transport=lambda _url, _payload, _timeout: {
            "models": [{"name": "local-model", "digest": "9" * 64}]
        },
    )

    readiness = provider.preflight()
    assert readiness.ready is False
    assert readiness.failure_code == "ollama_model_digest_mismatch"


def test_ollama_provider_falls_back_to_json_object_when_schema_grammar_is_rejected(
    tmp_path: Path,
) -> None:
    payloads: list[dict[str, object]] = []

    def transport(_url: str, payload: dict[str, object] | None, _timeout: float):
        assert payload is not None
        payloads.append(payload)
        if len(payloads) == 1:
            from super_rag.semantic.providers import SemanticProviderUnavailableError

            raise SemanticProviderUnavailableError("ollama_http_400")
        return {"response": '{"answer":"fallback"}', "model": "local-model"}

    trace = AnswerTrace.create(tmp_path / "traces", "A local model question")
    with use_trace(trace):
        response = OllamaSemanticProvider(
            _ollama_identity(),
            transport=transport,
        ).invoke(
            prompt="bounded prompt",
            output_schema={"type": "object"},
            binding=_binding(),
            cancellation=threading.Event(),
        )

    assert response.output_json == '{"answer":"fallback"}'
    assert payloads[1]["format"] == "json"
    assert "REQUIRED JSON SCHEMA" in str(payloads[1]["prompt"])
    recorded = (trace.directory / "11_draft_model_requests.txt").read_text(
        encoding="utf-8"
    )
    assert str(payloads[1]["prompt"]) in recorded
    trace.finish("completed")


def test_ollama_provider_acknowledges_cancellation_while_transport_is_blocked() -> None:
    started = threading.Event()
    release = threading.Event()
    cancellation = threading.Event()

    def transport(_url: str, _payload: dict[str, object] | None, _timeout: float):
        started.set()
        assert release.wait(timeout=2)
        return {"response": '{"answer":"too late"}', "model": "local-model"}

    provider = OllamaSemanticProvider(_ollama_identity(), transport=transport)

    def cancel() -> None:
        assert started.wait(timeout=1)
        cancellation.set()

    canceller = threading.Thread(target=cancel)
    canceller.start()
    began = time.monotonic()
    try:
        with pytest.raises(SemanticProviderCancelledError, match="Ollama dispatch"):
            provider.invoke(
                prompt="bounded prompt",
                output_schema={"type": "object"},
                binding=_binding(),
                cancellation=cancellation,
            )
    finally:
        release.set()
        canceller.join(timeout=1)

    assert time.monotonic() - began < 1


def test_codex_validation_time_consumes_dispatch_allowance(tmp_path, monkeypatch):
    from super_rag.semantic import codex_cli

    binary = tmp_path / 'codex'
    revision, digest = _write_fake_codex(binary)
    provider = CodexCliSemanticProvider(
        ModelExecutionIdentity(
            provider=SemanticProviderKind.codex_cli, requested_model_id='service-model',
            locality=SemanticLocality.service_backed, client_name='codex',
            client_revision=revision, client_digest=digest,
        ), binary_path=binary,
    )
    assert provider.preflight().ready is True
    now = [0.0]
    monkeypatch.setattr(codex_cli.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(provider, '_verify_binary', lambda: (binary, revision, digest))
    launches = []
    def launch(*args, **kwargs):
        launches.append(True)
        raise AssertionError('expired attempt started a process')
    monkeypatch.setattr(codex_cli.subprocess, 'Popen', launch)
    def guard():
        now[0] = 3.0
    provider.prompt_admission = lambda *_args: (guard(), True)[1]
    with pytest.raises(SemanticProviderTimeoutError):
        provider.invoke(
            prompt='synthetic', output_schema={'type': 'object'}, binding=_binding(),
            cancellation=threading.Event(),
        )
    assert not launches


def test_codex_execution_receives_only_time_remaining_after_guard(tmp_path, monkeypatch):
    from super_rag.semantic import codex_cli
    binary = tmp_path / 'codex'
    revision, digest = _write_fake_codex(binary)
    provider = CodexCliSemanticProvider(ModelExecutionIdentity(
        provider=SemanticProviderKind.codex_cli, requested_model_id='service-model',
        locality=SemanticLocality.service_backed, client_name='codex',
        client_revision=revision, client_digest=digest,
    ), binary_path=binary, poll_interval_seconds=0.25)
    assert provider.preflight().ready is True
    now = [0.0]
    monkeypatch.setattr(codex_cli.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(provider, '_verify_binary', lambda: (binary, revision, digest))
    class Process:
        returncode = None
        def poll(self):
            return self.returncode
    process = Process()
    monkeypatch.setattr(codex_cli.subprocess, 'Popen', lambda *a, **k: process)
    monkeypatch.setattr(provider, '_terminate', lambda p: setattr(p, 'returncode', -15))
    def sleep(seconds):
        now[0] += seconds
    monkeypatch.setattr(codex_cli.time, 'sleep', sleep)
    def guard():
        now[0] = 1.25
    provider.prompt_admission = lambda *_args: (guard(), True)[1]
    with pytest.raises(SemanticProviderTimeoutError):
        provider.invoke(prompt='synthetic', output_schema={'type': 'object'},
            binding=_binding(), cancellation=threading.Event())
    assert now[0] == 2.0
    assert provider.active_process_count == 0


def test_worker_cannot_inherit_desktop_tool_connections(tmp_path, monkeypatch):
    fake = tmp_path / "codex"
    log = tmp_path / "dispatch"
    revision, _ = _write_feature_probe_fake_codex(fake, log_path=log)
    bridges = (
        "CODEX_APP_TOOLS_PIPE_PATH",
        "CODEX_MCP_PARENT_BINDING",
        "CODEX_MCP_PARENT_PID",
        "CODEX_MCP_NODE_PATH",
        "CODEX_THREAD_ID",
        "CODEX_SESSION_ID",
        "CODEX_TOOL_CALL_ID",
    )
    for name in bridges:
        monkeypatch.setenv(name, "test-only-inherited-tool")
    monkeypatch.setenv("CODEX_SANDBOX_NETWORK_DISABLED", "1")
    check = "".join(
        f'if [ -n "${{{name}+x}}" ]; then echo inherited-{name} >> "{log}"; fi\n'
        for name in bridges
    )
    hook = (
        'if [ "$1" = exec ]; then\n'
        + check
        + f'test "$CODEX_SANDBOX_NETWORK_DISABLED" = 1 || echo missing-restriction >> "{log}"\nfi\n'
    )
    fake.write_text(fake.read_text().replace("#!/bin/sh\n", "#!/bin/sh\n" + hook))
    digest = "sha256:" + hashlib.sha256(fake.read_bytes()).hexdigest()
    _codex_provider_for_binary(fake, revision, digest).invoke(
        prompt="Do not use tools.",
        output_schema={"type": "object"},
        binding=_binding(),
        cancellation=threading.Event(),
    )
    assert "inherited-" not in log.read_text()
    assert "missing-restriction" not in log.read_text()
    assert all(os.environ[k] == "test-only-inherited-tool" for k in bridges)
    args = _logged_arguments(log, "exec:")
    assert "mcp_servers={}" in args and "apps._default.enabled=false" in args
    assert "features.hooks=false" in args
    assert any(
        arg.startswith("developer_instructions=") and "Never call a tool" in arg for arg in args
    )
