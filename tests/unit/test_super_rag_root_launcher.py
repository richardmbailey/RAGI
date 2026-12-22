"""Behavioural tests for the operator-facing root run.sh launcher."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from super_rag.version import RAGI_RELEASE_ID

ROOT_LAUNCHER = Path(__file__).resolve().parents[2] / "run.sh"


def _launcher_fixture(tmp_path: Path) -> Path:
    root = tmp_path / "RAGI"
    (root / "src" / "super_rag").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'super-rag'\n", encoding="utf-8")
    executable = root / ".venv" / "bin" / "super-rag-ragi"
    executable.parent.mkdir(parents=True)
    executable.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"${RAGI_TEST_HOLD_OPEN:-}\" == 1 ]]; then\n"
        "    if [[ -n \"${RAGI_TEST_READY_FILE:-}\" ]]; then : > \"${RAGI_TEST_READY_FILE}\"; fi\n"
        "    trap 'if [[ -n \"${RAGI_TEST_STOPPED_FILE:-}\" ]]; then "
        ": > \"${RAGI_TEST_STOPPED_FILE}\"; fi; exit 0' TERM\n"
        "    while true; do sleep 0.1; done\n"
        "fi\n"
        "printf 'Loaded from %s in %s\\n' \"$PYTHONPATH\" \"$PWD\"\n"
        "printf '%s\\n' \"$@\"\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    test_bin = root / "test-bin"
    test_bin.mkdir()
    lsof = test_bin / "lsof"
    lsof.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ -n \"${RAGI_TEST_LISTENER_PID:-}\" ]]; then\n"
        "    printf '%s\\n' \"${RAGI_TEST_LISTENER_PID}\"\n"
        "fi\n",
        encoding="utf-8",
    )
    lsof.chmod(0o755)
    ps = test_bin / "ps"
    ps.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ -z \"${RAGI_TEST_PROCESS_COMMAND:-}\" ]]; then exec /bin/ps \"$@\"; fi\n"
        "if [[ -n \"${RAGI_TEST_STOPPED_FILE:-}\" "
        "&& -e \"${RAGI_TEST_STOPPED_FILE}\" ]]; then exit 0; fi\n"
        "case \"$*\" in\n"
        "  *command=*) printf '%s\\n' \"${RAGI_TEST_PROCESS_COMMAND}\" ;;\n"
        "  *stat=*) printf '%s\\n' S ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    ps.chmod(0o755)
    curl = test_bin / "curl"
    curl.write_text(
        "#!/usr/bin/env bash\n"
        "case \"${RAGI_TEST_OLLAMA_STATE:-ready}\" in\n"
        "  unavailable|autostart-fails) exit 7 ;;\n"
        "  autostart)\n"
        "    if [[ ! -e \"${RAGI_TEST_OLLAMA_STARTED_FILE:-}\" ]]; then exit 7; fi\n"
        "    printf '%s\\n' "
        "'{\"models\":[{\"name\":\"qwen3-embedding:4b-q8_0\"}]}' ;;\n"
        "  missing-embedding) printf '%s\\n' '{\"models\":[{\"name\":\"qwen3.5:9b\"}]}' ;;\n"
        "  missing-semantic) printf '%s\\n' "
        "'{\"models\":[{\"name\":\"qwen3-embedding:4b-q8_0\"}]}' ;;\n"
        "  *) printf '%s\\n' "
        "'{\"models\":[{\"name\":\"qwen3-embedding:4b-q8_0\"},"
        "{\"name\":\"qwen3.5:9b\"}]}' ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    curl.chmod(0o755)
    ollama = test_bin / "ollama"
    ollama.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"${1:-}\" != serve ]]; then exit 2; fi\n"
        "if [[ \"${RAGI_TEST_OLLAMA_STATE:-}\" == autostart-fails ]]; then exit 1; fi\n"
        "if [[ -n \"${RAGI_TEST_OLLAMA_STARTED_FILE:-}\" ]]; then\n"
        "    : > \"${RAGI_TEST_OLLAMA_STARTED_FILE}\"\n"
        "fi\n",
        encoding="utf-8",
    )
    ollama.chmod(0o755)
    # Exercise server launch and profile resolution independently of macOS tools.
    (root / "setup.sh").write_text(
        "ragi_setup() { :; }\nragi_setup_runtime() { :; }\nragi_pdf_extractor() { echo original; }\n"
    )
    launcher = root / "run.sh"
    shutil.copyfile(ROOT_LAUNCHER, launcher)
    launcher.chmod(0o755)
    return launcher


def _run_launcher(
    launcher: Path,
    *arguments: str,
    environment: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    effective_environment = os.environ.copy()
    effective_environment.update(environment or {})
    effective_environment["PATH"] = (
        f"{launcher.parent / 'test-bin'}:"
        f"{effective_environment.get('PATH', '/usr/bin:/bin')}"
    )
    return subprocess.run(
        ("/bin/bash", str(launcher), *arguments),
        cwd=launcher.parent,
        env=effective_environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )


def _wait_for_ready_file(path: Path) -> None:
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.01)
    raise AssertionError(f"process did not report ready at: {path}")


def test_launcher_fails_clearly_outside_the_repository_root(tmp_path: Path) -> None:
    launcher = tmp_path / "run.sh"
    shutil.copyfile(ROOT_LAUNCHER, launcher)
    launcher.chmod(0o755)

    result = subprocess.run(
        ("/bin/bash", str(launcher)),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert f"Could not find RAGI in {tmp_path}" in result.stderr
    assert "Run this script from the RAGI repository root." in result.stderr


@pytest.mark.parametrize(
    "variant_arguments",
    (("--reader-variant", "claim-plan"), ("--reader-variant=claim-plan",)),
)
def test_explicit_reader_override_replaces_defaults_without_nounset_failure(
    tmp_path: Path,
    variant_arguments: tuple[str, ...],
) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(
        launcher,
        *variant_arguments,
        "--reader-backend",
        "ollama",
        "--reader-candidate-id",
        "ragi-qwen35-9b-v2",
    )

    assert result.returncode == 0, result.stderr
    assert "--reader-backend\nollama\n" in result.stdout
    assert "--reader-candidate-id\nragi-qwen35-9b-v2\n" in result.stdout
    assert "codex-cli" not in result.stdout
    assert "ragi-codex-cli-gpt56-sol-v3" not in result.stdout
    assert "--retrieval-profile\nragi-bm25-paragraph-requirement-wave.v1\n" in result.stdout


def test_default_launch_uses_the_canonical_application_profile(
    tmp_path: Path,
) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(launcher)

    assert result.returncode == 0, result.stderr
    assert (
        "--application-profile\nragi-application-v0.42\n"
        in result.stdout
    )
    assert "--semantic-profile" not in result.stdout
    assert "--reader-backend" not in result.stdout
    assert "--retrieval-profile" not in result.stdout
    assert (
        "--evidence-lane-profile\n"
        "ragi-evidence-lanes-utility-seed-production.v1\n"
        in result.stdout
    )
    assert "--codex-client-admission\ncompatible-revision\n" in result.stdout
    assert f"--root\n{launcher.parent}-library-data\n" in result.stdout
    assert "Open http://127.0.0.1:8765 in your browser." in result.stdout
    assert f"Release: RAGI {RAGI_RELEASE_ID}" in result.stdout.splitlines()
    assert f"Application: RAGI {RAGI_RELEASE_ID} (ragi-application-v0.42)" in result.stdout.splitlines()
    assert "Chat: full-text reading of one Topic with independent review" in result.stdout
    assert "all permitted extracted text" in result.stdout
    assert "60 minutes" in result.stdout
    assert "Answer policy: proportionate" not in result.stdout
    assert "Claim extraction:" not in result.stdout
    assert "Semantic provider: Codex CLI · gpt-6.2-sol · high" in result.stdout
    assert "Retrieval: BM25" not in result.stdout
    assert "Ollama embeddings: model listed (RAGI checks compatibility at startup)" in result.stdout
    assert "Reranker: disabled" in result.stdout
    assert "Specialisation: semantic matching and proven-utility priority" in result.stdout
    assert "Specialisation learning: on" in result.stdout


def test_launcher_uses_its_own_checkout_from_another_directory(tmp_path: Path) -> None:
    launcher = _launcher_fixture(tmp_path)
    other = _launcher_fixture(tmp_path / "other")
    library = tmp_path / "explicit library"
    result = subprocess.run(
        [str(launcher), "--root", str(library)],
        cwd=other.parent,
        env={
            **os.environ,
            "PATH": f"{launcher.parent / 'test-bin'}:/usr/bin:/bin",
            "PYTHONPATH": str(other.parent / "src"),
        },
        text=True, capture_output=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert f"Application folder: {launcher.parent.resolve()}" in result.stdout
    assert f"Loaded from {launcher.parent.resolve()}/src in {launcher.parent.resolve()}" in result.stdout
    assert f"--root\n{library}\n" in result.stdout
    assert "Chat: full-text reading" in result.stdout


@pytest.mark.parametrize("option", ["--rollback-unified-chat", "--disable-project-selection"])
def test_legacy_options_do_not_advertise_full_text_chat(tmp_path: Path, option: str) -> None:
    result = _run_launcher(_launcher_fixture(tmp_path), option)
    assert result.returncode == 0, result.stderr
    assert "Chat: full-text reading" not in result.stdout
    assert option in result.stdout


def test_remembered_library_and_explicit_override(tmp_path: Path) -> None:
    launcher = _launcher_fixture(tmp_path)
    remembered = tmp_path / "existing collection"
    remembered.mkdir()
    (launcher.parent / ".ragi-library-root").write_text(f"{remembered}\n")
    result = _run_launcher(launcher)
    assert result.returncode == 0, result.stderr
    assert f"--root\n{remembered}\n" in result.stdout
    remembered.rmdir()
    assert _run_launcher(launcher).returncode != 0
    result = _run_launcher(launcher, environment={"SUPER_RAG_LIBRARY_ROOT": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    assert f"--root\n{tmp_path}\n" in result.stdout


def test_saved_reasoning_choice_does_not_print_a_false_codex_selection(tmp_path: Path) -> None:
    launcher = _launcher_fixture(tmp_path)
    state = Path(f"{launcher.parent}-library-data") / "state"
    state.mkdir(parents=True)
    (state / "reasoning-model.json").write_text('{"provider":"ollama","model":"example:8b"}')
    result = _run_launcher(launcher)
    assert result.returncode == 0, result.stderr
    assert "Semantic provider: saved library choice" in result.stdout
    assert "Semantic provider: Codex CLI" not in result.stdout


@pytest.mark.parametrize(
    ("environment", "expected_profile", "expected_learning"),
    (
        (
            {
                "RAGI_SPECIALISATION": "off",
                "RAGI_SPECIALISATION_UTILITY": "off",
            },
            "ragi-evidence-lanes-production.v1",
            "on",
        ),
        (
            {"RAGI_SPECIALISATION_UTILITY": "off"},
            "ragi-evidence-lanes-semantic-seed-production.v1",
            "on",
        ),
        ({}, "ragi-evidence-lanes-utility-seed-production.v1", "on"),
        (
            {
                "RAGI_SPECIALISATION": "off",
                "RAGI_SPECIALISATION_UTILITY": "off",
                "RAGI_SPECIALISATION_LEARNING": "off",
            },
            "ragi-evidence-lanes-evaluation-111-shortcut-1.v1",
            "off",
        ),
        (
            {
                "RAGI_SPECIALISATION_UTILITY": "off",
                "RAGI_SPECIALISATION_LEARNING": "off",
            },
            "ragi-evidence-lanes-semantic-seed-evaluation.v1",
            "off",
        ),
        (
            {"RAGI_SPECIALISATION_LEARNING": "off"},
            "ragi-evidence-lanes-utility-seed-evaluation.v1",
            "off",
        ),
    ),
)
def test_specialisation_switches_select_a_coherent_evidence_lane_profile(
    tmp_path: Path,
    environment: dict[str, str],
    expected_profile: str,
    expected_learning: str,
) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(launcher, environment=environment)

    assert result.returncode == 0, result.stderr
    assert f"--evidence-lane-profile\n{expected_profile}\n" in result.stdout
    assert f"Specialisation learning: {expected_learning}" in result.stdout


def test_utility_priority_requires_semantic_specialisation(tmp_path: Path) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(
        launcher,
        environment={
            "RAGI_SPECIALISATION": "off",
            "RAGI_SPECIALISATION_UTILITY": "on",
        },
    )

    assert result.returncode == 2
    assert "RAGI_SPECIALISATION_UTILITY=on requires RAGI_SPECIALISATION=on" in (
        result.stderr
    )


def test_specialisation_switch_rejects_unknown_values(tmp_path: Path) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(
        launcher,
        environment={"RAGI_SPECIALISATION_LEARNING": "sometimes"},
    )

    assert result.returncode == 2
    assert "RAGI_SPECIALISATION_LEARNING must be 'on' or 'off'" in result.stderr


def test_explicit_evidence_lane_profile_overrides_specialisation_switches(
    tmp_path: Path,
) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(
        launcher,
        "--evidence-lane-profile",
        "operator-selected-profile.v1",
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("--evidence-lane-profile\n") == 1
    assert "--evidence-lane-profile\noperator-selected-profile.v1\n" in result.stdout
    assert "Specialisation: explicit evidence-lane profile" in result.stdout


def test_explicit_codex_client_admission_replaces_launcher_default(
    tmp_path: Path,
) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(
        launcher,
        "--codex-client-admission",
        "exact-digest",
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("--codex-client-admission\n") == 1
    assert "--codex-client-admission\nexact-digest\n" in result.stdout
    assert "compatible-revision" not in result.stdout


def test_successor_application_profile_can_be_selected_through_root_launcher(
    tmp_path: Path,
) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(
        launcher,
        environment={
            "PATH": "/usr/bin:/bin",
            "SUPER_RAG_APPLICATION_PROFILE": "ragi-application-codex-semantic-v5",
        },
    )

    assert result.returncode == 0, result.stderr
    assert "--application-profile\nragi-application-codex-semantic-v5\n" in result.stdout
    assert "--retrieval-profile" not in result.stdout


def test_explicit_v041_launch_distinguishes_profile_from_product_release(tmp_path: Path) -> None:
    launcher = _launcher_fixture(tmp_path)
    result = _run_launcher(launcher, "--application-profile", "ragi-application-v0.41")

    assert result.returncode == 0, result.stderr
    assert f"Release: RAGI {RAGI_RELEASE_ID}" in result.stdout.splitlines()
    assert "Application: RAGI v0.41 (ragi-application-v0.41)" in result.stdout


def test_v04_rollback_profile_remains_selectable_with_the_same_library_root(
    tmp_path: Path,
) -> None:
    launcher = _launcher_fixture(tmp_path)
    library_root = tmp_path / "retained-v041-library"

    result = _run_launcher(
        launcher,
        "--application-profile",
        "ragi-application-v0.4",
        environment={"SUPER_RAG_LIBRARY_ROOT": str(library_root)},
    )

    assert result.returncode == 0, result.stderr
    assert "--application-profile\nragi-application-v0.4\n" in result.stdout
    assert f"--root\n{library_root}\n" in result.stdout
    assert "--retrieval-profile" not in result.stdout


@pytest.mark.parametrize(
    "profile_id",
    (
        "ragi-application-v0.21-claim-closure-reliability.v1",
        "ragi-application-v0.21-verbatim-claim.v1",
        "ragi-application-v0.21-source-span-claim.v1",
    ),
)
def test_explicit_application_profile_does_not_add_component_retrieval_fallback(
    tmp_path: Path,
    profile_id: str,
) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(
        launcher,
        "--application-profile",
        profile_id,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("--application-profile\n") == 1
    assert (
        "--application-profile\n"
        f"{profile_id}\n" in result.stdout
    )
    assert "--retrieval-profile" not in result.stdout


def test_v01_default_to_explicit_v2_rollback_keeps_the_exact_library_root(
    tmp_path: Path,
) -> None:
    launcher = _launcher_fixture(tmp_path)
    library_root = tmp_path / "retained-library"
    common_environment = {
        "PATH": "/usr/bin:/bin",
        "SUPER_RAG_LIBRARY_ROOT": str(library_root),
    }

    learned = _run_launcher(launcher, environment=common_environment)
    rollback = _run_launcher(
        launcher,
        environment={
            **common_environment,
            "SUPER_RAG_APPLICATION_PROFILE": "ragi-application-codex-semantic-v2",
        },
    )

    assert learned.returncode == 0, learned.stderr
    assert rollback.returncode == 0, rollback.stderr
    assert f"--root\n{library_root}\n" in learned.stdout
    assert f"--root\n{library_root}\n" in rollback.stdout
    assert (
        "--application-profile\nragi-application-v0.42\n"
        in learned.stdout
    )
    assert "--application-profile\nragi-application-codex-semantic-v2\n" in rollback.stdout


def test_explicit_ollama_semantic_profile_replaces_codex_default(tmp_path: Path) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(
        launcher,
        "--semantic-profile",
        "ragi-ollama-semantic-pipeline.v1",
    )

    assert result.returncode == 0, result.stderr
    assert "--application-profile" not in result.stdout
    assert "--semantic-profile\nragi-ollama-semantic-pipeline.v1\n" in result.stdout
    assert "--retrieval-profile\nragi-bm25-paragraph-requirement-wave.v1\n" in result.stdout
    assert "ragi-codex-semantic-pipeline.v2" not in result.stdout


def test_unavailable_ollama_can_be_left_stopped_without_blocking_the_web_app(
    tmp_path: Path,
) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(
        launcher,
        environment={
            "RAGI_OLLAMA_AUTOSTART": "off",
            "RAGI_TEST_OLLAMA_STATE": "unavailable",
        },
    )

    assert result.returncode == 0, result.stderr
    assert "Ollama embeddings: unavailable" in result.stdout
    assert "Start Ollama before ingesting or searching documents." in result.stderr
    assert "The web app will still start" in result.stderr


def test_unavailable_ollama_is_started_before_the_web_app(tmp_path: Path) -> None:
    launcher = _launcher_fixture(tmp_path)
    started_file = tmp_path / "ollama-started"

    result = _run_launcher(
        launcher,
        environment={
            "RAGI_TEST_OLLAMA_STATE": "autostart",
            "RAGI_TEST_OLLAMA_STARTED_FILE": str(started_file),
            "RAGI_OLLAMA_LOG_FILE": str(tmp_path / "ollama.log"),
        },
    )

    assert result.returncode == 0, result.stderr
    assert started_file.exists()
    assert "Ollama service: starting" in result.stdout
    assert "Ollama service: started" in result.stdout
    assert "Ollama embeddings: model listed (RAGI checks compatibility at startup)" in result.stdout
    assert "Start Ollama before ingesting or searching documents." not in result.stderr


def test_failed_ollama_start_warns_without_blocking_the_web_app(tmp_path: Path) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(
        launcher,
        environment={
            "RAGI_TEST_OLLAMA_STATE": "autostart-fails",
            "RAGI_OLLAMA_LOG_FILE": str(tmp_path / "ollama.log"),
        },
    )

    assert result.returncode == 0, result.stderr
    assert "Ollama embeddings: unavailable" in result.stdout
    assert "Ollama did not become ready" in result.stderr
    assert "The web app will still start" in result.stderr


def test_missing_embedding_model_reports_the_exact_recovery_command(tmp_path: Path) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(
        launcher,
        environment={"RAGI_TEST_OLLAMA_STATE": "missing-embedding"},
    )

    assert result.returncode == 0, result.stderr
    assert "Ollama embeddings: model missing" in result.stdout
    assert "ollama pull qwen3-embedding:4b-q8_0" in result.stderr


def test_named_local_only_application_reports_its_coherent_setup(tmp_path: Path) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(
        launcher,
        environment={
            "SUPER_RAG_APPLICATION_PROFILE": "ragi-application-local-ollama-v1",
        },
    )

    assert result.returncode == 0, result.stderr
    assert "--application-profile\nragi-application-local-ollama-v1\n" in result.stdout
    assert "Application: local-only Ollama v1" in result.stdout
    assert "Semantic provider: Ollama · qwen3.5:9b · local" in result.stdout
    assert "Retrieval: BM25 paragraph search" in result.stdout
    assert "Ollama semantics: model listed (RAGI checks compatibility at startup)" in result.stdout


@pytest.mark.parametrize(
    ("address_arguments", "expected_url"),
    (
        (("--host", "127.0.0.2", "--port", "8766"), "http://127.0.0.2:8766"),
        (("--host=127.0.0.3", "--port=8767"), "http://127.0.0.3:8767"),
    ),
)
def test_launch_message_reports_the_effective_explicit_address(
    tmp_path: Path,
    address_arguments: tuple[str, ...],
    expected_url: str,
) -> None:
    launcher = _launcher_fixture(tmp_path)

    result = _run_launcher(launcher, *address_arguments)

    assert result.returncode == 0, result.stderr
    assert f"Open {expected_url} in your browser." in result.stdout


def test_restart_stops_an_existing_listener_owned_by_this_checkout(tmp_path: Path) -> None:
    launcher = _launcher_fixture(tmp_path)
    executable = launcher.parent / ".venv" / "bin" / "super-rag-ragi"
    ready_file = tmp_path / "owned-process-ready"
    stopped_file = tmp_path / "owned-process-stopped"
    owned_process = subprocess.Popen(
        (str(executable), "serve", "--root", str(tmp_path / "library")),
        env={
            **os.environ,
            "RAGI_TEST_HOLD_OPEN": "1",
            "RAGI_TEST_READY_FILE": str(ready_file),
            "RAGI_TEST_STOPPED_FILE": str(stopped_file),
        },
    )
    try:
        _wait_for_ready_file(ready_file)
        result = _run_launcher(
            launcher,
            environment={
                "RAGI_TEST_LISTENER_PID": str(owned_process.pid),
                "RAGI_TEST_PROCESS_COMMAND": f"{executable} serve --root {tmp_path / 'library'}",
                "RAGI_TEST_STOPPED_FILE": str(stopped_file),
            },
        )

        assert result.returncode == 0, result.stderr
        assert f"Stopping the existing RAGI instance (PID {owned_process.pid})" in result.stdout
        assert owned_process.wait(timeout=5) == 0
        assert (
            "--application-profile\nragi-application-v0.42\n"
            in result.stdout
        )
    finally:
        if owned_process.poll() is None:
            owned_process.kill()
            owned_process.wait(timeout=5)


def test_restart_never_stops_an_unrelated_listener(tmp_path: Path) -> None:
    launcher = _launcher_fixture(tmp_path)
    unrelated_process = subprocess.Popen(("/bin/sleep", "30"))
    try:
        result = _run_launcher(
            launcher,
            environment={
                "RAGI_TEST_LISTENER_PID": str(unrelated_process.pid),
                "RAGI_TEST_PROCESS_COMMAND": "/bin/sleep 30",
            },
        )

        assert result.returncode == 1
        assert "is already in use by a process that is not owned by this RAGI checkout" in (
            result.stderr
        )
        assert unrelated_process.poll() is None
    finally:
        unrelated_process.terminate()
        unrelated_process.wait(timeout=5)
