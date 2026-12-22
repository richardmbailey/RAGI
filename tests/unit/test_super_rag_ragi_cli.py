"""RAGI command-line security and argument tests."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn

from super_rag.library import reader_factory
from super_rag.ragi import api as ragi_api
from super_rag.ragi import cli
from super_rag.ragi.cli import _parser, _require_loopback, main
from super_rag.runtime.integrated_profile import PRODUCTION_INTEGRATED_PROFILE
from super_rag.semantic.profiles import semantic_pipeline_profile_by_id


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_loopback_hosts_are_accepted(host: str) -> None:
    _require_loopback(host)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.20", "example.test"])
def test_non_loopback_hosts_are_rejected(host: str) -> None:
    with pytest.raises(SystemExit, match="loopback"):
        _require_loopback(host)


def test_serve_parser_accepts_only_bounded_semantic_concurrency_limits(
    tmp_path: Path,
) -> None:
    parsed = _parser().parse_args(
        [
            "serve",
            "--root",
            str(tmp_path),
            "--semantic-concurrency-limit",
            "2",
        ]
    )
    assert parsed.semantic_concurrency_limit == 2

    with pytest.raises(SystemExit):
        _parser().parse_args(
            [
                "serve",
                "--root",
                str(tmp_path),
                "--semantic-concurrency-limit",
                "3",
            ]
        )


def test_serve_parser_trace_root_is_explicit_and_off_by_default(tmp_path: Path) -> None:
    baseline = _parser().parse_args(["serve", "--root", str(tmp_path)])
    assert baseline.qa_trace_root is None

    trace_root = tmp_path / "private-traces"
    enabled = _parser().parse_args(
        ["serve", "--root", str(tmp_path), "--qa-trace-root", str(trace_root)]
    )
    assert enabled.qa_trace_root == trace_root


@pytest.mark.parametrize(
    "options",
    [
        ["--reader-variant", "legacy"],
        ["--reader-backend", "ollama"],
        ["--semantic-profile", "ragi-ollama-semantic-pipeline.v1"],
        ["--query-planning"],
        ["--retrieval-profile", "ragi-bm25-table-routing.v1"],
    ],
)
def test_explicit_component_reader_is_never_switched_to_codex(tmp_path: Path, options: list[str]) -> None:
    args = _parser().parse_args(["serve", "--root", str(tmp_path), *options])
    cli._apply_serve_defaults(args)
    assert args.application_profile is None
    assert args.codex_client_admission == "exact-digest"


def test_main_serve_preserves_explicit_codex_pin(tmp_path: Path) -> None:
    args = _parser().parse_args(
        ["serve", "--root", str(tmp_path), "--codex-client-admission", "exact-digest"]
    )
    cli._apply_serve_defaults(args)
    assert args.application_profile == "ragi-application-v0.42"
    assert args.codex_client_admission == "exact-digest"


def test_status_backup_and_confirmed_restore_commands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "library"
    backup = tmp_path / "backup" / "ragi.sqlite3"

    assert main(["status", "--root", str(root)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["database_integrity"] == "ok"
    assert main(["backup", "--root", str(root), "--output", str(backup)]) == 0
    assert json.loads(capsys.readouterr().out)["backup"] == str(backup)
    with pytest.raises(SystemExit, match="confirm-restore"):
        main(["restore", "--root", str(root), "--input", str(backup)])
    assert main(
        [
            "restore",
            "--root",
            str(root),
            "--input",
            str(backup),
            "--confirm-restore",
        ]
    ) == 0
    restored = json.loads(capsys.readouterr().out)
    assert Path(restored["safety_backup"]).is_file()


@pytest.mark.parametrize(
    ("launch", "rollback_unified_chat", "writer_override", "expected_policy"),
    [
        ("installed", False, None, "approved-claims.v5"),
        ("component", False, None, None),
        ("profile", False, None, "approved-claims.v5"),
        ("profile", False, "approved-claims.v5-linked", "approved-claims.v5-linked"),
        ("profile", False, "approved-claims.v5-joined", "approved-claims.v5-joined"),
        ("profile", False, "approved-claims.v5", "approved-claims.v5"),
        ("profile", False, "approved-claims.v6", "approved-claims.v6"),
        ("profile", False, "approved-claims.v7", "approved-claims.v7"),
        ("profile", False, "approved-claims.v5-conditional", "approved-claims.v5-conditional"),
        ("profile", False, "approved-claims.v5-findings", "approved-claims.v5-findings"),
        ("profile", False, "approved-claims.v5-selective", "approved-claims.v5-selective"),
        ("profile", True, None, "approved-claims.v3"),
    ],
)
def test_serve_passes_shared_saved_body_root_to_application(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    launch: str,
    rollback_unified_chat: bool,
    writer_override: str | None,
    expected_policy: str | None,
) -> None:
    captured: dict[str, object] = {}
    lock_entered = False
    application = object()
    library_root = tmp_path / "library"
    saved_body_root = tmp_path / "saved-bodies"

    def fake_assembly(**kwargs):  # type: ignore[no-untyped-def]
        captured["assembly_options"] = kwargs
        semantic_id = kwargs.get("semantic_profile_id")
        return reader_factory.ReaderAssembly(
            reader_variant=kwargs["reader_variant"],
            semantic_requirement_grounder=None,
            integrated_profile=PRODUCTION_INTEGRATED_PROFILE,
            semantic_pipeline_profile=(
                semantic_pipeline_profile_by_id(semantic_id) if semantic_id else None
            ),
            writer_input_policy=kwargs.get("writer_input_policy"),
        )

    monkeypatch.setattr(reader_factory, "build_reader_assembly", fake_assembly)
    monkeypatch.setattr(cli, "require_web_dependencies", lambda: None)
    monkeypatch.setattr(
        ragi_api,
        "create_app",
        lambda root, **kwargs: captured.update(root=root, **kwargs) or application,
    )
    monkeypatch.setattr(
        uvicorn,
        "run",
        lambda app, **kwargs: captured.update(
            uvicorn_app=app,
            uvicorn_kwargs=kwargs,
            lock_entered=lock_entered,
        ),
    )

    @contextmanager
    def observe_lock(path: Path, **kwargs: object):
        nonlocal lock_entered
        captured["lock_path"] = path
        captured["lock_options"] = kwargs
        lock_entered = True
        try:
            yield
        finally:
            lock_entered = False

    monkeypatch.setattr(cli, "operating_system_advisory_lock", observe_lock)

    profile_args = {
        "installed": (),
        "profile": ("--application-profile", "ragi-application-v0.42"),
        "component": ("--reader-variant", "legacy"),
    }[launch]
    uses_main_profile = launch != "component"
    assert (
        cli.main(
            (
                "serve",
                "--root",
                str(library_root),
                "--saved-body-root",
                str(saved_body_root),
                "--qa-trace-root",
                str(tmp_path / "answer-traces"),
                *profile_args,
                *(("--rollback-unified-chat",) if rollback_unified_chat else ()),
                *(("--writer-input-policy", writer_override) if writer_override else ()),
            )
        )
        == 0
    )
    assert captured["full_text_chat"] is (uses_main_profile and not rollback_unified_chat)
    assert captured["reasoning_settings_enabled"] is uses_main_profile
    if launch == "installed":
        options = captured["assembly_options"]
        assert options["semantic_profile_id"] == "ragi-codex-semantic-pipeline.v62"
        assert options["codex_client_admission_policy"] == "compatible-revision"
        assert captured["evidence_lane_profile"].profile_id == (
            "ragi-evidence-lanes-utility-seed-production.v1"
        )
    else:
        assert captured["assembly_options"]["codex_client_admission_policy"] == "exact-digest"
    assert captured["root"] == library_root
    assert captured["saved_body_root"] == saved_body_root
    assert captured["qa_trace_root"] == tmp_path / "answer-traces"
    assert captured["uvicorn_app"] is application
    assert captured["uvicorn_kwargs"]["timeout_graceful_shutdown"] == 5
    assert captured["lock_entered"] is True
    assert captured["lock_path"] == library_root.resolve() / "state" / "ragi-server.lock"
    assert captured["lock_options"]["shared"] is False
    assert captured["lock_options"]["blocking"] is False

    assert captured["assembly_options"].get("writer_input_policy") == expected_policy
    assert captured["reader_assembly"].writer_input_policy == expected_policy
    assert captured["reader_assembly"].reconstruction_registry_profile == (
        "ragi-v0.42.local-20261014.v1" if uses_main_profile else "reference.v1"
    )
    if uses_main_profile:
        assert captured["reader_assembly"].application_runtime_profile_id.startswith(
            "ragi-application-v0.42+resolved-"
        )
        assert captured["reader_assembly"].application_runtime_profile_digest.startswith("sha256:")


def test_normal_entrypoints_select_marker_and_keep_original_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from super_rag.ingestion.preparation import DEFAULT_MARKER_POLICY
    from super_rag.library.cli import build_parser as library_parser

    assert _parser().parse_args(["serve", "--root", str(tmp_path)]).pdf_extractor == "marker"
    assert (
        _parser()
        .parse_args(["serve", "--root", str(tmp_path), "--pdf-extractor", "original"])
        .pdf_extractor
        == "original"
    )
    assert (
        library_parser().parse_args(["--root", str(tmp_path), "process-inbox"]).pdf_extractor
        == "marker"
    )
    assert (
        library_parser()
        .parse_args(["--root", str(tmp_path), "process-inbox", "--pdf-extractor", "original"])
        .pdf_extractor
        == "original"
    )
    assert DEFAULT_MARKER_POLICY.name == "policy-table-ocr-v3.json"

    monkeypatch.delenv("RAGI_SAVED_BODY_ROOT", raising=False)
    app = ragi_api.build_default_app(tmp_path / "factory-library")
    assert app.state.upload_manager.default_extractor == "marker"
