"""Command-line entry point for the local RAGI web application."""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import sqlite3
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from super_rag.locking import operating_system_advisory_lock
from super_rag.ragi.dependencies import require_web_dependencies
from super_rag.ragi.gui_cli import add_gui_parser, run_gui


def _server_lock_path(root: Path) -> Path:
    return root.resolve() / "state" / "ragi-server.lock"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="super-rag-ragi")
    subcommands = parser.add_subparsers(dest="command", required=True)
    add_gui_parser(subcommands)
    serve = subcommands.add_parser(
        "serve", help="serve the local RAGI page",
        description=(
            "Start the main RAGI application. Full-text Chat sends the question, titles "
            "and all permitted extracted text of one Topic to your selected model when it fits. "
            "For larger Topics, RAGI searches locally by meaning and keyword and sends "
            "the selected titles and passages for writing and review. "
            "Your selected model also receives any Topic guidance you apply to that question."
        ),
    )
    serve.add_argument("--root", type=Path, required=True, help="document-library root")
    serve.add_argument(
        "--saved-body-root",
        type=Path,
        help="shared immutable knowledge-body package store",
    )
    serve.add_argument(
        "--disable-project-selection",
        action="store_true",
        help="pause new saved-project questions while keeping saved answers readable",
    )
    writer_options = serve.add_mutually_exclusive_group()
    writer_options.add_argument(
        "--writer-input-policy",
        choices=("approved-claims.v5", "approved-claims.v5-linked", "approved-claims.v6", "approved-claims.v7",
                 "approved-claims.v5-conditional", "approved-claims.v5-findings", "approved-claims.v5-selective",
                 "approved-claims.v5-joined", "native-fast-answer.v1"),
        help="select the standard v62 writer or a versioned optional writer policy",
    )
    writer_options.add_argument(
        "--rollback-unified-chat", action="store_true",
        help="use the prior Standard working-copy route for new questions and keep saved history and Wiki readable",
    )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument(
        "--qa-trace-root",
        type=Path,
        help="write private, live full-text answer traces here for questions without guidance",
    )
    serve.add_argument(
        "--no-workers",
        action="store_true",
        help="accept commands without running background worker tasks",
    )
    serve.add_argument(
        "--reader-variant",
        choices=("legacy", "claim-plan"),
        help="select an explicit component reader instead of the main application",
    )
    serve.add_argument("--pdf-extractor", choices=("original", "marker"), default="marker")
    serve.add_argument(
        "--marker-original-fallback", action="store_true",
        help="let eligible Marker conversion failures try the contained Original importer",
    )
    serve.add_argument("--marker-policy", type=Path, help="Pinned local Marker OCR policy file")
    serve.add_argument("--reader-backend", choices=("codex-cli", "ollama"))
    serve.add_argument("--reader-candidate-registry", type=Path)
    serve.add_argument("--reader-candidate-id")
    serve.add_argument(
        "--application-profile",
        help="select one complete authenticated RAGI application profile",
    )
    serve.add_argument(
        "--semantic-profile",
        choices=(
            "ragi-codex-semantic-pipeline.v1",
            "ragi-codex-semantic-pipeline.v2",
            "ragi-ollama-semantic-pipeline.v1",
            "ragi-ollama-semantic-pipeline.v2",
        ),
        help="select one coherent model-backed semantic pipeline",
    )
    serve.add_argument(
        "--query-planning",
        action="store_true",
        help="enable the bounded pre-retrieval requirement-planning candidate",
    )
    serve.add_argument(
        "--retrieval-profile",
        help=(
            "Named retrieval profile; defaults to the requirement-wave paragraph "
            "profile with query planning and table routing otherwise"
        ),
    )
    serve.add_argument("--evidence-lane-profile")
    serve.add_argument("--efficiency-profile")
    serve.add_argument(
        "--codex-client-admission",
        choices=("exact-digest", "compatible-revision"),
        help=(
            "admit only the pinned Codex executable digest, or admit another "
            "build that reports the pinned client revision (the normal launcher default)"
        ),
    )
    serve.add_argument(
        "--semantic-concurrency-limit",
        type=int,
        choices=(1, 2),
        help="lower the selected profile's semantic scope width without changing it",
    )
    serve.add_argument(
        "--semantic-disclosure-authority-id",
        help="bind semantic call records to an external disclosure authority",
    )
    serve.add_argument(
        "--semantic-disclosure-authority-digest",
        help="sha256 digest of the external disclosure authority scope",
    )
    serve.add_argument(
        "--semantic-disclosure-session-nonce-digest",
        help="sha256 digest of the current ephemeral disclosure session nonce",
    )
    status = subcommands.add_parser("status", help="print operational health as JSON")
    status.add_argument("--root", type=Path, required=True)
    backup = subcommands.add_parser("backup", help="create an online SQLite state backup")
    backup.add_argument("--root", type=Path, required=True)
    backup.add_argument("--output", type=Path, required=True)
    restore = subcommands.add_parser("restore", help="restore SQLite operational state")
    restore.add_argument("--root", type=Path, required=True)
    restore.add_argument("--input", type=Path, required=True)
    restore.add_argument(
        "--confirm-restore",
        action="store_true",
        help="confirm that RAGI is stopped and the selected state should replace current state",
    )
    prepare_projects = subcommands.add_parser(
        "prepare-project-search", help="build missing indexes for current saved project versions",
    )
    prepare_projects.add_argument("--root", type=Path, required=True)
    prepare_projects.add_argument("--saved-body-root", type=Path)
    reconcile = subcommands.add_parser(
        "reconcile",
        help="repair recoverable queue state and clean expired upload staging",
    )
    reconcile.add_argument("--root", type=Path, required=True)
    return parser


def _apply_serve_defaults(args: argparse.Namespace) -> None:
    """Match run.sh on plain serve, without switching an explicit reader to Codex."""
    from super_rag.library.application_profiles import CURRENT_LAUNCHER_APPLICATION_PROFILE_ID
    from super_rag.wiki.routing_contracts import UTILITY_SEED_PRODUCTION_EVIDENCE_LANES

    explicit_components = (
        args.application_profile, args.reader_variant, args.reader_backend,
        args.reader_candidate_registry, args.reader_candidate_id, args.semantic_profile,
        args.retrieval_profile, args.evidence_lane_profile, args.efficiency_profile,
    )
    if not args.query_planning and all(value is None for value in explicit_components):
        args.application_profile = CURRENT_LAUNCHER_APPLICATION_PROFILE_ID
        args.evidence_lane_profile = UTILITY_SEED_PRODUCTION_EVIDENCE_LANES.profile_id
        args.codex_client_admission = args.codex_client_admission or "compatible-revision"
    args.reader_variant = args.reader_variant or "legacy"
    args.codex_client_admission = args.codex_client_admission or "exact-digest"


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "gui":
        return run_gui(args)
    if args.command == "serve":
        _require_loopback(args.host)
        if not 1 <= args.port <= 65_535:
            raise SystemExit("--port must be between 1 and 65535")
        require_web_dependencies()
        _apply_serve_defaults(args)
        import uvicorn

        from super_rag.ingestion.components import RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE
        from super_rag.library.application_profiles import (
            RAGI_V042_APPLICATION_PROFILE_ID,
            integrated_profile_for_application,
            resolve_application_runtime_profile,
        )
        from super_rag.library.provider import (
            RAGI_HYBRID_QWEN3_4B_PROFILE,
            RAGI_OPTIONAL_RERANKER_PROFILE,
            library_efficiency_profile_by_id,
            library_retrieval_profile_by_id,
        )
        from super_rag.library.reader_factory import build_reader_assembly
        from super_rag.ragi.api import create_app
        from super_rag.retrieval.answer_pipeline import ReaderVariant
        from super_rag.semantic.profiles import WriterInputPolicy
        from super_rag.semantic.runtime import SemanticDisclosureAuthority

        disclosure_values = (
            args.semantic_disclosure_authority_id,
            args.semantic_disclosure_authority_digest,
            args.semantic_disclosure_session_nonce_digest,
        )
        if any(value is None for value in disclosure_values) and not all(
            value is None for value in disclosure_values
        ):
            raise ValueError(
                "semantic disclosure authority ID, digest, and session nonce digest "
                "must be supplied together"
            )
        disclosure_authority = (
            SemanticDisclosureAuthority(
                authority_id=args.semantic_disclosure_authority_id,
                authority_digest=args.semantic_disclosure_authority_digest,
                session_nonce_digest=args.semantic_disclosure_session_nonce_digest,
            )
            if args.semantic_disclosure_authority_id is not None
            else None
        )

        ordinary_writer = (
            args.application_profile == RAGI_V042_APPLICATION_PROFILE_ID
            and args.semantic_profile in {None, "ragi-codex-semantic-pipeline.v62"}
        )
        if args.writer_input_policy and not ordinary_writer:
            raise ValueError("--writer-input-policy requires the ordinary v0.42 application and v62 semantic profile")
        writer_policy: WriterInputPolicy | None = None
        if ordinary_writer:
            writer_policy = "approved-claims.v3" if args.rollback_unified_chat else (
                args.writer_input_policy or "approved-claims.v5"
            )
        reranked_reader = None
        application_profile = None
        if args.application_profile is not None:
            if any(
                value is not None
                for value in (
                    args.reader_backend,
                    args.reader_candidate_registry,
                    args.reader_candidate_id,
                )
            ) or args.query_planning:
                raise ValueError(
                    "--application-profile cannot be combined with legacy reader flags"
                )
            application_profile = resolve_application_runtime_profile(
                args.application_profile,
                semantic_profile_id=args.semantic_profile,
                retrieval_profile_id=args.retrieval_profile,
                evidence_lane_profile_id=args.evidence_lane_profile,
                efficiency_profile_id=args.efficiency_profile,
                writer_input_policy=writer_policy,
            )
            reader_assembly = build_reader_assembly(
                reader_variant=ReaderVariant(application_profile.reader_variant),
                semantic_profile_id=application_profile.semantic_pipeline_profile_id,
                defer_preflight=application_profile.semantic_pipeline_profile_id == "ragi-codex-semantic-pipeline.v62",
                writer_input_policy=application_profile.writer_input_policy,
                codex_client_admission_policy=args.codex_client_admission,
                disclosure_authority=disclosure_authority,
            )
            reader_assembly = replace(
                reader_assembly,
                integrated_profile=integrated_profile_for_application(application_profile),
                request_budget=application_profile.request_budget,
                application_runtime_profile_id=application_profile.profile_id,
                application_runtime_profile_digest=application_profile.profile_digest,
                reconstruction_registry_profile=(
                    RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE
                    if args.application_profile == RAGI_V042_APPLICATION_PROFILE_ID
                    else "reference.v1"
                ),
            )
            retrieval_profile = library_retrieval_profile_by_id(
                application_profile.retrieval_profile_id
            )
            if ordinary_writer and retrieval_profile == RAGI_HYBRID_QWEN3_4B_PROFILE:
                ranked = resolve_application_runtime_profile(
                    args.application_profile,
                    retrieval_profile_id=RAGI_OPTIONAL_RERANKER_PROFILE.profile_id,
                    semantic_profile_id=args.semantic_profile,
                    evidence_lane_profile_id=args.evidence_lane_profile,
                    efficiency_profile_id=args.efficiency_profile,
                    writer_input_policy=writer_policy,
                )
                reranked_reader = replace(
                    reader_assembly, integrated_profile=integrated_profile_for_application(ranked),
                    application_runtime_profile_id=ranked.profile_id,
                    application_runtime_profile_digest=ranked.profile_digest,
                )
            from super_rag.wiki.routing_contracts import evidence_lane_profile_by_id

            evidence_lane_profile = evidence_lane_profile_by_id(
                application_profile.evidence_lane_profile_id
            )
            efficiency_profile = library_efficiency_profile_by_id(
                application_profile.efficiency_profile_id
            )
        else:
            if args.evidence_lane_profile is not None or args.efficiency_profile is not None:
                raise ValueError(
                    "evidence and efficiency overrides require --application-profile"
                )
            reader_assembly = build_reader_assembly(
                reader_variant=ReaderVariant(args.reader_variant),
                backend=args.reader_backend,
                candidate_registry_path=args.reader_candidate_registry,
                candidate_id=args.reader_candidate_id,
                enable_query_planning=args.query_planning,
                semantic_profile_id=args.semantic_profile,
                codex_client_admission_policy=args.codex_client_admission,
                disclosure_authority=disclosure_authority,
            )
            retrieval_profile = library_retrieval_profile_by_id(
                args.retrieval_profile
                or (
                    "ragi-bm25-paragraph-requirement-wave.v1"
                    if args.query_planning or args.semantic_profile is not None
                    else "ragi-bm25-table-routing.v1"
                )
            )
            evidence_lane_profile = None
            efficiency_profile = library_efficiency_profile_by_id(
                "ragi-library-efficiency-production.v1"
            )

        lock_metadata = json.dumps(
            {
                "pid": os.getpid(),
                "host": args.host,
                "port": args.port,
            },
            sort_keys=True,
        ).encode("utf-8")
        with operating_system_advisory_lock(
            _server_lock_path(args.root),
            shared=False,
            blocking=False,
            metadata=lock_metadata,
            busy_message="another RAGI server is already using this library",
        ):
            log_config = deepcopy(uvicorn.config.LOGGING_CONFIG)
            log_config["loggers"]["super_rag.semantic.ollama"] = {
                "handlers": ["default"], "level": "INFO", "propagate": False,
            }
            uvicorn.run(
                create_app(
                    args.root,
                    run_workers=not args.no_workers,
                    pdf_extractor=args.pdf_extractor,
                    marker_original_fallback=args.marker_original_fallback,
                    **(
                        {"marker_policy": args.marker_policy}
                        if args.marker_policy is not None
                        else {}
                    ),
                    reader_assembly=reader_assembly,
                    reranked_reader=reranked_reader,
                    reasoning_settings_enabled=bool(application_profile is not None and application_profile.semantic_pipeline_profile_id == "ragi-codex-semantic-pipeline.v62"),
                    retrieval_profile=retrieval_profile,
                    evidence_lane_profile=evidence_lane_profile,
                    efficiency_profile=efficiency_profile,
                    semantic_concurrency_limit=args.semantic_concurrency_limit,
                    saved_body_root=args.saved_body_root,
                    qa_trace_root=args.qa_trace_root,
                    project_selection_enabled=not args.disable_project_selection,
                    rollback_unified_chat=args.rollback_unified_chat,
                    full_text_chat=ordinary_writer and not args.rollback_unified_chat and not args.disable_project_selection,
                ),
                host=args.host,
                port=args.port,
                log_level="info",
                log_config=log_config,
                timeout_graceful_shutdown=5,
            )
        return 0
    if args.command == "status":
        from super_rag.ragi.database import RagiDatabase
        from super_rag.ragi.operations import RagiOperations

        database = RagiDatabase(args.root)
        report = RagiOperations(args.root, database).health(
            ingestion_worker_ready=False,
            query_worker_ready=False,
        )
        print(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
        return 0
    if args.command == "backup":
        from super_rag.ragi.database import RagiDatabase
        from super_rag.ragi.operations import RagiOperations

        path = RagiOperations(args.root, RagiDatabase(args.root)).backup(args.output)
        print(json.dumps({"backup": str(path)}, indent=2, sort_keys=True))
        return 0
    if args.command == "restore":
        if not args.confirm_restore:
            raise SystemExit("restore requires --confirm-restore after RAGI has been stopped")
        from super_rag.ragi.database import RagiDatabase
        from super_rag.ragi.operations import RagiOperations

        safety = RagiOperations(args.root, RagiDatabase(args.root)).restore(args.input)
        print(
            json.dumps(
                {"restored": str(args.input.resolve()), "safety_backup": str(safety)},
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "prepare-project-search":
        from super_rag.library.provider import RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE
        from super_rag.ragi.contracts import SavedProjectVersion
        from super_rag.ragi.database import RagiDatabase
        from super_rag.ragi.knowledge_body import KnowledgeBodyStore
        from super_rag.ragi.saved_project_search import prepare_saved_project_index

        database = RagiDatabase(args.root)
        if not database.path.is_file():
            raise SystemExit(f"No existing RAGI library database at {database.path}. Check --root.")
        configured = os.environ.get("RAGI_SAVED_BODY_ROOT")
        body_root = args.saved_body_root or (Path(configured).expanduser() if configured else None)
        bodies = KnowledgeBodyStore(args.root, saved_body_root=body_root)
        seen: set[str] = set()
        ready: list[str] = []
        failed: dict[str, str] = {}
        for version in reversed(database.list_knowledge_body_version_projections()):
            if version.body_id in seen:
                continue
            seen.add(version.body_id)
            if version.corpus_generation_id is None:
                continue
            try:
                prepare_saved_project_index(
                    bodies,
                    SavedProjectVersion(
                        project_id=version.body_id,
                        title=version.display_name,
                        version_id=version.version_id,
                        manifest_digest=version.manifest_digest,
                        corpus_generation_id=version.corpus_generation_id,
                    ),
                    RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
                )
            except (OSError, ValueError, sqlite3.DatabaseError, RuntimeError) as exc:
                failed[version.version_id] = str(exc)
            else:
                ready.append(version.version_id)
        print(json.dumps({"ready": ready, "failed": failed}, indent=2, sort_keys=True))
        return int(bool(failed))
    if args.command == "reconcile":
        reconciler = _reconciler(args.root)
        print(json.dumps(reconciler.run().__dict__, indent=2, sort_keys=True))
        return 0
    raise AssertionError("unreachable command")


def _require_loopback(host: str) -> None:
    selected = "127.0.0.1" if host.casefold() == "localhost" else host
    try:
        address = ipaddress.ip_address(selected)
    except ValueError as exc:
        raise SystemExit("RAGI --host must be a numeric loopback address or localhost") from exc
    if not address.is_loopback:
        raise SystemExit("RAGI refuses non-loopback binding in the local application profile")


def _reconciler(root: Path):
    from super_rag.library.services import DocumentLibraryServices
    from super_rag.library.store import DocumentLibraryStore
    from super_rag.library.workflow import DocumentLibraryApplication
    from super_rag.ragi.database import RagiDatabase
    from super_rag.ragi.reconcile import RagiReconciler
    from super_rag.ragi.runtime import RagiRuntime
    from super_rag.ragi.uploads import UploadManager

    store = DocumentLibraryStore(root)
    database = RagiDatabase(root)
    runtime = RagiRuntime(
        root,
        database,
        DocumentLibraryServices(DocumentLibraryApplication(store)),
    )
    uploads = UploadManager(root, database)
    return RagiReconciler(
        root,
        database,
        uploads,
        now=datetime.now(UTC),
        runtime=runtime,
    )


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
