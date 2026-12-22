"""Operate a local PDF inbox, corpus, question runner, and verified wiki."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from super_rag.library.contracts import QuestionPlan, QuestionRunReport
from super_rag.library.migration import (
    ParagraphMigrationResult,
    activate_paragraph_generation,
    prepare_paragraph_migration,
    rollback_paragraph_generation,
)
from super_rag.library.performance import build_question_run_performance_report
from super_rag.library.provider import (
    PRODUCTION_LIBRARY_EFFICIENCY,
    RAGI_TABLE_ROUTING_PROFILE,
    library_efficiency_profile_by_id,
    library_retrieval_profile_by_id,
    named_library_efficiency_profiles,
    named_library_retrieval_profiles,
)
from super_rag.library.reader_factory import ReaderAssembly, build_reader_assembly
from super_rag.library.store import DocumentLibraryStore
from super_rag.library.workflow import DocumentLibraryApplication
from super_rag.ragi.knowledge_body import KnowledgeBodyStore
from super_rag.ragi.operations import process_inbox_through_queue
from super_rag.retrieval.answer_pipeline import ReaderVariant
from super_rag.retrieval.contracts import canonical_json_bytes
from super_rag.runtime.integrated_profile import (
    PRODUCTION_INTEGRATED_PROFILE,
    integrated_profile_by_id,
    named_integrated_profiles,
)
from super_rag.wiki.admission import LEGACY_DEVELOPMENT_LOGICAL_BODY_ID
from super_rag.wiki.routing_contracts import (
    PRODUCTION_EVIDENCE_LANES,
    evidence_lane_profile_by_id,
    named_evidence_lane_profiles,
)
from super_rag.wiki.routing_store import QuestionGraphStore
from super_rag.wiki.store import WikiStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Local library directory")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Create the inbox and durable store layout")
    process = commands.add_parser("process-inbox", help="Process every PDF currently in inbox")
    process.add_argument("--run-id")
    process.add_argument("--pdf-extractor", choices=("original", "marker"), default="marker")
    process.add_argument("--marker-policy", type=Path)
    questions = commands.add_parser(
        "run-questions", help="Run a multi-session question plan and update the wiki"
    )
    questions.add_argument("--questions", type=Path, required=True)
    questions.add_argument("--run-id")
    _add_evidence_profile_argument(questions)
    _add_retrieval_profile_argument(questions)
    _add_efficiency_profile_argument(questions)
    _add_integrated_profile_argument(questions)
    _add_reader_arguments(questions)
    run = commands.add_parser("run", help="Process the inbox, then run a question plan")
    run.add_argument("--pdf-extractor", choices=("original", "marker"), default="marker")
    run.add_argument("--marker-policy", type=Path)
    run.add_argument("--questions", type=Path, required=True)
    run.add_argument("--run-id")
    _add_evidence_profile_argument(run)
    _add_retrieval_profile_argument(run)
    _add_efficiency_profile_argument(run)
    _add_integrated_profile_argument(run)
    _add_reader_arguments(run)
    commands.add_parser("status", help="Show inbox, corpus, run, and wiki state")
    performance = commands.add_parser(
        "performance-report",
        help="Summarize a durable question run separately by evidence lane",
    )
    performance.add_argument("--questions-run", type=Path, required=True)
    migrate = commands.add_parser(
        "paragraph-migrate",
        help="Prepare an authenticated v5 paragraph generation without activating it",
    )
    migrate.add_argument(
        "--language",
        action="append",
        default=[],
        metavar="DOCUMENT_ID=LANGUAGE",
        help="Explicit language for one document, for example document:library:abc=en",
    )
    migrate.add_argument(
        "--activate",
        action="store_true",
        help="Activate the verified successor after its durable receipt is written",
    )
    activate = commands.add_parser(
        "paragraph-activate",
        help="Activate a prepared paragraph generation from its receipt",
    )
    activate.add_argument("--receipt", type=Path, required=True)
    rollback = commands.add_parser(
        "paragraph-rollback",
        help="Restore a paragraph migration predecessor from its receipt",
    )
    rollback.add_argument("--receipt", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        knowledge_bodies = KnowledgeBodyStore(args.root)
        active_pointer = knowledge_bodies.read_active_pointer()
        store_root = (
            knowledge_bodies.active_body_root
            if active_pointer is not None
            else args.root
        )
        store = DocumentLibraryStore(store_root)
        if args.command == "performance-report":
            report = _read_question_run(args.questions_run)
            _write(build_question_run_performance_report(report))
            return 0
        if args.command == "paragraph-migrate":
            result = prepare_paragraph_migration(
                store,
                declared_languages=_language_declarations(args.language),
            )
            if args.activate:
                activate_paragraph_generation(store, result)
            _write(
                {
                    **result.model_dump(mode="json"),
                    "receipt_digest": result.receipt_digest,
                    "activated": bool(args.activate),
                }
            )
            return 0
        if args.command in {"paragraph-activate", "paragraph-rollback"}:
            result = _read_migration_receipt(args.receipt)
            changed_snapshot = (
                activate_paragraph_generation(store, result)
                if args.command == "paragraph-activate"
                else rollback_paragraph_generation(store, result)
            )
            _write(
                {
                    "status": "activated" if args.command == "paragraph-activate" else "rolled_back",
                    "generation_id": changed_snapshot.generation.generation_id,
                    "receipt_id": result.receipt_id,
                }
            )
            return 0
        selected_profile_id = getattr(
            args,
            "evidence_lane_profile",
            PRODUCTION_EVIDENCE_LANES.profile_id,
        )
        reader = _reader_assembly_from_args(args)
        explicitly_selected_integrated = getattr(args, "integrated_profile", "auto")
        integrated_profile = (
            integrated_profile_by_id(explicitly_selected_integrated)
            if explicitly_selected_integrated != "auto"
            else reader.integrated_profile
        )
        app = DocumentLibraryApplication(
            store,
            logical_body_id=(
                active_pointer.body_id
                if active_pointer is not None
                else LEGACY_DEVELOPMENT_LOGICAL_BODY_ID
            ),
            evidence_lane_profile=evidence_lane_profile_by_id(selected_profile_id),
            efficiency_profile=library_efficiency_profile_by_id(
                getattr(
                    args,
                    "efficiency_profile",
                    PRODUCTION_LIBRARY_EFFICIENCY.profile_id,
                )
            ),
            reader_variant=reader.reader_variant,
            semantic_requirement_grounder=reader.semantic_requirement_grounder,
            integrated_profile=integrated_profile,
            request_budget=reader.request_budget,
            retrieval_profile=library_retrieval_profile_by_id(
                getattr(args, "retrieval_profile", RAGI_TABLE_ROUTING_PROFILE.profile_id)
            ),
        )
        if args.command == "init":
            app.initialize()
            _write({"status": "initialized", "root": str(store.root), "inbox": str(store.inbox)})
            return 0
        if args.command == "status":
            app.initialize()
            snapshot = store.active_snapshot()
            wiki = WikiStore(store.wiki_root)
            graph = QuestionGraphStore(store.question_graph_root)
            _write(
                {
                    "status": "ready",
                    "root": str(store.root),
                    "inbox_pdf_count": len(store.inbox_pdfs()),
                    "active_corpus_generation_id": (
                        snapshot.generation.generation_id if snapshot else None
                    ),
                    "document_count": len(snapshot.documents) if snapshot else 0,
                    "source_leaf_count": len(snapshot.leaves) if snapshot else 0,
                    "active_wiki_generation_id": wiki.active_generation_id(),
                    "active_question_graph_generation_id": graph.active_generation_id(),
                    "inbox_run_count": len(tuple(store.inbox_runs.glob("*.json"))),
                    "question_run_count": len(tuple(store.question_runs.glob("*.json"))),
                }
            )
            return 0
        if args.command == "process-inbox":
            _write(process_inbox_through_queue(app, run_id=args.run_id, pdf_extractor=args.pdf_extractor, marker_policy=args.marker_policy))
            return 0
        plan = _read_plan(args.questions)
        if args.command == "run-questions":
            _write(app.run_questions(plan, run_id=args.run_id))
            return 0
        inbox_run_id = f"{args.run_id}:inbox" if args.run_id else None
        question_run_id = f"{args.run_id}:questions" if args.run_id else None
        inbox = process_inbox_through_queue(app, run_id=inbox_run_id, pdf_extractor=args.pdf_extractor, marker_policy=args.marker_policy)
        questions = app.run_questions(plan, run_id=question_run_id)
        _write(
            {"inbox": inbox.model_dump(mode="json"), "questions": questions.model_dump(mode="json")}
        )
        return 0
    except (OSError, RuntimeError, ValueError, ValidationError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2


def _read_plan(path: Path) -> QuestionPlan:
    original = path.expanduser().absolute()
    if original.is_symlink():
        raise ValueError("question plan cannot be a symbolic link")
    resolved = original.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError("question plan must be a regular JSON file")
    return QuestionPlan.model_validate_json(resolved.read_bytes())


def _read_question_run(path: Path) -> QuestionRunReport:
    original = path.expanduser().absolute()
    if original.is_symlink():
        raise ValueError("question run cannot be a symbolic link")
    resolved = original.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError("question run must be a regular JSON file")
    return QuestionRunReport.model_validate_json(resolved.read_bytes())


def _read_migration_receipt(path: Path) -> ParagraphMigrationResult:
    original = path.expanduser().absolute()
    if original.is_symlink():
        raise ValueError("paragraph migration receipt cannot be a symbolic link")
    resolved = original.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError("paragraph migration receipt must be a regular JSON file")
    return ParagraphMigrationResult.model_validate_json(resolved.read_bytes())


def _language_declarations(values: list[str]) -> dict[str, str]:
    declarations: dict[str, str] = {}
    for value in values:
        document_id, separator, language = value.rpartition("=")
        if not separator or not document_id.strip() or not language.strip():
            raise ValueError("language declarations must use DOCUMENT_ID=LANGUAGE")
        if document_id in declarations:
            raise ValueError(f"duplicate language declaration for {document_id!r}")
        declarations[document_id] = language
    return declarations


def _add_evidence_profile_argument(parser: argparse.ArgumentParser) -> None:
    profiles = named_evidence_lane_profiles()
    parser.add_argument(
        "--evidence-lane-profile",
        choices=tuple(profiles),
        default=PRODUCTION_EVIDENCE_LANES.profile_id,
        help=(
            "Versioned answer-memory, question-graph, and fresh-retrieval profile; "
            "non-production profiles are controlled evaluation ablations"
        ),
    )


def _add_retrieval_profile_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--retrieval-profile",
        choices=tuple(named_library_retrieval_profiles()),
        default=RAGI_TABLE_ROUTING_PROFILE.profile_id,
        help="Versioned source-leaf or paragraph representation retrieval profile",
    )


def _add_efficiency_profile_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--efficiency-profile",
        choices=tuple(named_library_efficiency_profiles()),
        default=PRODUCTION_LIBRARY_EFFICIENCY.profile_id,
        help="Versioned local index-reuse policy; use the thorough control for ablation",
    )


def _add_integrated_profile_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--integrated-profile",
        choices=("auto", *tuple(named_integrated_profiles())),
        default="auto",
        help=(
            "Bind the complete versioned RAGI mechanism set. The default auto mode "
            f"records {PRODUCTION_INTEGRATED_PROFILE.profile_id} when component "
            "profiles match and leaves deliberate mixed ablations unbound."
        ),
    )


def _add_reader_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--reader-variant",
        choices=(ReaderVariant.legacy.value, ReaderVariant.claim_plan.value),
        default=ReaderVariant.legacy.value,
        help="Use the deterministic legacy reader or the pinned semantic claim-plan reader",
    )
    parser.add_argument("--reader-backend", choices=("codex-cli", "ollama"))
    parser.add_argument("--reader-candidate-registry", type=Path)
    parser.add_argument("--reader-candidate-id")


def _reader_assembly_from_args(args: argparse.Namespace) -> ReaderAssembly:
    return build_reader_assembly(
        reader_variant=ReaderVariant(
            getattr(args, "reader_variant", ReaderVariant.legacy.value)
        ),
        backend=getattr(args, "reader_backend", None),
        candidate_registry_path=getattr(args, "reader_candidate_registry", None),
        candidate_id=getattr(args, "reader_candidate_id", None),
    )


def _write(value: Any) -> None:
    sys.stdout.buffer.write(canonical_json_bytes(value))


if __name__ == "__main__":
    raise SystemExit(main())
