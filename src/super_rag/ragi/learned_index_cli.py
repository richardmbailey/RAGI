"""Bounded operator commands for learned retrieval artifacts and durable jobs."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from super_rag.ragi.contracts import JobKind
from super_rag.ragi.database import RagiDatabase
from super_rag.retrieval.internal_reference_contracts import InternalReferenceArtifactManifest
from super_rag.retrieval.internal_reference_store import InternalReferenceArtifactStore
from super_rag.retrieval.learned_index_jobs import LearnedIndexJobQueue
from super_rag.retrieval.learned_index_store import PersistentLearnedDenseIndexStore, _safe_read


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="super-rag-learned-index")
    parser.add_argument("--library-root", type=Path, required=True)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for command in ("preflight", "status"):
        subcommands.add_parser(command)
    for command in ("build", "rebuild", "validate", "deactivate", "remove"):
        child = subcommands.add_parser(command)
        child.add_argument("--kind", choices=("dense", "reference"), required=True)
        child.add_argument("--generation-id", required=True)
        child.add_argument("--profile-digest", required=True)
        if command == "remove":
            child.add_argument("--confirm", required=True)
    return parser


def main(arguments: list[str] | None = None) -> int:
    args = _parser().parse_args(arguments)
    root = args.library_root.expanduser().resolve()
    if args.command == "preflight":
        database = RagiDatabase(root)
        database.initialize()
        dense = PersistentLearnedDenseIndexStore(root)
        references = InternalReferenceArtifactStore(root)
        _emit(
            {
                "state": "ready",
                "library_root": str(root),
                "private_artifact_mode": "0600",
                "dense_root": str(dense.indexes),
                "reference_root": str(references.artifacts),
            }
        )
        return 0
    if args.command == "status":
        database = RagiDatabase(root)
        database.initialize()
        jobs = database.list_jobs(limit=1_000)
        _emit(
            {
                "jobs": [
                    job.model_dump(mode="json")
                    for job in jobs
                    if job.kind in {JobKind.dense_index, JobKind.internal_reference_projection}
                ],
                "dense_manifest_count": len(
                    tuple((root / "indexes" / "learned-dense").glob("*/*/manifest.json"))
                ),
                "reference_manifest_count": len(
                    tuple((root / "indexes" / "internal-references").glob("*/*/manifest.json"))
                ),
            }
        )
        return 0
    kind = JobKind.dense_index if args.kind == "dense" else JobKind.internal_reference_projection
    if args.command in {"build", "rebuild"}:
        database = RagiDatabase(root)
        database.initialize()
        suffix = args.command if args.command == "build" else datetime.now(UTC).isoformat()
        job = LearnedIndexJobQueue(database).submit(
            kind=kind,
            generation_id=args.generation_id,
            component_profile_digest=args.profile_digest,
            idempotency_key=f"{kind.value}:{args.generation_id}:{args.profile_digest}:{suffix}",
        )
        _emit({"job": job.model_dump(mode="json")})
        return 0
    if args.kind == "dense":
        store = PersistentLearnedDenseIndexStore(root)
        if args.command == "validate":
            manifest = store.validate_stored_files(args.generation_id, args.profile_digest)
            _emit({"state": "valid", "manifest_digest": manifest.manifest_digest})
        elif args.command == "deactivate":
            store.deactivate(args.generation_id, args.profile_digest)
            _emit({"state": "deactivated"})
        else:
            _require_confirmation(args.confirm, args.generation_id, args.profile_digest)
            store.remove(args.generation_id, args.profile_digest)
            _emit({"state": "removed"})
        return 0
    reference_store = InternalReferenceArtifactStore(root)
    reference_manifest = InternalReferenceArtifactManifest.model_validate_json(
        _safe_read(
            reference_store.manifest_path(args.generation_id, args.profile_digest), 256 * 1024
        )
    )
    if args.command == "validate":
        opened = reference_store.open(
            generation_id=args.generation_id,
            profile_digest=args.profile_digest,
            corpus_manifest_digest=reference_manifest.corpus_manifest_digest,
            structure_artifact_digest=reference_manifest.structure_artifact_digest,
            access_domain_digest=reference_manifest.access_domain_digest,
        )
        _emit({"state": "valid", "manifest_digest": opened.manifest.manifest_digest})
    elif args.command == "deactivate":
        reference_store.deactivate(args.generation_id, args.profile_digest)
        _emit({"state": "deactivated"})
    else:
        _require_confirmation(args.confirm, args.generation_id, args.profile_digest)
        reference_store.remove(args.generation_id, args.profile_digest)
        _emit({"state": "removed"})
    return 0


def _require_confirmation(value: str, generation_id: str, profile_digest: str) -> None:
    expected = f"remove {generation_id} {profile_digest}"
    if value != expected:
        raise ValueError(f"bounded removal requires exact confirmation: {expected}")


def _emit(value: object) -> None:
    print(json.dumps(value, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    raise SystemExit(main())
