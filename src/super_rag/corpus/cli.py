"""Local, explicit-confirmation operator commands for immutable corpus generations."""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from super_rag.corpus.canonical import (
    CANONICAL_JSON_VERSION,
    HashDomain,
    canonical_json_bytes,
    hash_content,
)
from super_rag.corpus.contracts import CorpusGenerationManifest, GenerationState
from super_rag.corpus.publication import (
    GenerationPublisher,
    GenerationRepository,
    StagingGenerationBuilder,
    verify_generation_health,
)
from super_rag.corpus.signing import (
    ActivationAction,
    SignedActivationEnvelope,
    SignedManifestEnvelope,
    TrustStore,
    verify_manifest_envelope,
)
from super_rag.corpus.store import LocalArtifactStore, LocalAtomicStateBackend


class OperatorInputError(ValueError):
    """Raised for an unsafe or incomplete operator invocation."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    stage = subcommands.add_parser("generation-stage")
    _add_store_arguments(stage)
    stage.add_argument("--manifest", type=Path, required=True)
    stage.add_argument("--artifacts-dir", type=Path, required=True)
    stage.add_argument("--idempotency-key", required=True)
    stage.add_argument("--signed-manifest", type=Path)
    stage.add_argument("--trust-store", type=Path)
    stage.add_argument("--verification-time")
    stage.add_argument("--yes", action="store_true")

    verify = subcommands.add_parser("generation-verify")
    _add_store_arguments(verify)
    verify.add_argument("generation_id")
    verify.add_argument("--trust-store", type=Path, required=True)
    verify.add_argument("--verification-time", required=True)

    diff = subcommands.add_parser("generation-diff")
    _add_store_arguments(diff)
    diff.add_argument("from_generation_id")
    diff.add_argument("to_generation_id")
    diff.add_argument("--trust-store", type=Path, required=True)
    diff.add_argument("--verification-time", required=True)

    activate = subcommands.add_parser("generation-activate")
    _add_store_arguments(activate)
    activate.add_argument("--statement", type=Path, required=True)
    activate.add_argument("--trust-store", type=Path, required=True)
    activate.add_argument("--verification-time", required=True)
    activate.add_argument("--yes", action="store_true")

    rollback = subcommands.add_parser("generation-rollback")
    _add_store_arguments(rollback)
    rollback.add_argument("--statement", type=Path, required=True)
    rollback.add_argument("--trust-store", type=Path, required=True)
    rollback.add_argument("--verification-time", required=True)
    rollback.add_argument("--yes", action="store_true")

    health = subcommands.add_parser("generation-health")
    _add_store_arguments(health)
    health.add_argument("generation_id")
    health.add_argument("--trust-store", type=Path, required=True)
    health.add_argument("--verification-time", required=True)
    return parser


def _add_store_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--state-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except (
        OSError,
        OperatorInputError,
        ValidationError,
        ValueError,
    ) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    state_root = _safe_root(args.state_root, label="state root")
    artifact_root = _safe_root(args.artifact_root, label="artifact root")
    mutating = args.command in {
        "generation-stage",
        "generation-activate",
        "generation-rollback",
    }
    if mutating and not args.yes:
        raise OperatorInputError(
            f"{args.command} changes corpus state and requires explicit --yes confirmation"
        )
    if mutating:
        state_root.mkdir(parents=True, exist_ok=True)
        artifact_root.mkdir(parents=True, exist_ok=True)
    elif not state_root.is_dir() or not artifact_root.is_dir():
        raise OperatorInputError("read commands require existing state and artifact roots")
    repository = GenerationRepository(LocalAtomicStateBackend(state_root), prefix="corpus")
    artifact_store = LocalArtifactStore(artifact_root)

    if args.command == "generation-stage":
        result = _stage(args, repository=repository, artifact_store=artifact_store)
    elif args.command == "generation-verify":
        trust_store = _read_model(args.trust_store, TrustStore)
        envelope = repository.read_signed_manifest(args.generation_id)
        manifest = verify_manifest_envelope(
            envelope,
            trust_store=trust_store,
            verification_time=_parse_time(args.verification_time),
        )
        result = {
            "status": "verified",
            "generation_id": manifest.generation_id,
            "manifest_digest": envelope.manifest_identity.digest,
            "corpus_root_digest": manifest.corpus_root_identity().digest,
            "state": manifest.state.value,
        }
    elif args.command == "generation-diff":
        trust_store = _read_model(args.trust_store, TrustStore)
        verification_time = _parse_time(args.verification_time)
        before = repository.read_signed_manifest(args.from_generation_id)
        after = repository.read_signed_manifest(args.to_generation_id)
        verify_manifest_envelope(
            before,
            trust_store=trust_store,
            verification_time=verification_time,
        )
        verify_manifest_envelope(
            after,
            trust_store=trust_store,
            verification_time=verification_time,
        )
        result = _generation_diff(before, after)
    elif args.command in {"generation-activate", "generation-rollback"}:
        trust_store = _read_model(args.trust_store, TrustStore)
        envelope = _read_model(args.statement, SignedActivationEnvelope)
        expected_action = (
            ActivationAction.rollback
            if args.command == "generation-rollback"
            else None
        )
        if expected_action is not None and envelope.statement.action != expected_action:
            raise OperatorInputError("generation-rollback requires a signed rollback statement")
        if args.command == "generation-activate" and (
            envelope.statement.action == ActivationAction.rollback
        ):
            raise OperatorInputError("rollback statements require generation-rollback")
        publisher = GenerationPublisher(
            repository=repository,
            artifact_store=artifact_store,
            trust_store=trust_store,
        )
        publisher.apply(
            envelope,
            verification_time=_parse_time(args.verification_time),
        )
        result = {
            "status": "applied",
            "action": envelope.statement.action.value,
            "from_generation_id": envelope.statement.from_generation_id,
            "to_generation_id": envelope.statement.to_generation_id,
            "activation_sequence": envelope.statement.activation_sequence,
            "statement_digest": envelope.statement_identity.digest,
        }
    else:
        trust_store = _read_model(args.trust_store, TrustStore)
        report = verify_generation_health(
            repository=repository,
            artifact_store=artifact_store,
            generation_id=args.generation_id,
            trust_store=trust_store,
            verification_time=_parse_time(args.verification_time),
        )
        result = report.model_dump(mode="json")
        _write_json(result)
        return 0 if report.healthy else 1
    _write_json(result)
    return 0


def _stage(
    args: argparse.Namespace,
    *,
    repository: GenerationRepository,
    artifact_store: LocalArtifactStore,
) -> dict[str, Any]:
    provisional = _read_model(args.manifest, CorpusGenerationManifest)
    if provisional.state != GenerationState.provisional:
        raise OperatorInputError("generation-stage requires a provisional manifest")
    signed: SignedManifestEnvelope | None = None
    if args.signed_manifest is not None:
        if args.trust_store is None or args.verification_time is None:
            raise OperatorInputError(
                "finalization requires --trust-store and --verification-time"
            )
        signed = _read_model(args.signed_manifest, SignedManifestEnvelope)
        if signed.manifest.generation_id != provisional.generation_id:
            raise OperatorInputError("provisional and signed manifest generation IDs differ")
    input_payload = canonical_json_bytes(
        {
            "provisional_manifest": provisional.model_dump(mode="json"),
            "signed_manifest_digest": (
                signed.manifest_identity.digest if signed is not None else None
            ),
        }
    )
    input_identity = hash_content(
        input_payload,
        domain=HashDomain.canonical_json,
        canonicalization_version=CANONICAL_JSON_VERSION,
    )
    builder = StagingGenerationBuilder(
        repository=repository,
        artifact_store=artifact_store,
    )
    job = builder.start(
        idempotency_key=args.idempotency_key,
        generation_id=provisional.generation_id,
        input_identity=input_identity,
    )
    identities = {
        identity
        for manifest in [
            provisional,
            *([signed.manifest] if signed is not None else []),
        ]
        for identity in manifest.artifact_references()
    }
    artifact_directory = _existing_directory(args.artifacts_dir, label="artifacts directory")
    for identity in sorted(identities, key=lambda item: item.digest):
        path = artifact_directory / identity.digest.removeprefix("sha256:")
        resolved_path = path.resolve()
        if not path.is_file() or resolved_path.parent != artifact_directory:
            raise OperatorInputError(f"artifact file is missing: {path.name}")
        job, actual = builder.put_artifact(
            job,
            artifact_name=identity.digest.removeprefix("sha256:"),
            payload=resolved_path.read_bytes(),
            domain=identity.domain,
            canonicalization_version=identity.canonicalization_version,
        )
        if actual != identity:
            raise OperatorInputError(f"artifact identity mismatch: {path.name}")
    builder.stage_provisional(job, provisional)
    status = "provisional"
    manifest_digest = None
    if signed is not None:
        trust_store = _read_model(args.trust_store, TrustStore)
        job = builder.finalize(
            job,
            signed,
            trust_store=trust_store,
            verification_time=_parse_time(args.verification_time),
        )
        status = job.status.value
        manifest_digest = signed.manifest_identity.digest
    return {
        "status": status,
        "generation_id": provisional.generation_id,
        "artifact_count": len(job.artifacts),
        "manifest_digest": manifest_digest,
        "active_pointer_changed": False,
    }


def _generation_diff(
    before: SignedManifestEnvelope,
    after: SignedManifestEnvelope,
) -> dict[str, Any]:
    before_records = {record.record_id for record in before.manifest.all_records()}
    after_records = {record.record_id for record in after.manifest.all_records()}
    before_artifacts = {item.digest for item in before.manifest.artifact_references()}
    after_artifacts = {item.digest for item in after.manifest.artifact_references()}
    before_documents = {
        record.document_id: {
            "status": record.status.value,
            "access_scope": record.access_scope.value,
        }
        for record in before.manifest.registered_documents
    }
    after_documents = {
        record.document_id: {
            "status": record.status.value,
            "access_scope": record.access_scope.value,
        }
        for record in after.manifest.registered_documents
    }
    return {
        "status": "verified_diff",
        "from_generation_id": before.manifest.generation_id,
        "to_generation_id": after.manifest.generation_id,
        "predecessor_matches": (
            after.manifest.predecessor_generation_id == before.manifest.generation_id
        ),
        "records_added": sorted(after_records - before_records),
        "records_removed": sorted(before_records - after_records),
        "artifacts_added": sorted(after_artifacts - before_artifacts),
        "artifacts_removed": sorted(before_artifacts - after_artifacts),
        "documents_before": before_documents,
        "documents_after": after_documents,
        "provider_indexes_before": [
            {
                "backend_id": record.backend_id,
                "namespace": record.namespace,
                "ready": record.ready,
            }
            for record in before.manifest.index_publications
        ],
        "provider_indexes_after": [
            {
                "backend_id": record.backend_id,
                "namespace": record.namespace,
                "ready": record.ready,
            }
            for record in after.manifest.index_publications
        ],
    }


def _read_model(path: Path | None, model_type):
    if path is None:
        raise OperatorInputError("required JSON path was not provided")
    safe_path = path.expanduser().resolve()
    if not safe_path.is_file():
        raise OperatorInputError(f"JSON file does not exist: {safe_path}")
    return model_type.model_validate_json(safe_path.read_bytes())


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise OperatorInputError("verification time must include a UTC offset")
    return parsed.astimezone(UTC)


def _safe_root(path: Path, *, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == Path(resolved.anchor):
        raise OperatorInputError(f"{label} cannot be a filesystem root")
    if resolved.exists() and not resolved.is_dir():
        raise OperatorInputError(f"{label} must be a directory")
    return resolved


def _existing_directory(path: Path, *, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == Path(resolved.anchor):
        raise OperatorInputError(f"{label} cannot be a filesystem root")
    if not resolved.is_dir():
        raise OperatorInputError(f"{label} does not exist: {resolved}")
    return resolved


def _write_json(value: Any) -> None:
    sys.stdout.buffer.write(canonical_json_bytes(value))


if __name__ == "__main__":
    raise SystemExit(main())
