"""Operator CLI for the verified-answer wiki."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from super_rag.retrieval.contracts import canonical_json_bytes
from super_rag.runtime.executor import DeterministicRunResult
from super_rag.wiki.admission import (
    WikiAdmissionBundle,
    WikiRetentionPolicy,
    admit_verified_answer,
)
from super_rag.wiki.contracts import WIKI_GENERATION_POLICY_VERSION, WikiRevisionStatus
from super_rag.wiki.retrieval import (
    CurrentSourceState,
    assess_freshness,
    invalidation_successor,
    legal_deletion_successor,
    search_wiki,
)
from super_rag.wiki.sqlite_cache import SQLiteWikiCache
from super_rag.wiki.store import WikiBuildResult, WikiStore


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="super-rag-wiki")
    parser.add_argument("--root", type=Path, required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("inspect")
    validate = subparsers.add_parser("validate")
    validate.add_argument("--generation")
    subparsers.add_parser("doctor")

    propose = subparsers.add_parser("propose")
    propose.add_argument("--run", type=Path, required=True)
    propose.add_argument("--title", required=True)
    propose.add_argument("--alias", action="append", default=[])
    propose.add_argument("--tenant", required=True)
    propose.add_argument("--access", action="append", required=True)
    propose.add_argument("--verified-at", required=True)
    propose.add_argument("--expires-at", required=True)
    propose.add_argument("--output", type=Path, required=True)

    build = subparsers.add_parser("build")
    build.add_argument("--admission", type=Path, action="append", required=True)
    build.add_argument("--expected-predecessor")
    build.add_argument("--created-at", required=True)
    build.add_argument("--actor", required=True)
    build.add_argument("--authority", required=True)
    build.add_argument("--policy-version", default=WIKI_GENERATION_POLICY_VERSION)
    build.add_argument("--output", type=Path, required=True)

    activate = subparsers.add_parser("activate")
    activate.add_argument("--build", type=Path, required=True)
    activate.add_argument("--expected-predecessor")
    activate.add_argument("--actor", required=True)
    activate.add_argument("--authority", required=True)
    activate.add_argument("--activated-at", required=True)

    diff = subparsers.add_parser("diff")
    diff.add_argument("left")
    diff.add_argument("right")

    rollback = subparsers.add_parser("rollback")
    rollback.add_argument("--target", required=True)
    rollback.add_argument("--actor", required=True)
    rollback.add_argument("--authority", required=True)
    rollback.add_argument("--activated-at", required=True)

    recover = subparsers.add_parser("recover")
    recover.add_argument("--transaction", required=True)
    recover.add_argument("--authority", required=True)

    withdraw = subparsers.add_parser("withdraw")
    withdraw.add_argument("--revision", required=True)
    withdraw.add_argument("--status", choices=["withdrawn", "expired", "quarantined"], required=True)
    withdraw.add_argument("--reason", required=True)
    withdraw.add_argument("--changed-at", required=True)
    withdraw.add_argument("--actor", required=True)
    withdraw.add_argument("--authority", required=True)

    legal_delete = subparsers.add_parser("legal-delete")
    legal_delete.add_argument("--revision", required=True)
    legal_delete.add_argument("--reason", required=True)
    legal_delete.add_argument("--changed-at", required=True)
    legal_delete.add_argument("--actor", required=True)
    legal_delete.add_argument("--authority", required=True)

    revalidate = subparsers.add_parser("revalidate")
    revalidate.add_argument("--source-states", type=Path, required=True)
    revalidate.add_argument("--tenant", required=True)
    revalidate.add_argument("--access", action="append", required=True)
    revalidate.add_argument("--now", required=True)

    rebuild = subparsers.add_parser("rebuild")
    rebuild.add_argument("--authority", required=True)
    rebuild.add_argument("--cache", type=Path, required=True)

    query = subparsers.add_parser("query")
    query.add_argument("query")
    query.add_argument("--source-states", type=Path, required=True)
    query.add_argument("--tenant", required=True)
    query.add_argument("--access", action="append", required=True)
    query.add_argument("--now", required=True)
    query.add_argument("--limit", type=int, default=10)
    query.add_argument("--include-noncurrent", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    store = WikiStore(args.root)
    command = args.command
    if command == "inspect":
        active = store.active_generation_id()
        _print({"active_generation_id": active, "manifest": _dump(store.load_manifest(active)) if active else None})
        return 0
    if command == "validate":
        generation = args.generation or store.active_generation_id()
        if generation is None:
            raise SystemExit("no wiki generation is active")
        _print({"generation_id": generation, "checks": store.validate_generation(generation)})
        return 0
    if command == "doctor":
        report = store.doctor()
        _print(report)
        return 0 if report.healthy else 1
    if command == "propose":
        proposed_run = DeterministicRunResult.model_validate(_read(args.run))
        bundle = admit_verified_answer(
            result=proposed_run,
            title=args.title,
            aliases=tuple(args.alias),
            tenant_scope=args.tenant,
            access_scope=tuple(args.access),
            verified_at=args.verified_at,
            expires_at=args.expires_at,
            retention_policy=WikiRetentionPolicy(
                allowed_tenant_scopes=frozenset({args.tenant})
            ),
            answer_shape="source-grounded answer",
        )
        _write(args.output, bundle)
        _print(bundle.decision)
        return 0 if bundle.revision is not None else 2
    if command == "build":
        _require_authority(args.authority)
        admissions = tuple(
            WikiAdmissionBundle.model_validate(_read(path)) for path in args.admission
        )
        built = store.build_generation(
            admissions=admissions,
            expected_predecessor_generation_id=args.expected_predecessor,
            created_at=args.created_at,
            policy_version=args.policy_version,
            actor=args.actor,
        )
        _write(args.output, built)
        _print(built)
        return 0
    if command == "activate":
        _require_authority(args.authority)
        receipt = store.activate(
            build=WikiBuildResult.model_validate(_read(args.build)),
            expected_predecessor_generation_id=args.expected_predecessor,
            actor=args.actor,
            authority=args.authority,
            activated_at=args.activated_at,
        )
        _print(receipt or {"idempotent": True})
        return 0
    if command == "diff":
        _print(store.diff(args.left, args.right))
        return 0
    if command == "rollback":
        _require_authority(args.authority)
        _print(
            store.rollback(
                target_generation_id=args.target,
                actor=args.actor,
                authority=args.authority,
                activated_at=args.activated_at,
            )
        )
        return 0
    if command == "recover":
        _require_authority(args.authority)
        _print(store.recover(transaction_id=args.transaction))
        return 0
    if command == "withdraw":
        _require_authority(args.authority)
        active = store.active_generation_id()
        if active is None:
            raise SystemExit("no wiki generation is active")
        revision = store.load_revision(args.revision)
        bundle = invalidation_successor(
            revision=revision,
            status=WikiRevisionStatus(args.status),
            changed_at=args.changed_at,
            reason=args.reason,
        )
        build_result = store.build_generation(
            admissions=(bundle,),
            expected_predecessor_generation_id=active,
            created_at=args.changed_at,
            policy_version="wiki-invalidation.v1",
            actor=args.actor,
        )
        receipt = store.activate(
            build=build_result,
            expected_predecessor_generation_id=active,
            actor=args.actor,
            authority=args.authority,
            activated_at=args.changed_at,
        )
        _print({"build": _dump(build_result), "receipt": _dump(receipt)})
        return 0
    if command == "legal-delete":
        _require_authority(args.authority)
        active = store.active_generation_id()
        if active is None:
            raise SystemExit("no wiki generation is active")
        revision = store.load_revision(args.revision)
        bundle = legal_deletion_successor(
            revision=revision,
            changed_at=args.changed_at,
            reason=args.reason,
        )
        build_result = store.build_generation(
            admissions=(bundle,),
            expected_predecessor_generation_id=active,
            created_at=args.changed_at,
            policy_version="wiki-legal-deletion.v1",
            actor=args.actor,
        )
        receipt = store.activate(
            build=build_result,
            expected_predecessor_generation_id=active,
            actor=args.actor,
            authority=args.authority,
            activated_at=args.changed_at,
        )
        _print({"build": _dump(build_result), "receipt": _dump(receipt)})
        return 0
    if command == "revalidate":
        states = _source_states(args.source_states)
        active = store.active_generation_id()
        if active is None:
            _print({"wiki_generation_id": None, "revisions": []})
            return 0
        manifest = store.load_manifest(active)
        revisions = [
            {
                "entry_id": entry_id,
                "revision_id": revision_id,
                "freshness": assess_freshness(
                    revision=store.load_revision(revision_id),
                    source_states=states,
                    tenant_scope=args.tenant,
                    allowed_access_scope=frozenset(args.access),
                    now=args.now,
                ).value,
            }
            for entry_id, revision_id in sorted(manifest.entry_revision_ids.items())
        ]
        _print({"wiki_generation_id": active, "revisions": revisions})
        return 0
    if command == "query":
        states = _source_states(args.source_states)
        search_result = search_wiki(
            store=store,
            query=args.query,
            source_states=states,
            tenant_scope=args.tenant,
            allowed_access_scope=frozenset(args.access),
            now=args.now,
            limit=args.limit,
            include_noncurrent=args.include_noncurrent,
        )
        _print(search_result or {"wiki_generation_id": None, "candidates": []})
        return 0
    if command == "rebuild":
        _require_authority(args.authority)
        active = store.active_generation_id()
        if active is None:
            raise SystemExit("no wiki generation is active")
        store.validate_generation(active)
        cache_receipt = SQLiteWikiCache(args.cache).rebuild(
            store=store,
            wiki_generation_id=active,
        )
        _print(cache_receipt)
        return 0
    raise AssertionError(f"unhandled wiki command: {command}")


def _source_states(path: Path) -> dict[str, CurrentSourceState]:
    payload = _read(path)
    records = payload.get("source_states")
    if not isinstance(records, list):
        raise ValueError("source-state JSON requires a source_states list")
    values = [CurrentSourceState.model_validate(record) for record in records]
    return {value.source_leaf.evidence_id: value for value in values}


def _require_authority(authority: str) -> None:
    if not authority.strip():
        raise ValueError("wiki mutation commands require explicit authority")


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("wiki command input must be a JSON object")
    return value


def _write(path: Path, value: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(value))


def _dump(value: Any) -> Any:
    return value.model_dump(mode="json") if isinstance(value, BaseModel) else value


def _print(value: Any) -> None:
    print(canonical_json_bytes(_dump(value)).decode("utf-8"), end="")


if __name__ == "__main__":
    raise SystemExit(main())
