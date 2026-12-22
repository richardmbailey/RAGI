"""Content-addressed wiki store with deterministic builds and CAS activation."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from super_rag.locking import body_application_root, body_component_mutation_lock
from super_rag.retrieval.contracts import canonical_digest, canonical_json_bytes
from super_rag.wiki.admission import WikiAdmissionBundle
from super_rag.wiki.contracts import (
    WIKI_STORAGE_GENERATION,
    WikiEntry,
    WikiGenerationManifest,
    WikiMutationReceipt,
    WikiRevision,
    wiki_revision_id_for_revision,
)


class WikiBuildResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest: WikiGenerationManifest
    transaction_id: str = Field(min_length=1, max_length=300)
    changed_entry_ids: tuple[str, ...]
    idempotent: bool


class WikiDoctorReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    healthy: bool
    active_generation_id: str | None
    checks: tuple[str, ...]
    errors: tuple[str, ...]
    pending_transaction_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class VerifiedWikiGeneration:
    """One read of a verified generation. Never cached across requests."""

    manifest: WikiGenerationManifest
    checks: tuple[str, ...]
    entries: dict[str, WikiRevision]
    graph_bytes: bytes
    lexical_bytes: bytes

    def graph(self) -> dict[str, list[dict[str, str]]]:
        payload = json.loads(self.graph_bytes)
        nodes, edges = payload.get("nodes"), payload.get("edges")
        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise ValueError("wiki graph artifact is malformed")
        return {"nodes": nodes, "edges": edges}

    def search(
        self, query: str, *, limit: int, preferred_entry: str | None = None,
    ) -> tuple[tuple[str, float], ...]:
        return _search_index(json.loads(self.lexical_bytes), query, limit, preferred_entry)


class WikiStore:
    def __init__(self, root: Path) -> None:
        self.root = root.absolute()
        if self.root.exists() and self.root.is_symlink():
            raise ValueError("wiki root cannot be a symbolic link")
        application_root = body_application_root(self.root)
        operational_root = (
            application_root / "state" / "knowledge-bodies" / "components" / "wiki"
            if application_root is not None
            else self.root
        )
        self.revisions_dir = self.root / "objects" / "revisions"
        self.generations_dir = self.root / "generations"
        self.receipts_dir = self.root / "receipts"
        self.transactions_dir = operational_root / "transactions"
        self.staging_dir = operational_root / "staging"
        self.active_path = self.root / "ACTIVE.json"
        self.lock_path = operational_root / "mutation.lock"

    def initialize(self) -> None:
        for path in (
            self.revisions_dir,
            self.generations_dir,
            self.receipts_dir,
            self.transactions_dir,
            self.staging_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
            if path.is_symlink():
                raise ValueError("wiki storage directories cannot be symbolic links")

    @contextmanager
    def mutation_lock(self, *, actor: str) -> Iterator[None]:
        self.initialize()
        with body_component_mutation_lock(
            self.root,
            self.lock_path,
            actor=actor,
            local_busy_message="another wiki mutation holds the exclusive lock",
        ) as mutation:
            yield
            mutation.mark_incremental_components("wiki")

    def active_generation_id(self) -> str | None:
        if not self.active_path.exists():
            return None
        payload = _read_json(self.active_path)
        generation_id = payload.get("generation_id")
        manifest_digest = payload.get("manifest_digest")
        if not isinstance(generation_id, str) or not isinstance(manifest_digest, str):
            raise ValueError("active wiki pointer is malformed")
        manifest = self.load_manifest(generation_id)
        if canonical_digest(manifest) != manifest_digest:
            raise ValueError("active wiki pointer manifest digest does not authenticate")
        return generation_id

    def deactivate(self, *, expected_active_generation_id: str | None) -> None:
        """Deactivate the live Wiki without deleting its immutable history."""

        current = self.active_generation_id()
        if current != expected_active_generation_id:
            raise RuntimeError("wiki generation changed before deactivation")
        if current is None:
            return
        if self.active_path.is_symlink() or not self.active_path.is_file():
            raise ValueError("active wiki pointer is unsafe or missing")
        self.active_path.unlink()
        _sync_directory(self.active_path.parent)

    def load_manifest(self, generation_id: str) -> WikiGenerationManifest:
        payload = _read_json(self._generation_path(generation_id) / "manifest.json")
        if payload.get("storage_generation") != WIKI_STORAGE_GENERATION:
            raise ValueError("Wiki generation uses an unsupported storage generation")
        manifest = WikiGenerationManifest.model_validate(payload)
        seed = manifest.model_dump(
            mode="json", exclude={"schema_version", "storage_generation", "generation_id"}
        )
        if manifest.generation_id != generation_id or _generation_id(seed) != generation_id:
            raise ValueError("stored wiki generation content identity does not match")
        return manifest

    def load_revision(self, revision_id: str) -> WikiRevision:
        path = self.revision_path(revision_id)
        revision = WikiRevision.model_validate(_read_json(path))
        expected = wiki_revision_id_for_revision(revision)
        if revision.revision_id != revision_id or revision.revision_id != expected:
            raise ValueError("stored wiki revision content identity does not match")
        return revision

    def revision_path(self, revision_id: str) -> Path:
        return self.revisions_dir / f"{_safe_object_name(revision_id)}.json"

    def receipt_path(self, transaction_id: str) -> Path:
        return self.receipts_dir / f"{_safe_object_name(transaction_id)}.json"

    def load_graph(self, generation_id: str) -> dict[str, list[dict[str, str]]]:
        return self.read_verified_generation(generation_id, include_entries=False).graph()

    def build_generation(
        self,
        *,
        admissions: tuple[WikiAdmissionBundle, ...],
        expected_predecessor_generation_id: str | None,
        created_at: str,
        policy_version: str,
        actor: str,
    ) -> WikiBuildResult:
        if not admissions:
            raise ValueError("wiki generation builds require at least one admitted revision")
        with self.mutation_lock(actor=actor):
            active = self.active_generation_id()
            if active != expected_predecessor_generation_id:
                raise RuntimeError("wiki build predecessor differs from the active generation")
            predecessor = self.load_manifest(active) if active is not None else None
            entry_revision_ids = dict(predecessor.entry_revision_ids) if predecessor else {}
            entry_revision_history = (
                {key: list(value) for key, value in predecessor.entry_revision_history.items()}
                if predecessor
                else {}
            )
            changed: list[str] = []
            accepted_revisions: list[WikiRevision] = []
            for bundle in admissions:
                if bundle.revision is None:
                    raise ValueError("rejected wiki admission cannot enter a generation build")
                revision = bundle.revision
                accepted_revisions.append(revision)
                existing = entry_revision_ids.get(revision.entry_id)
                if existing == revision.revision_id:
                    continue
                entry_revision_ids[revision.entry_id] = revision.revision_id
                history = entry_revision_history.setdefault(revision.entry_id, [])
                if revision.revision_id not in history:
                    history.append(revision.revision_id)
                changed.append(revision.entry_id)
            if predecessor is not None and not changed:
                return WikiBuildResult(
                    manifest=predecessor,
                    transaction_id=(
                        "wiki-transaction:"
                        + canonical_digest(
                            {
                                "predecessor": active,
                                "changed": [],
                                "policy_version": policy_version,
                            }
                        ).removeprefix("sha256:")[:40]
                    ),
                    changed_entry_ids=(),
                    idempotent=True,
                )
            for revision in accepted_revisions:
                self._store_revision(revision)
            sequence = predecessor.sequence + 1 if predecessor else 1
            transaction_seed = {
                "predecessor": active,
                "entry_revision_ids": entry_revision_ids,
                "entry_revision_history": entry_revision_history,
                "created_at": created_at,
                "policy_version": policy_version,
            }
            transaction_id = (
                "wiki-transaction:"
                + canonical_digest(transaction_seed).removeprefix("sha256:")[:40]
            )
            staging = self.staging_dir / _safe_object_name(transaction_id)
            if staging.exists():
                if staging.is_symlink():
                    raise ValueError("wiki staging path cannot be a symbolic link")
                shutil.rmtree(staging)
            staging.mkdir(parents=True)
            file_payloads, source_generations = self._generation_payloads(
                entry_revision_ids,
                entry_revision_history,
            )
            file_digests: dict[str, str] = {}
            for relative_path, payload in sorted(file_payloads.items()):
                destination = staging / relative_path
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
                file_digests[relative_path] = _bytes_digest(payload)
            manifest_seed = {
                "sequence": sequence,
                "predecessor_generation_id": active,
                "created_at": created_at,
                "entry_revision_ids": entry_revision_ids,
                "entry_revision_history": entry_revision_history,
                "file_digests": file_digests,
                "source_corpus_generation_ids": source_generations,
                "policy_version": policy_version,
            }
            generation_id = _generation_id(manifest_seed)
            manifest = WikiGenerationManifest.model_validate(
                {"generation_id": generation_id, **manifest_seed}
            )
            (staging / "manifest.json").write_bytes(canonical_json_bytes(manifest))
            final = self._generation_path(generation_id)
            if final.exists():
                existing_manifest = self.load_manifest(generation_id)
                if existing_manifest != manifest:
                    raise RuntimeError("wiki generation identity collision")
                shutil.rmtree(staging)
            else:
                os.replace(staging, final)
            self.validate_generation(generation_id)
            return WikiBuildResult(
                manifest=manifest,
                transaction_id=transaction_id,
                changed_entry_ids=tuple(sorted(set(changed))),
                idempotent=False,
            )

    def activate(
        self,
        *,
        build: WikiBuildResult,
        expected_predecessor_generation_id: str | None,
        actor: str,
        authority: str,
        activated_at: str,
        fault: Literal["none", "before_pointer", "after_pointer"] = "none",
    ) -> WikiMutationReceipt | None:
        if build.idempotent:
            return None
        with self.mutation_lock(actor=actor):
            active = self.active_generation_id()
            if active != expected_predecessor_generation_id:
                raise RuntimeError("wiki activation compare-and-swap predecessor mismatch")
            self.validate_generation(build.manifest.generation_id)
            if fault == "before_pointer":
                raise RuntimeError("injected wiki activation failure before pointer movement")
            receipt = WikiMutationReceipt(
                transaction_id=build.transaction_id,
                actor=actor,
                authority=authority,
                predecessor_generation_id=expected_predecessor_generation_id,
                successor_generation_id=build.manifest.generation_id,
                changed_entry_ids=list(build.changed_entry_ids),
                manifest_digest=canonical_digest(build.manifest),
                activated_at=activated_at,
                policy_version=build.manifest.policy_version,
            )
            journal_path = self.transactions_dir / f"{_safe_object_name(build.transaction_id)}.json"
            _write_immutable(journal_path, canonical_json_bytes(receipt))
            pointer = {
                "generation_id": build.manifest.generation_id,
                "manifest_digest": canonical_digest(build.manifest),
                "transaction_id": build.transaction_id,
            }
            _atomic_write(self.active_path, canonical_json_bytes(pointer))
            if fault == "after_pointer":
                raise RuntimeError("injected wiki activation failure after pointer movement")
            self._finalize_receipt(receipt, journal_path)
            return receipt

    def recover(self, *, transaction_id: str) -> WikiMutationReceipt:
        with self.mutation_lock(actor="wiki-recovery"):
            journal_path = self.transactions_dir / f"{_safe_object_name(transaction_id)}.json"
            receipt = WikiMutationReceipt.model_validate(_read_json(journal_path))
            active = self.active_generation_id()
            if active != receipt.successor_generation_id:
                raise RuntimeError("recovery transaction does not match the active generation")
            if canonical_digest(self.load_manifest(active)) != receipt.manifest_digest:
                raise RuntimeError("recovery manifest differs from the transaction receipt")
            self._finalize_receipt(receipt, journal_path)
            return receipt

    def rollback(
        self,
        *,
        target_generation_id: str,
        actor: str,
        authority: str,
        activated_at: str,
    ) -> WikiMutationReceipt:
        active = self.active_generation_id()
        if active is None:
            raise RuntimeError("wiki rollback requires an active generation")
        target = self.load_manifest(target_generation_id)
        build = WikiBuildResult(
            manifest=target,
            transaction_id=(
                "wiki-rollback:"
                + canonical_digest(
                    {"active": active, "target": target_generation_id, "at": activated_at}
                ).removeprefix("sha256:")[:40]
            ),
            changed_entry_ids=tuple(target.entry_revision_ids),
            idempotent=False,
        )
        receipt = self.activate(
            build=build,
            expected_predecessor_generation_id=active,
            actor=actor,
            authority=authority,
            activated_at=activated_at,
        )
        assert receipt is not None
        return receipt

    def validate_generation(self, generation_id: str) -> tuple[str, ...]:
        return self.read_verified_generation(generation_id, include_entries=False).checks

    def read_verified_generation(
        self, generation_id: str, *, include_entries: bool = True,
        normalized_query: str | None = None,
    ) -> VerifiedWikiGeneration:
        """Verify every entry, optionally retaining only revisions of one question."""
        generation_path = self._generation_path(generation_id)
        if generation_path.is_symlink():
            raise ValueError("wiki generation directories cannot be symbolic links")
        manifest = self.load_manifest(generation_id)
        checks: list[str] = []
        for relative_path, expected_digest in sorted(manifest.file_digests.items()):
            path = generation_path / relative_path
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"wiki generation file is missing or unsafe: {relative_path}")
            if _bytes_digest(path.read_bytes()) != expected_digest:
                raise ValueError(f"wiki generation file digest mismatch: {relative_path}")
            checks.append(f"file:{relative_path}")
        # Reconstruct all derived files from the same authenticated revisions
        # whose entry and corpus identities we check. Keep no cross-call cache.
        entries: dict[str, WikiRevision] = {}
        expected, source_generations = self._generation_payloads(
            manifest.entry_revision_ids,
            manifest.entry_revision_history,
            entries=entries if include_entries else None,
            normalized_query=normalized_query,
        )
        if source_generations != manifest.source_corpus_generation_ids:
            raise ValueError("wiki generation lists different source generations")
        checks.extend(f"revision:{key}" for key in manifest.entry_revision_ids.values())
        for relative_path, payload in expected.items():
            if _bytes_digest(payload) != manifest.file_digests.get(relative_path):
                raise ValueError(f"wiki derived cache drift: {relative_path}")
        return VerifiedWikiGeneration(
            manifest=manifest, checks=tuple(checks), entries=entries,
            graph_bytes=expected["graph.json"], lexical_bytes=expected["lexical-index.json"],
        )

    def doctor(self) -> WikiDoctorReport:
        errors: list[str] = []
        checks: list[str] = []
        active: str | None = None
        try:
            active = self.active_generation_id()
            if active is not None:
                checks.extend(self.validate_generation(active))
            else:
                checks.append("no_active_generation")
        except Exception as exc:
            errors.append(f"{type(exc).__name__}:{exc}")
        pending = tuple(
            sorted(path.stem for path in self.transactions_dir.glob("*.json"))
        ) if self.transactions_dir.exists() else ()
        return WikiDoctorReport(
            healthy=not errors and not pending,
            active_generation_id=active,
            checks=tuple(checks),
            errors=tuple(errors),
            pending_transaction_ids=pending,
        )

    def diff(self, left_generation_id: str, right_generation_id: str) -> dict[str, list[str]]:
        left = self.load_manifest(left_generation_id).entry_revision_ids
        right = self.load_manifest(right_generation_id).entry_revision_ids
        return {
            "added": sorted(set(right) - set(left)),
            "removed": sorted(set(left) - set(right)),
            "changed": sorted(
                entry_id
                for entry_id in set(left) & set(right)
                if left[entry_id] != right[entry_id]
            ),
        }

    def search(self, query: str, *, limit: int = 10) -> tuple[tuple[str, float], ...]:
        active = self.active_generation_id()
        if active is None:
            return ()
        index = _read_json(self._generation_path(active) / "lexical-index.json")
        return _search_index(index, query, limit)

    def _generation_payloads(
        self,
        entry_revision_ids: dict[str, str],
        entry_revision_history: dict[str, list[str]],
        *,
        entries: dict[str, WikiRevision] | None = None,
        normalized_query: str | None = None,
    ) -> tuple[dict[str, bytes], list[str]]:
        source_generations: set[str] = set()
        payloads: dict[str, bytes] = {}
        postings: dict[str, list[str]] = {}
        graph_nodes: list[dict[str, object]] = []
        graph_edges: list[dict[str, str]] = []
        for entry_id, revision_id in sorted(entry_revision_ids.items()):
            revision = self.load_revision(revision_id)
            if revision.entry_id != entry_id:
                raise ValueError("wiki manifest entry points to another entry's revision")
            if entries is not None and (
                normalized_query is None or revision.normalized_query == normalized_query
            ):
                entries[entry_id] = revision
            source_generations.add(revision.corpus_generation_id)
            entry = WikiEntry(
                entry_id=entry_id,
                title=revision.title,
                aliases=revision.aliases,
                active_revision_id=revision_id,
                revision_ids=entry_revision_history[entry_id],
                tenant_scope=revision.tenant_scope,
                access_scope=revision.access_scope,
            )
            entry_name = _safe_object_name(entry_id)
            payloads[f"entries/{entry_name}.json"] = canonical_json_bytes(entry)
            payloads[f"pages/{entry_name}.md"] = render_markdown(revision).encode("utf-8")
            for term in _terms(
                " ".join((revision.title, *revision.aliases, revision.normalized_query, revision.answer_text))
            ):
                postings.setdefault(term, []).append(entry_id)
            graph_nodes.extend(
                [
                    {"id": entry_id, "type": "entry"},
                    {"id": revision_id, "type": "revision"},
                ]
            )
            graph_nodes.extend(
                {"id": binding.claim_id, "type": "claim"}
                for binding in revision.claim_bindings
            )
            graph_nodes.extend(
                {"id": binding.source_leaf_id, "type": "source_leaf"}
                for binding in revision.citation_bindings
            )
            graph_edges.append({"source": entry_id, "target": revision_id, "type": "active_revision"})
            for binding in revision.claim_bindings:
                graph_edges.append(
                    {"source": revision_id, "target": binding.claim_id, "type": "contains_claim"}
                )
                for leaf_id in binding.source_leaf_ids:
                    graph_edges.append(
                        {"source": binding.claim_id, "target": leaf_id, "type": "supported_by"}
                    )
        payloads["lexical-index.json"] = canonical_json_bytes(
            {"postings": {term: sorted(set(ids)) for term, ids in sorted(postings.items())}}
        )
        unique_nodes = {str(node["id"]): node for node in graph_nodes}
        unique_edges = {
            (edge["source"], edge["target"], edge["type"]): edge for edge in graph_edges
        }
        payloads["graph.json"] = canonical_json_bytes(
            {
                "nodes": [unique_nodes[key] for key in sorted(unique_nodes)],
                "edges": [unique_edges[key] for key in sorted(unique_edges)],
            }
        )
        return payloads, sorted(source_generations)

    def _store_revision(self, revision: WikiRevision) -> None:
        path = self.revisions_dir / f"{_safe_object_name(revision.revision_id)}.json"
        _write_immutable(path, canonical_json_bytes(revision))
        self.load_revision(revision.revision_id)

    def _generation_path(self, generation_id: str) -> Path:
        return self.generations_dir / _safe_object_name(generation_id)

    def _finalize_receipt(self, receipt: WikiMutationReceipt, journal_path: Path) -> None:
        receipt_path = self.receipt_path(receipt.transaction_id)
        _write_immutable(receipt_path, canonical_json_bytes(receipt))
        journal_path.unlink()


def _search_index(
    index: dict, query: str, limit: int, preferred_entry: str | None = None,
) -> tuple[tuple[str, float], ...]:
    terms = _terms(query)
    scores: dict[str, float] = {}
    for term in terms:
        postings = index.get("postings", {}).get(term, [])
        for entry_id in postings:
            scores[entry_id] = scores.get(entry_id, 0.0) + 1.0
    return tuple(sorted(
        scores.items(), key=lambda item: (-item[1], item[0] != preferred_entry, item[0])
    )[:limit])


def _generation_id(seed: Mapping[str, object]) -> str:
    return "wiki-generation:" + canonical_digest(seed).removeprefix("sha256:")[:48]


def render_markdown(revision: WikiRevision) -> str:
    front_matter = {
        "schema_version": revision.schema_version,
        "entry_id": revision.entry_id,
        "revision_id": revision.revision_id,
        "status": revision.status.value,
        "verified_at": revision.verified_at,
        "expires_at": revision.expires_at,
        "corpus_generation_id": revision.corpus_generation_id,
        "tenant_scope": revision.tenant_scope,
    }
    lines = ["---"]
    for key, value in front_matter.items():
        lines.append(f"{key}: {json.dumps(value, ensure_ascii=False)}")
    lines.extend(["---", "", f"# {revision.title}", "", revision.answer_text, ""])
    lines.extend(["## Sources", ""])
    for citation in revision.citation_bindings:
        lines.append(
            f"- {citation.citation_label} (`{citation.document_id}`, `{citation.source_leaf_id}`)"
        )
    if revision.limitations:
        lines.extend(["", "## Limitations", ""])
        lines.extend(f"- {item}" for item in revision.limitations)
    if revision.conflicts:
        lines.extend(["", "## Conflicts", ""])
        lines.extend(f"- {item}" for item in revision.conflicts)
    lines.extend(["", f"Revision: `{revision.revision_id}`", ""])
    return "\n".join(lines)


def _safe_object_name(identity: str) -> str:
    return canonical_digest({"identity": identity}).removeprefix("sha256:")


def _write_immutable(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != payload:
            raise RuntimeError(f"immutable wiki object differs at {path.name}")
        return
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read_json(path: Path) -> dict:
    if path.is_symlink():
        raise ValueError(f"wiki path cannot be a symbolic link: {path.name}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"wiki JSON object expected at {path.name}")
    return payload


def _bytes_digest(payload: bytes) -> str:
    import hashlib

    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _terms(text: str) -> tuple[str, ...]:
    import re

    return tuple(sorted(set(re.findall(r"[\w'-]+", text.casefold()))))


__all__ = [
    "WikiBuildResult",
    "WikiDoctorReport",
    "WikiStore",
    "render_markdown",
]
