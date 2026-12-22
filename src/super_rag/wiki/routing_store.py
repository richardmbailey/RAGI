"""Authenticated, atomically activated generations of the live question graph."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Literal

from super_rag.locking import body_application_root, body_component_mutation_lock
from super_rag.retrieval.contracts import SourceLeafRef, canonical_digest, canonical_json_bytes
from super_rag.wiki.contracts import WikiRevision
from super_rag.wiki.routing_contracts import (
    QUESTION_ROUTING_POLICY_VERSION,
    EvidenceLaneProfile,
    QuestionRoutingAnswerAudit,
    QuestionRoutingEdge,
    QuestionRoutingNode,
    QuestionRoutingSnapshot,
    RoutingSafetyScope,
    question_edge_id,
    question_graph_generation_id,
    question_node_id,
    question_nodes_share_routing_scope,
)

# Per-store retention bounds on entries and represented raw bytes, not Python heap size.
_SNAPSHOT_CACHE_MAX_ENTRIES = 64
_SNAPSHOT_CACHE_MAX_BYTES = 8 * 1024 * 1024


def _question_ancestors(
    question_id: str, edges: tuple[QuestionRoutingEdge, ...]
) -> set[str]:
    """Find every prior question that already leads to the revised question."""
    parents: dict[str, list[str]] = {}
    for edge in edges:
        # Publishing this revision replaces all of its old outgoing links.
        if edge.target_question_id is not None and edge.source_question_id != question_id:
            parents.setdefault(edge.target_question_id, []).append(edge.source_question_id)
    ancestors: set[str] = set()
    pending = [question_id]
    while pending:
        for parent in parents.get(pending.pop(), ()):
            if parent not in ancestors:
                ancestors.add(parent)
                pending.append(parent)
    return ancestors


class QuestionGraphStore:
    def __init__(self, root: Path) -> None:
        self._snapshot_cache: OrderedDict[
            tuple[str, bytes], tuple[QuestionRoutingSnapshot, int]
        ] = OrderedDict()
        self._snapshot_cache_bytes = 0
        self._snapshot_cache_lock = Lock()
        self.root = root.absolute()
        if self.root.exists() and self.root.is_symlink():
            raise ValueError("question graph root cannot be a symbolic link")
        application_root = body_application_root(self.root)
        self.generations = self.root / "generations"
        self.receipts = self.root / "receipts"
        self.active_path = self.root / "ACTIVE.json"
        self.lock_path = (
            application_root
            / "state"
            / "knowledge-bodies"
            / "component-locks"
            / "question-graph.lock"
            if application_root is not None
            else self.root / ".mutation.lock"
        )

    def initialize(self) -> None:
        for directory in (self.generations, self.receipts):
            directory.mkdir(parents=True, exist_ok=True)
            if directory.is_symlink():
                raise ValueError("question graph directories cannot be symbolic links")

    @contextmanager
    def mutation_lock(self, *, actor: str) -> Iterator[None]:
        self.initialize()
        with body_component_mutation_lock(
            self.root,
            self.lock_path,
            actor=actor,
            local_busy_message="another question-graph mutation holds the lock",
        ) as mutation:
            yield
            mutation.mark_incremental_components("question_graph")

    def active_generation_id(self) -> str | None:
        if not self.active_path.exists():
            return None
        pointer = _read_json(self.active_path)
        generation_id = pointer.get("generation_id")
        snapshot_digest = pointer.get("snapshot_digest")
        if not isinstance(generation_id, str) or not isinstance(snapshot_digest, str):
            raise ValueError("active question graph pointer is malformed")
        snapshot = self.load_snapshot(generation_id)
        if canonical_digest(snapshot) != snapshot_digest:
            raise ValueError("active question graph pointer does not authenticate its snapshot")
        return generation_id

    def active_snapshot(self) -> QuestionRoutingSnapshot | None:
        generation_id = self.active_generation_id()
        return self.load_snapshot(generation_id) if generation_id else None

    def deactivate(self, *, expected_active_generation_id: str | None) -> None:
        """Deactivate the live question graph without deleting prior generations."""

        current = self.active_generation_id()
        if current != expected_active_generation_id:
            raise RuntimeError("question graph generation changed before deactivation")
        if current is None:
            return
        if self.active_path.is_symlink() or not self.active_path.is_file():
            raise ValueError("active question graph pointer is unsafe or missing")
        self.active_path.unlink()
        _sync_directory(self.active_path.parent)

    def load_snapshot(self, generation_id: str) -> QuestionRoutingSnapshot:
        path = self._snapshot_path(generation_id)
        # Authenticate current bytes on every call, including cache hits. File metadata
        # alone cannot detect replacements that preserve size and modification time.
        payload = _read_bytes(path)
        key = (generation_id, hashlib.sha256(payload).digest())
        with self._snapshot_cache_lock:
            cached = self._snapshot_cache.get(key)
            if cached is not None:
                self._snapshot_cache.move_to_end(key)
        if cached is not None:
            snapshot = cached[0]
        else:
            snapshot = QuestionRoutingSnapshot.model_validate(_json_object(payload))
            if snapshot.generation_id != generation_id:
                raise ValueError("question graph snapshot path and identity differ")
        if snapshot.policy_version != QUESTION_ROUTING_POLICY_VERSION:
            raise ValueError("question graph generation uses an unsupported policy")
        if cached is None and len(payload) <= _SNAPSHOT_CACHE_MAX_BYTES:
            # Parsing and copying stay outside the lock. Concurrent misses may parse
            # twice; replacement accounting keeps the retained cache bounded.
            with self._snapshot_cache_lock:
                previous = self._snapshot_cache.pop(key, None)
                if previous is not None:
                    self._snapshot_cache_bytes -= previous[1]
                self._snapshot_cache[key] = (snapshot, len(payload))
                self._snapshot_cache_bytes += len(payload)
                while (
                    len(self._snapshot_cache) > _SNAPSHOT_CACHE_MAX_ENTRIES
                    or self._snapshot_cache_bytes > _SNAPSHOT_CACHE_MAX_BYTES
                ):
                    _, (_, size) = self._snapshot_cache.popitem(last=False)
                    self._snapshot_cache_bytes -= size
        # Frozen contracts contain mutable nested source-leaf lists. Never expose
        # the private cached model, even on its first load.
        return snapshot.model_copy(deep=True)

    def publish_answer(
        self,
        *,
        revision: WikiRevision,
        source_leaves: Iterable[SourceLeafRef],
        profile: EvidenceLaneProfile,
        library_namespace: str,
        request_constraints_digest: str,
        routing_safety_scope: RoutingSafetyScope,
        pinned_graph_generation_id: str | None,
        contributing_seed_ids_by_leaf: dict[str, tuple[str, ...]],
        created_at: str,
        actor: str,
        fault: Literal["none", "before_pointer"] = "none",
    ) -> QuestionRoutingSnapshot:
        if (
            routing_safety_scope.tenant_scope != revision.tenant_scope
            or routing_safety_scope.library_namespace != library_namespace
            or set(routing_safety_scope.allowed_access_scope) != set(revision.access_scope)
            or routing_safety_scope.effective_answer_shape != revision.answer_shape
        ):
            raise ValueError("graph publication routing scope differs from its Wiki revision")
        if (
            revision.answer_semantics_compatibility is None
            or routing_safety_scope.logical_body_id
            != revision.answer_semantics_compatibility.logical_body_id
        ):
            raise ValueError("graph publication routing scope has another logical body")
        leaves = {leaf.evidence_id: leaf for leaf in source_leaves}
        if any(
            leaf.generation_id != routing_safety_scope.corpus_generation_id
            for leaf in leaves.values()
        ):
            raise ValueError("graph publication source leaves have another corpus generation")
        used_ids = tuple(
            dict.fromkeys(binding.source_leaf_id for binding in revision.citation_bindings)
        )
        missing = sorted(set(used_ids) - set(leaves))
        if missing:
            raise ValueError(f"graph publication lacks final-used source leaves: {missing}")
        canonical_access_scope = tuple(sorted(set(revision.access_scope)))
        node_id = question_node_id(
            normalized_query=revision.normalized_query,
            routing_safety_scope_digest=routing_safety_scope.scope_digest,
        )
        node = QuestionRoutingNode(
            question_id=node_id,
            normalized_query=revision.normalized_query,
            query_digest=revision.query_digest,
            tenant_scope=revision.tenant_scope,
            library_namespace=library_namespace,
            access_scope=canonical_access_scope,
            request_constraints_digest=request_constraints_digest,
            answer_shape=revision.answer_shape,
            entry_id=revision.entry_id,
            active_revision_id=revision.revision_id,
            expires_at=revision.expires_at,
            routing_safety_scope=routing_safety_scope,
        )
        predecessor = self.active_snapshot()
        if (predecessor.generation_id if predecessor else None) != pinned_graph_generation_id:
            raise RuntimeError("question graph changed after the request pinned its generation")
        known_nodes = (
            {item.question_id: item for item in predecessor.nodes} if predecessor else {}
        )
        contributing_seeds = sorted(
            {
                seed_id
                for leaf_id in used_ids
                for seed_id in contributing_seed_ids_by_leaf.get(leaf_id, ())
                if seed_id in known_nodes
                and seed_id != node_id
                and question_nodes_share_routing_scope(node, known_nodes[seed_id])
            }
        )
        admitted_seeds = contributing_seeds
        if predecessor is not None and node_id in known_nodes and contributing_seeds:
            # All new links start at this node. One reverse walk checks all
            # proposed destinations, including indirect paths and shared children.
            ancestors = _question_ancestors(node_id, predecessor.edges)
            admitted_seeds = [seed for seed in contributing_seeds if seed not in ancestors]
            if len(admitted_seeds) != len(contributing_seeds):
                logging.getLogger(__name__).info(
                    "question_graph_link_rejected",
                    extra={
                        "reason": "would_create_cycle",
                        "rejected_count": len(contributing_seeds) - len(admitted_seeds),
                    },
                )
        question_edges = [
            QuestionRoutingEdge(
                edge_id=question_edge_id(
                    source_question_id=node_id,
                    target_kind="question",
                    target_identity=seed_id,
                    access_scope=canonical_access_scope,
                ),
                source_question_id=node_id,
                target_kind="question",
                target_question_id=seed_id,
                access_scope=canonical_access_scope,
                admitted_from_revision_id=revision.revision_id,
            )
            for seed_id in admitted_seeds
        ]
        leaf_edges = [
            QuestionRoutingEdge(
                edge_id=question_edge_id(
                    source_question_id=node_id,
                    target_kind="source_leaf",
                    target_identity=leaf_id,
                    access_scope=canonical_access_scope,
                ),
                source_question_id=node_id,
                target_kind="source_leaf",
                source_leaf=leaves[leaf_id],
                access_scope=canonical_access_scope,
                admitted_from_revision_id=revision.revision_id,
            )
            for leaf_id in used_ids
        ]
        sequence = predecessor.sequence + 1 if predecessor else 1
        audit = QuestionRoutingAnswerAudit(
            revision_id=revision.revision_id,
            question_id=node_id,
            evidence_lane_profile_id=profile.profile_id,
            pinned_graph_generation_id=pinned_graph_generation_id,
            published_graph_sequence=sequence,
            final_used_source_leaf_ids=used_ids,
            graph_seed_question_ids=tuple(admitted_seeds),
            graph_read=profile.graph_routing_enabled,
            graph_written=True,
        )
        return self.publish(
            added_nodes=(node,),
            added_edges=tuple((*question_edges, *leaf_edges)),
            added_audits=(audit,),
            replaced_outgoing_question_ids=(node_id,),
            expected_predecessor_generation_id=pinned_graph_generation_id,
            created_at=created_at,
            actor=actor,
            fault=fault,
        )

    def publish(
        self,
        *,
        added_nodes: tuple[QuestionRoutingNode, ...] = (),
        added_edges: tuple[QuestionRoutingEdge, ...] = (),
        added_audits: tuple[QuestionRoutingAnswerAudit, ...] = (),
        replaced_outgoing_question_ids: tuple[str, ...] = (),
        expected_predecessor_generation_id: str | None,
        created_at: str,
        actor: str,
        fault: Literal["none", "before_pointer"] = "none",
    ) -> QuestionRoutingSnapshot:
        if not added_nodes and not added_edges and not added_audits:
            raise ValueError("question graph publication requires a change")
        added_node_ids = {item.question_id for item in added_nodes}
        if not set(replaced_outgoing_question_ids).issubset(added_node_ids):
            raise ValueError("outgoing graph replacement requires the replacement node")
        with self.mutation_lock(actor=actor):
            active = self.active_generation_id()
            if active != expected_predecessor_generation_id:
                raise RuntimeError("question graph publication predecessor changed")
            predecessor = self.load_snapshot(active) if active else None
            if (
                predecessor is not None
                and predecessor.policy_version != QUESTION_ROUTING_POLICY_VERSION
            ):
                raise ValueError(
                    "active question graph policy requires a rebuild before mutation"
                )
            nodes = {item.question_id: item for item in predecessor.nodes} if predecessor else {}
            edges = {item.edge_id: item for item in predecessor.edges} if predecessor else {}
            if replaced_outgoing_question_ids:
                replaced = set(replaced_outgoing_question_ids)
                edges = {
                    edge_id: edge
                    for edge_id, edge in edges.items()
                    if edge.source_question_id not in replaced
                }
            audits = (
                {item.revision_id: item for item in predecessor.answer_audits}
                if predecessor
                else {}
            )
            nodes.update((item.question_id, item) for item in added_nodes)
            edges.update((item.edge_id, item) for item in added_edges)
            audits.update((item.revision_id, item) for item in added_audits)
            sequence = predecessor.sequence + 1 if predecessor else 1
            ordered_nodes = tuple(nodes[key] for key in sorted(nodes))
            ordered_edges = tuple(edges[key] for key in sorted(edges))
            ordered_audits = tuple(audits[key] for key in sorted(audits))
            generation_id = question_graph_generation_id(
                sequence=sequence,
                predecessor_generation_id=active,
                created_at=created_at,
                nodes=ordered_nodes,
                edges=ordered_edges,
                answer_audits=ordered_audits,
                policy_version=QUESTION_ROUTING_POLICY_VERSION,
            )
            snapshot = QuestionRoutingSnapshot(
                generation_id=generation_id,
                sequence=sequence,
                predecessor_generation_id=active,
                created_at=created_at,
                nodes=ordered_nodes,
                edges=ordered_edges,
                answer_audits=ordered_audits,
                policy_version=QUESTION_ROUTING_POLICY_VERSION,
            )
            path = self._snapshot_path(generation_id)
            _write_immutable(path, canonical_json_bytes(snapshot))
            if fault == "before_pointer":
                raise RuntimeError("injected question graph failure before activation")
            pointer = {
                "generation_id": generation_id,
                "snapshot_digest": canonical_digest(snapshot),
            }
            _atomic_write(self.active_path, canonical_json_bytes(pointer))
            receipt = {
                "actor": actor,
                "predecessor_generation_id": active,
                "successor_generation_id": generation_id,
                "snapshot_digest": canonical_digest(snapshot),
                "created_at": created_at,
            }
            _write_immutable(
                self.receipts / f"{_safe_name(generation_id)}.json",
                canonical_json_bytes(receipt),
            )
            return snapshot

    def rollback(
        self,
        *,
        target_generation_id: str,
        expected_active_generation_id: str,
        actor: str,
        rolled_back_at: str,
    ) -> QuestionRoutingSnapshot:
        with self.mutation_lock(actor=actor):
            if self.active_generation_id() != expected_active_generation_id:
                raise RuntimeError("question graph rollback active generation changed")
            target = self.load_snapshot(target_generation_id)
            _atomic_write(
                self.active_path,
                canonical_json_bytes(
                    {
                        "generation_id": target.generation_id,
                        "snapshot_digest": canonical_digest(target),
                    }
                ),
            )
            _write_immutable(
                self.receipts / f"rollback-{_safe_name(expected_active_generation_id)}-to-"
                f"{_safe_name(target_generation_id)}.json",
                canonical_json_bytes(
                    {
                        "actor": actor,
                        "from": expected_active_generation_id,
                        "to": target_generation_id,
                        "rolled_back_at": rolled_back_at,
                    }
                ),
            )
            return target

    def _snapshot_path(self, generation_id: str) -> Path:
        return self.generations / f"{_safe_name(generation_id)}.json"


def _read_bytes(path: Path) -> bytes:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"unsafe or missing question graph file: {path}")
    return path.read_bytes()


def _read_json(path: Path) -> dict[str, object]:
    return _json_object(_read_bytes(path))


def _json_object(payload: bytes) -> dict[str, object]:
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError("question graph JSON must be an object")
    return value


def _write_immutable(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError("immutable question graph artifact differs")
        return
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if temporary.exists():
        raise RuntimeError("question graph atomic-write temporary exists")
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


def _safe_name(value: str) -> str:
    safe = "".join(
        character if character.isalnum() or character in "._-" else "-" for character in value
    )
    if not safe or safe in {".", ".."}:
        raise ValueError("unsafe question graph identity")
    return safe[:240]




__all__ = ["QUESTION_ROUTING_POLICY_VERSION", "QuestionGraphStore"]
