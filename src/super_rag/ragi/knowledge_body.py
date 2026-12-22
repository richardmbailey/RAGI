"""Authenticated knowledge-body layout, closure, packages, leases, and switch recovery."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import mmap
import os
import re
import shutil
import stat
import sys
from bisect import bisect_left
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from super_rag.json_stream import CanonicalJsonStream
from super_rag.library.contracts import CorpusSnapshot, IngestReceipt, StoredDocument
from super_rag.library.store import DocumentLibraryStore
from super_rag.locking import (
    operating_system_advisory_lock,
    operating_system_reentrant_lock,
)
from super_rag.ragi.merkle_inventory import (
    InventoryRecord,
    MerkleInventoryNodeMissingError,
    MerkleInventoryStore,
    calculate_merkle_roots,
)
from super_rag.retrieval.contracts import canonical_digest, canonical_json_bytes
from super_rag.wiki.contracts import WikiSealedAuditRecord
from super_rag.wiki.routing_store import QuestionGraphStore
from super_rag.wiki.store import WikiStore

SHA256_PATTERN = r"^sha256:[0-9a-f]{64}$"
BODY_ID_PATTERN = r"^knowledge-body:[0-9a-f]{32}$"
NO_TOPIC_WORKSPACE_ID = f"knowledge-body:{'0' * 32}"
BODY_VERSION_ID_PATTERN = r"^knowledge-body-version:[0-9a-f]{32}$"
BODY_INSTANCE_ID_PATTERN = r"^knowledge-body-instance:[0-9a-f]{32}$"
TRANSACTION_ID_PATTERN = r"^knowledge-body-transaction:[0-9a-f]{32}$"
MAX_KNOWLEDGE_BODY_MANIFEST_BYTES = 256 * 1024 * 1024
MAX_KNOWLEDGE_BODY_PACKAGE_LINEAGE = 128
_SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9._-]+")
_LEGACY_FILE_RECORD = re.compile(
    rb'^\{"byte_size":([0-9]+),'
    rb'"content_digest":"sha256:[0-9a-f]{64}",'
    rb'"mode":([0-9]+),'
    rb'"relative_path":("(?:[^"\\]|\\.)*"),'
    rb'"role":("(?:[^"\\]|\\.)*")}\Z'
)


class KnowledgeBodyInventoryTooLargeError(Exception):
    """The file inventory of this version would exceed the reader's byte limit."""


class _ClosedModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class KnowledgeBodyFileRole(StrEnum):
    corpus_pointer = "corpus_pointer"
    corpus_generation = "corpus_generation"
    source_original = "source_original"
    document_artifact = "document_artifact"
    paragraph_artifact = "paragraph_artifact"
    citation_projection = "citation_projection"
    ingestion_receipt = "ingestion_receipt"
    migration_receipt = "migration_receipt"
    wiki_pointer = "wiki_pointer"
    wiki_generation = "wiki_generation"
    wiki_revision = "wiki_revision"
    wiki_receipt = "wiki_receipt"
    graph_pointer = "graph_pointer"
    graph_generation = "graph_generation"
    learned_dense = "learned_dense"
    internal_reference = "internal_reference"
    hierarchical_document = "hierarchical_document"
    sealed_audit = "sealed_audit"


class KnowledgeBodyRootScheme(StrEnum):
    canonical_list_v1 = "ragi-canonical-list-closure.v1"
    merkle_treap_v2 = "ragi-merkle-treap-closure.v2"


class KnowledgeBodyExclusionReason(StrEnum):
    inactive_generation = "inactive_generation"
    unreferenced_revision = "unreferenced_revision"
    operational_state = "operational_state"
    executable_report = "executable_report"
    reconciliation_report = "reconciliation_report"
    pending_upload = "pending_upload"
    quarantine = "quarantine"
    scratch = "scratch"
    cache = "cache"
    component_transaction = "component_transaction"
    lock_file = "lock_file"
    unsupported_memory = "unsupported_memory"


class KnowledgeBodyFile(_ClosedModel):
    relative_path: str = Field(min_length=1, max_length=2_000)
    role: KnowledgeBodyFileRole
    byte_size: int = Field(ge=0)
    content_digest: str = Field(pattern=SHA256_PATTERN)
    mode: int = Field(ge=0, le=0o777)

    @field_validator("relative_path")
    @classmethod
    def _path_is_confined(cls, value: str) -> str:
        return _confined_relative_path(value)


class KnowledgeBodyExclusion(_ClosedModel):
    relative_path: str = Field(min_length=1, max_length=2_000)
    reason: KnowledgeBodyExclusionReason

    @field_validator("relative_path")
    @classmethod
    def _path_is_confined(cls, value: str) -> str:
        return _confined_relative_path(value)


class KnowledgeBodyComponentRoots(_ClosedModel):
    corpus: str = Field(pattern=SHA256_PATTERN)
    sources: str = Field(pattern=SHA256_PATTERN)
    retrieval_artifacts: str = Field(pattern=SHA256_PATTERN)
    wiki: str = Field(pattern=SHA256_PATTERN)
    question_graph: str = Field(pattern=SHA256_PATTERN)
    sealed_provenance: str = Field(pattern=SHA256_PATTERN)

    @classmethod
    def empty(cls) -> KnowledgeBodyComponentRoots:
        empty = canonical_digest([])
        return cls(
            corpus=empty,
            sources=empty,
            retrieval_artifacts=empty,
            wiki=empty,
            question_graph=empty,
            sealed_provenance=empty,
        )


class KnowledgeBodyClosure(_ClosedModel):
    root_scheme: KnowledgeBodyRootScheme = KnowledgeBodyRootScheme.canonical_list_v1
    files: tuple[KnowledgeBodyFile, ...] = ()
    intentional_exclusions: tuple[KnowledgeBodyExclusion, ...] = ()
    component_roots: KnowledgeBodyComponentRoots
    root_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _inventory_is_canonical_and_authenticated(self) -> KnowledgeBodyClosure:
        paths = [item.relative_path for item in self.files]
        exclusions = [item.relative_path for item in self.intentional_exclusions]
        if paths != sorted(paths) or len(paths) != len(set(paths)):
            raise ValueError("knowledge-body closure files must be unique and sorted")
        if exclusions != sorted(exclusions) or len(exclusions) != len(set(exclusions)):
            raise ValueError("knowledge-body exclusions must be unique and sorted")
        if set(paths) & set(exclusions):
            raise ValueError("a body path cannot be both included and excluded")
        expected_components = _component_roots(self.files, root_scheme=self.root_scheme)
        if self.component_roots != expected_components:
            raise ValueError("knowledge-body component roots differ from the file inventory")
        expected_root = _closure_root_digest(
            files=self.files,
            exclusions=self.intentional_exclusions,
            component_roots=self.component_roots,
            root_scheme=self.root_scheme,
        )
        if self.root_digest != expected_root:
            raise ValueError("knowledge-body closure root digest is invalid")
        return self


class KnowledgeBodyLineage(_ClosedModel):
    parent_version_id: str | None = Field(default=None, pattern=BODY_VERSION_ID_PATTERN)
    branch_point_version_id: str | None = Field(
        default=None,
        pattern=BODY_VERSION_ID_PATTERN,
    )

    @model_validator(mode="after")
    def _branch_requires_parent(self) -> KnowledgeBodyLineage:
        if self.branch_point_version_id is not None and self.parent_version_id is None:
            raise ValueError("a body branch point requires a parent version")
        return self


class KnowledgeBodyManifest(_ClosedModel):
    schema_version: Literal[
        "ragi-knowledge-body-manifest.v1",
        "ragi-knowledge-body-manifest.v2",
        "ragi-knowledge-body-manifest.v3",
        "ragi-knowledge-body-manifest.v4",
    ] = "ragi-knowledge-body-manifest.v1"
    body_id: str = Field(pattern=BODY_ID_PATTERN)
    version_id: str = Field(pattern=BODY_VERSION_ID_PATTERN)
    source_working_instance_id: str = Field(pattern=BODY_INSTANCE_ID_PATTERN)
    display_name: str = Field(min_length=1, max_length=200)
    created_at: str = Field(min_length=1, max_length=100)
    lineage: KnowledgeBodyLineage
    corpus_generation_id: str | None = Field(default=None, max_length=300)
    wiki_generation_id: str | None = Field(default=None, max_length=300)
    question_graph_generation_id: str | None = Field(default=None, max_length=300)
    document_count: int = Field(default=0, ge=0)
    wiki_entry_count: int = Field(default=0, ge=0)
    total_bytes: int = Field(default=0, ge=0)
    parent_manifest_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    storage_parent_version_id: str | None = Field(
        default=None,
        pattern=BODY_VERSION_ID_PATTERN,
    )
    storage_parent_manifest_digest: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
    )
    root_scheme: KnowledgeBodyRootScheme = KnowledgeBodyRootScheme.canonical_list_v1
    files: tuple[KnowledgeBodyFile, ...] = ()
    removed_paths: tuple[str, ...] = ()
    intentional_exclusions: tuple[KnowledgeBodyExclusion, ...] = ()
    component_roots: KnowledgeBodyComponentRoots
    body_root_digest: str = Field(pattern=SHA256_PATTERN)
    manifest_root_digest: str = Field(pattern=SHA256_PATTERN)

    def model_dump(
        self,
        *args: object,
        **kwargs: object,
    ) -> dict[str, object]:
        payload = super().model_dump(*args, **kwargs)  # type: ignore[arg-type]
        if self.schema_version not in {
            "ragi-knowledge-body-manifest.v3",
            "ragi-knowledge-body-manifest.v4",
        }:
            payload.pop("parent_manifest_digest", None)
            payload.pop("removed_paths", None)
        if self.schema_version != "ragi-knowledge-body-manifest.v4":
            payload.pop("storage_parent_version_id", None)
            payload.pop("storage_parent_manifest_digest", None)
        return payload

    @model_validator(mode="after")
    def _manifest_is_authenticated(self) -> KnowledgeBodyManifest:
        paths = tuple(item.relative_path for item in self.files)
        if paths != tuple(sorted(paths)) or len(paths) != len(set(paths)):
            raise ValueError("knowledge-body manifest files must be unique and sorted")
        if self.removed_paths != tuple(sorted(self.removed_paths)) or len(
            self.removed_paths
        ) != len(set(self.removed_paths)):
            raise ValueError("knowledge-body manifest removals must be unique and sorted")
        for relative_path in self.removed_paths:
            _confined_relative_path(relative_path)
        if set(paths) & set(self.removed_paths):
            raise ValueError("a compact manifest path cannot be both stored and removed")
        if self.schema_version in {
            "ragi-knowledge-body-manifest.v3",
            "ragi-knowledge-body-manifest.v4",
        }:
            if self.root_scheme != KnowledgeBodyRootScheme.merkle_treap_v2:
                raise ValueError("compact manifests require Merkle component roots")
            if self.lineage.parent_version_id is None or self.parent_manifest_digest is None:
                raise ValueError("compact manifests require an authenticated parent")
            if self.schema_version == "ragi-knowledge-body-manifest.v3":
                if (
                    self.storage_parent_version_id is not None
                    or self.storage_parent_manifest_digest is not None
                ):
                    raise ValueError("ordinary compact manifests cannot override storage lineage")
            elif (
                self.storage_parent_version_id is None
                or self.storage_parent_manifest_digest is None
            ):
                raise ValueError("compacted checkpoints require a storage parent")
            expected_body_root = _closure_root_digest(
                files=(),
                exclusions=self.intentional_exclusions,
                component_roots=self.component_roots,
                root_scheme=self.root_scheme,
            )
            if expected_body_root != self.body_root_digest:
                raise ValueError("manifest body root differs from its component roots")
        else:
            if (
                self.parent_manifest_digest is not None
                or self.storage_parent_version_id is not None
                or self.storage_parent_manifest_digest is not None
                or self.removed_paths
            ):
                raise ValueError("legacy manifests cannot contain compact lineage fields")
            closure = _closure_from_parts(
                self.files,
                self.intentional_exclusions,
                self.component_roots,
                root_scheme=self.root_scheme,
            )
            if closure.root_digest != self.body_root_digest:
                raise ValueError("manifest body root differs from its closure")
        payload = self.model_dump(mode="json", exclude={"manifest_root_digest"})
        if self.schema_version not in {
            "ragi-knowledge-body-manifest.v3",
            "ragi-knowledge-body-manifest.v4",
        }:
            payload.pop("parent_manifest_digest", None)
            payload.pop("removed_paths", None)
        if self.schema_version != "ragi-knowledge-body-manifest.v4":
            payload.pop("storage_parent_version_id", None)
            payload.pop("storage_parent_manifest_digest", None)
        if self.schema_version == "ragi-knowledge-body-manifest.v1":
            payload.pop("root_scheme", None)
        if canonical_digest(payload) != self.manifest_root_digest:
            raise ValueError("knowledge-body manifest root digest is invalid")
        return self

    @property
    def digest(self) -> str:
        payload = self.model_dump(mode="json")
        if self.schema_version not in {
            "ragi-knowledge-body-manifest.v3",
            "ragi-knowledge-body-manifest.v4",
        }:
            payload.pop("parent_manifest_digest", None)
            payload.pop("removed_paths", None)
        if self.schema_version != "ragi-knowledge-body-manifest.v4":
            payload.pop("storage_parent_version_id", None)
            payload.pop("storage_parent_manifest_digest", None)
        if self.schema_version == "ragi-knowledge-body-manifest.v1":
            payload.pop("root_scheme", None)
        return canonical_digest(payload)


class VerifiedKnowledgeBodyManifestMetadata(_ClosedModel):
    """Authenticated package metadata without an expanded file inventory."""

    schema_version: Literal[
        "ragi-knowledge-body-manifest.v1",
        "ragi-knowledge-body-manifest.v2",
        "ragi-knowledge-body-manifest.v3",
        "ragi-knowledge-body-manifest.v4",
    ]
    body_id: str = Field(pattern=BODY_ID_PATTERN)
    version_id: str = Field(pattern=BODY_VERSION_ID_PATTERN)
    source_working_instance_id: str = Field(pattern=BODY_INSTANCE_ID_PATTERN)
    display_name: str = Field(min_length=1, max_length=200)
    created_at: str = Field(min_length=1, max_length=100)
    lineage: KnowledgeBodyLineage
    corpus_generation_id: str | None = Field(default=None, max_length=300)
    wiki_generation_id: str | None = Field(default=None, max_length=300)
    question_graph_generation_id: str | None = Field(default=None, max_length=300)
    document_count: int = Field(default=0, ge=0)
    wiki_entry_count: int = Field(default=0, ge=0)
    total_bytes: int = Field(default=0, ge=0)
    parent_manifest_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    storage_parent_version_id: str | None = Field(
        default=None,
        pattern=BODY_VERSION_ID_PATTERN,
    )
    storage_parent_manifest_digest: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
    )
    root_scheme: KnowledgeBodyRootScheme = KnowledgeBodyRootScheme.canonical_list_v1
    component_roots: KnowledgeBodyComponentRoots
    body_root_digest: str = Field(pattern=SHA256_PATTERN)
    manifest_root_digest: str = Field(pattern=SHA256_PATTERN)
    manifest_digest: str = Field(pattern=SHA256_PATTERN)

    @property
    def digest(self) -> str:
        return self.manifest_digest


@dataclass(frozen=True)
class KnowledgeBodyInventoryDelta:
    """Authenticated file changes between two complete Merkle root sets."""

    files: tuple[KnowledgeBodyFile, ...]
    removed_paths: tuple[str, ...]
    byte_delta: int
    base_component_roots: KnowledgeBodyComponentRoots


class KnowledgeBodyVersionProjectionRecord(_ClosedModel):
    """Compact durable metadata used by saved-topic listings."""

    schema_version: Literal["ragi-knowledge-body-version-projection.v1"] = (
        "ragi-knowledge-body-version-projection.v1"
    )
    body_id: str = Field(pattern=BODY_ID_PATTERN)
    version_id: str = Field(pattern=BODY_VERSION_ID_PATTERN)
    parent_version_id: str | None = Field(default=None, pattern=BODY_VERSION_ID_PATTERN)
    branch_point_version_id: str | None = Field(
        default=None,
        pattern=BODY_VERSION_ID_PATTERN,
    )
    display_name: str = Field(min_length=1, max_length=200)
    published_at: str = Field(min_length=1, max_length=100)
    package_relative_path: str = Field(min_length=1, max_length=2_000)
    manifest_digest: str = Field(pattern=SHA256_PATTERN)
    document_count: int = Field(default=0, ge=0)
    wiki_entry_count: int = Field(default=0, ge=0)
    corpus_generation_id: str | None = Field(default=None, max_length=300)
    wiki_generation_id: str | None = Field(default=None, max_length=300)
    question_graph_generation_id: str | None = Field(default=None, max_length=300)
    total_bytes: int = Field(default=0, ge=0)


class AuthenticatedBodyMaterialization(_ClosedModel):
    """Bind one authenticated private working copy to its switch transaction."""

    schema_version: Literal["ragi-authenticated-body-materialization.v1"] = (
        "ragi-authenticated-body-materialization.v1"
    )
    transaction_id: str = Field(pattern=TRANSACTION_ID_PATTERN)
    staged_relative_path: str = Field(min_length=1, max_length=2_000)
    manifest_digest: str = Field(pattern=SHA256_PATTERN)
    component_roots: KnowledgeBodyComponentRoots
    body_root_digest: str = Field(pattern=SHA256_PATTERN)
    file_count: int = Field(ge=0)
    byte_count: int = Field(ge=0)

    @field_validator("staged_relative_path")
    @classmethod
    def _staging_path_is_confined(cls, value: str) -> str:
        confined = _confined_relative_path(value)
        if not confined.startswith("bodies/.staging/"):
            raise ValueError("materialized body is outside the staging root")
        return confined


class KnowledgeBodyBinding(_ClosedModel):
    body_id: str = Field(pattern=BODY_ID_PATTERN)
    working_instance_id: str = Field(pattern=BODY_INSTANCE_ID_PATTERN)
    base_saved_body_version_id: str | None = Field(
        default=None,
        pattern=BODY_VERSION_ID_PATTERN,
    )
    parent_version_id: str | None = Field(default=None, pattern=BODY_VERSION_ID_PATTERN)
    branch_point_version_id: str | None = Field(
        default=None,
        pattern=BODY_VERSION_ID_PATTERN,
    )
    active_epoch: int = Field(ge=1)
    mutation_sequence: int = Field(ge=0)
    component_roots: KnowledgeBodyComponentRoots


class ActiveKnowledgeBodyPointer(_ClosedModel):
    schema_version: Literal[
        "ragi-active-knowledge-body.v1",
        "ragi-active-knowledge-body.v2",
    ] = "ragi-active-knowledge-body.v1"
    root_scheme: KnowledgeBodyRootScheme = KnowledgeBodyRootScheme.canonical_list_v1
    body_id: str = Field(pattern=BODY_ID_PATTERN)
    working_instance_id: str = Field(pattern=BODY_INSTANCE_ID_PATTERN)
    base_saved_body_version_id: str | None = Field(
        default=None,
        pattern=BODY_VERSION_ID_PATTERN,
    )
    parent_version_id: str | None = Field(default=None, pattern=BODY_VERSION_ID_PATTERN)
    branch_point_version_id: str | None = Field(
        default=None,
        pattern=BODY_VERSION_ID_PATTERN,
    )
    active_epoch: int = Field(ge=1)
    mutation_sequence: int = Field(ge=0)
    body_relative_path: Literal["bodies/active"] = "bodies/active"
    component_roots: KnowledgeBodyComponentRoots
    body_root_digest: str = Field(pattern=SHA256_PATTERN)
    base_manifest_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    activated_at: str = Field(min_length=1, max_length=100)
    pointer_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _pointer_is_authenticated(self) -> ActiveKnowledgeBodyPointer:
        if (self.base_saved_body_version_id is None) != (self.base_manifest_digest is None):
            raise ValueError("active body base version and manifest digest must be paired")
        payload = self.model_dump(mode="json", exclude={"pointer_digest"})
        if self.schema_version == "ragi-active-knowledge-body.v1":
            payload.pop("root_scheme", None)
        if canonical_digest(payload) != self.pointer_digest:
            raise ValueError("active knowledge-body pointer digest is invalid")
        return self

    @property
    def binding(self) -> KnowledgeBodyBinding:
        return KnowledgeBodyBinding(
            body_id=self.body_id,
            working_instance_id=self.working_instance_id,
            base_saved_body_version_id=self.base_saved_body_version_id,
            parent_version_id=self.parent_version_id,
            branch_point_version_id=self.branch_point_version_id,
            active_epoch=self.active_epoch,
            mutation_sequence=self.mutation_sequence,
            component_roots=self.component_roots,
        )


def _active_pointer_payload(pointer: ActiveKnowledgeBodyPointer) -> dict[str, object]:
    payload = pointer.model_dump(mode="json")
    if pointer.schema_version == "ragi-active-knowledge-body.v1":
        payload.pop("root_scheme", None)
    return payload


class ActiveKnowledgeBodyClosureCache(_ClosedModel):
    """Durable trusted inventory bound to one exact active pointer."""

    schema_version: Literal["ragi-active-closure-cache.v1"] = "ragi-active-closure-cache.v1"
    pointer_digest: str = Field(pattern=SHA256_PATTERN)
    body_id: str = Field(pattern=BODY_ID_PATTERN)
    working_instance_id: str = Field(pattern=BODY_INSTANCE_ID_PATTERN)
    active_epoch: int = Field(ge=1)
    mutation_sequence: int = Field(ge=0)
    closure: KnowledgeBodyClosure
    corpus_generation_id: str | None = Field(default=None, max_length=300)
    corpus_documents: tuple[StoredDocument, ...] = ()
    cache_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _cache_is_bound(self) -> ActiveKnowledgeBodyClosureCache:
        expected = canonical_digest(
            {
                "pointer_digest": self.pointer_digest,
                "body_id": self.body_id,
                "working_instance_id": self.working_instance_id,
                "active_epoch": self.active_epoch,
                "mutation_sequence": self.mutation_sequence,
                "closure_root_digest": self.closure.root_digest,
                "corpus_generation_id": self.corpus_generation_id,
                "corpus_documents": [
                    item.model_dump(mode="json") for item in self.corpus_documents
                ],
            }
        )
        if self.cache_digest != expected:
            raise ValueError("active closure cache digest is invalid")
        if (self.corpus_generation_id is None) != (not self.corpus_documents):
            raise ValueError("active closure cache corpus metadata is incomplete")
        return self


class ActiveMerkleInventoryCache(_ClosedModel):
    """Small pointer-bound root record for the partitioned active inventory."""

    schema_version: Literal["ragi-active-merkle-inventory-cache.v1"] = (
        "ragi-active-merkle-inventory-cache.v1"
    )
    pointer_digest: str = Field(pattern=SHA256_PATTERN)
    body_id: str = Field(pattern=BODY_ID_PATTERN)
    working_instance_id: str = Field(pattern=BODY_INSTANCE_ID_PATTERN)
    active_epoch: int = Field(ge=1)
    mutation_sequence: int = Field(ge=0)
    component_roots: KnowledgeBodyComponentRoots
    body_root_digest: str = Field(pattern=SHA256_PATTERN)
    corpus_generation_id: str | None = Field(default=None, max_length=300)
    corpus_documents: tuple[StoredDocument, ...] = ()
    cache_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _cache_is_bound(self) -> ActiveMerkleInventoryCache:
        expected = canonical_digest(self.model_dump(mode="json", exclude={"cache_digest"}))
        if self.cache_digest != expected:
            raise ValueError("active Merkle inventory cache digest is invalid")
        if (self.corpus_generation_id is None) != (not self.corpus_documents):
            raise ValueError("active Merkle inventory corpus metadata is incomplete")
        return self


@dataclass
class _LegacyClosureMigration:
    path: Path
    pointer: ActiveKnowledgeBodyPointer
    corpus_generation_id: str | None = None
    corpus_documents: tuple[StoredDocument, ...] = ()

    def records(self) -> Iterator[InventoryRecord]:
        component_groups = _component_role_groups()
        component_by_role = {
            role: name for name, roles in component_groups.items() for role in roles
        }
        with self.path.open("rb") as source:
            stream = CanonicalJsonStream(source)
            stream.expect(b'{"active_epoch":')
            active_epoch = self._canonical_value(stream, maximum=100)
            stream.expect(b',"body_id":')
            body_id = self._canonical_value(stream, maximum=1_000)
            stream.expect(b',"cache_digest":')
            cache_digest = self._canonical_value(stream, maximum=1_000)
            stream.expect(b',"closure":{"component_roots":')
            roots_raw = stream.value(maximum=10_000)
            component_roots = KnowledgeBodyComponentRoots.model_validate_json(roots_raw)
            if roots_raw != canonical_json_bytes(component_roots).rstrip(b"\n"):
                raise ValueError("legacy closure component roots are not canonical")
            stream.expect(b',"files":[')

            closure_hash = hashlib.sha256()
            closure_hash.update(b'{"component_roots":')
            closure_hash.update(roots_raw)
            closure_hash.update(b',"files":[')
            component_hashes = {name: hashlib.sha256(b"[") for name in component_groups}
            component_first = {name: True for name in component_groups}
            previous_path: str | None = None
            first_file = True
            while stream.peek() != b"]":
                if not first_file:
                    stream.expect(b",")
                    closure_hash.update(b",")
                raw = stream.value(maximum=20_000)
                item = KnowledgeBodyFile.model_validate_json(raw)
                canonical = canonical_json_bytes(item).rstrip(b"\n")
                if raw != canonical:
                    raise ValueError("legacy closure file record is not canonical")
                if previous_path is not None and item.relative_path <= previous_path:
                    raise ValueError("legacy closure file paths are not unique and sorted")
                previous_path = item.relative_path
                closure_hash.update(raw)
                component = component_by_role[item.role]
                if not component_first[component]:
                    component_hashes[component].update(b",")
                component_hashes[component].update(raw)
                component_first[component] = False
                first_file = False
                yield InventoryRecord(
                    relative_path=item.relative_path,
                    component=component,
                    payload=item.model_dump(mode="json"),
                )
            stream.expect(b"]")
            stream.expect(b',"intentional_exclusions":')
            exclusions_raw = stream.value(maximum=10_000_000)
            exclusions_value = json.loads(exclusions_raw)
            if not isinstance(exclusions_value, list):
                raise ValueError("legacy closure exclusions are malformed")
            exclusions = tuple(
                KnowledgeBodyExclusion.model_validate(item) for item in exclusions_value
            )
            if exclusions_raw != canonical_json_bytes(
                [item.model_dump(mode="json") for item in exclusions]
            ).rstrip(b"\n"):
                raise ValueError("legacy closure exclusions are not canonical")
            stream.expect(b',"root_digest":')
            root_digest = self._canonical_value(stream, maximum=1_000)
            if stream.peek() == b",":
                stream.expect(b',"root_scheme":')
                root_scheme = self._canonical_value(stream, maximum=1_000)
                if root_scheme != KnowledgeBodyRootScheme.canonical_list_v1.value:
                    raise ValueError("legacy closure root scheme is unsupported")
            stream.expect(b"}")
            closure_hash.update(b'],"intentional_exclusions":')
            closure_hash.update(exclusions_raw)
            closure_hash.update(b"}\n")
            expected_root = f"sha256:{closure_hash.hexdigest()}"
            if root_digest != expected_root:
                raise ValueError("legacy closure root digest is invalid")
            for name, digest in component_hashes.items():
                digest.update(b"]\n")
                if getattr(component_roots, name) != f"sha256:{digest.hexdigest()}":
                    raise ValueError("legacy closure component root is invalid")

            stream.expect(b',"corpus_documents":')
            documents_raw = stream.value(maximum=10_000_000)
            documents_value = json.loads(documents_raw)
            if not isinstance(documents_value, list):
                raise ValueError("legacy closure corpus documents are malformed")
            documents = tuple(StoredDocument.model_validate(item) for item in documents_value)
            if documents_raw != canonical_json_bytes(
                [item.model_dump(mode="json") for item in documents]
            ).rstrip(b"\n"):
                raise ValueError("legacy closure corpus documents are not canonical")
            stream.expect(b',"corpus_generation_id":')
            generation_id = self._canonical_value(stream, maximum=1_000)
            if generation_id is not None and not isinstance(generation_id, str):
                raise ValueError("legacy closure corpus generation is malformed")
            stream.expect(b',"mutation_sequence":')
            mutation_sequence = self._canonical_value(stream, maximum=100)
            stream.expect(b',"pointer_digest":')
            pointer_digest = self._canonical_value(stream, maximum=1_000)
            stream.expect(b',"schema_version":')
            schema_version = self._canonical_value(stream, maximum=1_000)
            stream.expect(b',"working_instance_id":')
            working_instance_id = self._canonical_value(stream, maximum=1_000)
            stream.expect(b"}\n")
            if stream.peek():
                raise ValueError("legacy closure cache has trailing data")

        digest_payload = {
            "pointer_digest": pointer_digest,
            "body_id": body_id,
            "working_instance_id": working_instance_id,
            "active_epoch": active_epoch,
            "mutation_sequence": mutation_sequence,
            "closure_root_digest": root_digest,
            "corpus_generation_id": generation_id,
            "corpus_documents": [item.model_dump(mode="json") for item in documents],
        }
        if schema_version != "ragi-active-closure-cache.v1":
            raise ValueError("legacy closure cache schema is unsupported")
        if cache_digest != canonical_digest(digest_payload):
            raise ValueError("legacy closure cache digest is invalid")
        if (generation_id is None) != (not documents):
            raise ValueError("legacy closure cache corpus metadata is incomplete")
        if (
            body_id != self.pointer.body_id
            or working_instance_id != self.pointer.working_instance_id
            or active_epoch != self.pointer.active_epoch
            or mutation_sequence != self.pointer.mutation_sequence
            or component_roots != self.pointer.component_roots
            or root_digest != self.pointer.body_root_digest
        ):
            raise ValueError("legacy closure cache differs from its active pointer")
        # Saving a topic can change package-lineage metadata, activation time, and
        # therefore the pointer digest without changing any authenticated body
        # bytes.  The closure remains safe to migrate when its body identity,
        # epoch, mutation sequence, component roots, and complete root still match.
        # ``pointer_digest`` remains covered by ``cache_digest`` above, so a
        # malformed or partially edited legacy cache is still rejected.
        self.corpus_generation_id = generation_id
        self.corpus_documents = documents

    @staticmethod
    def _canonical_value(stream: CanonicalJsonStream, *, maximum: int) -> object:
        raw = stream.value(maximum=maximum)
        value = json.loads(raw)
        if raw != canonical_json_bytes(value).rstrip(b"\n"):
            raise ValueError("legacy closure cache value is not canonical")
        return value


@dataclass(frozen=True)
class _LegacyManifestInventory:
    """Stream and authenticate a legacy saved-package file inventory."""

    path: Path
    metadata: VerifiedKnowledgeBodyManifestMetadata

    def records(self) -> Iterator[InventoryRecord]:
        if self.metadata.root_scheme != KnowledgeBodyRootScheme.canonical_list_v1:
            raise ValueError("legacy manifest inventory requires canonical-list roots")
        groups = _component_role_groups()
        component_by_role = {
            role: name for name, roles in groups.items() for role in roles
        }
        with self.path.open("rb") as source:
            files_marker = b',"files":['
            buffer = source.read(1_048_576)
            while files_marker not in buffer:
                chunk = source.read(1_048_576)
                if not chunk:
                    raise ValueError("legacy manifest has no file inventory")
                buffer += chunk
                if len(buffer) > 2_097_152:
                    raise ValueError("legacy manifest header exceeds its safe limit")
            files_index = buffer.index(files_marker)
            prefix = buffer[: files_index + len(files_marker)]
            cursor = files_index + len(files_marker)
            semantic_hash = hashlib.sha256()
            semantic_hash.update(prefix)

            closure_hash = hashlib.sha256()
            closure_hash.update(b'{"component_roots":')
            closure_hash.update(
                canonical_json_bytes(self.metadata.component_roots).rstrip(b"\n")
            )
            closure_hash.update(b',"files":[')
            component_hashes = {name: hashlib.sha256(b"[") for name in groups}
            component_first = {name: True for name in groups}
            previous_path: str | None = None
            total_bytes = 0
            first_file = True
            separator = b',{"byte_size":'
            inventory_end = b'],"intentional_exclusions":'
            while True:
                separator_index = buffer.find(separator, cursor)
                end_index = (
                    buffer.find(inventory_end, cursor)
                    if separator_index < 0
                    else -1
                )
                while separator_index < 0 and end_index < 0:
                    if cursor:
                        buffer = buffer[cursor:]
                        cursor = 0
                    chunk = source.read(1_048_576)
                    if not chunk:
                        raise ValueError("legacy manifest file inventory is incomplete")
                    buffer += chunk
                    if len(buffer) > 2_097_152:
                        raise ValueError("legacy manifest file record exceeds its safe limit")
                    separator_index = buffer.find(separator)
                    end_index = (
                        buffer.find(inventory_end) if separator_index < 0 else -1
                    )
                is_last = end_index >= 0
                boundary = end_index if is_last else separator_index
                raw = buffer[cursor:boundary]
                cursor = boundary + (len(inventory_end) if is_last else 1)
                if not raw:
                    if first_file and is_last:
                        semantic_hash.update(inventory_end)
                        break
                    raise ValueError("legacy manifest contains an empty file record")
                if not first_file:
                    semantic_hash.update(b",")
                    closure_hash.update(b",")
                semantic_hash.update(raw)
                match = _LEGACY_FILE_RECORD.fullmatch(raw)
                if match is None:
                    raise ValueError("legacy manifest file record is not canonical")
                byte_size = int(match.group(1))
                mode = int(match.group(2))
                relative_path = _confined_relative_path(json.loads(match.group(3)))
                role = KnowledgeBodyFileRole(json.loads(match.group(4)))
                if mode > 0o777:
                    raise ValueError("legacy manifest file mode is invalid")
                if previous_path is not None and relative_path <= previous_path:
                    raise ValueError("legacy manifest file paths are not unique and sorted")
                previous_path = relative_path
                total_bytes += byte_size
                closure_hash.update(raw)
                component = component_by_role[role]
                if not component_first[component]:
                    component_hashes[component].update(b",")
                component_hashes[component].update(raw)
                component_first[component] = False
                first_file = False
                yield InventoryRecord(
                    relative_path=relative_path,
                    component=component,
                    payload={"relative_path": relative_path},
                    encoded_payload=raw,
                )
                if is_last:
                    semantic_hash.update(inventory_end)
                    break

            remainder_prefix = buffer[cursor:]
            maximum_tail_bytes = 10_000_000
            if len(remainder_prefix) > maximum_tail_bytes:
                raise ValueError("legacy manifest tail is malformed")
            remainder = remainder_prefix + source.read(
                maximum_tail_bytes - len(remainder_prefix) + 1
            )
            lineage_marker = b',"lineage":'
            lineage_index = remainder.find(lineage_marker)
            if lineage_index < 0 or len(remainder) > maximum_tail_bytes:
                raise ValueError("legacy manifest tail is malformed")
            exclusions_raw = remainder[:lineage_index]
            tail = remainder[lineage_index:]
            exclusions_value = json.loads(exclusions_raw)
            if not isinstance(exclusions_value, list):
                raise ValueError("legacy manifest exclusions are malformed")
            exclusions = tuple(
                KnowledgeBodyExclusion.model_validate(item) for item in exclusions_value
            )
            if exclusions_raw != canonical_json_bytes(
                [item.model_dump(mode="json") for item in exclusions]
            ).rstrip(b"\n"):
                raise ValueError("legacy manifest exclusions are not canonical")
            closure_hash.update(b'],"intentional_exclusions":')
            closure_hash.update(exclusions_raw)
            closure_hash.update(b"}\n")
            root_marker = b',"root_scheme":'
            schema_marker = b',"schema_version":'
            root_index = tail.find(root_marker)
            schema_index = tail.find(schema_marker)
            if root_index < 0 or schema_index <= root_index or not tail.endswith(b"}\n"):
                raise ValueError("legacy manifest root scheme is malformed")
            root_raw = tail[root_index + len(root_marker) : schema_index]
            if json.loads(root_raw) != KnowledgeBodyRootScheme.canonical_list_v1.value:
                raise ValueError("legacy manifest root scheme is unsupported")
            semantic_hash.update(exclusions_raw)
            semantic_hash.update(tail[:root_index])
            semantic_hash.update(tail[schema_index:])

        observed_components: dict[str, str] = {}
        for name, digest in component_hashes.items():
            digest.update(b"]\n")
            observed_components[name] = f"sha256:{digest.hexdigest()}"
        if (
            KnowledgeBodyComponentRoots.model_validate(observed_components)
            != self.metadata.component_roots
        ):
            raise ValueError("legacy manifest component roots are invalid")
        if f"sha256:{closure_hash.hexdigest()}" != self.metadata.body_root_digest:
            raise ValueError("legacy manifest body root is invalid")
        if total_bytes != self.metadata.total_bytes:
            raise ValueError("legacy manifest total bytes differ from its inventory")
        if f"sha256:{semantic_hash.hexdigest()}" != self.metadata.digest:
            raise ValueError("legacy manifest changed during streaming")


class KnowledgeBodyWorkingState(_ClosedModel):
    binding: KnowledgeBodyBinding
    body_root_digest: str = Field(pattern=SHA256_PATTERN)
    base_component_roots: KnowledgeBodyComponentRoots | None = None

    @property
    def modified(self) -> bool:
        return (
            self.base_component_roots is None
            or self.binding.component_roots != self.base_component_roots
        )


class KnowledgeBodyMaintenanceMode(StrEnum):
    open = "open"
    switching = "switching"
    recovery_required = "recovery_required"


class KnowledgeBodyMaintenanceState(_ClosedModel):
    schema_version: Literal["ragi-knowledge-body-maintenance.v1"] = (
        "ragi-knowledge-body-maintenance.v1"
    )
    mode: KnowledgeBodyMaintenanceMode
    transaction_id: str | None = Field(default=None, pattern=TRANSACTION_ID_PATTERN)
    updated_at: str = Field(min_length=1, max_length=100)
    reason_code: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def _transaction_matches_mode(self) -> KnowledgeBodyMaintenanceState:
        if self.mode == KnowledgeBodyMaintenanceMode.open and self.transaction_id is not None:
            raise ValueError("open maintenance state cannot retain a transaction")
        if self.mode != KnowledgeBodyMaintenanceMode.open and self.transaction_id is None:
            raise ValueError("closed maintenance state requires a transaction")
        return self


class KnowledgeBodyTransactionKind(StrEnum):
    save = "save"
    load = "load"
    new_body = "new_body"
    delete_wiki = "delete_wiki"
    initialization = "initialization"
    discard = "discard"


class KnowledgeBodyTransactionState(StrEnum):
    prepared = "prepared"
    predecessor_moved = "predecessor_moved"
    successor_activated = "successor_activated"
    pointer_committed = "pointer_committed"
    projected = "projected"
    completed = "completed"
    rolled_back = "rolled_back"
    compensated = "compensated"
    recovery_required = "recovery_required"


class KnowledgeBodyFilesystemJournal(_ClosedModel):
    schema_version: Literal["ragi-knowledge-body-journal.v1"] = "ragi-knowledge-body-journal.v1"
    transaction_id: str = Field(pattern=TRANSACTION_ID_PATTERN)
    kind: KnowledgeBodyTransactionKind
    state: KnowledgeBodyTransactionState
    expected_active_epoch: int = Field(ge=0)
    predecessor_pointer: ActiveKnowledgeBodyPointer | None = None
    intended_pointer: ActiveKnowledgeBodyPointer
    predecessor_relative_path: Literal["bodies/active"] = "bodies/active"
    staged_relative_path: str = Field(min_length=1, max_length=2_000)
    recovery_relative_path: str = Field(min_length=1, max_length=2_000)
    updated_at: str = Field(min_length=1, max_length=100)
    journal_digest: str = Field(pattern=SHA256_PATTERN)

    @field_validator("staged_relative_path", "recovery_relative_path")
    @classmethod
    def _journal_paths_are_confined(cls, value: str) -> str:
        return _confined_relative_path(value)

    @model_validator(mode="after")
    def _journal_is_closed(self) -> KnowledgeBodyFilesystemJournal:
        if not self.staged_relative_path.startswith("bodies/.staging/"):
            raise ValueError("journal staging path is outside the body staging root")
        if not self.recovery_relative_path.startswith("state/knowledge-bodies/recovery/"):
            raise ValueError("journal recovery path is outside the recovery root")
        predecessor_epoch = self.predecessor_pointer.active_epoch if self.predecessor_pointer else 0
        if predecessor_epoch != self.expected_active_epoch:
            raise ValueError("journal predecessor epoch differs from its expected epoch")
        if self.intended_pointer.active_epoch != self.expected_active_epoch + 1:
            raise ValueError("journal successor must advance the active epoch exactly once")
        payload = self.model_dump(mode="json", exclude={"journal_digest"})
        payload["predecessor_pointer"] = (
            _active_pointer_payload(self.predecessor_pointer)
            if self.predecessor_pointer is not None
            else None
        )
        payload["intended_pointer"] = _active_pointer_payload(self.intended_pointer)
        if canonical_digest(payload) != self.journal_digest:
            raise ValueError("knowledge-body journal digest is invalid")
        return self


class KnowledgeBodyPackageProjection(_ClosedModel):
    body_id: str = Field(pattern=BODY_ID_PATTERN)
    version_id: str = Field(pattern=BODY_VERSION_ID_PATTERN)
    package_relative_path: str = Field(min_length=1, max_length=2_000)
    manifest_digest: str = Field(pattern=SHA256_PATTERN)
    projected_at: str = Field(min_length=1, max_length=100)

    @field_validator("package_relative_path")
    @classmethod
    def _package_path_is_confined(cls, value: str) -> str:
        return _confined_relative_path(value)


class OperationalBodyRecordBinding(_ClosedModel):
    schema_version: Literal["ragi-operational-body-binding.v1"] = "ragi-operational-body-binding.v1"
    record_kind: str = Field(min_length=1, max_length=100)
    record_id: str = Field(min_length=1, max_length=500)
    legacy_view_only: bool
    binding: KnowledgeBodyBinding | None = None
    bound_at: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _legacy_and_binding_are_exclusive(self) -> OperationalBodyRecordBinding:
        if self.legacy_view_only == (self.binding is not None):
            raise ValueError("legacy body bindings must be view-only and unbound")
        return self


class KnowledgeBodyReadLease(_ClosedModel):
    binding: KnowledgeBodyBinding
    body_root: Path
    pointer_digest: str = Field(pattern=SHA256_PATTERN)


class KnowledgeBodySwitchFault(StrEnum):
    none = "none"
    after_journal = "after_journal"
    after_predecessor_move = "after_predecessor_move"
    after_successor_move = "after_successor_move"
    after_pointer = "after_pointer"


def new_body_id() -> str:
    return f"knowledge-body:{uuid4().hex}"


def new_body_version_id() -> str:
    return f"knowledge-body-version:{uuid4().hex}"


def new_body_instance_id() -> str:
    return f"knowledge-body-instance:{uuid4().hex}"


def new_body_transaction_id() -> str:
    return f"knowledge-body-transaction:{uuid4().hex}"


def make_active_pointer(
    *,
    body_id: str,
    working_instance_id: str,
    active_epoch: int,
    mutation_sequence: int,
    component_roots: KnowledgeBodyComponentRoots,
    body_root_digest: str,
    activated_at: str,
    base_saved_body_version_id: str | None = None,
    parent_version_id: str | None = None,
    branch_point_version_id: str | None = None,
    base_manifest_digest: str | None = None,
    root_scheme: KnowledgeBodyRootScheme = KnowledgeBodyRootScheme.canonical_list_v1,
) -> ActiveKnowledgeBodyPointer:
    payload = {
        "schema_version": (
            "ragi-active-knowledge-body.v2"
            if root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2
            else "ragi-active-knowledge-body.v1"
        ),
        "body_id": body_id,
        "working_instance_id": working_instance_id,
        "base_saved_body_version_id": base_saved_body_version_id,
        "parent_version_id": parent_version_id,
        "branch_point_version_id": branch_point_version_id,
        "active_epoch": active_epoch,
        "mutation_sequence": mutation_sequence,
        "body_relative_path": "bodies/active",
        "component_roots": component_roots.model_dump(mode="json"),
        "body_root_digest": body_root_digest,
        "base_manifest_digest": base_manifest_digest,
        "activated_at": activated_at,
    }
    if root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2:
        payload["root_scheme"] = root_scheme.value
    return ActiveKnowledgeBodyPointer.model_validate(
        {**payload, "pointer_digest": canonical_digest(payload)}
    )


def make_knowledge_body_manifest(
    *,
    body_id: str,
    version_id: str,
    source_working_instance_id: str,
    display_name: str,
    created_at: str,
    lineage: KnowledgeBodyLineage,
    closure: KnowledgeBodyClosure,
    corpus_generation_id: str | None,
    wiki_generation_id: str | None,
    question_graph_generation_id: str | None,
    document_count: int = 0,
    wiki_entry_count: int = 0,
) -> KnowledgeBodyManifest:
    payload = {
        "schema_version": (
            "ragi-knowledge-body-manifest.v2"
            if closure.root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2
            else "ragi-knowledge-body-manifest.v1"
        ),
        "body_id": body_id,
        "version_id": version_id,
        "source_working_instance_id": source_working_instance_id,
        "display_name": display_name,
        "created_at": created_at,
        "lineage": lineage.model_dump(mode="json"),
        "corpus_generation_id": corpus_generation_id,
        "wiki_generation_id": wiki_generation_id,
        "question_graph_generation_id": question_graph_generation_id,
        "document_count": document_count,
        "wiki_entry_count": wiki_entry_count,
        "total_bytes": sum(item.byte_size for item in closure.files),
        "files": [item.model_dump(mode="json") for item in closure.files],
        "intentional_exclusions": [
            item.model_dump(mode="json") for item in closure.intentional_exclusions
        ],
        "component_roots": closure.component_roots.model_dump(mode="json"),
        "body_root_digest": closure.root_digest,
    }
    if closure.root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2:
        payload["root_scheme"] = closure.root_scheme.value
    return KnowledgeBodyManifest.model_validate(
        {**payload, "manifest_root_digest": canonical_digest(payload)}
    )


def make_incremental_knowledge_body_manifest(
    *,
    body_id: str,
    version_id: str,
    source_working_instance_id: str,
    display_name: str,
    created_at: str,
    lineage: KnowledgeBodyLineage,
    parent_manifest_digest: str,
    component_roots: KnowledgeBodyComponentRoots,
    body_root_digest: str,
    files: tuple[KnowledgeBodyFile, ...],
    removed_paths: tuple[str, ...],
    total_bytes: int,
    corpus_generation_id: str | None,
    wiki_generation_id: str | None,
    question_graph_generation_id: str | None,
    document_count: int = 0,
    wiki_entry_count: int = 0,
) -> KnowledgeBodyManifest:
    """Create a compact successor bound to one exact authenticated parent."""

    payload = {
        "schema_version": "ragi-knowledge-body-manifest.v3",
        "body_id": body_id,
        "version_id": version_id,
        "source_working_instance_id": source_working_instance_id,
        "display_name": display_name,
        "created_at": created_at,
        "lineage": lineage.model_dump(mode="json"),
        "corpus_generation_id": corpus_generation_id,
        "wiki_generation_id": wiki_generation_id,
        "question_graph_generation_id": question_graph_generation_id,
        "document_count": document_count,
        "wiki_entry_count": wiki_entry_count,
        "total_bytes": total_bytes,
        "parent_manifest_digest": parent_manifest_digest,
        "root_scheme": KnowledgeBodyRootScheme.merkle_treap_v2.value,
        "files": [item.model_dump(mode="json") for item in files],
        "removed_paths": list(removed_paths),
        "intentional_exclusions": [
            item.model_dump(mode="json") for item in _declared_exclusions()
        ],
        "component_roots": component_roots.model_dump(mode="json"),
        "body_root_digest": body_root_digest,
    }
    return KnowledgeBodyManifest.model_validate(
        {**payload, "manifest_root_digest": canonical_digest(payload)}
    )


def make_compacted_knowledge_body_manifest(
    *,
    body_id: str,
    version_id: str,
    source_working_instance_id: str,
    display_name: str,
    created_at: str,
    lineage: KnowledgeBodyLineage,
    parent_manifest_digest: str,
    storage_parent_version_id: str,
    storage_parent_manifest_digest: str,
    component_roots: KnowledgeBodyComponentRoots,
    body_root_digest: str,
    files: tuple[KnowledgeBodyFile, ...],
    removed_paths: tuple[str, ...],
    total_bytes: int,
    corpus_generation_id: str | None,
    wiki_generation_id: str | None,
    question_graph_generation_id: str | None,
    document_count: int = 0,
    wiki_entry_count: int = 0,
) -> KnowledgeBodyManifest:
    """Create a compact checkpoint with separate logical and storage parents."""

    payload = {
        "schema_version": "ragi-knowledge-body-manifest.v4",
        "body_id": body_id,
        "version_id": version_id,
        "source_working_instance_id": source_working_instance_id,
        "display_name": display_name,
        "created_at": created_at,
        "lineage": lineage.model_dump(mode="json"),
        "corpus_generation_id": corpus_generation_id,
        "wiki_generation_id": wiki_generation_id,
        "question_graph_generation_id": question_graph_generation_id,
        "document_count": document_count,
        "wiki_entry_count": wiki_entry_count,
        "total_bytes": total_bytes,
        "parent_manifest_digest": parent_manifest_digest,
        "storage_parent_version_id": storage_parent_version_id,
        "storage_parent_manifest_digest": storage_parent_manifest_digest,
        "root_scheme": KnowledgeBodyRootScheme.merkle_treap_v2.value,
        "files": [item.model_dump(mode="json") for item in files],
        "removed_paths": list(removed_paths),
        "intentional_exclusions": [
            item.model_dump(mode="json") for item in _declared_exclusions()
        ],
        "component_roots": component_roots.model_dump(mode="json"),
        "body_root_digest": body_root_digest,
    }
    return KnowledgeBodyManifest.model_validate(
        {**payload, "manifest_root_digest": canonical_digest(payload)}
    )


def build_merkle_inventory_delta(
    *,
    inventory_store: MerkleInventoryStore,
    base_component_roots: KnowledgeBodyComponentRoots,
    current_component_roots: KnowledgeBodyComponentRoots,
) -> KnowledgeBodyInventoryDelta:
    """Compare only changed components and retain only their file-level delta."""

    files: list[KnowledgeBodyFile] = []
    removed_paths: list[str] = []
    byte_delta = 0
    for component in _component_role_groups():
        base_root = getattr(base_component_roots, component)
        current_root = getattr(current_component_roots, component)
        if base_root == current_root:
            continue
        for base_item, current_item in inventory_store.iter_differences(
            base_root,
            current_root,
        ):
            if base_item is not None and base_item.component != component:
                raise ValueError("base Merkle record belongs to the wrong component")
            if current_item is not None and current_item.component != component:
                raise ValueError("current Merkle record belongs to the wrong component")
            old = (
                KnowledgeBodyFile.model_validate(base_item.payload)
                if base_item is not None
                else None
            )
            new = (
                KnowledgeBodyFile.model_validate(current_item.payload)
                if current_item is not None
                else None
            )
            if old is not None and new is None:
                removed_paths.append(old.relative_path)
                byte_delta -= old.byte_size
            elif new is not None and old is None:
                files.append(new)
                byte_delta += new.byte_size
            elif old is not None and new is not None:
                files.append(new)
                byte_delta += new.byte_size - old.byte_size
    return KnowledgeBodyInventoryDelta(
        files=tuple(sorted(files, key=lambda item: item.relative_path)),
        removed_paths=tuple(sorted(removed_paths)),
        byte_delta=byte_delta,
        base_component_roots=base_component_roots,
    )


def build_legacy_manifest_inventory_delta(
    *,
    inventory_store: MerkleInventoryStore,
    manifest_path: Path,
    base_manifest: VerifiedKnowledgeBodyManifestMetadata,
    current_component_roots: KnowledgeBodyComponentRoots,
) -> KnowledgeBodyInventoryDelta:
    """Bridge one verified canonical-list package to a compact Merkle save."""

    legacy = _LegacyManifestInventory(manifest_path, base_manifest)
    base_roots = KnowledgeBodyComponentRoots.model_validate(
        inventory_store.build_roots_streaming(
            legacy.records(),
            components=_component_role_groups(),
        )
    )
    return build_merkle_inventory_delta(
        inventory_store=inventory_store,
        base_component_roots=base_roots,
        current_component_roots=current_component_roots,
    )


def build_active_body_closure(
    body_root: Path,
    *,
    document_store: DocumentLibraryStore | None = None,
    root_scheme: KnowledgeBodyRootScheme = KnowledgeBodyRootScheme.canonical_list_v1,
) -> KnowledgeBodyClosure:
    """Build the exact closure reachable from the active component pointers."""

    return _build_body_closure(
        body_root,
        include_corpus=True,
        include_wiki=True,
        validate_complete=True,
        document_store=document_store,
        root_scheme=root_scheme,
    )


def reproject_knowledge_body_closure(
    closure: KnowledgeBodyClosure,
    *,
    root_scheme: KnowledgeBodyRootScheme,
) -> KnowledgeBodyClosure:
    """Recompute roots for an authenticated file inventory without rereading files."""

    component_roots = _component_roots(closure.files, root_scheme=root_scheme)
    return _closure_from_parts(
        closure.files,
        closure.intentional_exclusions,
        component_roots,
        root_scheme=root_scheme,
    )


def build_fresh_only_body_closure(body_root: Path) -> KnowledgeBodyClosure:
    """Authenticate corpus and retrieval state while treating Wiki state as unavailable."""

    return _build_body_closure(
        body_root,
        include_corpus=True,
        include_wiki=False,
        validate_complete=True,
    )


def build_incremental_active_body_closure(
    body_root: Path,
    *,
    base_manifest: KnowledgeBodyManifest,
    expected_component_roots: KnowledgeBodyComponentRoots,
    expected_root_digest: str,
    root_scheme: KnowledgeBodyRootScheme = KnowledgeBodyRootScheme.canonical_list_v1,
) -> KnowledgeBodyClosure:
    """Reuse unchanged heavy inventories and authenticate only mutable Wiki components."""

    heavy_components_unchanged = all(
        getattr(base_manifest.component_roots, name) == getattr(expected_component_roots, name)
        for name in ("corpus", "sources", "retrieval_artifacts")
    )
    if not heavy_components_unchanged:
        return build_active_body_closure(body_root, root_scheme=root_scheme)
    light = _build_body_closure(
        body_root,
        include_corpus=False,
        include_wiki=True,
        validate_complete=False,
        root_scheme=root_scheme,
    )
    light_roles = {
        KnowledgeBodyFileRole.wiki_pointer,
        KnowledgeBodyFileRole.wiki_generation,
        KnowledgeBodyFileRole.wiki_revision,
        KnowledgeBodyFileRole.wiki_receipt,
        KnowledgeBodyFileRole.graph_pointer,
        KnowledgeBodyFileRole.graph_generation,
        KnowledgeBodyFileRole.sealed_audit,
    }
    files = tuple(
        sorted(
            (
                *(item for item in base_manifest.files if item.role not in light_roles),
                *light.files,
            ),
            key=lambda item: item.relative_path,
        )
    )
    closure = _closure_from_parts(
        files,
        _declared_exclusions(),
        _component_roots(files, root_scheme=root_scheme),
        root_scheme=root_scheme,
    )
    if (
        closure.component_roots != expected_component_roots
        or closure.root_digest != expected_root_digest
    ):
        return build_active_body_closure(body_root, root_scheme=root_scheme)
    return closure


def build_incremental_document_append_closure(
    body_root: Path,
    *,
    base_closure: KnowledgeBodyClosure,
    document_store: DocumentLibraryStore,
    base_generation_id: str | None = None,
    base_documents: tuple[StoredDocument, ...] = (),
) -> KnowledgeBodyClosure:
    """Authenticate append-only corpus growth while reusing the trusted file inventory."""

    root = _safe_root(body_root)
    if document_store.root.resolve() != root:
        raise ValueError("document store belongs to another knowledge body")
    current = document_store.active_generation_metadata()
    if current is None:
        raise ValueError("an incremental document append requires an active corpus")
    prior_generation_files = tuple(
        item for item in base_closure.files if item.role == KnowledgeBodyFileRole.corpus_generation
    )
    if len(prior_generation_files) > 1:
        raise ValueError("prior closure contains an ambiguous corpus generation")
    if base_generation_id is not None:
        expected_path = document_store._snapshot_path(base_generation_id).relative_to(root)
        if (
            len(prior_generation_files) != 1
            or prior_generation_files[0].relative_path != expected_path.as_posix()
        ):
            raise ValueError("prior corpus metadata differs from the trusted closure")
        prior_documents = {item.document_id: item for item in base_documents}
        current_documents = {item.document_id: item for item in current.documents}
        added_document_ids = set(current_documents) - set(prior_documents)
        if not added_document_ids or any(
            current_documents.get(document_id) != document
            for document_id, document in prior_documents.items()
        ):
            raise ValueError("corpus change is not append-only document growth")
        prior_artifact_directories = {item.artifact_directory for item in base_documents}
        added_artifact_directories = {
            current_documents[document_id].artifact_directory for document_id in added_document_ids
        }
        if (
            len(added_artifact_directories) != len(added_document_ids)
            or added_artifact_directories & prior_artifact_directories
        ):
            raise ValueError("appended documents reuse an artifact directory")
    elif prior_generation_files or base_documents:
        raise ValueError("prior corpus documents lack a generation binding")
    elif len(current.documents) != 1:
        raise ValueError("first incremental corpus mutation must add exactly one document")
    trusted = {item.relative_path: item for item in base_closure.files}
    return _build_body_closure(
        root,
        include_corpus=True,
        include_wiki=True,
        validate_complete=False,
        document_store=document_store,
        trusted_files=trusted,
        reusable_tree_roles=frozenset(
            {
                KnowledgeBodyFileRole.document_artifact,
                KnowledgeBodyFileRole.source_original,
                KnowledgeBodyFileRole.hierarchical_document,
            }
        ),
        force_reinventory=frozenset({"corpus/ACTIVE.json"}),
    )


def build_incremental_document_append_roots(
    body_root: Path,
    *,
    base_component_roots: KnowledgeBodyComponentRoots,
    document_store: DocumentLibraryStore,
    base_generation_id: str | None,
    base_documents: tuple[StoredDocument, ...],
    inventory_store: MerkleInventoryStore,
) -> KnowledgeBodyComponentRoots:
    """Authenticate only files added, replaced, or retired by document growth."""

    root = _safe_root(body_root)
    if document_store.root.resolve() != root:
        raise ValueError("document store belongs to another knowledge body")
    current = document_store.active_generation_metadata()
    if current is None:
        raise ValueError("an incremental document append requires an active corpus")
    prior_documents = {item.document_id: item for item in base_documents}
    current_documents = {item.document_id: item for item in current.documents}
    added_ids = set(current_documents) - set(prior_documents)
    if not added_ids or any(
        current_documents.get(document_id) != document
        for document_id, document in prior_documents.items()
    ):
        raise ValueError("corpus change is not append-only document growth")
    if base_generation_id is None and base_documents:
        raise ValueError("prior corpus documents lack a generation binding")

    upserts: list[InventoryRecord] = []
    removals: list[tuple[str, str]] = []
    remove_prefixes: list[tuple[str, str]] = []

    def add(path: Path, role: KnowledgeBodyFileRole) -> None:
        item = _inventory_file(root, _safe_regular_relative(root, path), role)
        upserts.append(_merkle_inventory_record(item))

    def add_tree(path: Path, role: KnowledgeBodyFileRole) -> None:
        if not path.exists() or path.is_symlink() or not path.is_dir():
            raise ValueError("incremental body dependency directory is unsafe")
        for child in sorted(path.rglob("*"), key=lambda item: item.as_posix()):
            if child.is_symlink():
                raise ValueError("incremental body closure cannot contain symbolic links")
            if child.is_file():
                add(child, role)
            elif not child.is_dir():
                raise ValueError("incremental body closure cannot contain special files")

    add(root / "corpus" / "ACTIVE.json", KnowledgeBodyFileRole.corpus_pointer)
    base_generation_path = (
        document_store._snapshot_path(base_generation_id)
        if base_generation_id is not None
        else None
    )
    for generation_path in document_store.corpus_generation_chain(current.generation.generation_id):
        if base_generation_path is not None and generation_path == base_generation_path:
            break
        add(generation_path, KnowledgeBodyFileRole.corpus_generation)
    if base_generation_id is not None:
        for base in (
            root / "indexes" / "learned-dense",
            root / "indexes" / "internal-references",
        ):
            if not base.exists():
                continue
            for manifest_path in base.rglob("manifest.json"):
                if _read_json_object(manifest_path).get("generation_id") == base_generation_id:
                    prefix = manifest_path.parent.relative_to(root).as_posix().rstrip("/") + "/"
                    remove_prefixes.append(("retrieval_artifacts", prefix))

    for document_id in sorted(added_ids):
        document = current_documents[document_id]
        add_tree(
            root / document.artifact_directory,
            KnowledgeBodyFileRole.document_artifact,
        )
        add_tree(
            root
            / "filestore"
            / "originals"
            / "accepted"
            / document.raw_digest.removeprefix("sha256:"),
            KnowledgeBodyFileRole.source_original,
        )
    for reference in current.paragraph_artifacts:
        if reference.document_id not in added_ids:
            continue
        add(root / reference.structure_relative_path, KnowledgeBodyFileRole.paragraph_artifact)
        add(root / reference.bundle_relative_path, KnowledgeBodyFileRole.paragraph_artifact)

    for citation_manifest_path, citation_manifest in document_store.citation_projection_chain(
        current.generation.generation_id
    ):
        if citation_manifest.generation_id == base_generation_id:
            break
        add(citation_manifest_path, KnowledgeBodyFileRole.citation_projection)
        add(
            root / citation_manifest.projection_relative_path,
            KnowledgeBodyFileRole.citation_projection,
        )
    receipt_root = root / "receipts" / "ingestion"
    if receipt_root.exists():
        for receipt_path in sorted(receipt_root.glob("*.json")):
            receipt = IngestReceipt.model_validate_json(receipt_path.read_bytes())
            if receipt.document_id in added_ids:
                add(receipt_path, KnowledgeBodyFileRole.ingestion_receipt)
    migration_root = root / "receipts" / "paragraph-migrations"
    if migration_root.exists():
        for receipt_path in sorted(migration_root.glob("*.json")):
            if current.generation.generation_id in _all_string_values(
                _read_json_object(receipt_path)
            ):
                add(receipt_path, KnowledgeBodyFileRole.migration_receipt)
    selected: dict[str, KnowledgeBodyFileRole] = {}

    def include_tree(path: Path, role: KnowledgeBodyFileRole) -> None:
        add_tree(path, role)

    _include_generation_bound_indexes(
        root,
        current.generation.generation_id,
        selected,
        include_tree,
    )
    roots = inventory_store.apply(
        base_component_roots.model_dump(mode="python"),
        upserts=upserts,
        removals=removals,
        remove_prefixes=remove_prefixes,
    )
    return KnowledgeBodyComponentRoots.model_validate(roots)


def build_incremental_component_roots(
    body_root: Path,
    *,
    base_component_roots: KnowledgeBodyComponentRoots,
    components: frozenset[str],
    inventory_store: MerkleInventoryStore,
) -> KnowledgeBodyComponentRoots:
    """Reauthenticate mutable local components without reading the document corpus."""

    supported = frozenset({"wiki", "question_graph", "sealed_provenance"})
    if not components or not components <= supported:
        raise ValueError("incremental component refresh contains an unsupported component")
    light = _build_body_closure(
        body_root,
        include_corpus=False,
        include_wiki=True,
        validate_complete=False,
        root_scheme=KnowledgeBodyRootScheme.merkle_treap_v2,
    )
    roles = _component_role_groups()
    selected_roles = frozenset(
        role for component in components for role in roles[component]
    )
    records = tuple(
        _merkle_inventory_record(item)
        for item in light.files
        if item.role in selected_roles
    )

    def apply_delta() -> dict[str, str]:
        return inventory_store.apply(
            base_component_roots.model_dump(mode="python"),
            remove_prefixes=((component, "") for component in sorted(components)),
            upserts=records,
        )

    try:
        roots = apply_delta()
    except MerkleInventoryNodeMissingError as missing:
        recovered = inventory_store.build_roots(
            records,
            components=sorted(components),
        )
        if any(
            recovered[component] != getattr(base_component_roots, component)
            for component in components
        ):
            raise ValueError(
                "missing Merkle predecessor cannot be reconstructed from active component files"
            ) from missing
        roots = apply_delta()
    return KnowledgeBodyComponentRoots.model_validate(roots)


def _build_body_closure(
    body_root: Path,
    *,
    include_corpus: bool,
    include_wiki: bool,
    validate_complete: bool,
    document_store: DocumentLibraryStore | None = None,
    trusted_files: Mapping[str, KnowledgeBodyFile] | None = None,
    reusable_tree_roles: frozenset[KnowledgeBodyFileRole] = frozenset(),
    force_reinventory: frozenset[str] = frozenset(),
    force_reinventory_roles: frozenset[KnowledgeBodyFileRole] = frozenset(),
    root_scheme: KnowledgeBodyRootScheme = KnowledgeBodyRootScheme.canonical_list_v1,
) -> KnowledgeBodyClosure:

    root = _safe_root(body_root)
    selected: dict[str, KnowledgeBodyFileRole] = {}
    trusted = dict(trusted_files or {})
    trusted_paths_by_role: dict[KnowledgeBodyFileRole, tuple[str, ...]] = {}
    for role in reusable_tree_roles:
        entries = tuple(
            sorted(
                (item for item in trusted.values() if item.role == role),
                key=lambda item: item.relative_path,
            )
        )
        trusted_paths_by_role[role] = tuple(item.relative_path for item in entries)

    def include(path: Path, role: KnowledgeBodyFileRole) -> None:
        relative = _safe_regular_relative(root, path)
        previous = selected.get(relative)
        if previous is not None and previous != role:
            raise ValueError(f"body file has conflicting roles: {relative}")
        selected[relative] = role

    def include_tree(path: Path, role: KnowledgeBodyFileRole) -> None:
        if role in reusable_tree_roles:
            prefix = _confined_relative_path(path.relative_to(root).as_posix()).rstrip("/") + "/"
            paths = trusted_paths_by_role.get(role, ())
            start = bisect_left(paths, prefix)
            reused = False
            for index in range(start, len(paths)):
                if not paths[index].startswith(prefix):
                    break
                cached_relative = paths[index]
                previous = selected.get(cached_relative)
                if previous is not None and previous != role:
                    raise ValueError(f"body file has conflicting roles: {cached_relative}")
                selected[cached_relative] = role
                reused = True
            if reused:
                return
        if not path.exists():
            raise ValueError(f"required body directory is missing: {path.relative_to(root)}")
        if path.is_symlink() or not path.is_dir():
            raise ValueError("body dependency directory is unsafe")
        for child in sorted(path.rglob("*"), key=lambda item: item.as_posix()):
            if child.is_symlink():
                raise ValueError("knowledge-body closure cannot contain symbolic links")
            if child.is_file():
                include(child, role)
            elif not child.is_dir():
                raise ValueError("knowledge-body closure cannot contain special files")

    corpus_generation_id: str | None = None
    corpus_pointer = root / "corpus" / "ACTIVE.json"
    snapshot: CorpusSnapshot | None = None
    if include_corpus and (corpus_pointer.exists() or corpus_pointer.is_symlink()):
        include(corpus_pointer, KnowledgeBodyFileRole.corpus_pointer)
        if document_store is not None and document_store.root.resolve() != root:
            raise ValueError("document store belongs to another knowledge body")
        library = document_store or DocumentLibraryStore(root)
        snapshot = library.active_snapshot()
        if snapshot is None:
            raise ValueError("active corpus pointer did not resolve to a snapshot")
        corpus_generation_id = snapshot.generation.generation_id
        for generation_path in library.corpus_generation_chain(corpus_generation_id):
            include(generation_path, KnowledgeBodyFileRole.corpus_generation)
        selected_document_ids = {item.document_id for item in snapshot.documents}
        selected_raw_digests = {item.raw_digest for item in snapshot.documents}
        for document in snapshot.documents:
            include_tree(
                root / document.artifact_directory,
                KnowledgeBodyFileRole.document_artifact,
            )
            accepted = (
                root
                / "filestore"
                / "originals"
                / "accepted"
                / document.raw_digest.removeprefix("sha256:")
            )
            include_tree(accepted, KnowledgeBodyFileRole.source_original)
        for reference in snapshot.paragraph_artifacts:
            include(
                root / reference.structure_relative_path,
                KnowledgeBodyFileRole.paragraph_artifact,
            )
            include(
                root / reference.bundle_relative_path,
                KnowledgeBodyFileRole.paragraph_artifact,
            )
        for citation_manifest_path, citation_manifest in library.citation_projection_chain(
            corpus_generation_id
        ):
            include(citation_manifest_path, KnowledgeBodyFileRole.citation_projection)
            include(
                root / citation_manifest.projection_relative_path,
                KnowledgeBodyFileRole.citation_projection,
            )
        receipt_root = root / "receipts" / "ingestion"
        if receipt_root.exists():
            for receipt_path in sorted(receipt_root.glob("*.json")):
                receipt = IngestReceipt.model_validate_json(receipt_path.read_bytes())
                if (
                    receipt.document_id in selected_document_ids
                    and receipt.raw_digest in selected_raw_digests
                ):
                    include(receipt_path, KnowledgeBodyFileRole.ingestion_receipt)
        migration_root = root / "receipts" / "paragraph-migrations"
        if migration_root.exists():
            for receipt_path in sorted(migration_root.glob("*.json")):
                payload = _read_json_object(receipt_path)
                if corpus_generation_id in _all_string_values(payload):
                    include(receipt_path, KnowledgeBodyFileRole.migration_receipt)
        from super_rag.library.marker_associations import (
            association_input_paths,
            load_reviewed_table_associations,
        )

        load_reviewed_table_associations(library)
        for association_path in association_input_paths(library):
            include(association_path, KnowledgeBodyFileRole.internal_reference)
        _include_generation_bound_indexes(
            root,
            corpus_generation_id,
            selected,
            include_tree,
        )
        hierarchical_root = root / "derived" / "hierarchical-document-reading"
        for retained_root in (
            hierarchical_root / "context-inventories",
            hierarchical_root / "source-scope-checkpoints",
        ):
            if retained_root.exists():
                include_tree(
                    retained_root,
                    KnowledgeBodyFileRole.hierarchical_document,
                )

    wiki_pointer = root / "wiki-state" / "wiki" / "ACTIVE.json"
    if include_wiki and (wiki_pointer.exists() or wiki_pointer.is_symlink()):
        include(wiki_pointer, KnowledgeBodyFileRole.wiki_pointer)
        wiki = WikiStore(root / "wiki-state" / "wiki")
        wiki_generation_id = wiki.active_generation_id()
        if wiki_generation_id is None:
            raise ValueError("active Wiki pointer did not resolve to a generation")
        manifest = wiki.load_manifest(wiki_generation_id)
        include_tree(
            wiki._generation_path(wiki_generation_id),
            KnowledgeBodyFileRole.wiki_generation,
        )
        revision_ids = sorted(
            {
                revision_id
                for history in manifest.entry_revision_history.values()
                for revision_id in history
            }
        )
        for revision_id in revision_ids:
            revision_path = wiki.revision_path(revision_id)
            include(revision_path, KnowledgeBodyFileRole.wiki_revision)
            revision = wiki.load_revision(revision_id)
            if revision.sealed_audit_relative_path is None:
                raise ValueError("active Wiki revision lacks sealed body provenance")
            audit_path = root / revision.sealed_audit_relative_path
            include(audit_path, KnowledgeBodyFileRole.sealed_audit)
            sealed_audit = WikiSealedAuditRecord.model_validate_json(
                _safe_read_bytes(audit_path, maximum=100_000_000)
            )
            if (
                sealed_audit.revision_id != revision.revision_id
                or sealed_audit.audit_report_id != revision.audit_report_id
                or sealed_audit.originating_request_id != revision.originating_request_id
                or sealed_audit.corpus_generation_id != revision.corpus_generation_id
                or sealed_audit.corpus_manifest_digest != revision.corpus_manifest_digest
                or sealed_audit.disclosure_decision_id != revision.disclosure_decision_id
                or sealed_audit.citation_bindings != revision.citation_bindings
                or sealed_audit.knowledge_body_provenance != revision.knowledge_body_provenance
            ):
                raise ValueError("sealed Wiki audit differs from its active revision")
        pointer_payload = _read_json_object(wiki_pointer)
        transaction_id = pointer_payload.get("transaction_id")
        if isinstance(transaction_id, str):
            wiki_receipt_path = wiki.receipt_path(transaction_id)
            include(wiki_receipt_path, KnowledgeBodyFileRole.wiki_receipt)

    graph_pointer = root / "wiki-state" / "question-routing" / "ACTIVE.json"
    if include_wiki and (graph_pointer.exists() or graph_pointer.is_symlink()):
        include(graph_pointer, KnowledgeBodyFileRole.graph_pointer)
        graph = QuestionGraphStore(root / "wiki-state" / "question-routing")
        graph_generation_id = graph.active_generation_id()
        if graph_generation_id is None:
            raise ValueError("active graph pointer did not resolve to a generation")
        include(
            graph._snapshot_path(graph_generation_id),
            KnowledgeBodyFileRole.graph_generation,
        )

    files = tuple(
        trusted[relative]
        if (
            relative in trusted
            and trusted[relative].role == selected[relative]
            and relative not in force_reinventory
            and selected[relative] not in force_reinventory_roles
        )
        else _inventory_file(root, relative, selected[relative])
        for relative in sorted(selected)
    )
    exclusions = _declared_exclusions()
    if not include_wiki:
        exclusions = tuple(
            sorted(
                (
                    *exclusions,
                    KnowledgeBodyExclusion(
                        relative_path="wiki-state/**",
                        reason=KnowledgeBodyExclusionReason.unsupported_memory,
                    ),
                ),
                key=lambda item: item.relative_path,
            )
        )
    if not validate_complete:
        return _closure_from_parts(
            files,
            exclusions,
            _component_roots(files, root_scheme=root_scheme),
            root_scheme=root_scheme,
        )
    all_paths = sorted(root.rglob("*"), key=lambda item: item.as_posix())
    casefolded: dict[str, str] = {}
    for path in all_paths:
        relative = path.relative_to(root).as_posix()
        previous = casefolded.setdefault(relative.casefold(), relative)
        if previous != relative:
            raise ValueError("knowledge-body storage contains case-colliding paths")
    for path in all_paths:
        if path.is_symlink():
            raise ValueError("knowledge-body storage cannot contain symbolic links")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("knowledge-body storage cannot contain special files")
        relative = path.relative_to(root).as_posix()
        if relative in selected:
            continue
        if not include_wiki and PurePosixPath(relative).parts[:1] == ("wiki-state",):
            continue
        reason = _exclusion_reason(relative)
        if reason is None:
            raise ValueError(f"unclassified extra file in knowledge body: {relative}")
    return _closure_from_parts(
        files,
        exclusions,
        _component_roots(files, root_scheme=root_scheme),
        root_scheme=root_scheme,
    )


class KnowledgeBodyStore:
    """Own the stable operational authority around the swappable active body."""

    def __init__(
        self,
        application_root: Path,
        *,
        saved_body_root: Path | None = None,
    ) -> None:
        self.root = _safe_root(application_root, require_exists=False)
        self.bodies_root = self.root / "bodies"
        self.active_body_root = self.bodies_root / "active"
        self.body_staging_root = self.bodies_root / ".staging"
        self.state_root = self.root / "state" / "knowledge-bodies"
        self.journal_root = self.state_root / "journals"
        self.recovery_root = self.state_root / "recovery"
        self.saved_body_root = _safe_root(
            saved_body_root or (self.root / "saved-bodies"),
            require_exists=False,
        )
        if (
            self.saved_body_root == self.root
            or self.saved_body_root.is_relative_to(self.bodies_root)
            or self.saved_body_root.is_relative_to(self.state_root)
        ):
            raise ValueError("saved-body store must be outside active and operational body state")
        self.package_root = self.saved_body_root / "packages"
        self.package_staging_root = self.package_root / ".staging"
        self.active_pointer_path = self.root / "ACTIVE_BODY.json"
        self.active_closure_cache_path = self.state_root / "ACTIVE_CLOSURE_CACHE.json"
        self.active_merkle_cache_path = self.state_root / "ACTIVE_MERKLE_INVENTORY.json"
        self.merkle_inventory_path = self.state_root / "MERKLE_INVENTORY.sqlite3"
        self.maintenance_path = self.state_root / "MAINTENANCE.json"
        self.access_lock_path = self.state_root / "body-access.lock"
        self.global_mutation_lock_path = self.state_root / "global-mutation.lock"

    def initialize_operational(self) -> None:
        for path in (
            self.bodies_root,
            self.body_staging_root,
            self.state_root,
            self.journal_root,
            self.recovery_root,
            self.package_root,
            self.package_staging_root,
        ):
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
            if path.is_symlink() or not path.is_dir():
                raise ValueError("knowledge-body operational path is unsafe")

    def read_active_pointer(self) -> ActiveKnowledgeBodyPointer | None:
        if not self.active_pointer_path.exists():
            if self.active_pointer_path.is_symlink():
                raise ValueError("active body pointer cannot be a symbolic link")
            return None
        return ActiveKnowledgeBodyPointer.model_validate_json(
            _safe_read_bytes(self.active_pointer_path, maximum=1_000_000)
        )

    def read_active_closure_cache_record(
        self,
        pointer: ActiveKnowledgeBodyPointer,
    ) -> ActiveKnowledgeBodyClosureCache | None:
        """Read a trusted inventory only when it is bound to the exact active pointer."""

        path = self.active_closure_cache_path
        try:
            if not path.exists() or path.is_symlink() or not path.is_file():
                return None
            cached = ActiveKnowledgeBodyClosureCache.model_validate_json(
                _safe_read_bytes(path, maximum=1_000_000_000)
            )
        except (OSError, ValueError):
            return None
        if (
            cached.pointer_digest != pointer.pointer_digest
            or cached.body_id != pointer.body_id
            or cached.working_instance_id != pointer.working_instance_id
            or cached.active_epoch != pointer.active_epoch
            or cached.mutation_sequence != pointer.mutation_sequence
            or cached.closure.component_roots != pointer.component_roots
            or cached.closure.root_digest != pointer.body_root_digest
        ):
            return None
        return cached

    def read_active_closure_cache(
        self,
        pointer: ActiveKnowledgeBodyPointer,
    ) -> KnowledgeBodyClosure | None:
        cached = self.read_active_closure_cache_record(pointer)
        return cached.closure if cached is not None else None

    def cache_active_closure(
        self,
        pointer: ActiveKnowledgeBodyPointer,
        closure: KnowledgeBodyClosure,
        *,
        document_store: DocumentLibraryStore | None = None,
    ) -> None:
        """Persist a closure that has already been authenticated for this pointer."""

        if (
            closure.component_roots != pointer.component_roots
            or closure.root_digest != pointer.body_root_digest
        ):
            raise ValueError("active closure cache differs from its pointer")
        generation_files = tuple(
            item for item in closure.files if item.role == KnowledgeBodyFileRole.corpus_generation
        )
        corpus_generation_id: str | None = None
        corpus_documents: tuple[StoredDocument, ...] = ()
        if generation_files:
            library = document_store or DocumentLibraryStore(self.active_body_root)
            snapshot = library.active_snapshot()
            if snapshot is None:
                raise ValueError("active closure corpus metadata is unavailable")
            expected_path = library._snapshot_path(snapshot.generation.generation_id).relative_to(
                self.active_body_root
            )
            if expected_path.as_posix() not in {item.relative_path for item in generation_files}:
                raise ValueError("active closure differs from the active corpus generation")
            corpus_generation_id = snapshot.generation.generation_id
            corpus_documents = snapshot.documents
        digest_payload = {
            "pointer_digest": pointer.pointer_digest,
            "body_id": pointer.body_id,
            "working_instance_id": pointer.working_instance_id,
            "active_epoch": pointer.active_epoch,
            "mutation_sequence": pointer.mutation_sequence,
            "closure_root_digest": closure.root_digest,
            "corpus_generation_id": corpus_generation_id,
            "corpus_documents": [item.model_dump(mode="json") for item in corpus_documents],
        }
        cached = ActiveKnowledgeBodyClosureCache(
            pointer_digest=pointer.pointer_digest,
            body_id=pointer.body_id,
            working_instance_id=pointer.working_instance_id,
            active_epoch=pointer.active_epoch,
            mutation_sequence=pointer.mutation_sequence,
            closure=closure,
            corpus_generation_id=corpus_generation_id,
            corpus_documents=corpus_documents,
            cache_digest=canonical_digest(digest_payload),
        )
        _atomic_replace_file(
            self.active_closure_cache_path,
            canonical_json_bytes(cached),
            mode=0o600,
        )

    def read_active_merkle_cache(
        self,
        pointer: ActiveKnowledgeBodyPointer,
    ) -> ActiveMerkleInventoryCache | None:
        if pointer.root_scheme != KnowledgeBodyRootScheme.merkle_treap_v2:
            return None
        try:
            path = self.active_merkle_cache_path
            if not path.exists() or path.is_symlink() or not path.is_file():
                return None
            cached = ActiveMerkleInventoryCache.model_validate_json(
                _safe_read_bytes(path, maximum=10_000_000)
            )
        except (OSError, ValueError):
            return None
        if (
            cached.pointer_digest != pointer.pointer_digest
            or cached.body_id != pointer.body_id
            or cached.working_instance_id != pointer.working_instance_id
            or cached.active_epoch != pointer.active_epoch
            or cached.mutation_sequence != pointer.mutation_sequence
            or cached.component_roots != pointer.component_roots
            or cached.body_root_digest != pointer.body_root_digest
        ):
            return None
        return cached

    def _write_active_merkle_cache(
        self,
        pointer: ActiveKnowledgeBodyPointer,
        *,
        corpus_generation_id: str | None,
        corpus_documents: tuple[StoredDocument, ...],
    ) -> ActiveMerkleInventoryCache:
        payload = {
            "schema_version": "ragi-active-merkle-inventory-cache.v1",
            "pointer_digest": pointer.pointer_digest,
            "body_id": pointer.body_id,
            "working_instance_id": pointer.working_instance_id,
            "active_epoch": pointer.active_epoch,
            "mutation_sequence": pointer.mutation_sequence,
            "component_roots": pointer.component_roots.model_dump(mode="json"),
            "body_root_digest": pointer.body_root_digest,
            "corpus_generation_id": corpus_generation_id,
            "corpus_documents": [item.model_dump(mode="json") for item in corpus_documents],
        }
        cached = ActiveMerkleInventoryCache.model_validate(
            {**payload, "cache_digest": canonical_digest(payload)}
        )
        _atomic_replace_file(
            self.active_merkle_cache_path,
            canonical_json_bytes(cached),
            mode=0o600,
        )
        return cached

    def _seed_merkle_inventory(
        self,
        closure: KnowledgeBodyClosure,
    ) -> KnowledgeBodyComponentRoots:
        groups = _component_role_groups()
        component_by_role = {role: name for name, roles in groups.items() for role in roles}
        roots = MerkleInventoryStore(self.merkle_inventory_path).build_roots(
            (
                InventoryRecord(
                    relative_path=item.relative_path,
                    component=component_by_role[item.role],
                    payload=item.model_dump(mode="json"),
                )
                for item in closure.files
            ),
            components=groups,
        )
        return KnowledgeBodyComponentRoots.model_validate(roots)

    def _migrate_legacy_closure_inventory(
        self,
        pointer: ActiveKnowledgeBodyPointer,
    ) -> tuple[KnowledgeBodyComponentRoots, str | None, tuple[StoredDocument, ...]]:
        path = self.active_closure_cache_path
        if not path.exists() or path.is_symlink() or not path.is_file():
            raise ValueError("trusted legacy closure cache is unavailable")
        migration = _LegacyClosureMigration(path=path, pointer=pointer)
        roots = MerkleInventoryStore(self.merkle_inventory_path).build_roots_streaming(
            migration.records(),
            components=_component_role_groups(),
        )
        return (
            KnowledgeBodyComponentRoots.model_validate(roots),
            migration.corpus_generation_id,
            migration.corpus_documents,
        )

    def bootstrap_active_pointer(self, pointer: ActiveKnowledgeBodyPointer) -> None:
        """Install only the first epoch for an already prepared empty or authenticated body."""

        self.initialize_operational()
        if pointer.active_epoch != 1:
            raise ValueError("the first active knowledge-body pointer must use epoch one")
        with self.exclusive_body_transaction(actor="knowledge-body-bootstrap"):
            if self.read_active_pointer() is not None:
                raise RuntimeError("an active knowledge body is already selected")
            library = DocumentLibraryStore(self.active_body_root)
            closure = build_active_body_closure(
                self.active_body_root,
                document_store=library,
                root_scheme=pointer.root_scheme,
            )
            if (
                closure.root_digest != pointer.body_root_digest
                or closure.component_roots != pointer.component_roots
            ):
                raise ValueError("bootstrap body differs from its active pointer")
            self._replace_active_pointer(pointer)
            try:
                self.cache_active_closure(pointer, closure, document_store=library)
            except OSError:
                # The cache is only an optimisation. The authenticated pointer is
                # authoritative and a later mutation can safely rebuild the cache.
                pass

    @contextmanager
    def read_lease(self) -> Iterator[KnowledgeBodyReadLease]:
        with self.optional_read_lease() as lease:
            if lease is None:
                raise RuntimeError("no active knowledge body is selected")
            yield lease

    @contextmanager
    def optional_read_lease(self) -> Iterator[KnowledgeBodyReadLease | None]:
        """Pin an active epoch when present while also closing the no-pointer race."""

        self.initialize_operational()
        with operating_system_advisory_lock(
            self.access_lock_path,
            shared=True,
            blocking=True,
            busy_message="knowledge-body access is in maintenance",
        ):
            pointer = self.read_active_pointer()
            if pointer is None:
                yield None
                return
            if not self.active_body_root.is_dir() or self.active_body_root.is_symlink():
                raise RuntimeError("the selected knowledge body is unavailable")
            lease = KnowledgeBodyReadLease(
                binding=pointer.binding,
                body_root=self.active_body_root,
                pointer_digest=pointer.pointer_digest,
            )
            yield lease
            current = self.read_active_pointer()
            if (
                current is None
                or current.body_id != lease.binding.body_id
                or current.working_instance_id != lease.binding.working_instance_id
                or current.active_epoch != lease.binding.active_epoch
            ):
                raise RuntimeError("knowledge-body reader crossed an active epoch")

    def working_state(self) -> KnowledgeBodyWorkingState:
        """Derive modified state from authenticated bytes, never from a cached Boolean."""

        with self.read_lease() as lease:
            pointer = self.read_active_pointer()
            assert pointer is not None
            closure = build_active_body_closure(
                lease.body_root,
                root_scheme=pointer.root_scheme,
            )
            base_roots: KnowledgeBodyComponentRoots | None = None
            if pointer.base_saved_body_version_id is not None:
                package = self._package_path(
                    pointer.body_id,
                    pointer.base_saved_body_version_id,
                )
                base = self.verify_package(package)
                if (
                    pointer.base_manifest_digest is None
                    or base.digest != pointer.base_manifest_digest
                ):
                    raise ValueError("active body's base manifest binding is invalid")
                base_roots = base.component_roots
            current_binding = pointer.binding.model_copy(
                update={"component_roots": closure.component_roots}
            )
            return KnowledgeBodyWorkingState(
                binding=current_binding,
                body_root_digest=closure.root_digest,
                base_component_roots=base_roots,
            )

    def working_state_runtime(self) -> KnowledgeBodyWorkingState:
        """Report modified state from roots already authenticated by the live pointer."""

        pointer = self.read_active_pointer()
        if pointer is None:
            raise RuntimeError("no active knowledge body is selected")
        base_roots: KnowledgeBodyComponentRoots | None = None
        if pointer.base_saved_body_version_id is not None:
            manifest = self.read_verified_package_metadata(
                self._package_path(pointer.body_id, pointer.base_saved_body_version_id)
            )
            if (
                pointer.base_manifest_digest is None
                or manifest.digest != pointer.base_manifest_digest
            ):
                raise ValueError("active body's base manifest binding is invalid")
            base_roots = manifest.component_roots
        return KnowledgeBodyWorkingState(
            binding=pointer.binding,
            body_root_digest=pointer.body_root_digest,
            base_component_roots=base_roots,
        )

    def record_active_mutation(
        self,
        *,
        expected_binding: KnowledgeBodyBinding,
        updated_at: str,
        document_store: DocumentLibraryStore | None = None,
        incremental_document_append: bool = False,
        incremental_components: frozenset[str] = frozenset(),
    ) -> ActiveKnowledgeBodyPointer:
        """Advance audit state after component authorities have committed authenticated roots."""

        with self.body_mutation_transaction(actor="knowledge-body-component-mutation"):
            pointer = self.read_active_pointer()
            if pointer is None or (
                pointer.body_id != expected_binding.body_id
                or pointer.working_instance_id != expected_binding.working_instance_id
                or pointer.active_epoch != expected_binding.active_epoch
                or pointer.mutation_sequence != expected_binding.mutation_sequence
            ):
                raise RuntimeError("active body changed before mutation-root publication")
            if incremental_document_append and incremental_components:
                raise ValueError(
                    "active mutation cannot append a document and refresh components"
                )
            merkle_cached = self.read_active_merkle_cache(pointer)
            if incremental_components:
                if merkle_cached is not None:
                    base_roots = merkle_cached.component_roots
                    base_generation_id = merkle_cached.corpus_generation_id
                    base_documents = merkle_cached.corpus_documents
                elif pointer.root_scheme == KnowledgeBodyRootScheme.canonical_list_v1:
                    (
                        base_roots,
                        base_generation_id,
                        base_documents,
                    ) = self._migrate_legacy_closure_inventory(pointer)
                else:
                    raise RuntimeError(
                        "trusted incremental inventory is unavailable for the active body"
                    )
                component_roots = build_incremental_component_roots(
                    self.active_body_root,
                    base_component_roots=base_roots,
                    components=incremental_components,
                    inventory_store=MerkleInventoryStore(self.merkle_inventory_path),
                )
                body_root_digest = _closure_root_digest(
                    files=(),
                    exclusions=_declared_exclusions(),
                    component_roots=component_roots,
                    root_scheme=KnowledgeBodyRootScheme.merkle_treap_v2,
                )
                successor = make_active_pointer(
                    body_id=pointer.body_id,
                    working_instance_id=pointer.working_instance_id,
                    base_saved_body_version_id=pointer.base_saved_body_version_id,
                    parent_version_id=pointer.parent_version_id,
                    branch_point_version_id=pointer.branch_point_version_id,
                    active_epoch=pointer.active_epoch,
                    mutation_sequence=pointer.mutation_sequence + 1,
                    component_roots=component_roots,
                    body_root_digest=body_root_digest,
                    base_manifest_digest=pointer.base_manifest_digest,
                    activated_at=updated_at,
                    root_scheme=KnowledgeBodyRootScheme.merkle_treap_v2,
                )
                self._replace_active_pointer(successor)
                try:
                    self._write_active_merkle_cache(
                        successor,
                        corpus_generation_id=base_generation_id,
                        corpus_documents=base_documents,
                    )
                except OSError:
                    pass
                return successor
            if incremental_document_append and document_store is not None:
                if merkle_cached is not None:
                    base_roots = merkle_cached.component_roots
                    base_generation_id = merkle_cached.corpus_generation_id
                    base_documents = merkle_cached.corpus_documents
                elif pointer.root_scheme == KnowledgeBodyRootScheme.canonical_list_v1:
                    (
                        base_roots,
                        base_generation_id,
                        base_documents,
                    ) = self._migrate_legacy_closure_inventory(pointer)
                else:
                    raise RuntimeError(
                        "trusted incremental inventory is unavailable for the active body"
                    )
                component_roots = build_incremental_document_append_roots(
                    self.active_body_root,
                    base_component_roots=base_roots,
                    document_store=document_store,
                    base_generation_id=base_generation_id,
                    base_documents=base_documents,
                    inventory_store=MerkleInventoryStore(self.merkle_inventory_path),
                )
                body_root_digest = _closure_root_digest(
                    files=(),
                    exclusions=_declared_exclusions(),
                    component_roots=component_roots,
                    root_scheme=KnowledgeBodyRootScheme.merkle_treap_v2,
                )
                successor = make_active_pointer(
                    body_id=pointer.body_id,
                    working_instance_id=pointer.working_instance_id,
                    base_saved_body_version_id=pointer.base_saved_body_version_id,
                    parent_version_id=pointer.parent_version_id,
                    branch_point_version_id=pointer.branch_point_version_id,
                    active_epoch=pointer.active_epoch,
                    mutation_sequence=pointer.mutation_sequence + 1,
                    component_roots=component_roots,
                    body_root_digest=body_root_digest,
                    base_manifest_digest=pointer.base_manifest_digest,
                    activated_at=updated_at,
                    root_scheme=KnowledgeBodyRootScheme.merkle_treap_v2,
                )
                snapshot = document_store.active_generation_metadata()
                if snapshot is None:
                    raise RuntimeError("published corpus disappeared before root binding")
                self._replace_active_pointer(successor)
                try:
                    self._write_active_merkle_cache(
                        successor,
                        corpus_generation_id=snapshot.generation.generation_id,
                        corpus_documents=snapshot.documents,
                    )
                except OSError:
                    pass
                return successor
            else:
                closure = build_active_body_closure(
                    self.active_body_root,
                    document_store=document_store,
                )
            successor = make_active_pointer(
                body_id=pointer.body_id,
                working_instance_id=pointer.working_instance_id,
                base_saved_body_version_id=pointer.base_saved_body_version_id,
                parent_version_id=pointer.parent_version_id,
                branch_point_version_id=pointer.branch_point_version_id,
                active_epoch=pointer.active_epoch,
                mutation_sequence=pointer.mutation_sequence + 1,
                component_roots=closure.component_roots,
                body_root_digest=closure.root_digest,
                base_manifest_digest=pointer.base_manifest_digest,
                activated_at=updated_at,
            )
            self._replace_active_pointer(successor)
            try:
                self.cache_active_closure(
                    successor,
                    closure,
                    document_store=document_store,
                )
            except OSError:
                # Do not report a committed document as failed merely because the
                # reusable inventory could not be persisted.
                pass
            return successor

    def replace_active_pointer_cas(
        self,
        *,
        expected_pointer_digest: str,
        successor: ActiveKnowledgeBodyPointer,
        actor: str,
    ) -> ActiveKnowledgeBodyPointer:
        """Replace pointer metadata only after authenticating the same active body bytes."""

        with self.exclusive_body_transaction(actor=actor):
            current = self.read_active_pointer()
            if current is None or current.pointer_digest != expected_pointer_digest:
                raise RuntimeError("active knowledge body changed before pointer publication")
            if (
                successor.body_id != current.body_id
                or successor.working_instance_id != current.working_instance_id
                or successor.active_epoch != current.active_epoch
            ):
                raise ValueError("metadata-only pointer replacement changed active identity")
            library = DocumentLibraryStore(self.active_body_root)
            closure = build_active_body_closure(
                self.active_body_root,
                document_store=library,
                root_scheme=current.root_scheme,
            )
            if (
                closure.root_digest != successor.body_root_digest
                or closure.component_roots != successor.component_roots
            ):
                raise ValueError("metadata-only pointer differs from active body bytes")
            self._replace_active_pointer(successor)
            try:
                self.cache_active_closure(
                    successor,
                    closure,
                    document_store=library,
                )
            except OSError:
                pass
            return successor

    def replace_verified_metadata_pointer_cas(
        self,
        *,
        expected_pointer_digest: str,
        successor: ActiveKnowledgeBodyPointer,
        actor: str,
    ) -> ActiveKnowledgeBodyPointer:
        """Publish verified save metadata without rehashing unchanged active bytes."""

        with self.exclusive_body_transaction(actor=actor):
            current = self.read_active_pointer()
            if current is None or current.pointer_digest != expected_pointer_digest:
                raise RuntimeError("active knowledge body changed before pointer publication")
            if (
                successor.body_id != current.body_id
                or successor.working_instance_id != current.working_instance_id
                or successor.active_epoch != current.active_epoch
            ):
                raise ValueError("metadata-only pointer replacement changed active identity")
            if (
                successor.component_roots != current.component_roots
                or successor.body_root_digest != current.body_root_digest
                or successor.root_scheme != current.root_scheme
            ):
                raise ValueError("verified metadata replacement changed active body roots")
            self._replace_active_pointer(successor)
            return successor

    def require_recovery(
        self,
        *,
        transaction_id: str,
        updated_at: str,
        reason_code: str,
    ) -> None:
        """Close body admission when a native operation has an ambiguous outcome."""

        self.initialize_operational()
        self._write_maintenance(
            KnowledgeBodyMaintenanceState(
                mode=KnowledgeBodyMaintenanceMode.recovery_required,
                transaction_id=transaction_id,
                updated_at=updated_at,
                reason_code=reason_code,
            )
        )

    @contextmanager
    def exclusive_body_transaction(self, *, actor: str) -> Iterator[None]:
        self.initialize_operational()
        metadata = canonical_json_bytes({"actor": actor, "pid": os.getpid()})
        with operating_system_reentrant_lock(
            self.access_lock_path,
            metadata=metadata,
            busy_message="another knowledge-body operation holds the switch barrier",
            blocking=True,
        ):
            with operating_system_reentrant_lock(
                self.global_mutation_lock_path,
                metadata=metadata,
                busy_message="another knowledge-body mutation holds the global lock",
                blocking=True,
            ):
                yield

    @contextmanager
    def body_mutation_transaction(self, *, actor: str) -> Iterator[None]:
        """Serialize mutation while retaining one stable, non-switchable active epoch."""

        self.initialize_operational()
        metadata = canonical_json_bytes({"actor": actor, "pid": os.getpid()})
        with operating_system_advisory_lock(
            self.access_lock_path,
            shared=True,
            blocking=True,
            busy_message="knowledge-body access is in maintenance",
        ):
            with operating_system_reentrant_lock(
                self.global_mutation_lock_path,
                metadata=metadata,
                busy_message="another knowledge-body mutation holds the global lock",
            ):
                yield

    def switch_active_body(
        self,
        *,
        staged_body: Path,
        intended_pointer: ActiveKnowledgeBodyPointer,
        transaction_id: str,
        kind: KnowledgeBodyTransactionKind,
        updated_at: str,
        expected_pointer_digest: str | None = None,
        authenticated_materialization: AuthenticatedBodyMaterialization | None = None,
        fault: KnowledgeBodySwitchFault = KnowledgeBodySwitchFault.none,
    ) -> KnowledgeBodyFilesystemJournal:
        self.initialize_operational()
        expected_staging = self.body_staging_root / _safe_name(transaction_id)
        if staged_body.absolute() != expected_staging.absolute():
            raise ValueError("switch staging path is not the transaction's confined path")
        if authenticated_materialization is None:
            closure = build_active_body_closure(
                staged_body,
                root_scheme=intended_pointer.root_scheme,
            )
            if (
                closure.root_digest != intended_pointer.body_root_digest
                or closure.component_roots != intended_pointer.component_roots
            ):
                raise ValueError("staged body differs from the intended active pointer")
        else:
            expected_relative = staged_body.relative_to(self.root).as_posix()
            if (
                authenticated_materialization.transaction_id != transaction_id
                or authenticated_materialization.staged_relative_path != expected_relative
                or authenticated_materialization.manifest_digest
                != intended_pointer.base_manifest_digest
                or authenticated_materialization.body_root_digest
                != intended_pointer.body_root_digest
                or authenticated_materialization.component_roots != intended_pointer.component_roots
                or staged_body.is_symlink()
                or not staged_body.is_dir()
            ):
                raise ValueError("authenticated staging receipt differs from the intended switch")
        with self.exclusive_body_transaction(actor=transaction_id):
            predecessor = self.read_active_pointer()
            if expected_pointer_digest is not None and (
                predecessor is None or predecessor.pointer_digest != expected_pointer_digest
            ):
                raise RuntimeError("active knowledge body changed before switch")
            expected_epoch = predecessor.active_epoch if predecessor is not None else 0
            if intended_pointer.active_epoch != expected_epoch + 1:
                raise ValueError("switch pointer does not advance the active epoch")
            recovery_relative = (
                Path("state")
                / "knowledge-bodies"
                / "recovery"
                / _safe_name(transaction_id)
                / "predecessor"
            ).as_posix()
            journal = make_filesystem_journal(
                transaction_id=transaction_id,
                kind=kind,
                state=KnowledgeBodyTransactionState.prepared,
                predecessor_pointer=predecessor,
                intended_pointer=intended_pointer,
                staged_relative_path=staged_body.relative_to(self.root).as_posix(),
                recovery_relative_path=recovery_relative,
                updated_at=updated_at,
            )
            self._write_journal(journal)
            self._write_maintenance(
                KnowledgeBodyMaintenanceState(
                    mode=KnowledgeBodyMaintenanceMode.switching,
                    transaction_id=transaction_id,
                    updated_at=updated_at,
                    reason_code="knowledge_body_switch",
                )
            )
            if fault == KnowledgeBodySwitchFault.after_journal:
                raise RuntimeError("injected failure after switch journal")
            recovery_path = self.root / journal.recovery_relative_path
            recovery_path.parent.mkdir(parents=True, exist_ok=False)
            if self.active_body_root.exists():
                os.replace(self.active_body_root, recovery_path)
                _sync_directory(self.bodies_root)
                _sync_directory(recovery_path.parent)
            journal = self._advance_journal(
                journal,
                KnowledgeBodyTransactionState.predecessor_moved,
                updated_at,
            )
            if fault == KnowledgeBodySwitchFault.after_predecessor_move:
                raise RuntimeError("injected failure after predecessor move")
            os.replace(staged_body, self.active_body_root)
            _sync_directory(self.bodies_root)
            journal = self._advance_journal(
                journal,
                KnowledgeBodyTransactionState.successor_activated,
                updated_at,
            )
            if fault == KnowledgeBodySwitchFault.after_successor_move:
                raise RuntimeError("injected failure after successor move")
            self._replace_active_pointer(intended_pointer)
            journal = self._advance_journal(
                journal,
                KnowledgeBodyTransactionState.pointer_committed,
                updated_at,
            )
            if fault == KnowledgeBodySwitchFault.after_pointer:
                raise RuntimeError("injected failure after active pointer commit")
            journal = self._advance_journal(
                journal,
                KnowledgeBodyTransactionState.completed,
                updated_at,
            )
            self._write_maintenance(
                KnowledgeBodyMaintenanceState(
                    mode=KnowledgeBodyMaintenanceMode.open,
                    updated_at=updated_at,
                )
            )
            return journal

    def recover_switch(
        self,
        transaction_id: str,
        *,
        updated_at: str,
    ) -> KnowledgeBodyFilesystemJournal:
        self.initialize_operational()
        with self.exclusive_body_transaction(actor=f"recovery:{transaction_id}"):
            journal = self.read_journal(transaction_id)
            if journal.state == KnowledgeBodyTransactionState.compensated:
                return journal
            current = self.read_active_pointer()
            if (
                current is not None
                and current.pointer_digest == journal.intended_pointer.pointer_digest
            ):
                closure = build_active_body_closure(
                    self.active_body_root,
                    root_scheme=current.root_scheme,
                )
                if closure.root_digest != current.body_root_digest:
                    return self._mark_recovery_required(
                        journal,
                        updated_at=updated_at,
                        reason="committed_successor_authentication_failed",
                    )
                recovered = self._advance_journal(
                    journal,
                    KnowledgeBodyTransactionState.completed,
                    updated_at,
                )
                self._write_maintenance(
                    KnowledgeBodyMaintenanceState(
                        mode=KnowledgeBodyMaintenanceMode.open,
                        updated_at=updated_at,
                    )
                )
                return recovered

            predecessor = journal.predecessor_pointer
            if current is not None and (
                predecessor is None or current.pointer_digest != predecessor.pointer_digest
            ):
                return self._mark_recovery_required(
                    journal,
                    updated_at=updated_at,
                    reason="active_pointer_is_neither_predecessor_nor_successor",
                )
            if journal.state == KnowledgeBodyTransactionState.prepared:
                recovered = self._advance_journal(
                    journal,
                    KnowledgeBodyTransactionState.rolled_back,
                    updated_at,
                )
                self._write_maintenance(
                    KnowledgeBodyMaintenanceState(
                        mode=KnowledgeBodyMaintenanceMode.open,
                        updated_at=updated_at,
                    )
                )
                return recovered
            recovery_path = self.root / journal.recovery_relative_path
            retained_root = recovery_path.parent
            retained_root.mkdir(parents=True, exist_ok=True)
            if self.active_body_root.exists():
                uncommitted = retained_root / "uncommitted-successor"
                if uncommitted.exists():
                    return self._mark_recovery_required(
                        journal,
                        updated_at=updated_at,
                        reason="uncommitted_successor_retention_conflict",
                    )
                os.replace(self.active_body_root, uncommitted)
                _sync_directory(self.bodies_root)
                _sync_directory(retained_root)
            if recovery_path.exists():
                os.replace(recovery_path, self.active_body_root)
                _sync_directory(self.bodies_root)
                _sync_directory(retained_root)
            elif predecessor is not None:
                return self._mark_recovery_required(
                    journal,
                    updated_at=updated_at,
                    reason="predecessor_recovery_copy_missing",
                )
            recovered = self._advance_journal(
                journal,
                KnowledgeBodyTransactionState.rolled_back,
                updated_at,
            )
            self._write_maintenance(
                KnowledgeBodyMaintenanceState(
                    mode=KnowledgeBodyMaintenanceMode.open,
                    updated_at=updated_at,
                )
            )
            return recovered

    def compensate_committed_switch(
        self,
        transaction_id: str,
        *,
        updated_at: str,
    ) -> KnowledgeBodyFilesystemJournal:
        """Restore a retained predecessor after successor resource validation fails."""

        with self.exclusive_body_transaction(actor=f"compensate:{transaction_id}"):
            journal = self.read_journal(transaction_id)
            current = self.read_active_pointer()
            predecessor = journal.predecessor_pointer
            if (
                journal.state != KnowledgeBodyTransactionState.completed
                or current is None
                or current.pointer_digest != journal.intended_pointer.pointer_digest
                or predecessor is None
            ):
                self.require_recovery(
                    transaction_id=transaction_id,
                    updated_at=updated_at,
                    reason_code="switch_compensation_not_safe",
                )
                raise RuntimeError("committed switch cannot be compensated safely")
            recovery_path = self.root / journal.recovery_relative_path
            if not recovery_path.is_dir() or recovery_path.is_symlink():
                self.require_recovery(
                    transaction_id=transaction_id,
                    updated_at=updated_at,
                    reason_code="switch_predecessor_recovery_missing",
                )
                raise RuntimeError("switch predecessor recovery copy is unavailable")
            failed_successor = recovery_path.parent / "failed-successor"
            if failed_successor.exists() or failed_successor.is_symlink():
                self.require_recovery(
                    transaction_id=transaction_id,
                    updated_at=updated_at,
                    reason_code="failed_successor_retention_conflict",
                )
                raise RuntimeError("failed successor retention path already exists")
            os.replace(self.active_body_root, failed_successor)
            os.replace(recovery_path, self.active_body_root)
            self._replace_active_pointer(predecessor)
            compensated = self._advance_journal(
                journal,
                KnowledgeBodyTransactionState.compensated,
                updated_at,
            )
            self._write_maintenance(
                KnowledgeBodyMaintenanceState(
                    mode=KnowledgeBodyMaintenanceMode.open,
                    updated_at=updated_at,
                )
            )
            return compensated

    def read_journal(self, transaction_id: str) -> KnowledgeBodyFilesystemJournal:
        path = self.journal_root / f"{_safe_name(transaction_id)}.json"
        return KnowledgeBodyFilesystemJournal.model_validate_json(
            _safe_read_bytes(path, maximum=2_000_000)
        )

    def publish_package(
        self,
        *,
        source_body_root: Path,
        manifest: KnowledgeBodyManifest,
        authenticated_closure: KnowledgeBodyClosure | None = None,
        authenticated_stored_files: tuple[KnowledgeBodyFile, ...] | None = None,
        authenticated_parent_manifest: (
            KnowledgeBodyManifest | VerifiedKnowledgeBodyManifestMetadata | None
        ) = None,
        authenticated_storage_parent_manifest: (
            KnowledgeBodyManifest | VerifiedKnowledgeBodyManifestMetadata | None
        ) = None,
        authenticated_parent_component_roots: KnowledgeBodyComponentRoots | None = None,
        fault: Literal[
            "none",
            "before_manifest",
            "after_manifest",
            "after_publication",
        ] = "none",
        progress: Callable[[int, int], None] | None = None,
        cancellation_check: Callable[[], None] | None = None,
        copy_started_callback: Callable[[], None] | None = None,
        commit_callback: Callable[[], None] | None = None,
    ) -> Path:
        self.initialize_operational()
        if manifest.schema_version in {
            "ragi-knowledge-body-manifest.v3",
            "ragi-knowledge-body-manifest.v4",
        }:
            if authenticated_closure is not None:
                raise ValueError("compact publication cannot accept an expanded closure")
            if authenticated_parent_manifest is None:
                raise ValueError("compact publication requires its authenticated parent")
            if (
                authenticated_parent_manifest.body_id != manifest.body_id
                or authenticated_parent_manifest.version_id
                != manifest.lineage.parent_version_id
                or authenticated_parent_manifest.digest != manifest.parent_manifest_digest
            ):
                raise ValueError("compact manifest parent differs from its lineage binding")
            storage_parent = authenticated_parent_manifest
            if manifest.schema_version == "ragi-knowledge-body-manifest.v4":
                if authenticated_storage_parent_manifest is None:
                    raise ValueError("compacted publication requires its storage parent")
                if (
                    authenticated_storage_parent_manifest.body_id != manifest.body_id
                    or authenticated_storage_parent_manifest.version_id
                    != manifest.storage_parent_version_id
                    or authenticated_storage_parent_manifest.digest
                    != manifest.storage_parent_manifest_digest
                ):
                    raise ValueError(
                        "compacted manifest storage parent differs from its binding"
                    )
                storage_parent = authenticated_storage_parent_manifest
            elif authenticated_storage_parent_manifest is not None:
                raise ValueError("ordinary compact publication cannot override storage lineage")
            stored_files = authenticated_stored_files or manifest.files
            if stored_files != manifest.files:
                raise ValueError("stored package files differ from the compact manifest")
            parent_roots = (
                storage_parent.component_roots
                if storage_parent.root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2
                else authenticated_parent_component_roots
            )
            if parent_roots is None:
                raise ValueError("compact publication requires authenticated Merkle parent roots")
            self._validate_compact_transition(
                manifest,
                parent_manifest=storage_parent,
                parent_component_roots=parent_roots,
            )
            if manifest.schema_version == "ragi-knowledge-body-manifest.v3":
                parent_path = self._package_path(
                    manifest.body_id,
                    manifest.lineage.parent_version_id,
                )
                if self.package_storage_lineage_depth(parent_path) >= (
                    MAX_KNOWLEDGE_BODY_PACKAGE_LINEAGE
                ):
                    raise ValueError(
                        "compact package requires a compacted checkpoint before publication"
                    )
        else:
            closure = authenticated_closure or build_active_body_closure(source_body_root)
            if (
                closure.files != manifest.files
                or closure.intentional_exclusions != manifest.intentional_exclusions
                or closure.root_digest != manifest.body_root_digest
            ):
                raise ValueError("saved-body manifest differs from the active closure")
            stored_files = (
                authenticated_stored_files
                if authenticated_stored_files is not None
                else self.package_files_to_store(manifest)
            )
            if authenticated_stored_files is not None:
                if manifest.lineage.parent_version_id is None:
                    expected_stored_files = manifest.files
                    if authenticated_parent_manifest is not None:
                        raise ValueError("root saved body cannot have an authenticated parent")
                else:
                    if authenticated_parent_manifest is None:
                        raise ValueError(
                            "precomputed stored files require their authenticated parent"
                        )
                    if not isinstance(authenticated_parent_manifest, KnowledgeBodyManifest):
                        raise ValueError("legacy publication requires an expanded parent manifest")
                    expected_stored_files = self.package_files_to_store(
                        manifest,
                        parent_manifest=authenticated_parent_manifest,
                    )
                if stored_files != expected_stored_files:
                    raise ValueError(
                        "stored package files differ from the authenticated manifest"
                    )
            elif authenticated_parent_manifest is not None:
                raise ValueError("authenticated parent requires precomputed stored files")

        stage = self.package_staging_root / _safe_name(manifest.version_id)
        final = self._package_path(manifest.body_id, manifest.version_id)
        if final.exists():
            existing = self.verify_package(final)
            if existing != manifest:
                raise RuntimeError("saved body version is already bound to different bytes")
            return final
        # Reject an unreadable version before any copy, commit callback or publication.
        # The limit applies to this version's inventory, including changes in a compact save.
        encoded_manifest = canonical_json_bytes(manifest)
        if len(encoded_manifest) > MAX_KNOWLEDGE_BODY_MANIFEST_BYTES:
            raise KnowledgeBodyInventoryTooLargeError("the Topic inventory is too large to reopen")
        if stage.exists():
            if stage.is_symlink() or not stage.is_dir():
                raise RuntimeError("saved body staging identity is unsafe")
            shutil.rmtree(stage)
        (stage / "body").mkdir(parents=True, mode=0o700)

        if cancellation_check is not None:
            cancellation_check()
        if copy_started_callback is not None:
            copy_started_callback()
        completed_bytes = 0
        for item in stored_files:
            if cancellation_check is not None:
                cancellation_check()
            source = source_body_root / item.relative_path
            target = stage / "body" / item.relative_path
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            _copy_authenticated_file(source, target, item)
            completed_bytes += item.byte_size
            if progress is not None:
                progress(1, item.byte_size)
        _sync_tree(stage / "body")
        if completed_bytes != sum(item.byte_size for item in stored_files):
            raise RuntimeError("saved body copy progress differs from its manifest")
        if cancellation_check is not None:
            cancellation_check()
        if commit_callback is not None:
            commit_callback()
        if fault == "before_manifest":
            raise RuntimeError("injected package failure before manifest publication")
        _write_new_file(stage / "MANIFEST.json", encoded_manifest, mode=0o600)
        _sync_directory(stage)
        if fault == "after_manifest":
            raise RuntimeError("injected package failure after manifest publication")
        final.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.replace(stage, final)
        _sync_directory(final.parent)
        if fault == "after_publication":
            raise RuntimeError("injected package failure after immutable publication")
        self._verify_package_local_storage(
            final,
            manifest,
            required_files=stored_files,
        )
        return final

    def _validate_compact_transition(
        self,
        manifest: KnowledgeBodyManifest,
        *,
        parent_manifest: KnowledgeBodyManifest | VerifiedKnowledgeBodyManifestMetadata,
        parent_component_roots: KnowledgeBodyComponentRoots,
    ) -> None:
        inventory = MerkleInventoryStore(self.merkle_inventory_path)
        component_roots = parent_component_roots.model_dump(mode="python")
        removals: list[tuple[str, str]] = []
        upserts: list[InventoryRecord] = []
        byte_delta = 0
        component_names = tuple(_component_role_groups())

        def prior(relative_path: str) -> InventoryRecord | None:
            matches = tuple(
                item
                for component in component_names
                if (
                    item := inventory.find(
                        str(component_roots[component]),
                        relative_path,
                    )
                )
                is not None
            )
            if len(matches) > 1:
                raise ValueError("compact parent contains a path in multiple components")
            return matches[0] if matches else None

        for relative_path in manifest.removed_paths:
            old = prior(relative_path)
            if old is None:
                raise ValueError("compact package removes a path absent from its parent")
            old_file = KnowledgeBodyFile.model_validate(old.payload)
            removals.append((old.component, relative_path))
            byte_delta -= old_file.byte_size
        for item in manifest.files:
            record = _merkle_inventory_record(item)
            old = prior(item.relative_path)
            if old is not None and old.component != record.component:
                raise ValueError("compact package cannot move a path between components")
            if old is not None:
                byte_delta -= KnowledgeBodyFile.model_validate(old.payload).byte_size
            byte_delta += item.byte_size
            upserts.append(record)
        observed = KnowledgeBodyComponentRoots.model_validate(
            inventory.apply(
                component_roots,
                upserts=upserts,
                removals=removals,
            )
        )
        if observed != manifest.component_roots:
            raise ValueError("compact package delta differs from its component roots")
        if parent_manifest.total_bytes + byte_delta != manifest.total_bytes:
            raise ValueError("compact package total bytes differ from its transition")

    def verify_package(self, package_path: Path) -> KnowledgeBodyManifest:
        manifest = self.read_package_manifest(package_path)
        self._verify_package_local_storage(
            package_path,
            manifest,
            authenticate_files=False,
        )
        lineage = self._package_lineage(package_path, manifest)
        inventory = self._resolve_lineage_inventory(lineage)
        sources = self._resolve_package_files(lineage, inventory)
        for item in inventory:
            source = sources[item.relative_path]
            observed = _inventory_file(source.parent, source.name, item.role)
            if observed.model_copy(update={"relative_path": item.relative_path}) != item:
                raise ValueError("saved body package inventory differs from its manifest")
        return manifest

    def read_package_manifest(self, package_path: Path) -> KnowledgeBodyManifest:
        """Authenticate package metadata without rehashing its complete body inventory."""

        confined = package_path.absolute()
        if not confined.is_relative_to(self.package_root.absolute()):
            raise ValueError("saved body package is outside the configured store")
        if confined.is_symlink() or not confined.is_dir():
            raise ValueError("saved body package is unsafe")
        manifest_path = confined / "MANIFEST.json"
        manifest = KnowledgeBodyManifest.model_validate_json(
            _safe_read_bytes(
                manifest_path,
                maximum=MAX_KNOWLEDGE_BODY_MANIFEST_BYTES,
            )
        )
        expected_path = self._package_path(manifest.body_id, manifest.version_id)
        if confined != expected_path.absolute():
            raise ValueError("saved body package path differs from its generated identity")
        body = confined / "body"
        if body.is_symlink() or not body.is_dir():
            raise ValueError("saved body package has no safe body directory")
        return manifest

    def read_verified_package_metadata(
        self,
        package_path: Path,
    ) -> VerifiedKnowledgeBodyManifestMetadata:
        """Read metadata from a package already verified before durable projection.

        This path authenticates the canonical manifest bytes without constructing one
        Python model for every file. It is intentionally limited to recovery after the
        durable lifecycle stage proves full package verification already completed.
        """

        confined = package_path.absolute()
        if not confined.is_relative_to(self.package_root.absolute()):
            raise ValueError("saved body package is outside the configured store")
        if confined.is_symlink() or not confined.is_dir():
            raise ValueError("saved body package is unsafe")
        manifest_path = confined / "MANIFEST.json"
        metadata = _verified_manifest_metadata_from_canonical_path(manifest_path)
        expected_path = self._package_path(metadata.body_id, metadata.version_id)
        if confined != expected_path.absolute():
            raise ValueError("saved body package path differs from its generated identity")
        body = confined / "body"
        if body.is_symlink() or not body.is_dir():
            raise ValueError("saved body package has no safe body directory")
        return metadata

    def materialize_package_body(
        self,
        *,
        package_path: Path,
        destination: Path,
        transaction_id: str,
        expected_manifest: KnowledgeBodyManifest | None = None,
        progress: Callable[[int, int], None] | None = None,
        inventory_ready: Callable[[int], None] | None = None,
        authenticated_closure_ready: Callable[[KnowledgeBodyClosure], None] | None = None,
        cancellation_check: Callable[[], None] | None = None,
    ) -> AuthenticatedBodyMaterialization:
        """Create one private working copy while authenticating every saved file once."""

        self.initialize_operational()
        manifest = self.read_package_manifest(package_path)
        if expected_manifest is not None and manifest != expected_manifest:
            raise ValueError("saved-body manifest changed before materialisation")
        expected_destination = self.body_staging_root / _safe_name(transaction_id)
        if destination.absolute() != expected_destination.absolute():
            raise ValueError("materialisation destination is outside its transaction")
        self._verify_package_local_storage(
            package_path,
            manifest,
            authenticate_files=False,
        )
        lineage = self._package_lineage(package_path, manifest)
        inventory = self._resolve_lineage_inventory(lineage)
        sources = self._resolve_package_files(lineage, inventory)
        if inventory_ready is not None:
            inventory_ready(len(inventory))
        if destination.exists() or destination.is_symlink():
            if destination.is_symlink() or not destination.is_dir():
                raise ValueError("body switch staging path is unsafe")
            shutil.rmtree(destination)
        destination.mkdir(parents=True, exist_ok=False, mode=0o700)
        try:
            for item in inventory:
                if cancellation_check is not None:
                    cancellation_check()
                target = destination / item.relative_path
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                _materialize_authenticated_file(
                    sources[item.relative_path],
                    target,
                    item,
                )
                if progress is not None:
                    progress(1, item.byte_size)
            if cancellation_check is not None:
                cancellation_check()
            _sync_directory(destination)
            if authenticated_closure_ready is not None:
                authenticated_closure_ready(KnowledgeBodyClosure(
                    root_scheme=manifest.root_scheme,
                    files=inventory,
                    intentional_exclusions=manifest.intentional_exclusions,
                    component_roots=manifest.component_roots,
                    root_digest=manifest.body_root_digest,
                ))
        except Exception:
            if destination.is_dir() and not destination.is_symlink():
                shutil.rmtree(destination)
            raise
        return AuthenticatedBodyMaterialization(
            transaction_id=transaction_id,
            staged_relative_path=destination.relative_to(self.root).as_posix(),
            manifest_digest=manifest.digest,
            component_roots=manifest.component_roots,
            body_root_digest=manifest.body_root_digest,
            file_count=len(inventory),
            byte_count=manifest.total_bytes,
        )

    def package_files_to_store(
        self,
        manifest: KnowledgeBodyManifest,
        *,
        parent_manifest: KnowledgeBodyManifest | None = None,
    ) -> tuple[KnowledgeBodyFile, ...]:
        """Return only files whose authenticated identity differs from the parent."""

        if manifest.schema_version in {
            "ragi-knowledge-body-manifest.v3",
            "ragi-knowledge-body-manifest.v4",
        }:
            return manifest.files

        parent_version_id = manifest.lineage.parent_version_id
        if parent_version_id is None:
            return manifest.files
        if parent_manifest is None:
            parent_path = self._package_path(manifest.body_id, parent_version_id)
            if not parent_path.is_dir() or parent_path.is_symlink():
                return manifest.files
            parent = self.read_package_manifest(parent_path)
        else:
            parent = parent_manifest
            if parent.body_id != manifest.body_id or parent.version_id != parent_version_id:
                raise ValueError("saved body parent manifest differs from its lineage")
        parent_files = {item.relative_path: item for item in parent.files}
        return tuple(
            item for item in manifest.files if parent_files.get(item.relative_path) != item
        )

    def _verify_package_local_storage(
        self,
        package_path: Path,
        manifest: KnowledgeBodyManifest,
        *,
        authenticate_files: bool = True,
        required_files: tuple[KnowledgeBodyFile, ...] | None = None,
    ) -> None:
        body = package_path.absolute() / "body"
        required = (
            required_files
            if required_files is not None
            else self.package_files_to_store(manifest)
        )
        expected = {item.relative_path: item for item in required}
        observed_paths: set[str] = set()
        for path in sorted(body.rglob("*"), key=lambda item: item.as_posix()):
            if path.is_symlink():
                raise ValueError("saved body package cannot contain symbolic links")
            if path.is_dir():
                continue
            if not path.is_file():
                raise ValueError("saved body package cannot contain special files")
            relative = path.relative_to(body).as_posix()
            item = expected.get(relative)
            if item is None:
                raise ValueError("saved body package contains an extra file")
            observed_paths.add(relative)
            if authenticate_files and _inventory_file(body, relative, item.role) != item:
                raise ValueError("saved body package inventory differs from its manifest")
        if set(expected) != observed_paths:
            raise ValueError("saved body package omits changed content")

    def _package_lineage(
        self,
        package_path: Path,
        manifest: KnowledgeBodyManifest,
    ) -> tuple[tuple[Path, KnowledgeBodyManifest], ...]:
        current_path = package_path.absolute()
        current_manifest = manifest
        visited: set[str] = set()
        lineage: list[tuple[Path, KnowledgeBodyManifest]] = []
        while True:
            if len(lineage) >= MAX_KNOWLEDGE_BODY_PACKAGE_LINEAGE:
                raise ValueError("saved body package lineage exceeds its safe depth")
            if current_manifest.version_id in visited:
                raise ValueError("saved body package lineage contains a cycle")
            visited.add(current_manifest.version_id)
            lineage.append((current_path, current_manifest))
            parent_version_id = current_manifest.lineage.parent_version_id
            if parent_version_id is None:
                return tuple(lineage)
            if current_manifest.schema_version == "ragi-knowledge-body-manifest.v4":
                logical_parent = self.read_verified_package_metadata(
                    self._package_path(manifest.body_id, parent_version_id)
                )
                if current_manifest.parent_manifest_digest != logical_parent.digest:
                    raise ValueError(
                        "compacted package logical parent digest differs from its lineage"
                    )
                parent_version_id = current_manifest.storage_parent_version_id
                if parent_version_id is None:
                    raise ValueError("compacted package has no storage parent")
            current_path = self._package_path(manifest.body_id, parent_version_id)
            parent_manifest = self.read_package_manifest(current_path)
            if (
                current_manifest.schema_version == "ragi-knowledge-body-manifest.v3"
                and current_manifest.parent_manifest_digest != parent_manifest.digest
            ):
                raise ValueError("compact package parent digest differs from its lineage")
            if (
                current_manifest.schema_version == "ragi-knowledge-body-manifest.v4"
                and current_manifest.storage_parent_manifest_digest
                != parent_manifest.digest
            ):
                raise ValueError(
                    "compacted package storage parent digest differs from its lineage"
                )
            current_manifest = parent_manifest

    def package_storage_lineage_metadata(
        self,
        package_path: Path,
    ) -> tuple[tuple[Path, VerifiedKnowledgeBodyManifestMetadata], ...]:
        """Authenticate the physical dependency chain without expanding file arrays."""

        current_path = package_path.absolute()
        current = self.read_verified_package_metadata(current_path)
        visited: set[str] = set()
        lineage: list[tuple[Path, VerifiedKnowledgeBodyManifestMetadata]] = []
        while True:
            if len(lineage) >= MAX_KNOWLEDGE_BODY_PACKAGE_LINEAGE:
                raise ValueError("saved body package lineage exceeds its safe depth")
            if current.version_id in visited:
                raise ValueError("saved body package lineage contains a cycle")
            visited.add(current.version_id)
            lineage.append((current_path, current))
            parent_version_id = current.lineage.parent_version_id
            if parent_version_id is None:
                return tuple(lineage)
            if current.schema_version == "ragi-knowledge-body-manifest.v4":
                logical_parent = self.read_verified_package_metadata(
                    self._package_path(current.body_id, parent_version_id)
                )
                if current.parent_manifest_digest != logical_parent.digest:
                    raise ValueError(
                        "compacted package logical parent digest differs from its lineage"
                    )
                parent_version_id = current.storage_parent_version_id
                if parent_version_id is None:
                    raise ValueError("compacted package has no storage parent")
            current_path = self._package_path(current.body_id, parent_version_id)
            parent = self.read_verified_package_metadata(current_path)
            if (
                current.schema_version == "ragi-knowledge-body-manifest.v3"
                and current.parent_manifest_digest != parent.digest
            ):
                raise ValueError("compact package parent digest differs from its lineage")
            if (
                current.schema_version == "ragi-knowledge-body-manifest.v4"
                and current.storage_parent_manifest_digest != parent.digest
            ):
                raise ValueError(
                    "compacted package storage parent digest differs from its lineage"
                )
            current = parent

    def package_storage_lineage_depth(self, package_path: Path) -> int:
        return len(self.package_storage_lineage_metadata(package_path))

    @staticmethod
    def _resolve_lineage_inventory(
        lineage: tuple[tuple[Path, KnowledgeBodyManifest], ...],
    ) -> tuple[KnowledgeBodyFile, ...]:
        inventory: dict[str, KnowledgeBodyFile] = {}
        for _package_path, manifest in reversed(lineage):
            if manifest.schema_version not in {
                "ragi-knowledge-body-manifest.v3",
                "ragi-knowledge-body-manifest.v4",
            }:
                inventory = {item.relative_path: item for item in manifest.files}
                continue
            for relative_path in manifest.removed_paths:
                if relative_path not in inventory:
                    raise ValueError("compact package removes a path absent from its parent")
                del inventory[relative_path]
            for item in manifest.files:
                inventory[item.relative_path] = item
        files = tuple(sorted(inventory.values(), key=lambda item: item.relative_path))
        newest = lineage[0][1]
        if newest.schema_version in {
            "ragi-knowledge-body-manifest.v3",
            "ragi-knowledge-body-manifest.v4",
        }:
            observed_roots = _component_roots(
                files,
                root_scheme=KnowledgeBodyRootScheme.merkle_treap_v2,
            )
            if observed_roots != newest.component_roots:
                raise ValueError("compact package inventory differs from its component roots")
            observed_root = _closure_root_digest(
                files=(),
                exclusions=newest.intentional_exclusions,
                component_roots=observed_roots,
                root_scheme=KnowledgeBodyRootScheme.merkle_treap_v2,
            )
            if observed_root != newest.body_root_digest:
                raise ValueError("compact package inventory differs from its body root")
            if sum(item.byte_size for item in files) != newest.total_bytes:
                raise ValueError("compact package total bytes differ from its inventory")
        return files

    @staticmethod
    def _resolve_package_files(
        lineage: tuple[tuple[Path, KnowledgeBodyManifest], ...],
        expected_files: tuple[KnowledgeBodyFile, ...],
    ) -> dict[str, Path]:
        expected = {item.relative_path: item for item in expected_files}
        resolved: dict[str, Path] = {}
        for package_path, manifest in reversed(lineage):
            if manifest.schema_version in {
                "ragi-knowledge-body-manifest.v3",
                "ragi-knowledge-body-manifest.v4",
            }:
                for relative in manifest.removed_paths:
                    resolved.pop(relative, None)
            else:
                declared = {item.relative_path for item in manifest.files}
                resolved = {
                    relative: source
                    for relative, source in resolved.items()
                    if relative in declared
                }
            for item in manifest.files:
                relative = item.relative_path
                candidate = package_path / "body" / relative
                if not (candidate.exists() or candidate.is_symlink()):
                    continue
                if candidate.is_symlink() or not candidate.is_file():
                    raise ValueError("saved body package cannot contain symbolic links")
                resolved[relative] = candidate
        if set(resolved) != set(expected):
            raise ValueError("saved body package omits required content")
        return resolved

    def discover_package_manifests(self) -> tuple[tuple[Path, KnowledgeBodyManifest], ...]:
        """Discover authenticated saved metadata for responsive runtime listings."""

        self.initialize_operational()
        discovered: list[tuple[Path, KnowledgeBodyManifest]] = []
        for body_directory in sorted(self.package_root.iterdir(), key=lambda item: item.name):
            if body_directory.name == ".staging":
                continue
            if body_directory.is_symlink() or not body_directory.is_dir():
                raise ValueError("saved body store contains an unsafe package namespace")
            for version_directory in sorted(body_directory.iterdir(), key=lambda item: item.name):
                if version_directory.is_symlink() or not version_directory.is_dir():
                    raise ValueError("saved body store contains an unsafe version path")
                if not (version_directory / "MANIFEST.json").is_file():
                    continue
                discovered.append(
                    (version_directory, self.read_package_manifest(version_directory))
                )
        return tuple(discovered)

    def discover_complete_packages(self) -> tuple[tuple[Path, KnowledgeBodyManifest], ...]:
        self.initialize_operational()
        discovered: list[tuple[Path, KnowledgeBodyManifest]] = []
        for body_directory in sorted(self.package_root.iterdir(), key=lambda item: item.name):
            if body_directory.name == ".staging":
                continue
            if body_directory.is_symlink() or not body_directory.is_dir():
                raise ValueError("saved body store contains an unsafe package namespace")
            for version_directory in sorted(body_directory.iterdir(), key=lambda item: item.name):
                if version_directory.is_symlink() or not version_directory.is_dir():
                    raise ValueError("saved body store contains an unsafe version path")
                if not (version_directory / "MANIFEST.json").is_file():
                    continue
                discovered.append((version_directory, self.verify_package(version_directory)))
        return tuple(discovered)

    def verify_saved_package(
        self,
        body_id: str,
        version_id: str,
    ) -> tuple[Path, KnowledgeBodyManifest]:
        package = self._package_path(body_id, version_id)
        return package, self.verify_package(package)

    def _package_path(self, body_id: str, version_id: str) -> Path:
        return self.package_root / _safe_name(body_id) / _safe_name(version_id)

    def _replace_active_pointer(self, pointer: ActiveKnowledgeBodyPointer) -> None:
        _atomic_replace_file(
            self.active_pointer_path,
            canonical_json_bytes(pointer),
            mode=0o600,
        )

    def _write_journal(self, journal: KnowledgeBodyFilesystemJournal) -> None:
        _atomic_replace_file(
            self.journal_root / f"{_safe_name(journal.transaction_id)}.json",
            canonical_json_bytes(journal),
            mode=0o600,
        )

    def _advance_journal(
        self,
        journal: KnowledgeBodyFilesystemJournal,
        state: KnowledgeBodyTransactionState,
        updated_at: str,
    ) -> KnowledgeBodyFilesystemJournal:
        if journal.state == state:
            return journal
        allowed = _TRANSACTION_TRANSITIONS[journal.state]
        if state not in allowed:
            raise RuntimeError(
                f"illegal knowledge-body transaction transition: "
                f"{journal.state.value} -> {state.value}"
            )
        successor = make_filesystem_journal(
            transaction_id=journal.transaction_id,
            kind=journal.kind,
            state=state,
            predecessor_pointer=journal.predecessor_pointer,
            intended_pointer=journal.intended_pointer,
            staged_relative_path=journal.staged_relative_path,
            recovery_relative_path=journal.recovery_relative_path,
            updated_at=updated_at,
        )
        self._write_journal(successor)
        return successor

    def _write_maintenance(self, state: KnowledgeBodyMaintenanceState) -> None:
        _atomic_replace_file(self.maintenance_path, canonical_json_bytes(state), mode=0o600)

    def _mark_recovery_required(
        self,
        journal: KnowledgeBodyFilesystemJournal,
        *,
        updated_at: str,
        reason: str,
    ) -> KnowledgeBodyFilesystemJournal:
        failed = self._advance_journal(
            journal,
            KnowledgeBodyTransactionState.recovery_required,
            updated_at,
        )
        self._write_maintenance(
            KnowledgeBodyMaintenanceState(
                mode=KnowledgeBodyMaintenanceMode.recovery_required,
                transaction_id=journal.transaction_id,
                updated_at=updated_at,
                reason_code=reason,
            )
        )
        return failed


def make_filesystem_journal(
    *,
    transaction_id: str,
    kind: KnowledgeBodyTransactionKind,
    state: KnowledgeBodyTransactionState,
    predecessor_pointer: ActiveKnowledgeBodyPointer | None,
    intended_pointer: ActiveKnowledgeBodyPointer,
    staged_relative_path: str,
    recovery_relative_path: str,
    updated_at: str,
) -> KnowledgeBodyFilesystemJournal:
    payload = {
        "schema_version": "ragi-knowledge-body-journal.v1",
        "transaction_id": transaction_id,
        "kind": kind.value,
        "state": state.value,
        "expected_active_epoch": (
            predecessor_pointer.active_epoch if predecessor_pointer is not None else 0
        ),
        "predecessor_pointer": (
            _active_pointer_payload(predecessor_pointer) if predecessor_pointer else None
        ),
        "intended_pointer": _active_pointer_payload(intended_pointer),
        "predecessor_relative_path": "bodies/active",
        "staged_relative_path": staged_relative_path,
        "recovery_relative_path": recovery_relative_path,
        "updated_at": updated_at,
    }
    return KnowledgeBodyFilesystemJournal.model_validate(
        {**payload, "journal_digest": canonical_digest(payload)}
    )


def _closure_from_parts(
    files: tuple[KnowledgeBodyFile, ...],
    exclusions: tuple[KnowledgeBodyExclusion, ...],
    component_roots: KnowledgeBodyComponentRoots,
    *,
    root_scheme: KnowledgeBodyRootScheme = KnowledgeBodyRootScheme.canonical_list_v1,
) -> KnowledgeBodyClosure:
    return KnowledgeBodyClosure(
        root_scheme=root_scheme,
        files=files,
        intentional_exclusions=exclusions,
        component_roots=component_roots,
        root_digest=_closure_root_digest(
            files=files,
            exclusions=exclusions,
            component_roots=component_roots,
            root_scheme=root_scheme,
        ),
    )


def _component_roots(
    files: tuple[KnowledgeBodyFile, ...],
    *,
    root_scheme: KnowledgeBodyRootScheme = KnowledgeBodyRootScheme.canonical_list_v1,
) -> KnowledgeBodyComponentRoots:
    groups = _component_role_groups()
    if root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2:
        component_by_role = {role: name for name, roles in groups.items() for role in roles}
        roots = calculate_merkle_roots(
            (
                InventoryRecord(
                    relative_path=item.relative_path,
                    component=component_by_role[item.role],
                    payload=item.model_dump(mode="json"),
                )
                for item in files
            ),
            components=groups,
        )
        return KnowledgeBodyComponentRoots.model_validate(roots)
    values: dict[str, str] = {}
    for name, roles in groups.items():
        values[name] = canonical_digest(
            [item.model_dump(mode="json") for item in files if item.role in roles]
        )
    return KnowledgeBodyComponentRoots.model_validate(values)


def _component_role_groups() -> Mapping[str, frozenset[KnowledgeBodyFileRole]]:
    return {
        "corpus": frozenset(
            {
                KnowledgeBodyFileRole.corpus_pointer,
                KnowledgeBodyFileRole.corpus_generation,
                KnowledgeBodyFileRole.paragraph_artifact,
                KnowledgeBodyFileRole.citation_projection,
            }
        ),
        "sources": frozenset(
            {
                KnowledgeBodyFileRole.source_original,
                KnowledgeBodyFileRole.document_artifact,
                KnowledgeBodyFileRole.ingestion_receipt,
                KnowledgeBodyFileRole.migration_receipt,
            }
        ),
        "retrieval_artifacts": frozenset(
            {
                KnowledgeBodyFileRole.learned_dense,
                KnowledgeBodyFileRole.internal_reference,
                KnowledgeBodyFileRole.hierarchical_document,
            }
        ),
        "wiki": frozenset(
            {
                KnowledgeBodyFileRole.wiki_pointer,
                KnowledgeBodyFileRole.wiki_generation,
                KnowledgeBodyFileRole.wiki_revision,
                KnowledgeBodyFileRole.wiki_receipt,
            }
        ),
        "question_graph": frozenset(
            {
                KnowledgeBodyFileRole.graph_pointer,
                KnowledgeBodyFileRole.graph_generation,
            }
        ),
        "sealed_provenance": frozenset({KnowledgeBodyFileRole.sealed_audit}),
    }


def _merkle_inventory_record(item: KnowledgeBodyFile) -> InventoryRecord:
    component_by_role = {
        role: name for name, roles in _component_role_groups().items() for role in roles
    }
    return InventoryRecord(
        relative_path=item.relative_path,
        component=component_by_role[item.role],
        payload=item.model_dump(mode="json"),
    )


def _closure_root_digest(
    *,
    files: tuple[KnowledgeBodyFile, ...],
    exclusions: tuple[KnowledgeBodyExclusion, ...],
    component_roots: KnowledgeBodyComponentRoots,
    root_scheme: KnowledgeBodyRootScheme,
) -> str:
    if root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2:
        return canonical_digest(
            {
                "root_scheme": root_scheme.value,
                "intentional_exclusions": [item.model_dump(mode="json") for item in exclusions],
                "component_roots": component_roots.model_dump(mode="json"),
            }
        )
    return canonical_digest(
        {
            "files": [item.model_dump(mode="json") for item in files],
            "intentional_exclusions": [item.model_dump(mode="json") for item in exclusions],
            "component_roots": component_roots.model_dump(mode="json"),
        }
    )


_TRANSACTION_TRANSITIONS: Mapping[
    KnowledgeBodyTransactionState,
    frozenset[KnowledgeBodyTransactionState],
] = {
    KnowledgeBodyTransactionState.prepared: frozenset(
        {
            KnowledgeBodyTransactionState.predecessor_moved,
            KnowledgeBodyTransactionState.rolled_back,
            KnowledgeBodyTransactionState.recovery_required,
        }
    ),
    KnowledgeBodyTransactionState.predecessor_moved: frozenset(
        {
            KnowledgeBodyTransactionState.successor_activated,
            KnowledgeBodyTransactionState.rolled_back,
            KnowledgeBodyTransactionState.recovery_required,
        }
    ),
    KnowledgeBodyTransactionState.successor_activated: frozenset(
        {
            KnowledgeBodyTransactionState.pointer_committed,
            KnowledgeBodyTransactionState.rolled_back,
            KnowledgeBodyTransactionState.recovery_required,
        }
    ),
    KnowledgeBodyTransactionState.pointer_committed: frozenset(
        {
            KnowledgeBodyTransactionState.projected,
            KnowledgeBodyTransactionState.completed,
            KnowledgeBodyTransactionState.recovery_required,
        }
    ),
    KnowledgeBodyTransactionState.projected: frozenset(
        {
            KnowledgeBodyTransactionState.completed,
            KnowledgeBodyTransactionState.recovery_required,
        }
    ),
    KnowledgeBodyTransactionState.completed: frozenset(
        {
            KnowledgeBodyTransactionState.compensated,
            KnowledgeBodyTransactionState.recovery_required,
        }
    ),
    KnowledgeBodyTransactionState.rolled_back: frozenset(
        {KnowledgeBodyTransactionState.recovery_required}
    ),
    KnowledgeBodyTransactionState.compensated: frozenset(
        {KnowledgeBodyTransactionState.recovery_required}
    ),
    KnowledgeBodyTransactionState.recovery_required: frozenset(),
}


def _include_generation_bound_indexes(
    root: Path,
    generation_id: str,
    selected: dict[str, KnowledgeBodyFileRole],
    include_tree: object,
) -> None:
    callback = include_tree
    assert callable(callback)
    for base, role in (
        (root / "indexes" / "learned-dense", KnowledgeBodyFileRole.learned_dense),
        (
            root / "indexes" / "internal-references",
            KnowledgeBodyFileRole.internal_reference,
        ),
    ):
        if not base.exists():
            continue
        for manifest_path in sorted(base.rglob("manifest.json")):
            payload = _read_json_object(manifest_path)
            if payload.get("generation_id") == generation_id:
                callback(manifest_path.parent, role)


def _exclusion_reason(relative: str) -> KnowledgeBodyExclusionReason | None:
    parts = PurePosixPath(relative).parts
    if not parts:
        return None
    if parts[0] in {"state", "logs"}:
        return KnowledgeBodyExclusionReason.operational_state
    if parts[0] == "runs":
        return KnowledgeBodyExclusionReason.executable_report
    if parts[0] in {"reconciliation", "reconciliation-reports"}:
        return KnowledgeBodyExclusionReason.reconciliation_report
    if parts[0] == "inbox":
        return KnowledgeBodyExclusionReason.pending_upload
    if parts[0] == "quarantine":
        return KnowledgeBodyExclusionReason.quarantine
    if parts[0] == ".scratch" or ".staging" in parts or "staging" in parts:
        return KnowledgeBodyExclusionReason.scratch
    if (
        len(parts) >= 3
        and parts[:2] == ("derived", "hierarchical-document-reading")
        and parts[2] == ".source-scope-checkpoint-staging"
    ):
        return KnowledgeBodyExclusionReason.scratch
    if parts[0] in {"embedding-cache", "reference-resolution-cache", "cache"}:
        return KnowledgeBodyExclusionReason.cache
    if len(parts) >= 2 and parts[:2] == ("indexes", "paragraph-bm25"):
        return KnowledgeBodyExclusionReason.cache
    if relative.endswith(".lock"):
        return KnowledgeBodyExclusionReason.lock_file
    if len(parts) >= 3 and parts[:2] == ("wiki-state", "wiki") and parts[2] == "transactions":
        return KnowledgeBodyExclusionReason.component_transaction
    if (
        len(parts) >= 3
        and (
            parts[0] in {"corpus", "indexes"}
            or parts[:2]
            in {
                ("wiki-state", "wiki"),
                ("wiki-state", "question-routing"),
            }
        )
        and "generations" in parts
    ):
        return KnowledgeBodyExclusionReason.inactive_generation
    if len(parts) >= 4 and parts[:4] == ("wiki-state", "wiki", "objects", "revisions"):
        return KnowledgeBodyExclusionReason.unreferenced_revision
    if len(parts) >= 3 and parts[:3] == ("wiki-state", "wiki", "receipts"):
        return KnowledgeBodyExclusionReason.component_transaction
    if len(parts) >= 3 and parts[:3] == ("wiki-state", "question-routing", "receipts"):
        return KnowledgeBodyExclusionReason.component_transaction
    if len(parts) >= 2 and parts[0] == "receipts":
        return KnowledgeBodyExclusionReason.inactive_generation
    if len(parts) >= 3 and parts[:3] == ("filestore", "originals", "duplicates"):
        return KnowledgeBodyExclusionReason.inactive_generation
    if len(parts) >= 3 and parts[:2] == ("filestore", "documents"):
        return KnowledgeBodyExclusionReason.inactive_generation
    if len(parts) >= 3 and parts[:3] == ("filestore", "originals", "accepted"):
        return KnowledgeBodyExclusionReason.inactive_generation
    if len(parts) >= 3 and parts[:3] == ("filestore", "derived", "paragraphs"):
        return KnowledgeBodyExclusionReason.inactive_generation
    if len(parts) >= 3 and parts[:3] == ("filestore", "derived", "citations"):
        return KnowledgeBodyExclusionReason.inactive_generation
    if parts[0] == "sealed-audit":
        return KnowledgeBodyExclusionReason.inactive_generation
    if len(parts) >= 2 and parts[:2] == ("indexes", "learned-dense"):
        return KnowledgeBodyExclusionReason.inactive_generation
    if len(parts) >= 2 and parts[:2] == ("indexes", "internal-references"):
        return KnowledgeBodyExclusionReason.inactive_generation
    return None


def _declared_exclusions() -> tuple[KnowledgeBodyExclusion, ...]:
    rules = {
        ".scratch/**": KnowledgeBodyExclusionReason.scratch,
        "**/*.lock": KnowledgeBodyExclusionReason.lock_file,
        "cache/**": KnowledgeBodyExclusionReason.cache,
        "corpus/generations/**": KnowledgeBodyExclusionReason.inactive_generation,
        "embedding-cache/**": KnowledgeBodyExclusionReason.cache,
        "derived/hierarchical-document-reading/.source-scope-checkpoint-staging/**": (
            KnowledgeBodyExclusionReason.scratch
        ),
        "filestore/derived/citations/**": KnowledgeBodyExclusionReason.inactive_generation,
        "filestore/derived/paragraphs/**": KnowledgeBodyExclusionReason.inactive_generation,
        "filestore/documents/**": KnowledgeBodyExclusionReason.inactive_generation,
        "filestore/originals/accepted/**": KnowledgeBodyExclusionReason.inactive_generation,
        "filestore/originals/duplicates/**": KnowledgeBodyExclusionReason.inactive_generation,
        "inbox/**": KnowledgeBodyExclusionReason.pending_upload,
        "indexes/internal-references/**": KnowledgeBodyExclusionReason.inactive_generation,
        "indexes/learned-dense/**": KnowledgeBodyExclusionReason.inactive_generation,
        "indexes/paragraph-bm25/**": KnowledgeBodyExclusionReason.cache,
        "logs/**": KnowledgeBodyExclusionReason.operational_state,
        "quarantine/**": KnowledgeBodyExclusionReason.quarantine,
        "reconciliation-reports/**": KnowledgeBodyExclusionReason.reconciliation_report,
        "reconciliation/**": KnowledgeBodyExclusionReason.reconciliation_report,
        "receipts/**": KnowledgeBodyExclusionReason.inactive_generation,
        "reference-resolution-cache/**": KnowledgeBodyExclusionReason.cache,
        "runs/**": KnowledgeBodyExclusionReason.executable_report,
        "sealed-audit/**": KnowledgeBodyExclusionReason.inactive_generation,
        "staging/**": KnowledgeBodyExclusionReason.scratch,
        "state/**": KnowledgeBodyExclusionReason.operational_state,
        "wiki-state/question-routing/generations/**": KnowledgeBodyExclusionReason.inactive_generation,
        "wiki-state/question-routing/receipts/**": KnowledgeBodyExclusionReason.component_transaction,
        "wiki-state/wiki/generations/**": KnowledgeBodyExclusionReason.inactive_generation,
        "wiki-state/wiki/objects/revisions/**": KnowledgeBodyExclusionReason.unreferenced_revision,
        "wiki-state/wiki/receipts/**": KnowledgeBodyExclusionReason.component_transaction,
        "wiki-state/wiki/staging/**": KnowledgeBodyExclusionReason.scratch,
        "wiki-state/wiki/transactions/**": KnowledgeBodyExclusionReason.component_transaction,
    }
    return tuple(
        KnowledgeBodyExclusion(relative_path=path, reason=reason)
        for path, reason in sorted(rules.items())
    )


_FCLONEFILEAT_LIBRARY: ctypes.CDLL | None = None
_FCLONEFILEAT: Callable[[int, int, bytes, int], int] | None = None
_FCLONEFILEAT_RESOLVED = False


def _darwin_fclonefileat() -> Callable[[int, int, bytes, int], int] | None:
    """Resolve macOS copy-on-write cloning once, without making it a dependency."""

    global _FCLONEFILEAT_LIBRARY, _FCLONEFILEAT, _FCLONEFILEAT_RESOLVED
    if _FCLONEFILEAT_RESOLVED:
        return _FCLONEFILEAT
    _FCLONEFILEAT_RESOLVED = True
    if sys.platform != "darwin":
        return None
    library = ctypes.CDLL(None, use_errno=True)
    try:
        function = library.fclonefileat
    except AttributeError:
        return None
    function.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    function.restype = ctypes.c_int
    _FCLONEFILEAT_LIBRARY = library
    _FCLONEFILEAT = function
    return function


def _clone_from_descriptor(source_descriptor: int, target: Path) -> bool:
    """Create a private copy-on-write file, or report that cloning is unsupported."""

    function = _darwin_fclonefileat()
    if function is None:
        return False
    directory_descriptor = os.open(
        target.parent,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
    )
    try:
        result = function(source_descriptor, directory_descriptor, os.fsencode(target.name), 0)
        if result == 0:
            return True
        error_number = ctypes.get_errno()
    finally:
        os.close(directory_descriptor)
    if error_number in {
        errno.EINVAL,
        errno.ENOSYS,
        errno.ENOTSUP,
        errno.EXDEV,
    }:
        if target.exists() and not target.is_symlink():
            target.unlink()
        return False
    raise OSError(error_number, os.strerror(error_number), target)


def _materialize_authenticated_file(
    source: Path,
    target: Path,
    expected: KnowledgeBodyFile,
) -> None:
    """Authenticate one stable source while cloning or copying it into private storage."""

    if source.is_symlink() or not source.is_file():
        raise ValueError("body source changed after its manifest inventory")
    source_descriptor = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    target_descriptor: int | None = None
    cloned = False
    try:
        before = os.fstat(source_descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_size != expected.byte_size
            or stat.S_IMODE(before.st_mode) != expected.mode
        ):
            raise ValueError("body source changed after its manifest inventory")
        cloned = _clone_from_descriptor(source_descriptor, target)
        if not cloned:
            target_descriptor = os.open(
                target,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                expected.mode,
            )
        digest = hashlib.sha256()
        byte_size = 0
        while True:
            chunk = os.read(source_descriptor, 1_048_576)
            if not chunk:
                break
            byte_size += len(chunk)
            if byte_size > expected.byte_size:
                raise ValueError("body source changed after its manifest inventory")
            digest.update(chunk)
            if target_descriptor is not None:
                view = memoryview(chunk)
                while view:
                    written = os.write(target_descriptor, view)
                    if written <= 0:
                        raise OSError("saved-body copy made no progress")
                    view = view[written:]
        after = os.fstat(source_descriptor)
        if (
            before.st_dev != after.st_dev
            or before.st_ino != after.st_ino
            or before.st_mode != after.st_mode
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or byte_size != expected.byte_size
            or f"sha256:{digest.hexdigest()}" != expected.content_digest
        ):
            raise ValueError("body source changed after its manifest inventory")
        if target_descriptor is not None:
            os.fsync(target_descriptor)
        else:
            cloned_descriptor = os.open(
                target,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            )
            try:
                os.fsync(cloned_descriptor)
            finally:
                os.close(cloned_descriptor)
    except Exception:
        if target.exists() and not target.is_symlink():
            target.unlink()
        raise
    finally:
        if target_descriptor is not None:
            os.close(target_descriptor)
        os.close(source_descriptor)
    os.chmod(target, expected.mode, follow_symlinks=False)


def _inventory_file(
    root: Path,
    relative: str,
    role: KnowledgeBodyFileRole,
) -> KnowledgeBodyFile:
    path = root / relative
    byte_size, content_digest, mode = _authenticated_file_observation(
        path,
        maximum=4_000_000_000,
    )
    return KnowledgeBodyFile(
        relative_path=relative,
        role=role,
        byte_size=byte_size,
        content_digest=content_digest,
        mode=mode,
    )


def canonical_digest_bytes(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _copy_authenticated_file(
    source: Path,
    target: Path,
    expected: KnowledgeBodyFile,
) -> None:
    if source.is_symlink() or not source.is_file():
        raise ValueError("body source changed after its manifest inventory")
    source_descriptor = os.open(
        source,
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
    )
    try:
        target_descriptor = os.open(
            target,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            expected.mode,
        )
        try:
            before = os.fstat(source_descriptor)
            if (
                not stat.S_ISREG(before.st_mode)
                or before.st_size != expected.byte_size
                or stat.S_IMODE(before.st_mode) != expected.mode
            ):
                raise ValueError("body source changed after its manifest inventory")
            digest = hashlib.sha256()
            byte_size = 0
            while True:
                chunk = os.read(source_descriptor, 1_048_576)
                if not chunk:
                    break
                byte_size += len(chunk)
                if byte_size > expected.byte_size:
                    raise ValueError("body source changed after its manifest inventory")
                digest.update(chunk)
                view = memoryview(chunk)
                while view:
                    written = os.write(target_descriptor, view)
                    if written <= 0:
                        raise OSError("saved-body copy made no progress")
                    view = view[written:]
            after = os.fstat(source_descriptor)
            if (
                before.st_dev != after.st_dev
                or before.st_ino != after.st_ino
                or before.st_mode != after.st_mode
                or before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns
                or byte_size != expected.byte_size
                or f"sha256:{digest.hexdigest()}" != expected.content_digest
            ):
                raise ValueError("body source changed after its manifest inventory")
            os.fsync(target_descriptor)
        finally:
            os.close(target_descriptor)
    finally:
        os.close(source_descriptor)
    os.chmod(target, expected.mode, follow_symlinks=False)
    observed = _inventory_file(target.parent, target.name, expected.role)
    if (
        observed.byte_size != expected.byte_size
        or observed.content_digest != expected.content_digest
        or observed.mode != expected.mode
    ):
        raise RuntimeError("saved-body copy verification failed")


def _safe_root(path: Path, *, require_exists: bool = True) -> Path:
    original = path.expanduser().absolute()
    if original == Path(original.anchor):
        raise ValueError("knowledge-body root cannot be a filesystem root")
    if original.exists() and original.is_symlink():
        raise ValueError("knowledge-body root cannot be a symbolic link")
    if require_exists and (not original.exists() or not original.is_dir()):
        raise ValueError("knowledge-body root does not exist")
    return original.resolve(strict=require_exists)


def _safe_regular_relative(root: Path, path: Path) -> str:
    absolute = path.absolute()
    if not absolute.is_relative_to(root.absolute()):
        raise ValueError("knowledge-body dependency escaped its root")
    if absolute.is_symlink() or not absolute.is_file():
        raise ValueError("knowledge-body dependency is not a regular file")
    metadata = absolute.stat(follow_symlinks=False)
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("knowledge-body dependency is not a regular file")
    return absolute.relative_to(root).as_posix()


def _verified_manifest_metadata_from_canonical_path(
    path: Path,
) -> VerifiedKnowledgeBodyManifestMetadata:
    """Authenticate large canonical manifests without copying their file array."""

    if path.is_symlink() or not path.is_file():
        raise ValueError(f"unsafe or missing file: {path}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_size > MAX_KNOWLEDGE_BODY_MANIFEST_BYTES
            or before.st_size < 3
        ):
            raise ValueError("file is not regular or exceeds its byte limit")
        with mmap.mmap(descriptor, 0, access=mmap.ACCESS_READ) as payload:
            canonical_end = before.st_size - 1
            if payload[0:1] != b"{" or payload[canonical_end:] != b"\n":
                raise ValueError("saved body manifest is not canonical JSON")
            files_marker = b',"files":['
            exclusions_marker = b'],"intentional_exclusions":'
            files_index = payload.find(files_marker, 0, canonical_end)
            exclusions_index = payload.rfind(exclusions_marker, 0, canonical_end)
            if (
                files_index <= 0
                or exclusions_index <= files_index
                or payload.find(files_marker, files_index + 1, canonical_end) >= 0
                or payload.find(exclusions_marker, exclusions_index + 1, canonical_end) >= 0
            ):
                raise ValueError(
                    "saved body manifest has no canonical file inventory boundary"
                )
            header_bytes = b"{" + payload[1:files_index] + b"}"
            tail_bytes = b"{" + payload[exclusions_index + 2 : canonical_end]
            try:
                header = json.loads(header_bytes)
                tail = json.loads(tail_bytes)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("saved body manifest metadata is invalid") from exc
            if not isinstance(header, dict) or not isinstance(tail, dict):
                raise ValueError("saved body manifest metadata is invalid")
            if (
                canonical_json_bytes(header) != header_bytes + b"\n"
                or canonical_json_bytes(tail) != tail_bytes + b"\n"
            ):
                raise ValueError("saved body manifest metadata is not canonical")

            metadata = {**header, **tail}
            metadata.pop("intentional_exclusions", None)
            metadata.pop("removed_paths", None)

            def string_field_bounds(field_name: str) -> tuple[int, int]:
                marker = b'"' + field_name.encode("ascii") + b'":'
                start = payload.find(marker, 0, canonical_end)
                if (
                    start < 1
                    or payload.find(marker, start + 1, canonical_end) >= 0
                    or payload[start - 1 : start] not in {b"{", b","}
                ):
                    raise ValueError(f"saved body manifest omits {field_name}")
                value_start = start + len(marker)
                if payload[value_start : value_start + 1] != b'"':
                    raise ValueError(
                        f"saved body manifest has an invalid {field_name} value"
                    )
                value_end = payload.find(b'"', value_start + 1, canonical_end)
                if value_end < 0 or payload[value_end + 1 : value_end + 2] != b",":
                    raise ValueError(
                        f"saved body manifest has an invalid {field_name} boundary"
                    )
                return start, value_end + 2

            manifest_start, manifest_after = string_field_bounds(
                "manifest_root_digest"
            )
            root_start: int | None = None
            root_after: int | None = None
            if (
                metadata.get("schema_version") == "ragi-knowledge-body-manifest.v1"
                and "root_scheme" in metadata
            ):
                root_start, root_after = string_field_bounds("root_scheme")

            semantic_hash = hashlib.sha256()
            manifest_root_hash = hashlib.sha256()
            view = memoryview(payload)
            try:
                if root_start is None or root_after is None:
                    semantic_hash.update(view[:canonical_end])
                    manifest_root_hash.update(view[:manifest_start])
                    manifest_root_hash.update(view[manifest_after:canonical_end])
                else:
                    if not (manifest_after <= root_start):
                        raise ValueError("saved body manifest fields are not canonical")
                    semantic_hash.update(view[:root_start])
                    semantic_hash.update(view[root_after:canonical_end])
                    manifest_root_hash.update(view[:manifest_start])
                    manifest_root_hash.update(view[manifest_after:root_start])
                    manifest_root_hash.update(view[root_after:canonical_end])
            finally:
                view.release()
            semantic_hash.update(b"\n")
            manifest_root_hash.update(b"\n")
            observed_root_digest = f"sha256:{manifest_root_hash.hexdigest()}"
            if metadata.get("manifest_root_digest") != observed_root_digest:
                raise ValueError("knowledge-body manifest root digest is invalid")
            metadata["manifest_digest"] = f"sha256:{semantic_hash.hexdigest()}"

        after = os.fstat(descriptor)
        if (
            before.st_dev != after.st_dev
            or before.st_ino != after.st_ino
            or before.st_mode != after.st_mode
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
        ):
            raise ValueError("file changed while it was authenticated")
        return VerifiedKnowledgeBodyManifestMetadata.model_validate(metadata)
    finally:
        os.close(descriptor)


def _safe_read_bytes(path: Path, *, maximum: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"unsafe or missing file: {path}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_size > maximum:
            raise ValueError("file is not regular or exceeds its byte limit")
        chunks: list[bytes] = []
        byte_size = 0
        while byte_size <= maximum:
            chunk = os.read(descriptor, min(1_048_576, maximum + 1 - byte_size))
            if not chunk:
                break
            chunks.append(chunk)
            byte_size += len(chunk)
        after = os.fstat(descriptor)
        if (
            byte_size > maximum
            or before.st_dev != after.st_dev
            or before.st_ino != after.st_ino
            or before.st_mode != after.st_mode
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or byte_size != after.st_size
        ):
            raise ValueError("file changed while it was authenticated")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _authenticated_file_observation(
    path: Path,
    *,
    maximum: int,
    check: Callable[[], None] | None = None,
) -> tuple[int, str, int]:
    """Hash one stable regular file without retaining its contents in memory."""

    if path.is_symlink() or not path.is_file():
        raise ValueError(f"unsafe or missing file: {path}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_size > maximum:
            raise ValueError("file is not regular or exceeds its byte limit")
        digest = hashlib.sha256()
        byte_size = 0
        while True:
            if check is not None:
                check()
            chunk = os.read(descriptor, 1_048_576)
            if not chunk:
                break
            byte_size += len(chunk)
            if byte_size > maximum:
                raise ValueError("file exceeds its byte limit")
            digest.update(chunk)
        after = os.fstat(descriptor)
        if (
            before.st_dev != after.st_dev
            or before.st_ino != after.st_ino
            or before.st_mode != after.st_mode
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or byte_size != after.st_size
        ):
            raise ValueError("file changed while it was authenticated")
        return (
            byte_size,
            f"sha256:{digest.hexdigest()}",
            stat.S_IMODE(after.st_mode),
        )
    finally:
        os.close(descriptor)


def _read_json_object(path: Path) -> dict[str, object]:
    value = json.loads(_safe_read_bytes(path, maximum=100_000_000))
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _all_string_values(value: object) -> frozenset[str]:
    found: set[str] = set()
    if isinstance(value, str):
        found.add(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str):
                found.add(key)
            found.update(_all_string_values(item))
    elif isinstance(value, list):
        for item in value:
            found.update(_all_string_values(item))
    return frozenset(found)


def _confined_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts or "." in path.parts:
        raise ValueError("knowledge-body paths must be confined relative paths")
    normalized = path.as_posix()
    if normalized != value or "\\" in value:
        raise ValueError("knowledge-body paths must use canonical POSIX separators")
    return normalized


def _safe_name(value: str) -> str:
    normalized = _SAFE_COMPONENT.sub("_", value).strip("._")
    if not normalized or normalized in {".", ".."}:
        raise ValueError("generated body identity cannot form a safe path component")
    return normalized[:240]


def _write_new_file(path: Path, payload: bytes, *, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        mode,
    )
    try:
        os.write(descriptor, payload)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    _sync_directory(path.parent)


def _atomic_replace_file(path: Path, payload: bytes, *, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid4().hex}.partial"
    _write_new_file(temporary, payload, mode=mode)
    os.replace(temporary, path)
    _sync_directory(path.parent)


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sync_tree(root: Path) -> None:
    for directory in sorted(
        (item for item in root.rglob("*") if item.is_dir()),
        key=lambda item: len(item.parts),
        reverse=True,
    ):
        _sync_directory(directory)
    _sync_directory(root)


__all__ = [
    "MAX_KNOWLEDGE_BODY_PACKAGE_LINEAGE",
    "ActiveKnowledgeBodyPointer",
    "AuthenticatedBodyMaterialization",
    "KnowledgeBodyBinding",
    "KnowledgeBodyClosure",
    "KnowledgeBodyComponentRoots",
    "KnowledgeBodyExclusion",
    "KnowledgeBodyExclusionReason",
    "KnowledgeBodyFile",
    "KnowledgeBodyFileRole",
    "KnowledgeBodyFilesystemJournal",
    "KnowledgeBodyInventoryDelta",
    "KnowledgeBodyLineage",
    "KnowledgeBodyMaintenanceMode",
    "KnowledgeBodyMaintenanceState",
    "KnowledgeBodyManifest",
    "KnowledgeBodyPackageProjection",
    "KnowledgeBodyReadLease",
    "KnowledgeBodyStore",
    "KnowledgeBodySwitchFault",
    "KnowledgeBodyTransactionKind",
    "KnowledgeBodyTransactionState",
    "KnowledgeBodyVersionProjectionRecord",
    "KnowledgeBodyWorkingState",
    "OperationalBodyRecordBinding",
    "VerifiedKnowledgeBodyManifestMetadata",
    "build_active_body_closure",
    "build_incremental_active_body_closure",
    "build_incremental_document_append_closure",
    "build_legacy_manifest_inventory_delta",
    "build_merkle_inventory_delta",
    "canonical_digest_bytes",
    "make_active_pointer",
    "make_compacted_knowledge_body_manifest",
    "make_filesystem_journal",
    "make_incremental_knowledge_body_manifest",
    "make_knowledge_body_manifest",
    "new_body_id",
    "new_body_instance_id",
    "new_body_transaction_id",
    "new_body_version_id",
    "reproject_knowledge_body_closure",
]
