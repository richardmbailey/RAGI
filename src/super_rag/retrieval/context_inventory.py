"""Immutable metadata inventories for token-aware hierarchical document reading."""

from __future__ import annotations

import os
import shutil
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from threading import Event
from typing import Literal, TypedDict
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.ingestion.paragraphs import LogicalParagraphStructure
from super_rag.library.contracts import CorpusSnapshot, ParagraphArtifactRef
from super_rag.locking import body_application_root, body_component_mutation_lock
from super_rag.ragi.contracts import IndexingOutcome, JobKind, JobRecord, JobState
from super_rag.ragi.database import RagiDatabase
from super_rag.retrieval.artifact_io import (
    _digest_component,
    _safe_component,
    _safe_read,
    _write_new,
)
from super_rag.retrieval.contracts import canonical_digest, canonical_json_bytes, text_digest
from super_rag.retrieval.contracts.base import SHA256_PATTERN
from super_rag.retrieval.local_index import IndexedLeaf
from super_rag.retrieval.paragraph_chunking import ParagraphRepresentationBundle


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _SectionSpecification(TypedDict):
    section_node_id: str
    normalized_heading_path: tuple[str, ...]
    display_heading_path: tuple[str, ...]
    source_order_start: int
    source_order_end: int
    ordered_source_leaf_ids: tuple[str, ...]
    source_leaf_closure_digest: str
    rendered_source_scope_digest: str
    character_count: int
    utf8_byte_count: int
    token_count: int | None


class _ScopeMeasurements(TypedDict):
    rendered_source_scope_digest: str
    character_count: int
    utf8_byte_count: int
    token_count: int | None


class InventoryAccountingDisposition(StrEnum):
    exact_tokenizer = "exact_tokenizer"
    conservative_upper_bound = "conservative_upper_bound"
    unavailable = "unavailable"


class ContextInventoryState(StrEnum):
    ready = "ready"
    deactivated = "deactivated"
    unavailable = "unavailable"


def _strip_legacy_subdocument_measurement_defaults(
    payload: dict[str, object],
) -> dict[str, object]:
    """Restore the exact pre-v2 serialization before checking historical digests."""

    documents = payload.get("documents")
    document_payloads = documents if isinstance(documents, list) else [payload]
    for document in document_payloads:
        if not isinstance(document, dict):
            continue
        for key, fields in (
            (
                "section_nodes",
                (
                    "rendered_source_scope_digest",
                    "character_count",
                    "utf8_byte_count",
                    "token_count",
                ),
            ),
            (
                "paragraphs",
                ("rendered_source_scope_digest", "utf8_byte_count", "token_count"),
            ),
            (
                "atomic_records",
                ("rendered_source_scope_digest", "utf8_byte_count", "token_count"),
            ),
        ):
            records = document.get(key)
            if not isinstance(records, list):
                continue
            for record in records:
                if not isinstance(record, dict):
                    continue
                for field in fields:
                    if record.get(field) is None:
                        record.pop(field, None)
    return payload


class ContextInventoryProfile(_FrozenModel):
    schema_version: Literal["ragi-context-inventory-profile.v1"] = (
        "ragi-context-inventory-profile.v1"
    )
    profile_id: str = Field(min_length=1, max_length=300)
    source_renderer_id: str = Field(min_length=1, max_length=300)
    accounting_profile_id: str = Field(min_length=1, max_length=300)
    tokenizer_profile_id: str | None = Field(default=None, max_length=300)
    estimator_profile_id: str | None = Field(default=None, max_length=300)
    maximum_tokens_per_utf8_byte: int | None = Field(default=None, ge=1, le=100)
    accounting_disposition: InventoryAccountingDisposition

    @model_validator(mode="after")
    def _tokenizer_matches_disposition(self) -> ContextInventoryProfile:
        exact = self.accounting_disposition == InventoryAccountingDisposition.exact_tokenizer
        bounded = (
            self.accounting_disposition == InventoryAccountingDisposition.conservative_upper_bound
        )
        if exact != (self.tokenizer_profile_id is not None):
            raise ValueError("exact inventory accounting requires exactly one tokenizer")
        if bounded != (
            self.estimator_profile_id is not None and self.maximum_tokens_per_utf8_byte is not None
        ):
            raise ValueError("conservative accounting requires one documented byte bound")
        if not bounded and (
            self.estimator_profile_id is not None or self.maximum_tokens_per_utf8_byte is not None
        ):
            raise ValueError("non-conservative accounting cannot carry a byte bound")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


CODEPOINT_CONTEXT_INVENTORY_PROFILE_V1 = ContextInventoryProfile(
    profile_id="ragi-provider-free-context-inventory.v1",
    source_renderer_id="ragi-complete-document-source-renderer.v1",
    accounting_profile_id="ragi-context-accounting-profile.v1",
    tokenizer_profile_id="ragi-codepoint-test-tokenizer.v1",
    accounting_disposition=InventoryAccountingDisposition.exact_tokenizer,
)


CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V1 = ContextInventoryProfile(
    profile_id="ragi-codex-gpt-5.6-luna-byte-bound-context-inventory.v1",
    source_renderer_id="ragi-complete-document-source-renderer.v1",
    accounting_profile_id="ragi-codex-gpt-5.6-luna-prompt-envelope.v1",
    estimator_profile_id="openai-byte-bpe-upper-bound.v1",
    maximum_tokens_per_utf8_byte=1,
    accounting_disposition=InventoryAccountingDisposition.conservative_upper_bound,
)


CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2 = ContextInventoryProfile(
    profile_id="ragi-provider-free-context-inventory.v2",
    source_renderer_id="ragi-complete-document-source-renderer.v1",
    accounting_profile_id="ragi-context-accounting-profile.v1",
    tokenizer_profile_id="ragi-codepoint-test-tokenizer.v1",
    accounting_disposition=InventoryAccountingDisposition.exact_tokenizer,
)


CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2 = ContextInventoryProfile(
    profile_id="ragi-codex-gpt-5.6-luna-byte-bound-context-inventory.v2",
    source_renderer_id="ragi-complete-document-source-renderer.v1",
    accounting_profile_id="ragi-codex-gpt-5.6-luna-prompt-envelope.v1",
    estimator_profile_id="openai-byte-bpe-upper-bound.v1",
    maximum_tokens_per_utf8_byte=1,
    accounting_disposition=InventoryAccountingDisposition.conservative_upper_bound,
)


class ContextInventorySourceRecord(_FrozenModel):
    schema_version: Literal["ragi-context-inventory-source-record.v1"] = (
        "ragi-context-inventory-source-record.v1"
    )
    source_order: int = Field(ge=0)
    source_leaf_id: str = Field(min_length=1, max_length=500)
    content_digest: str = Field(pattern=SHA256_PATTERN)
    heading_path: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    page_index: int = Field(ge=0)
    element_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    region_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100_000)
    modality: str = Field(min_length=1, max_length=100)
    character_count: int = Field(ge=1, le=5_000_000)
    utf8_byte_count: int = Field(ge=1, le=20_000_000)


class ContextInventorySectionNode(_FrozenModel):
    schema_version: Literal[
        "ragi-context-inventory-section-node.v1",
        "ragi-context-inventory-section-node.v2",
    ] = "ragi-context-inventory-section-node.v2"
    section_node_id: str = Field(min_length=1, max_length=500)
    normalized_heading_path: tuple[str, ...] = Field(min_length=1, max_length=100)
    display_heading_path: tuple[str, ...] = Field(min_length=1, max_length=100)
    parent_section_node_id: str | None = Field(default=None, max_length=500)
    child_section_node_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100_000)
    source_order_start: int = Field(ge=0)
    source_order_end: int = Field(ge=0)
    ordered_source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=1_000_000)
    source_leaf_closure_digest: str = Field(pattern=SHA256_PATTERN)
    rendered_source_scope_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    character_count: int | None = Field(default=None, ge=1, le=5_000_000)
    utf8_byte_count: int | None = Field(default=None, ge=1, le=20_000_000)
    token_count: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _range_and_closure_are_exact(self) -> ContextInventorySectionNode:
        if self.source_order_end < self.source_order_start:
            raise ValueError("section source-order range is reversed")
        if len(self.ordered_source_leaf_ids) != len(set(self.ordered_source_leaf_ids)):
            raise ValueError("section source-leaf closure contains duplicates")
        if self.source_leaf_closure_digest != canonical_digest(list(self.ordered_source_leaf_ids)):
            raise ValueError("section source-leaf closure digest differs")
        relations = (
            *((self.parent_section_node_id,) if self.parent_section_node_id else ()),
            *self.child_section_node_ids,
        )
        if self.section_node_id in relations or len(relations) != len(set(relations)):
            raise ValueError("section relationships must be unique and non-reflexive")
        measurements = (
            self.rendered_source_scope_digest,
            self.character_count,
            self.utf8_byte_count,
        )
        current = self.schema_version == "ragi-context-inventory-section-node.v2"
        if current != all(item is not None for item in measurements):
            raise ValueError("section measurement fields differ from schema version")
        if not current and self.token_count is not None:
            raise ValueError("historical section record cannot claim token accounting")
        return self


class ContextInventoryParagraphRecord(_FrozenModel):
    schema_version: Literal[
        "ragi-context-inventory-paragraph.v1",
        "ragi-context-inventory-paragraph.v2",
    ] = "ragi-context-inventory-paragraph.v2"
    paragraph_record_id: str = Field(min_length=1, max_length=500)
    paragraph_id: str = Field(min_length=1, max_length=500)
    ordered_source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    source_leaf_closure_digest: str = Field(pattern=SHA256_PATTERN)
    heading_path: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    character_count: int = Field(ge=1, le=5_000_000)
    utf8_byte_count: int | None = Field(default=None, ge=1, le=20_000_000)
    token_count: int | None = Field(default=None, ge=1)
    rendered_source_scope_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    content_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _closure_is_exact(self) -> ContextInventoryParagraphRecord:
        if len(self.ordered_source_leaf_ids) != len(set(self.ordered_source_leaf_ids)):
            raise ValueError("paragraph source-leaf closure contains duplicates")
        if self.source_leaf_closure_digest != canonical_digest(list(self.ordered_source_leaf_ids)):
            raise ValueError("paragraph source-leaf closure digest differs")
        current = self.schema_version == "ragi-context-inventory-paragraph.v2"
        if current != all(
            item is not None for item in (self.utf8_byte_count, self.rendered_source_scope_digest)
        ):
            raise ValueError("paragraph measurement fields differ from schema version")
        if not current and self.token_count is not None:
            raise ValueError("historical paragraph record cannot claim token accounting")
        return self


class ContextInventoryAtomicRecord(_FrozenModel):
    schema_version: Literal[
        "ragi-context-inventory-atomic.v1",
        "ragi-context-inventory-atomic.v2",
    ] = "ragi-context-inventory-atomic.v2"
    atomic_record_id: str = Field(min_length=1, max_length=500)
    source_leaf_id: str = Field(min_length=1, max_length=500)
    source_order: int = Field(ge=0)
    modality: str = Field(min_length=1, max_length=100)
    content_digest: str = Field(pattern=SHA256_PATTERN)
    character_count: int = Field(ge=1, le=5_000_000)
    utf8_byte_count: int | None = Field(default=None, ge=1, le=20_000_000)
    token_count: int | None = Field(default=None, ge=1)
    rendered_source_scope_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _measurements_match_version(self) -> ContextInventoryAtomicRecord:
        current = self.schema_version == "ragi-context-inventory-atomic.v2"
        if current != all(
            item is not None for item in (self.utf8_byte_count, self.rendered_source_scope_digest)
        ):
            raise ValueError("atomic measurement fields differ from schema version")
        if not current and self.token_count is not None:
            raise ValueError("historical atomic record cannot claim token accounting")
        return self


class ContextInventoryExclusionRecord(_FrozenModel):
    schema_version: Literal["ragi-context-inventory-exclusion.v1"] = (
        "ragi-context-inventory-exclusion.v1"
    )
    element_id: str = Field(min_length=1, max_length=500)
    reason: str = Field(min_length=1, max_length=200)
    assurance: str = Field(min_length=1, max_length=100)
    algorithm_version: str = Field(min_length=1, max_length=200)


class ContextInventoryDocumentRecord(_FrozenModel):
    schema_version: Literal[
        "ragi-context-inventory-document.v2",
        "ragi-context-inventory-document.v3",
    ] = "ragi-context-inventory-document.v3"
    document_id: str = Field(min_length=1, max_length=300)
    document_version: str = Field(min_length=1, max_length=300)
    raw_digest: str = Field(pattern=SHA256_PATTERN)
    paragraph_artifact_digest: str = Field(pattern=SHA256_PATTERN)
    ordered_source_records: tuple[ContextInventorySourceRecord, ...] = Field(
        min_length=1, max_length=1_000_000
    )
    section_nodes: tuple[ContextInventorySectionNode, ...] = Field(
        default_factory=tuple, max_length=1_000_000
    )
    paragraphs: tuple[ContextInventoryParagraphRecord, ...] = Field(
        min_length=1, max_length=1_000_000
    )
    atomic_records: tuple[ContextInventoryAtomicRecord, ...] = Field(
        default_factory=tuple, max_length=1_000_000
    )
    excluded_records: tuple[ContextInventoryExclusionRecord, ...] = Field(
        default_factory=tuple, max_length=1_000_000
    )
    rendered_source_scope_digest: str = Field(pattern=SHA256_PATTERN)
    character_count: int = Field(ge=1)
    utf8_byte_count: int = Field(ge=1)
    token_count: int | None = Field(default=None, ge=1)
    source_leaf_closure_digest: str = Field(pattern=SHA256_PATTERN)
    record_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _document_is_closed(self) -> ContextInventoryDocumentRecord:
        orders = tuple(record.source_order for record in self.ordered_source_records)
        if orders != tuple(sorted(orders)) or len(orders) != len(set(orders)):
            raise ValueError("document source records must have unique ordered positions")
        leaf_ids = tuple(record.source_leaf_id for record in self.ordered_source_records)
        if len(leaf_ids) != len(set(leaf_ids)):
            raise ValueError("document source records repeat a source leaf")
        if self.source_leaf_closure_digest != canonical_digest(list(leaf_ids)):
            raise ValueError("document source-leaf closure digest differs")
        if self.character_count != sum(
            item.character_count for item in self.ordered_source_records
        ):
            raise ValueError("document character count differs from source records")
        if self.utf8_byte_count != sum(
            item.utf8_byte_count for item in self.ordered_source_records
        ):
            raise ValueError("document byte count differs from source records")
        known = set(leaf_ids)
        covered = {
            leaf_id
            for paragraph in self.paragraphs
            for leaf_id in paragraph.ordered_source_leaf_ids
        } | {item.source_leaf_id for item in self.atomic_records}
        if covered != known:
            raise ValueError("paragraph and atomic records do not cover the document leaves")
        if any(
            leaf_id not in known
            for section in self.section_nodes
            for leaf_id in section.ordered_source_leaf_ids
        ):
            raise ValueError("section node contains a source leaf outside its document")
        current = self.schema_version == "ragi-context-inventory-document.v3"
        child_versions = {
            *(item.schema_version for item in self.section_nodes),
            *(item.schema_version for item in self.paragraphs),
            *(item.schema_version for item in self.atomic_records),
        }
        expected_child_versions = (
            {
                "ragi-context-inventory-section-node.v2",
                "ragi-context-inventory-paragraph.v2",
                "ragi-context-inventory-atomic.v2",
            }
            if current
            else {
                "ragi-context-inventory-section-node.v1",
                "ragi-context-inventory-paragraph.v1",
                "ragi-context-inventory-atomic.v1",
            }
        )
        if not child_versions.issubset(expected_child_versions):
            raise ValueError("document child schemas differ from document schema")
        source_by_id = {item.source_leaf_id: item for item in self.ordered_source_records}
        if current:
            for section in self.section_nodes:
                section_records = tuple(
                    source_by_id[item] for item in section.ordered_source_leaf_ids
                )
                if section.character_count != sum(item.character_count for item in section_records):
                    raise ValueError("section character count differs from source closure")
                if section.utf8_byte_count != sum(item.utf8_byte_count for item in section_records):
                    raise ValueError("section byte count differs from source closure")
            for paragraph in self.paragraphs:
                paragraph_records = tuple(
                    source_by_id[item] for item in paragraph.ordered_source_leaf_ids
                )
                if paragraph.character_count != sum(
                    item.character_count for item in paragraph_records
                ):
                    raise ValueError("paragraph character count differs from source closure")
                if paragraph.utf8_byte_count != sum(
                    item.utf8_byte_count for item in paragraph_records
                ):
                    raise ValueError("paragraph byte count differs from source closure")
            for atomic in self.atomic_records:
                source = source_by_id[atomic.source_leaf_id]
                if atomic.character_count != source.character_count:
                    raise ValueError("atomic character count differs from source closure")
                if atomic.utf8_byte_count != source.utf8_byte_count:
                    raise ValueError("atomic byte count differs from source closure")
        excluded_ids = tuple(item.element_id for item in self.excluded_records)
        if len(excluded_ids) != len(set(excluded_ids)):
            raise ValueError("document inventory repeats an excluded source element")
        admitted_element_ids = {
            element_id
            for source_record in self.ordered_source_records
            for element_id in source_record.element_ids
        }
        if admitted_element_ids & set(excluded_ids):
            raise ValueError("admitted and excluded inventory elements overlap")
        digest_payload = self.model_dump(mode="json", exclude={"record_digest"})
        if not current:
            digest_payload = _strip_legacy_subdocument_measurement_defaults(digest_payload)
        expected = canonical_digest(digest_payload)
        if self.record_digest != expected:
            raise ValueError("document inventory record digest differs")
        return self


class ContextInventoryManifest(_FrozenModel):
    schema_version: Literal["ragi-context-inventory.v1", "ragi-context-inventory.v2"] = (
        "ragi-context-inventory.v2"
    )
    inventory_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    corpus_manifest_digest: str = Field(pattern=SHA256_PATTERN)
    corpus_root_digest: str = Field(pattern=SHA256_PATTERN)
    paragraph_artifacts_digest: str = Field(pattern=SHA256_PATTERN)
    access_partition_digest: str = Field(pattern=SHA256_PATTERN)
    profile_id: str = Field(min_length=1, max_length=300)
    profile_digest: str = Field(pattern=SHA256_PATTERN)
    source_renderer_id: str = Field(min_length=1, max_length=300)
    accounting_profile_id: str = Field(min_length=1, max_length=300)
    tokenizer_profile_id: str | None = Field(default=None, max_length=300)
    estimator_profile_id: str | None = Field(default=None, max_length=300)
    maximum_tokens_per_utf8_byte: int | None = Field(default=None, ge=1, le=100)
    accounting_disposition: InventoryAccountingDisposition
    documents: tuple[ContextInventoryDocumentRecord, ...] = Field(
        min_length=1, max_length=1_000_000
    )
    manifest_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _manifest_is_closed(self) -> ContextInventoryManifest:
        ids = tuple(document.document_id for document in self.documents)
        if ids != tuple(sorted(ids)) or len(ids) != len(set(ids)):
            raise ValueError("inventory documents must be uniquely sorted")
        profile = ContextInventoryProfile(
            profile_id=self.profile_id,
            source_renderer_id=self.source_renderer_id,
            accounting_profile_id=self.accounting_profile_id,
            tokenizer_profile_id=self.tokenizer_profile_id,
            estimator_profile_id=self.estimator_profile_id,
            maximum_tokens_per_utf8_byte=self.maximum_tokens_per_utf8_byte,
            accounting_disposition=self.accounting_disposition,
        )
        if profile.digest != self.profile_digest:
            raise ValueError("context inventory profile identity differs")
        current = self.schema_version == "ragi-context-inventory.v2"
        expected_document_version = (
            "ragi-context-inventory-document.v3"
            if current
            else "ragi-context-inventory-document.v2"
        )
        if any(document.schema_version != expected_document_version for document in self.documents):
            raise ValueError("inventory document schemas differ from manifest schema")
        accounted = self.accounting_disposition in {
            InventoryAccountingDisposition.exact_tokenizer,
            InventoryAccountingDisposition.conservative_upper_bound,
        }
        token_counts = [document.token_count for document in self.documents]
        if current:
            for document in self.documents:
                token_counts.extend(record.token_count for record in document.section_nodes)
                token_counts.extend(record.token_count for record in document.paragraphs)
                token_counts.extend(record.token_count for record in document.atomic_records)
        if accounted and any(token_count is None for token_count in token_counts):
            raise ValueError("available inventory accounting requires token counts")
        if not accounted and any(token_count is not None for token_count in token_counts):
            raise ValueError("unavailable inventory accounting cannot claim token counts")
        digest_payload = self.model_dump(mode="json", exclude={"manifest_digest"})
        identity_payload = self.model_dump(mode="json", exclude={"inventory_id", "manifest_digest"})
        if not current:
            digest_payload = _strip_legacy_subdocument_measurement_defaults(digest_payload)
            identity_payload = _strip_legacy_subdocument_measurement_defaults(identity_payload)
        expected = canonical_digest(digest_payload)
        if self.manifest_digest != expected:
            raise ValueError("context inventory manifest digest differs")
        identity_digest = canonical_digest(identity_payload)
        expected_id = "context-inventory:" + identity_digest.removeprefix("sha256:")[:48]
        if self.inventory_id != expected_id:
            raise ValueError("context inventory identity differs from its manifest")
        return self


class ContextInventoryReadiness(_FrozenModel):
    schema_version: Literal["ragi-context-inventory-readiness.v1"] = (
        "ragi-context-inventory-readiness.v1"
    )
    generation_id: str
    profile_digest: str = Field(pattern=SHA256_PATTERN)
    access_partition_digest: str = Field(pattern=SHA256_PATTERN)
    state: ContextInventoryState
    manifest_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    job_id: str | None = None
    closed_reason: str | None = None


@dataclass(frozen=True, slots=True)
class OpenContextInventory:
    manifest: ContextInventoryManifest
    reused_cached_value: bool


@dataclass(frozen=True, slots=True)
class ContextInventoryJobResult:
    result_id: str
    outcome: IndexingOutcome

    def __post_init__(self) -> None:
        if not self.result_id:
            raise ValueError("context-inventory job result requires an identity")


class ContextInventoryJobQueue:
    """Submit inventory projection through the existing durable jobs table."""

    def __init__(self, database: RagiDatabase) -> None:
        self.database = database

    def submit(
        self,
        *,
        generation_id: str,
        profile_digest: str,
        idempotency_key: str,
        created_at: str,
        identity: str | None = None,
    ) -> JobRecord:
        return self.database.create_or_replay_active_index_job(
            JobRecord(
                job_id=f"job:context_inventory:{identity or uuid4().hex}",
                kind=JobKind.context_inventory,
                state=JobState.queued,
                created_at=created_at,
                updated_at=created_at,
                attempt_count=0,
                generation_id=generation_id,
                component_profile_digest=profile_digest,
                idempotency_key=idempotency_key,
            )
        )


def context_inventory_job_handler(
    *,
    library_store: object,
    artifact_store: ContextInventoryArtifactStore,
    access_partition_digest: str,
    profile: ContextInventoryProfile = CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2,
) -> Callable[[JobRecord, Event], ContextInventoryJobResult]:
    """Return a cancellation-aware handler for one authenticated generation."""

    def handle(job: JobRecord, cancellation: Event) -> ContextInventoryJobResult:
        if job.kind != JobKind.context_inventory or job.generation_id is None:
            raise ValueError("context inventory handler received another job kind")
        if job.component_profile_digest != profile.digest:
            raise ValueError("context inventory job profile differs")
        if cancellation.is_set():
            raise RuntimeError("context inventory build cancelled")
        loader = getattr(library_store, "load_snapshot", None)
        if loader is None:
            raise TypeError("library store does not expose immutable snapshots")
        snapshot = loader(job.generation_id)
        if cancellation.is_set():
            raise RuntimeError("context inventory build cancelled")
        bundle_loader = getattr(library_store, "load_paragraph_bundles", None)
        structure_loader = getattr(library_store, "load_paragraph_structures", None)
        if bundle_loader is None or structure_loader is None:
            raise TypeError("library store does not expose verified paragraph artifacts")
        inventory = build_context_inventory(
            snapshot=snapshot,
            paragraph_structures=structure_loader(snapshot),
            paragraph_bundles=bundle_loader(snapshot),
            access_partition_digest=access_partition_digest,
            profile=profile,
        )
        if cancellation.is_set():
            raise RuntimeError("context inventory build cancelled")
        artifact_store.publish(inventory)
        return ContextInventoryJobResult(
            result_id=inventory.manifest_digest,
            outcome=IndexingOutcome.published,
        )

    return handle


def _normalized_heading_path(path: Sequence[str]) -> tuple[str, ...]:
    return tuple(" ".join(item.split()).casefold() for item in path if " ".join(item.split()))


def _render_document_scope(document_id: str, leaves: Sequence[IndexedLeaf]) -> str:
    return canonical_json_bytes(
        {
            "document_id": document_id,
            "source_units": [
                {
                    "content_digest": leaf.content_digest,
                    "element_ids": leaf.element_ids,
                    "heading_path": leaf.heading_path,
                    "modality": leaf.modality,
                    "page_index": leaf.page_index,
                    "region_ids": leaf.region_ids,
                    "source_leaf_id": leaf.leaf_id,
                    "source_order": leaf.source_order,
                    "text": leaf.text,
                }
                for leaf in leaves
            ],
        }
    ).decode("utf-8")


def _source_scope_measurements(
    *,
    document_id: str,
    leaves: Sequence[IndexedLeaf],
    profile: ContextInventoryProfile,
) -> _ScopeMeasurements:
    """Measure one final source-scope rendering without claiming prompt fit."""

    rendered = _render_document_scope(document_id, leaves)
    rendered_bytes = rendered.encode("utf-8")
    token_count: int | None
    if profile.accounting_disposition == InventoryAccountingDisposition.exact_tokenizer:
        token_count = len(rendered)
    elif (
        profile.accounting_disposition == InventoryAccountingDisposition.conservative_upper_bound
        and profile.maximum_tokens_per_utf8_byte is not None
    ):
        token_count = len(rendered_bytes) * profile.maximum_tokens_per_utf8_byte
    else:
        token_count = None
    return {
        "rendered_source_scope_digest": text_digest(rendered),
        "character_count": sum(len(leaf.text) for leaf in leaves),
        "utf8_byte_count": sum(len(leaf.text.encode("utf-8")) for leaf in leaves),
        "token_count": token_count,
    }


def _section_nodes(
    *,
    generation_id: str,
    document_id: str,
    leaves: Sequence[IndexedLeaf],
    profile: ContextInventoryProfile,
) -> tuple[ContextInventorySectionNode, ...]:
    """Compile heading occurrences, keeping repeated equal labels distinct."""

    specifications: list[_SectionSpecification] = []
    starts = [
        index
        for index, leaf in enumerate(leaves)
        if leaf.modality == "heading" and _normalized_heading_path(leaf.heading_path)
    ]
    for position, start_index in enumerate(starts):
        start = leaves[start_index]
        path = _normalized_heading_path(start.heading_path)
        end_index = len(leaves)
        for candidate_index in starts[position + 1 :]:
            candidate_path = _normalized_heading_path(leaves[candidate_index].heading_path)
            if len(candidate_path) <= len(path):
                end_index = candidate_index
                break
        closure = tuple(leaf.leaf_id for leaf in leaves[start_index:end_index])
        identity_material = {
            "schema_version": "ragi-context-inventory-section-node.v1",
            "generation_id": generation_id,
            "document_id": document_id,
            "normalized_heading_path": path,
            "source_order_start": start.source_order,
            "source_order_end": leaves[end_index - 1].source_order,
            "ordered_source_leaf_ids": closure,
        }
        measurements = _source_scope_measurements(
            document_id=document_id,
            leaves=leaves[start_index:end_index],
            profile=profile,
        )
        specifications.append(
            {
                "section_node_id": (
                    "context-section:"
                    + canonical_digest(identity_material).removeprefix("sha256:")[:48]
                ),
                "normalized_heading_path": path,
                "display_heading_path": tuple(start.heading_path),
                "source_order_start": start.source_order,
                "source_order_end": leaves[end_index - 1].source_order,
                "ordered_source_leaf_ids": closure,
                "source_leaf_closure_digest": canonical_digest(list(closure)),
                "rendered_source_scope_digest": measurements["rendered_source_scope_digest"],
                "character_count": measurements["character_count"],
                "utf8_byte_count": measurements["utf8_byte_count"],
                "token_count": measurements["token_count"],
            }
        )
    parents: dict[str, str | None] = {}
    children: dict[str, list[str]] = {str(item["section_node_id"]): [] for item in specifications}
    for index, item in enumerate(specifications):
        node_id = str(item["section_node_id"])
        path = item["normalized_heading_path"]
        parent_id = None
        for candidate in reversed(specifications[:index]):
            candidate_path = candidate["normalized_heading_path"]
            if (
                len(candidate_path) + 1 == len(path)
                and path[:-1] == candidate_path
                and candidate["source_order_end"] >= item["source_order_end"]
            ):
                parent_id = str(candidate["section_node_id"])
                children[parent_id].append(node_id)
                break
        parents[node_id] = parent_id
    return tuple(
        ContextInventorySectionNode.model_validate(
            item
            | {
                "parent_section_node_id": parents[str(item["section_node_id"])],
                "child_section_node_ids": children[str(item["section_node_id"])],
            }
        )
        for item in specifications
    )


def _paragraph_records(
    *,
    structure: LogicalParagraphStructure,
    leaves_by_id: dict[str, IndexedLeaf],
    profile: ContextInventoryProfile,
) -> tuple[ContextInventoryParagraphRecord, ...]:
    records: list[ContextInventoryParagraphRecord] = []
    for paragraph in structure.paragraphs:
        closure = tuple(paragraph.source_leaf_ids)
        if not set(closure).issubset(leaves_by_id):
            raise ValueError("paragraph artifact contains a leaf outside its document")
        leaves = tuple(leaves_by_id[item] for item in closure)
        material = {
            "paragraph_id": paragraph.paragraph_id,
            "ordered_source_leaf_ids": closure,
            "content_digest": paragraph.content_digest,
        }
        measurements = _source_scope_measurements(
            document_id=structure.document_id,
            leaves=leaves,
            profile=profile,
        )
        records.append(
            ContextInventoryParagraphRecord(
                paragraph_record_id=(
                    "context-paragraph:" + canonical_digest(material).removeprefix("sha256:")[:48]
                ),
                paragraph_id=paragraph.paragraph_id,
                ordered_source_leaf_ids=closure,
                source_leaf_closure_digest=canonical_digest(list(closure)),
                heading_path=paragraph.section_path,
                content_digest=paragraph.content_digest,
                rendered_source_scope_digest=measurements["rendered_source_scope_digest"],
                character_count=measurements["character_count"],
                utf8_byte_count=measurements["utf8_byte_count"],
                token_count=measurements["token_count"],
            )
        )
    return tuple(records)


def _paragraph_artifact_digest(references: Sequence[ParagraphArtifactRef]) -> str:
    return canonical_digest([item.model_dump(mode="json") for item in references])


def build_context_inventory(
    *,
    snapshot: CorpusSnapshot,
    paragraph_structures: Sequence[LogicalParagraphStructure],
    paragraph_bundles: Sequence[ParagraphRepresentationBundle],
    access_partition_digest: str,
    profile: ContextInventoryProfile = CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2,
) -> ContextInventoryManifest:
    """Project an authenticated v5 snapshot into one metadata-only inventory."""

    snapshot = CorpusSnapshot.model_validate(snapshot.model_dump(mode="python"))
    profile = ContextInventoryProfile.model_validate(profile.model_dump(mode="python"))
    if profile.digest in {
        CODEPOINT_CONTEXT_INVENTORY_PROFILE_V1.digest,
        CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V1.digest,
    }:
        raise ValueError("built-in v1 context inventory profiles are historical read-only")
    if snapshot.schema_version != "super-rag-library-corpus.v5":
        raise ValueError("context inventory requires an authenticated v5 snapshot")
    reference_by_structure = {
        reference.structure_id: reference for reference in snapshot.paragraph_artifacts
    }
    structure_by_document: dict[str, LogicalParagraphStructure] = {}
    for supplied in paragraph_structures:
        structure = LogicalParagraphStructure.model_validate(supplied.model_dump(mode="python"))
        reference = reference_by_structure.get(structure.structure_id)
        if reference is None:
            raise ValueError("paragraph structure is outside the authenticated snapshot")
        if (
            structure.document_id != reference.document_id
            or structure.document_ir_digest != reference.document_ir_digest
            or canonical_digest(structure.model_dump(mode="json")) != reference.structure_digest
        ):
            raise ValueError("paragraph structure identity differs from its snapshot reference")
        structure_by_document[reference.document_id] = structure
    bundle_by_document: dict[str, ParagraphRepresentationBundle] = {}
    for supplied_bundle in paragraph_bundles:
        bundle = ParagraphRepresentationBundle.model_validate(
            supplied_bundle.model_dump(mode="python")
        )
        reference = reference_by_structure.get(bundle.paragraph_structure_id)
        if reference is None:
            raise ValueError("paragraph bundle is outside the authenticated snapshot")
        checks = (
            (bundle.generation_id, reference.source_generation_id),
            (bundle.bundle_id, reference.bundle_id),
            (canonical_digest(bundle.model_dump(mode="json")), reference.bundle_digest),
            (bundle.profile_digest, reference.profile_digest),
            (bundle.document_ir_digest, reference.document_ir_digest),
        )
        if any(observed != expected for observed, expected in checks):
            raise ValueError("paragraph bundle identity differs from its snapshot reference")
        bundle_by_document[reference.document_id] = bundle
    document_ids = {document.document_id for document in snapshot.documents}
    if set(bundle_by_document) != document_ids or set(structure_by_document) != document_ids:
        raise ValueError(
            "context inventory requires one paragraph structure and bundle per document"
        )

    documents: list[ContextInventoryDocumentRecord] = []
    for document in sorted(snapshot.documents, key=lambda item: item.document_id):
        leaves = tuple(
            sorted(
                (leaf for leaf in snapshot.leaves if leaf.document_id == document.document_id),
                key=lambda item: (item.source_order, item.leaf_id),
            )
        )
        if not leaves:
            raise ValueError("context inventory document has no source leaves")
        records = tuple(
            ContextInventorySourceRecord(
                source_order=leaf.source_order,
                source_leaf_id=leaf.leaf_id,
                content_digest=leaf.content_digest,
                heading_path=leaf.heading_path,
                page_index=leaf.page_index,
                element_ids=leaf.element_ids,
                region_ids=leaf.region_ids,
                modality=leaf.modality,
                character_count=len(leaf.text),
                utf8_byte_count=len(leaf.text.encode("utf-8")),
            )
            for leaf in leaves
        )
        leaves_by_id = {leaf.leaf_id: leaf for leaf in leaves}
        paragraphs = _paragraph_records(
            structure=structure_by_document[document.document_id],
            leaves_by_id=leaves_by_id,
            profile=profile,
        )
        paragraph_leaf_ids = {
            leaf_id for paragraph in paragraphs for leaf_id in paragraph.ordered_source_leaf_ids
        }
        atomic_records: list[ContextInventoryAtomicRecord] = []
        for leaf in leaves:
            if leaf.leaf_id in paragraph_leaf_ids:
                continue
            measurements = _source_scope_measurements(
                document_id=document.document_id,
                leaves=(leaf,),
                profile=profile,
            )
            atomic_records.append(
                ContextInventoryAtomicRecord(
                    atomic_record_id=(
                        "context-atomic:"
                        + canonical_digest(
                            [snapshot.generation.generation_id, leaf.leaf_id, leaf.content_digest]
                        ).removeprefix("sha256:")[:48]
                    ),
                    source_leaf_id=leaf.leaf_id,
                    source_order=leaf.source_order,
                    modality=leaf.modality,
                    content_digest=leaf.content_digest,
                    rendered_source_scope_digest=measurements["rendered_source_scope_digest"],
                    character_count=measurements["character_count"],
                    utf8_byte_count=measurements["utf8_byte_count"],
                    token_count=measurements["token_count"],
                ),
            )
        atomic = tuple(atomic_records)
        document_measurements = _source_scope_measurements(
            document_id=document.document_id,
            leaves=leaves,
            profile=profile,
        )
        admitted_element_ids = {element_id for leaf in leaves for element_id in leaf.element_ids}
        excluded = tuple(
            ContextInventoryExclusionRecord(
                element_id=decision.element_id,
                reason=decision.reason.value,
                assurance=decision.assurance.value,
                algorithm_version=decision.algorithm_version,
            )
            for decision in structure_by_document[document.document_id].exclusion_decisions
            if decision.element_id not in admitted_element_ids
        )
        reference = next(
            item
            for item in snapshot.paragraph_artifacts
            if item.document_id == document.document_id
        )
        data_json = {
            "schema_version": "ragi-context-inventory-document.v3",
            "document_id": document.document_id,
            "document_version": document.document_version,
            "raw_digest": document.raw_digest,
            "paragraph_artifact_digest": reference.bundle_digest,
            "ordered_source_records": [item.model_dump(mode="json") for item in records],
            "section_nodes": [
                item.model_dump(mode="json")
                for item in _section_nodes(
                    generation_id=snapshot.generation.generation_id,
                    document_id=document.document_id,
                    leaves=leaves,
                    profile=profile,
                )
            ],
            "paragraphs": [item.model_dump(mode="json") for item in paragraphs],
            "atomic_records": [item.model_dump(mode="json") for item in atomic],
            "excluded_records": [item.model_dump(mode="json") for item in excluded],
            **document_measurements,
            "source_leaf_closure_digest": canonical_digest([leaf.leaf_id for leaf in leaves]),
        }
        record_payload = ContextInventoryDocumentRecord.model_validate(
            data_json | {"record_digest": canonical_digest(data_json)}
        )
        documents.append(record_payload)

    paragraph_digest = _paragraph_artifact_digest(snapshot.paragraph_artifacts)
    seed: dict[str, object] = {
        "generation_id": snapshot.generation.generation_id,
        "corpus_manifest_digest": snapshot.generation.manifest_digest,
        "corpus_root_digest": snapshot.generation.corpus_root_digest,
        "paragraph_artifacts_digest": paragraph_digest,
        "access_partition_digest": access_partition_digest,
        "profile_id": profile.profile_id,
        "profile_digest": profile.digest,
        "source_renderer_id": profile.source_renderer_id,
        "accounting_profile_id": profile.accounting_profile_id,
        "tokenizer_profile_id": profile.tokenizer_profile_id,
        "estimator_profile_id": profile.estimator_profile_id,
        "maximum_tokens_per_utf8_byte": profile.maximum_tokens_per_utf8_byte,
        "accounting_disposition": profile.accounting_disposition,
        "documents": [document.model_dump(mode="json") for document in documents],
    }
    digest = canonical_digest({"schema_version": "ragi-context-inventory.v2", **seed})
    inventory_id = "context-inventory:" + digest.removeprefix("sha256:")[:48]
    return ContextInventoryManifest.model_validate(
        {
            "inventory_id": inventory_id,
            **seed,
            "manifest_digest": canonical_digest(
                {
                    "schema_version": "ragi-context-inventory.v2",
                    "inventory_id": inventory_id,
                    **seed,
                }
            ),
        }
    )


class ContextInventoryArtifactStore:
    """Descriptor-safe immutable storage with explicit activation state."""

    def __init__(self, root: Path, *, cache_limit: int = 8) -> None:
        original = root.expanduser().absolute()
        if original == Path(original.anchor):
            raise ValueError("context-inventory root cannot be a filesystem root")
        if original.exists() and original.is_symlink():
            raise ValueError("context-inventory root cannot be a symbolic link")
        self.root = original.resolve()
        self.body_application_root = body_application_root(self.root)
        self.artifacts = self.root / "context-inventories"
        application_root = self.body_application_root or self.root
        self.staging = (
            application_root / ".scratch" / "hierarchical-document-reading" / "inventories"
            if self.body_application_root is not None
            else self.root / ".context-inventory-staging"
        )
        self.mutation_lock_path = (
            application_root
            / "state"
            / "knowledge-bodies"
            / "component-locks"
            / "hierarchical-document-inventory.lock"
            if self.body_application_root is not None
            else self.root / ".context-inventory-mutation.lock"
        )
        for directory in (self.artifacts, self.staging):
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(directory, 0o700)
        self._cache_limit = cache_limit
        self._cache: OrderedDict[
            Path, tuple[bytes, tuple[int, int, int, int], ContextInventoryManifest]
        ] = OrderedDict()

    @contextmanager
    def _body_mutation(self, *, actor: str) -> Iterator[None]:
        if self.body_application_root is None:
            yield
            return
        with body_component_mutation_lock(
            self.root,
            self.mutation_lock_path,
            actor=actor,
            local_busy_message="another context-inventory mutation holds the lock",
        ):
            yield

    def _require_safe_directory(self, directory: Path) -> None:
        try:
            relative = directory.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("context inventory path escapes its artifact root") from exc
        cursor = self.root
        for component in relative.parts:
            cursor = cursor / component
            if cursor.exists() and cursor.is_symlink():
                raise ValueError("context inventory path contains a symbolic link")
        try:
            directory.resolve().relative_to(self.root)
        except ValueError as exc:
            raise ValueError("context inventory path escapes its artifact root") from exc

    def manifest_path(
        self, generation_id: str, profile_digest: str, access_partition_digest: str
    ) -> Path:
        return (
            self.artifacts
            / _safe_component(generation_id)
            / _digest_component(profile_digest)
            / _digest_component(access_partition_digest)
            / "manifest.json"
        )

    def publish(self, inventory: ContextInventoryManifest) -> ContextInventoryManifest:
        inventory = ContextInventoryManifest.model_validate(inventory.model_dump(mode="python"))
        path = self.manifest_path(
            inventory.generation_id,
            inventory.profile_digest,
            inventory.access_partition_digest,
        )
        payload = canonical_json_bytes(inventory)
        with self._body_mutation(actor="context-inventory-publish"):
            self._require_safe_directory(path.parent)
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            self._require_safe_directory(path.parent)
            staged = self.staging / f"{uuid4().hex}.json"
            _write_new(staged, payload)
            try:
                os.link(staged, path, follow_symlinks=False)
            except FileExistsError as exc:
                existing = _safe_read(path, 512 * 1024 * 1024)
                if existing != payload:
                    raise ValueError(
                        "existing context inventory has a conflicting identity"
                    ) from exc
            finally:
                staged.unlink(missing_ok=True)
        return inventory

    def open(
        self,
        *,
        generation_id: str,
        corpus_manifest_digest: str,
        corpus_root_digest: str,
        paragraph_artifacts_digest: str,
        profile_digest: str,
        access_partition_digest: str,
    ) -> OpenContextInventory:
        path = self.manifest_path(generation_id, profile_digest, access_partition_digest)
        self._require_safe_directory(path.parent)
        if (path.parent / "DEACTIVATED").exists():
            raise ValueError("context inventory is deactivated")
        payload = _safe_read(path, 512 * 1024 * 1024)
        stat = path.stat()
        signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = self._cache.get(path)
        if cached is not None and cached[0] == payload and cached[1] == signature:
            reused = True
            inventory = cached[2]
            self._cache.move_to_end(path)
        else:
            reused = False
            inventory = ContextInventoryManifest.model_validate_json(payload)
            self._cache[path] = (payload, signature, inventory)
            self._cache.move_to_end(path)
            while len(self._cache) > self._cache_limit:
                self._cache.popitem(last=False)
        checks = (
            (inventory.generation_id, generation_id, "generation"),
            (inventory.corpus_manifest_digest, corpus_manifest_digest, "corpus"),
            (inventory.corpus_root_digest, corpus_root_digest, "corpus root"),
            (inventory.paragraph_artifacts_digest, paragraph_artifacts_digest, "paragraph"),
            (inventory.profile_digest, profile_digest, "profile"),
            (inventory.access_partition_digest, access_partition_digest, "access"),
        )
        for observed, expected, label in checks:
            if observed != expected:
                raise ValueError(f"context inventory {label} identity differs")
        return OpenContextInventory(inventory, reused)

    def deactivate(
        self, generation_id: str, profile_digest: str, access_partition_digest: str
    ) -> None:
        path = self.manifest_path(generation_id, profile_digest, access_partition_digest)
        if not path.exists():
            raise FileNotFoundError(path)
        marker = path.parent / "DEACTIVATED"
        with self._body_mutation(actor="context-inventory-deactivate"):
            if not marker.exists():
                _write_new(marker, b"deactivated\n")
        self._cache.pop(path, None)

    def stored_manifests(
        self, *, generation_id: str | None = None
    ) -> tuple[ContextInventoryManifest, ...]:
        """List validated artifact identities without exposing source text."""

        generation_root = (
            self.artifacts / _safe_component(generation_id)
            if generation_id is not None
            else self.artifacts
        )
        if not generation_root.exists():
            return ()
        self._require_safe_directory(generation_root)
        manifests: list[ContextInventoryManifest] = []
        for path in sorted(generation_root.glob("**/manifest.json")):
            self._require_safe_directory(path.parent)
            manifests.append(
                ContextInventoryManifest.model_validate_json(_safe_read(path, 512 * 1024 * 1024))
            )
        return tuple(manifests)

    def deactivate_generation(self, generation_id: str) -> int:
        """Deactivate every access/profile projection for one exact generation."""

        manifests = self.stored_manifests(generation_id=generation_id)
        for inventory in manifests:
            self.deactivate(
                inventory.generation_id,
                inventory.profile_digest,
                inventory.access_partition_digest,
            )
        return len(manifests)

    def deactivate_other_generations(self, active_generation_id: str) -> int:
        """Switch active generation without deleting predecessor recovery material."""

        manifests = tuple(
            inventory
            for inventory in self.stored_manifests()
            if inventory.generation_id != active_generation_id
        )
        for inventory in manifests:
            self.deactivate(
                inventory.generation_id,
                inventory.profile_digest,
                inventory.access_partition_digest,
            )
        return len(manifests)

    def deactivate_all(self) -> int:
        """Fail closed for reset while retaining immutable recovery artifacts."""

        manifests = self.stored_manifests()
        for inventory in manifests:
            self.deactivate(
                inventory.generation_id,
                inventory.profile_digest,
                inventory.access_partition_digest,
            )
        return len(manifests)

    def remove_generation(self, generation_id: str) -> int:
        """Boundedly remove one generation only after every projection is deactivated."""

        manifests = self.stored_manifests(generation_id=generation_id)
        for inventory in manifests:
            path = self.manifest_path(
                inventory.generation_id,
                inventory.profile_digest,
                inventory.access_partition_digest,
            )
            if not (path.parent / "DEACTIVATED").exists():
                raise ValueError(
                    "every context inventory projection must be deactivated before removal"
                )
        for inventory in manifests:
            self.remove(
                inventory.generation_id,
                inventory.profile_digest,
                inventory.access_partition_digest,
            )
        return len(manifests)

    def open_for_snapshot(
        self,
        *,
        snapshot: CorpusSnapshot,
        profile: ContextInventoryProfile,
        access_partition_digest: str,
    ) -> OpenContextInventory:
        """Open only the inventory that exactly matches an authenticated snapshot."""

        snapshot = CorpusSnapshot.model_validate(snapshot.model_dump(mode="python"))
        profile = ContextInventoryProfile.model_validate(profile.model_dump(mode="python"))
        opened = self.open(
            generation_id=snapshot.generation.generation_id,
            corpus_manifest_digest=snapshot.generation.manifest_digest,
            corpus_root_digest=snapshot.generation.corpus_root_digest,
            paragraph_artifacts_digest=_paragraph_artifact_digest(snapshot.paragraph_artifacts),
            profile_digest=profile.digest,
            access_partition_digest=access_partition_digest,
        )
        expected_documents = tuple(sorted(item.document_id for item in snapshot.documents))
        if tuple(item.document_id for item in opened.manifest.documents) != expected_documents:
            raise ValueError("context inventory document closure differs from its snapshot")
        return opened

    def activate(
        self,
        *,
        generation_id: str,
        corpus_manifest_digest: str,
        corpus_root_digest: str,
        paragraph_artifacts_digest: str,
        profile_digest: str,
        access_partition_digest: str,
    ) -> None:
        path = self.manifest_path(generation_id, profile_digest, access_partition_digest)
        marker = path.parent / "DEACTIVATED"
        if not marker.exists():
            return
        marker.unlink()
        try:
            self.open(
                generation_id=generation_id,
                corpus_manifest_digest=corpus_manifest_digest,
                corpus_root_digest=corpus_root_digest,
                paragraph_artifacts_digest=paragraph_artifacts_digest,
                profile_digest=profile_digest,
                access_partition_digest=access_partition_digest,
            )
        except Exception:
            _write_new(marker, b"deactivated\n")
            raise

    def remove(self, generation_id: str, profile_digest: str, access_partition_digest: str) -> None:
        path = self.manifest_path(generation_id, profile_digest, access_partition_digest)
        if not (path.parent / "DEACTIVATED").exists():
            raise ValueError("context inventory must be deactivated before bounded removal")
        self._cache.pop(path, None)
        shutil.rmtree(path.parent)

    def readiness(
        self,
        *,
        generation_id: str,
        profile_digest: str,
        access_partition_digest: str,
        corpus_manifest_digest: str,
        corpus_root_digest: str,
        paragraph_artifacts_digest: str,
        job_id: str | None = None,
    ) -> ContextInventoryReadiness:
        path = self.manifest_path(generation_id, profile_digest, access_partition_digest)
        if (path.parent / "DEACTIVATED").exists():
            return ContextInventoryReadiness(
                generation_id=generation_id,
                profile_digest=profile_digest,
                access_partition_digest=access_partition_digest,
                state=ContextInventoryState.deactivated,
                job_id=job_id,
                closed_reason="deactivated",
            )
        try:
            opened = self.open(
                generation_id=generation_id,
                corpus_manifest_digest=corpus_manifest_digest,
                corpus_root_digest=corpus_root_digest,
                paragraph_artifacts_digest=paragraph_artifacts_digest,
                profile_digest=profile_digest,
                access_partition_digest=access_partition_digest,
            )
        except (FileNotFoundError, ValueError, OSError):
            return ContextInventoryReadiness(
                generation_id=generation_id,
                profile_digest=profile_digest,
                access_partition_digest=access_partition_digest,
                state=ContextInventoryState.unavailable,
                job_id=job_id,
                closed_reason="missing_or_invalid",
            )
        return ContextInventoryReadiness(
            generation_id=generation_id,
            profile_digest=profile_digest,
            access_partition_digest=access_partition_digest,
            state=ContextInventoryState.ready,
            manifest_digest=opened.manifest.manifest_digest,
            job_id=job_id,
        )


def build_context_inventory_for_library(
    *,
    library_store: object,
    snapshot: CorpusSnapshot,
    artifact_store: ContextInventoryArtifactStore,
    access_partition_digest: str,
    profile: ContextInventoryProfile = CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2,
) -> ContextInventoryManifest:
    """Build from verified v5 library artifacts without reopening raw source files."""

    loader = getattr(library_store, "load_paragraph_bundles", None)
    structure_loader = getattr(library_store, "load_paragraph_structures", None)
    if loader is None or structure_loader is None:
        raise TypeError("library store does not expose verified paragraph artifacts")
    bundles = loader(snapshot)
    structures = structure_loader(snapshot)
    return artifact_store.publish(
        build_context_inventory(
            snapshot=snapshot,
            paragraph_structures=structures,
            paragraph_bundles=bundles,
            access_partition_digest=access_partition_digest,
            profile=profile,
        )
    )


__all__ = [
    "CODEPOINT_CONTEXT_INVENTORY_PROFILE_V1",
    "CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2",
    "CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V1",
    "CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2",
    "ContextInventoryArtifactStore",
    "ContextInventoryAtomicRecord",
    "ContextInventoryDocumentRecord",
    "ContextInventoryExclusionRecord",
    "ContextInventoryJobQueue",
    "ContextInventoryJobResult",
    "ContextInventoryManifest",
    "ContextInventoryParagraphRecord",
    "ContextInventoryProfile",
    "ContextInventoryReadiness",
    "ContextInventorySectionNode",
    "ContextInventorySourceRecord",
    "ContextInventoryState",
    "InventoryAccountingDisposition",
    "OpenContextInventory",
    "build_context_inventory",
    "build_context_inventory_for_library",
    "context_inventory_job_handler",
]
