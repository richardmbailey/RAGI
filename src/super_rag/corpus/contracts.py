"""Strict manifest v2 records for immutable corpus generations."""

from __future__ import annotations

from collections import Counter
from enum import StrEnum
from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.corpus.canonical import (
    CANONICAL_JSON_VERSION,
    ContentHash,
    HashDomain,
    canonical_json_bytes,
    hash_content,
)
from super_rag.corpus.vectors import VectorSpecification

MANIFEST_SCHEMA_VERSION: Literal["super-rag-corpus-manifest.v2"] = (
    "super-rag-corpus-manifest.v2"
)


class GenerationState(StrEnum):
    provisional = "provisional"
    final = "final"


class DocumentLifecycleStatus(StrEnum):
    active = "active"
    draft = "draft"
    superseded = "superseded"
    withdrawn = "withdrawn"


class AccessScope(StrEnum):
    public = "public"
    internal = "internal"
    restricted = "restricted"
    denied = "denied"


class ReconstructionStatus(StrEnum):
    complete = "complete"
    partial = "partial"
    quarantined = "quarantined"


class ComponentDecision(StrEnum):
    approved = "approved"
    rejected = "rejected"
    quarantined = "quarantined"


class QualityDecision(StrEnum):
    allowed = "allowed"
    review_required = "review_required"
    rejected = "rejected"


class HistoricalBlobDisposition(StrEnum):
    retained = "retained"
    access_restricted = "access_restricted"
    cryptographically_erased = "cryptographically_erased"
    legally_deleted = "legally_deleted"


class _FrozenRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def _normalize_strings_and_lists(self) -> _FrozenRecord:
        for field_name in type(self).model_fields:
            value = getattr(self, field_name)
            if isinstance(value, str):
                cleaned = value.strip()
                if not cleaned:
                    raise ValueError(f"{field_name} must be non-empty")
                if cleaned != value:
                    object.__setattr__(self, field_name, cleaned)
            if isinstance(value, list) and value and all(type(item) is str for item in value):
                cleaned_values = [item.strip() for item in value]
                if any(not item for item in cleaned_values):
                    raise ValueError(f"{field_name} cannot contain empty values")
                if len(cleaned_values) != len(set(cleaned_values)):
                    raise ValueError(f"{field_name} cannot contain duplicate values")
                if cleaned_values != value:
                    object.__setattr__(self, field_name, cleaned_values)
        return self


class GenerationRecord(_FrozenRecord):
    record_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    depends_on_ids: list[str] = Field(default_factory=list, max_length=100_000)


class ComponentRecord(GenerationRecord):
    component_id: str = Field(min_length=1, max_length=500)
    version: str = Field(min_length=1, max_length=200)
    licence_id: str = Field(min_length=1, max_length=200)
    decision: ComponentDecision
    binary_artifact: ContentHash


class RegisteredDocumentRecord(GenerationRecord):
    document_id: str = Field(min_length=1, max_length=500)
    status: DocumentLifecycleStatus
    access_scope: AccessScope
    registry_artifact: ContentHash

    @model_validator(mode="after")
    def _status_matches_access(self) -> RegisteredDocumentRecord:
        if self.status == DocumentLifecycleStatus.withdrawn and self.access_scope != AccessScope.denied:
            raise ValueError("withdrawn documents require denied access")
        if self.status == DocumentLifecycleStatus.active and self.access_scope == AccessScope.denied:
            raise ValueError("active documents cannot have denied access")
        return self


class RawSourceRecord(GenerationRecord):
    document_record_id: str = Field(min_length=1, max_length=500)
    source_uri: str = Field(min_length=1, max_length=4_000)
    raw_artifact: ContentHash


class ReconstructionRecord(GenerationRecord):
    document_record_id: str = Field(min_length=1, max_length=500)
    raw_source_record_id: str | None = Field(default=None, max_length=500)
    status: ReconstructionStatus
    preflight_artifact: ContentHash | None = None
    reconstruction_artifact: ContentHash | None = None
    document_ir_artifact: ContentHash | None = None
    page_classification_artifacts: list[ContentHash] = Field(
        default_factory=list, max_length=100_000
    )
    component_registry_artifact: ContentHash | None = None

    @model_validator(mode="after")
    def _status_matches_artifact(self) -> ReconstructionRecord:
        if self.status == ReconstructionStatus.complete and (
            self.preflight_artifact is None
            or self.reconstruction_artifact is None
            or self.document_ir_artifact is None
            or not self.page_classification_artifacts
            or self.component_registry_artifact is None
        ):
            raise ValueError(
                "complete reconstruction requires preflight, decision, DocumentIR, "
                "page-classification, and component-registry artifacts"
            )
        return self


class ParseObservationRecord(GenerationRecord):
    reconstruction_record_id: str = Field(min_length=1, max_length=500)
    component_record_id: str = Field(min_length=1, max_length=500)
    observation_artifact: ContentHash


class ProjectionRecord(GenerationRecord):
    reconstruction_record_id: str = Field(min_length=1, max_length=500)
    markdown_artifact: ContentHash
    mapping_artifact: ContentHash


class SourceLeafRecord(GenerationRecord):
    document_record_id: str = Field(min_length=1, max_length=500)
    projection_record_id: str | None = Field(default=None, max_length=500)
    content_artifact: ContentHash | None
    extraction_assurance: Literal[
        "unverified", "single_route", "cross_checked", "human_reviewed"
    ]
    element_ids: list[str] = Field(default_factory=list, max_length=100_000)
    region_ids: list[str] = Field(default_factory=list, max_length=100_000)
    revoked: bool

    @model_validator(mode="after")
    def _readable_leaf_has_valid_projection(self) -> SourceLeafRecord:
        if not self.revoked and self.content_artifact is None:
            raise ValueError("readable source leaves require a content artifact")
        if (
            not self.revoked
            and self.extraction_assurance != "unverified"
            and self.projection_record_id is None
        ):
            raise ValueError("verified source leaves require a projection record")
        return self


class DerivedRepresentationRecord(GenerationRecord):
    representation_kind: str = Field(min_length=1, max_length=200)
    source_leaf_record_ids: list[str] = Field(min_length=1, max_length=100_000)
    representation_artifact: ContentHash
    specification_artifact: ContentHash


class GraphNodeRecord(GenerationRecord):
    source_leaf_record_ids: list[str] = Field(min_length=1, max_length=100_000)
    node_artifact: ContentHash


class GraphEdgeRecord(GenerationRecord):
    from_node_record_id: str = Field(min_length=1, max_length=500)
    to_node_record_id: str = Field(min_length=1, max_length=500)
    source_leaf_record_ids: list[str] = Field(min_length=1, max_length=100_000)
    relation: str = Field(min_length=1, max_length=500)
    edge_artifact: ContentHash

    @model_validator(mode="after")
    def _edge_is_not_self_loop(self) -> GraphEdgeRecord:
        if self.from_node_record_id == self.to_node_record_id:
            raise ValueError("graph edges cannot be self loops")
        return self


class EmbeddingInputRecord(GenerationRecord):
    input_record_ids: list[str] = Field(min_length=1, max_length=100_000)
    input_artifact: ContentHash


class EmbeddingSpecificationRecord(GenerationRecord):
    component_record_id: str = Field(min_length=1, max_length=500)
    vector_specification: VectorSpecification
    specification_artifact: ContentHash


class VectorRecord(GenerationRecord):
    embedding_input_record_id: str = Field(min_length=1, max_length=500)
    embedding_specification_record_id: str = Field(min_length=1, max_length=500)
    vector_artifact: ContentHash


class IndexPublicationRecord(GenerationRecord):
    backend_id: str = Field(min_length=1, max_length=500)
    namespace: str = Field(min_length=1, max_length=1_000)
    vector_record_ids: list[str] = Field(min_length=1, max_length=1_000_000)
    ready: bool
    receipt_artifact: ContentHash


class QualityDecisionRecord(GenerationRecord):
    target_record_id: str = Field(min_length=1, max_length=500)
    decision: QualityDecision
    reviewer_reference: str = Field(min_length=1, max_length=500)
    decision_artifact: ContentHash


class WithdrawalRecord(GenerationRecord):
    document_record_id: str = Field(min_length=1, max_length=500)
    revoked_source_leaf_record_ids: list[str] = Field(
        min_length=1, max_length=10_000_000
    )
    disposition: HistoricalBlobDisposition
    authorized_role: str = Field(min_length=1, max_length=300)
    reason: str = Field(min_length=1, max_length=8_000)
    destruction_receipt_artifact: ContentHash | None = None

    @model_validator(mode="after")
    def _destruction_has_receipt(self) -> WithdrawalRecord:
        destructive = {
            HistoricalBlobDisposition.cryptographically_erased,
            HistoricalBlobDisposition.legally_deleted,
        }
        if self.disposition in destructive and self.destruction_receipt_artifact is None:
            raise ValueError("destructive disposition requires a destruction receipt")
        if self.disposition not in destructive and self.destruction_receipt_artifact is not None:
            raise ValueError("non-destructive disposition cannot claim a destruction receipt")
        return self


AnyGenerationRecord: TypeAlias = Annotated[
    ComponentRecord
    | RegisteredDocumentRecord
    | RawSourceRecord
    | ReconstructionRecord
    | ParseObservationRecord
    | ProjectionRecord
    | SourceLeafRecord
    | DerivedRepresentationRecord
    | GraphNodeRecord
    | GraphEdgeRecord
    | EmbeddingInputRecord
    | EmbeddingSpecificationRecord
    | VectorRecord
    | IndexPublicationRecord
    | QualityDecisionRecord
    | WithdrawalRecord,
    Field(discriminator=None),
]


class CorpusGenerationManifest(_FrozenRecord):
    schema_version: Literal["super-rag-corpus-manifest.v2"] = MANIFEST_SCHEMA_VERSION
    generation_id: str = Field(min_length=1, max_length=500)
    sequence: int = Field(ge=0)
    predecessor_generation_id: str | None = Field(default=None, max_length=500)
    state: GenerationState
    components: list[ComponentRecord] = Field(default_factory=list, max_length=10_000)
    registered_documents: list[RegisteredDocumentRecord] = Field(
        default_factory=list, max_length=1_000_000
    )
    raw_sources: list[RawSourceRecord] = Field(default_factory=list, max_length=1_000_000)
    reconstructions: list[ReconstructionRecord] = Field(
        default_factory=list, max_length=1_000_000
    )
    parse_observations: list[ParseObservationRecord] = Field(
        default_factory=list, max_length=10_000_000
    )
    projections: list[ProjectionRecord] = Field(default_factory=list, max_length=1_000_000)
    source_leaves: list[SourceLeafRecord] = Field(
        default_factory=list, max_length=10_000_000
    )
    derived_representations: list[DerivedRepresentationRecord] = Field(
        default_factory=list, max_length=10_000_000
    )
    graph_nodes: list[GraphNodeRecord] = Field(default_factory=list, max_length=10_000_000)
    graph_edges: list[GraphEdgeRecord] = Field(default_factory=list, max_length=20_000_000)
    embedding_inputs: list[EmbeddingInputRecord] = Field(
        default_factory=list, max_length=10_000_000
    )
    embedding_specifications: list[EmbeddingSpecificationRecord] = Field(
        default_factory=list, max_length=100_000
    )
    vectors: list[VectorRecord] = Field(default_factory=list, max_length=10_000_000)
    index_publications: list[IndexPublicationRecord] = Field(
        default_factory=list, max_length=100_000
    )
    quality_decisions: list[QualityDecisionRecord] = Field(
        default_factory=list, max_length=10_000_000
    )
    withdrawals: list[WithdrawalRecord] = Field(default_factory=list, max_length=1_000_000)
    required_index_record_ids: list[str] = Field(default_factory=list, max_length=100_000)

    @model_validator(mode="after")
    def _validate_manifest(self) -> CorpusGenerationManifest:
        if self.predecessor_generation_id == self.generation_id:
            raise ValueError("a generation cannot be its own predecessor")
        if self.sequence > 1 and self.predecessor_generation_id is None:
            raise ValueError("non-initial generations require a predecessor")
        records = self.all_records()
        record_ids = [record.record_id for record in records]
        duplicates = sorted(
            record_id for record_id, count in Counter(record_ids).items() if count > 1
        )
        if duplicates:
            raise ValueError(f"duplicate record IDs: {duplicates}")
        mixed = sorted(
            {record.generation_id for record in records if record.generation_id != self.generation_id}
        )
        if mixed:
            raise ValueError(f"manifest contains mixed generations: {mixed}")
        duplicate_document_ids = sorted(
            document_id
            for document_id, count in Counter(
                record.document_id for record in self.registered_documents
            ).items()
            if count > 1
        )
        if duplicate_document_ids:
            raise ValueError(
                f"duplicate registered document IDs: {duplicate_document_ids}"
            )
        record_by_id = {record.record_id: record for record in records}
        self._validate_references(record_by_id)
        self._reject_dependency_cycles(record_by_id)
        self._validate_document_safety(record_by_id)
        if self.state == GenerationState.final:
            self._validate_final(record_by_id)
        return self

    def all_records(self) -> list[GenerationRecord]:
        return [
            *self.components,
            *self.registered_documents,
            *self.raw_sources,
            *self.reconstructions,
            *self.parse_observations,
            *self.projections,
            *self.source_leaves,
            *self.derived_representations,
            *self.graph_nodes,
            *self.graph_edges,
            *self.embedding_inputs,
            *self.embedding_specifications,
            *self.vectors,
            *self.index_publications,
            *self.quality_decisions,
            *self.withdrawals,
        ]

    def artifact_references(self) -> list[ContentHash]:
        artifacts: list[ContentHash] = []
        for record in self.all_records():
            for value in record.__dict__.values():
                if isinstance(value, ContentHash):
                    artifacts.append(value)
                elif isinstance(value, list):
                    artifacts.extend(
                        item for item in value if isinstance(item, ContentHash)
                    )
        return artifacts

    def corpus_root_identity(self) -> ContentHash:
        """Return a stable root over the generation's unique immutable artifacts."""

        leaves = sorted(
            {
                (
                    artifact.algorithm,
                    artifact.domain.value,
                    artifact.canonicalization_version,
                    artifact.digest,
                    artifact.size_bytes,
                )
                for artifact in self.artifact_references()
            }
        )
        payload = canonical_json_bytes(
            {
                "schema_version": "super-rag-corpus-root.v1",
                "artifact_leaves": [
                    {
                        "algorithm": algorithm,
                        "domain": domain,
                        "canonicalization_version": version,
                        "digest": digest,
                        "size_bytes": size_bytes,
                    }
                    for algorithm, domain, version, digest, size_bytes in leaves
                ],
            }
        )
        return hash_content(
            payload,
            domain=HashDomain.canonical_json,
            canonicalization_version=CANONICAL_JSON_VERSION,
        )

    def _validate_references(self, records: dict[str, GenerationRecord]) -> None:
        for record in records.values():
            for reference_id, expected_types in _typed_references(record):
                referenced = records.get(reference_id)
                if referenced is None:
                    raise ValueError(
                        f"record {record.record_id!r} references unknown record {reference_id!r}"
                    )
                if expected_types and not isinstance(referenced, expected_types):
                    names = sorted(record_type.__name__ for record_type in expected_types)
                    raise ValueError(
                        f"record {record.record_id!r} reference {reference_id!r} has wrong "
                        f"type; expected {names}"
                    )

    def _reject_dependency_cycles(self, records: dict[str, GenerationRecord]) -> None:
        graph = {
            record_id: [reference_id for reference_id, _ in _typed_references(record)]
            for record_id, record in records.items()
        }
        state: dict[str, int] = {}
        for start in graph:
            if state.get(start) == 2:
                continue
            stack: list[tuple[str, int]] = [(start, 0)]
            while stack:
                record_id, dependency_index = stack[-1]
                if state.get(record_id, 0) == 0:
                    state[record_id] = 1
                dependencies = graph[record_id]
                if dependency_index >= len(dependencies):
                    state[record_id] = 2
                    stack.pop()
                    continue
                dependency_id = dependencies[dependency_index]
                stack[-1] = (record_id, dependency_index + 1)
                dependency_state = state.get(dependency_id, 0)
                if dependency_state == 1:
                    raise ValueError(
                        f"manifest dependency cycle includes {dependency_id!r}"
                    )
                if dependency_state == 0:
                    stack.append((dependency_id, 0))

    def _validate_document_safety(self, records: dict[str, GenerationRecord]) -> None:
        documents = {
            record.record_id: record
            for record in records.values()
            if isinstance(record, RegisteredDocumentRecord)
        }
        for leaf in self.source_leaves:
            document = documents[leaf.document_record_id]
            if (
                document.status == DocumentLifecycleStatus.withdrawn
                or document.access_scope == AccessScope.denied
            ) and not leaf.revoked:
                raise ValueError("withdrawn or denied documents require revoked leaves")
        revoked_leaf_ids = {leaf.record_id for leaf in self.source_leaves if leaf.revoked}
        derived_records: list[
            DerivedRepresentationRecord | GraphNodeRecord | GraphEdgeRecord
        ] = [*self.derived_representations, *self.graph_nodes, *self.graph_edges]
        for record in derived_records:
            if revoked_leaf_ids.intersection(record.source_leaf_record_ids):
                raise ValueError("derived artifacts cannot reference revoked leaves")
        projection_leaf_ids: dict[str, set[str]] = {}
        for leaf in self.source_leaves:
            if leaf.projection_record_id is not None:
                projection_leaf_ids.setdefault(leaf.projection_record_id, set()).add(
                    leaf.record_id
                )
        for embedding_input in self.embedding_inputs:
            directly_referenced_leaf_ids = {
                record_id
                for record_id in embedding_input.input_record_ids
                if isinstance(records[record_id], SourceLeafRecord)
            }
            projection_referenced_leaf_ids = {
                leaf_id
                for record_id in embedding_input.input_record_ids
                if isinstance(records[record_id], ProjectionRecord)
                for leaf_id in projection_leaf_ids.get(record_id, set())
            }
            if revoked_leaf_ids.intersection(
                directly_referenced_leaf_ids | projection_referenced_leaf_ids
            ):
                raise ValueError("embedding inputs cannot reference revoked leaves")
        withdrawn_document_ids = {
            record.record_id
            for record in documents.values()
            if record.status == DocumentLifecycleStatus.withdrawn
        }
        withdrawal_document_ids = {record.document_record_id for record in self.withdrawals}
        if len(withdrawal_document_ids) != len(self.withdrawals):
            raise ValueError("a withdrawn document can have only one current disposition")
        if self.state != GenerationState.provisional and (
            withdrawn_document_ids - withdrawal_document_ids
        ):
            raise ValueError("withdrawn documents require withdrawal records")
        leaf_by_id = {record.record_id: record for record in self.source_leaves}
        raw_document_ids = {record.document_record_id for record in self.raw_sources}
        reconstruction_document_ids = {
            record.document_record_id for record in self.reconstructions
        }
        reconstruction_ids = {
            record.record_id: record.document_record_id
            for record in self.reconstructions
        }
        projection_document_ids = {
            reconstruction_ids[record.reconstruction_record_id]
            for record in self.projections
        }
        destructive = {
            HistoricalBlobDisposition.cryptographically_erased,
            HistoricalBlobDisposition.legally_deleted,
        }
        for withdrawal in self.withdrawals:
            document = documents[withdrawal.document_record_id]
            if document.status != DocumentLifecycleStatus.withdrawn:
                raise ValueError("withdrawal records must target withdrawn documents")
            document_leaf_ids = {
                leaf.record_id
                for leaf in self.source_leaves
                if leaf.document_record_id == withdrawal.document_record_id
            }
            if set(withdrawal.revoked_source_leaf_record_ids) != document_leaf_ids:
                raise ValueError("withdrawal records must enumerate every source leaf")
            if any(
                not leaf_by_id[record_id].revoked
                for record_id in withdrawal.revoked_source_leaf_record_ids
            ):
                raise ValueError("withdrawal records may reference only revoked leaves")
            if withdrawal.disposition in destructive:
                if any(
                    leaf_by_id[record_id].content_artifact is not None
                    for record_id in withdrawal.revoked_source_leaf_record_ids
                ):
                    raise ValueError(
                        "destructive withdrawal leaves cannot retain content artifacts"
                    )
                if withdrawal.document_record_id in (
                    raw_document_ids
                    | reconstruction_document_ids
                    | projection_document_ids
                ):
                    raise ValueError(
                        "destructive withdrawals cannot retain source or reconstruction artifacts"
                    )

    def _validate_final(self, records: dict[str, GenerationRecord]) -> None:
        if self.sequence < 1:
            raise ValueError("final manifests require a positive generation sequence")
        if any(component.decision != ComponentDecision.approved for component in self.components):
            raise ValueError("final manifests may reference only approved components")
        has_active_documents = any(
            document.status == DocumentLifecycleStatus.active
            for document in self.registered_documents
        )
        if has_active_documents and not self.required_index_record_ids:
            raise ValueError("final manifests require at least one versioned index publication")
        index_by_id = {record.record_id: record for record in self.index_publications}
        missing_indices = sorted(set(self.required_index_record_ids) - set(index_by_id))
        if missing_indices:
            raise ValueError(f"required index publications are missing: {missing_indices}")
        unready = sorted(
            record_id
            for record_id in self.required_index_record_ids
            if not index_by_id[record_id].ready
        )
        if unready:
            raise ValueError(f"required index publications must be ready: {unready}")
        required_indexes = [index_by_id[record_id] for record_id in self.required_index_record_ids]
        provider_keys = [(record.backend_id, record.namespace) for record in required_indexes]
        if len(provider_keys) != len(set(provider_keys)):
            raise ValueError("required provider index namespaces must be unique")
        mutable_aliases = {"current", "default", "latest", "live", "production", "prod"}
        unsafe_namespaces = sorted(
            record.namespace
            for record in required_indexes
            if record.namespace.strip().lower() in mutable_aliases
        )
        if unsafe_namespaces:
            raise ValueError(
                f"required indexes cannot use mutable provider aliases: {unsafe_namespaces}"
            )
        allowed_targets = {
            decision.target_record_id
            for decision in self.quality_decisions
            if decision.decision == QualityDecision.allowed
        }
        required_quality_targets = {
            reconstruction.record_id
            for reconstruction in self.reconstructions
            if reconstruction.status == ReconstructionStatus.complete
        } | set(self.required_index_record_ids)
        missing_quality = sorted(required_quality_targets - allowed_targets)
        if missing_quality:
            raise ValueError(f"final manifest lacks allowed quality decisions: {missing_quality}")
        raw_documents = {record.document_record_id for record in self.raw_sources}
        complete_documents = {
            record.document_record_id
            for record in self.reconstructions
            if record.status == ReconstructionStatus.complete
        }
        usable_leaf_documents = {
            record.document_record_id for record in self.source_leaves if not record.revoked
        }
        for document in self.registered_documents:
            if document.status != DocumentLifecycleStatus.active:
                continue
            if document.record_id not in raw_documents:
                raise ValueError(f"active document {document.record_id!r} lacks a raw source")
            if document.record_id not in complete_documents:
                raise ValueError(
                    f"active document {document.record_id!r} lacks complete reconstruction"
                )
            if document.record_id not in usable_leaf_documents:
                raise ValueError(f"active document {document.record_id!r} lacks usable leaves")

def _typed_references(
    record: GenerationRecord,
) -> list[tuple[str, tuple[type[GenerationRecord], ...]]]:
    references: list[tuple[str, tuple[type[GenerationRecord], ...]]] = [
        (record_id, ()) for record_id in record.depends_on_ids
    ]
    if isinstance(record, RawSourceRecord):
        references.append((record.document_record_id, (RegisteredDocumentRecord,)))
    elif isinstance(record, ReconstructionRecord):
        references.append((record.document_record_id, (RegisteredDocumentRecord,)))
        if record.raw_source_record_id is not None:
            references.append((record.raw_source_record_id, (RawSourceRecord,)))
    elif isinstance(record, ParseObservationRecord):
        references.extend(
            [
                (record.reconstruction_record_id, (ReconstructionRecord,)),
                (record.component_record_id, (ComponentRecord,)),
            ]
        )
    elif isinstance(record, ProjectionRecord):
        references.append((record.reconstruction_record_id, (ReconstructionRecord,)))
    elif isinstance(record, SourceLeafRecord):
        references.append((record.document_record_id, (RegisteredDocumentRecord,)))
        if record.projection_record_id is not None:
            references.append((record.projection_record_id, (ProjectionRecord,)))
    elif isinstance(record, DerivedRepresentationRecord | GraphNodeRecord):
        references.extend(
            (record_id, (SourceLeafRecord,))
            for record_id in record.source_leaf_record_ids
        )
    elif isinstance(record, GraphEdgeRecord):
        references.extend(
            [
                (record.from_node_record_id, (GraphNodeRecord,)),
                (record.to_node_record_id, (GraphNodeRecord,)),
            ]
        )
        references.extend(
            (record_id, (SourceLeafRecord,))
            for record_id in record.source_leaf_record_ids
        )
    elif isinstance(record, EmbeddingInputRecord):
        allowed = (
            SourceLeafRecord,
            DerivedRepresentationRecord,
            GraphNodeRecord,
            GraphEdgeRecord,
            ProjectionRecord,
        )
        references.extend((record_id, allowed) for record_id in record.input_record_ids)
    elif isinstance(record, EmbeddingSpecificationRecord):
        references.append((record.component_record_id, (ComponentRecord,)))
    elif isinstance(record, VectorRecord):
        references.extend(
            [
                (record.embedding_input_record_id, (EmbeddingInputRecord,)),
                (
                    record.embedding_specification_record_id,
                    (EmbeddingSpecificationRecord,),
                ),
            ]
        )
    elif isinstance(record, IndexPublicationRecord):
        references.extend(
            (record_id, (VectorRecord,)) for record_id in record.vector_record_ids
        )
    elif isinstance(record, QualityDecisionRecord):
        references.append((record.target_record_id, (GenerationRecord,)))
    elif isinstance(record, WithdrawalRecord):
        references.append((record.document_record_id, (RegisteredDocumentRecord,)))
        references.extend(
            (record_id, (SourceLeafRecord,))
            for record_id in record.revoked_source_leaf_record_ids
        )
    return references


def record_reference_ids(record: GenerationRecord) -> list[str]:
    """Return every explicit and typed dependency used by manifest validation."""

    return [record_id for record_id, _ in _typed_references(record)]


__all__ = [
    "MANIFEST_SCHEMA_VERSION",
    "AccessScope",
    "ComponentDecision",
    "ComponentRecord",
    "CorpusGenerationManifest",
    "DerivedRepresentationRecord",
    "DocumentLifecycleStatus",
    "EmbeddingInputRecord",
    "EmbeddingSpecificationRecord",
    "GenerationRecord",
    "GenerationState",
    "GraphEdgeRecord",
    "GraphNodeRecord",
    "HistoricalBlobDisposition",
    "IndexPublicationRecord",
    "ParseObservationRecord",
    "ProjectionRecord",
    "QualityDecision",
    "QualityDecisionRecord",
    "RawSourceRecord",
    "ReconstructionRecord",
    "ReconstructionStatus",
    "RegisteredDocumentRecord",
    "SourceLeafRecord",
    "VectorRecord",
    "WithdrawalRecord",
    "record_reference_ids",
]
