"""Provider-free document routing and bounded routed-local union contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.admission import SourcePolicyRecord
from super_rag.retrieval.contracts import (
    DerivedRepresentationRef,
    GenerationRef,
    RepresentationGranularity,
    RepresentationKind,
    RepresentationModality,
    RepresentationUse,
    SourceLeafRef,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.learned_retrieval_contracts import (
    EmbeddingProjectionInput,
    EmbeddingProjectionProfile,
    EmbeddingRepresentationKind,
)
from super_rag.retrieval.local_index import (
    IndexedLeaf,
    LocalIndexDocument,
    LocalIndexDocumentLexicalIndex,
    representation_index_document,
)
from super_rag.retrieval.representations import RepresentationArtifact
from super_rag.runner import RetrievalObservation


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RoutedLocalKind(StrEnum):
    paragraph_child_parent = "paragraph_child_parent"
    structured_table = "structured_table"
    eligible_structure = "eligible_structure"
    internal_reference = "internal_reference"


class RouteDisposition(StrEnum):
    allowed = "allowed"
    below_allowlist_depth = "below_allowlist_depth"


class DocumentRoutingProfile(_FrozenModel):
    """Document routing requires explicit activation in development."""

    schema_version: Literal["ragi-document-routing-profile.v1"] = "ragi-document-routing-profile.v1"
    profile_id: str = Field(min_length=1, max_length=300)
    activation: Literal["explicit_development_only"] = "explicit_development_only"
    projection_generator_id: str = Field(min_length=1, max_length=300)
    deterministic_answer_stub_id: str = Field(min_length=1, max_length=300)
    maximum_projection_characters: int = Field(ge=1, le=16_384)
    document_candidate_depth: int = Field(ge=1, le=8)
    allowlist_depth: int = Field(ge=1, le=8)
    pre_assessment_capacity: int = Field(ge=1, le=20)
    protected_global_original_slots: int = Field(ge=1, le=10)
    maximum_routed_local_slots: int = Field(ge=1, le=10)
    paragraph_slot_ceiling: int = Field(ge=0, le=6)
    structured_table_slot_ceiling: int = Field(ge=0, le=2)
    semantic_input_ceiling: int = Field(ge=1, le=64)
    final_evidence_ceiling: int = Field(ge=1, le=64)

    @property
    def profile_digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))

    @model_validator(mode="after")
    def _capacities_are_closed(self) -> DocumentRoutingProfile:
        if self.allowlist_depth > self.document_candidate_depth:
            raise ValueError("document allowlist depth exceeds candidate depth")
        if self.protected_global_original_slots > self.pre_assessment_capacity:
            raise ValueError("protected global slots exceed pre-assessment capacity")
        if self.maximum_routed_local_slots > self.pre_assessment_capacity:
            raise ValueError("routed-local slots exceed pre-assessment capacity")
        if (
            self.paragraph_slot_ceiling + self.structured_table_slot_ceiling
            > self.maximum_routed_local_slots
        ):
            raise ValueError("representation slot ceilings exceed routed-local capacity")
        if self.semantic_input_ceiling < self.pre_assessment_capacity:
            raise ValueError("semantic-input ceiling is below the pre-assessment capacity")
        if self.final_evidence_ceiling < self.pre_assessment_capacity:
            raise ValueError("final-evidence ceiling is below the pre-assessment capacity")
        return self


RAGI_DOCUMENT_ROUTING_PROVIDER_FREE_PHASE1 = DocumentRoutingProfile(
    profile_id="ragi-document-routing-provider-free-phase1.v1",
    projection_generator_id="ragi-extractive-document-routing-projection.v1",
    deterministic_answer_stub_id="ragi-source-closed-answer-stub.v1",
    # Reserve space for the learned projection's authenticated representation label.
    maximum_projection_characters=16_000,
    document_candidate_depth=8,
    allowlist_depth=8,
    pre_assessment_capacity=20,
    protected_global_original_slots=4,
    maximum_routed_local_slots=10,
    paragraph_slot_ceiling=6,
    structured_table_slot_ceiling=2,
    semantic_input_ceiling=64,
    final_evidence_ceiling=64,
)


class DocumentRoutingProjectionManifest(_FrozenModel):
    """Content-safe immutable identity of one routing projection access partition."""

    schema_version: Literal["ragi-document-routing-projection-manifest.v1"] = (
        "ragi-document-routing-projection-manifest.v1"
    )
    manifest_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    corpus_manifest_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    access_domain_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    access_scope: tuple[str, ...] = Field(min_length=1, max_length=100)
    access_scope_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    route_profile_id: str = Field(min_length=1, max_length=300)
    route_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    learned_projection_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    ordered_representation_ids: tuple[str, ...] = Field(min_length=1, max_length=1_000_000)
    ordered_index_document_ids: tuple[str, ...] = Field(min_length=1, max_length=1_000_000)
    source_leaf_closure_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    projection_records_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    embedding_input_records_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    embedding_specification_record_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    manifest_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _manifest_is_exact(self) -> DocumentRoutingProjectionManifest:
        if self.access_scope != tuple(sorted(set(self.access_scope))):
            raise ValueError("document routing manifest access scope is not canonical")
        if self.access_scope_digest != canonical_digest({"access_scope": self.access_scope}):
            raise ValueError("document routing manifest access-scope digest differs")
        if len(self.ordered_representation_ids) != len(set(self.ordered_representation_ids)):
            raise ValueError("document routing manifest repeats a representation")
        if len(self.ordered_index_document_ids) != len(set(self.ordered_index_document_ids)):
            raise ValueError("document routing manifest repeats an index document")
        if len(self.ordered_representation_ids) != len(self.ordered_index_document_ids):
            raise ValueError("document routing manifest row identities differ")
        expected_digest = canonical_digest(
            self.model_dump(mode="json", exclude={"manifest_id", "manifest_digest"})
        )
        if self.manifest_digest != expected_digest:
            raise ValueError("document routing projection manifest digest differs")
        expected_id = "document-routing-projection-manifest:" + expected_digest.removeprefix(
            "sha256:"
        )
        if self.manifest_id != expected_id:
            raise ValueError("document routing projection manifest identity differs")
        return self


@dataclass(frozen=True, slots=True)
class DocumentRoutingIndexPartition:
    """Runtime indexes and inputs authenticated by one immutable projection manifest."""

    manifest: DocumentRoutingProjectionManifest
    lexical_index: LocalIndexDocumentLexicalIndex
    embedding_inputs: tuple[EmbeddingProjectionInput, ...]

    def __post_init__(self) -> None:
        if self.lexical_index.receipt.generation_id != self.manifest.generation_id:
            raise ValueError("document routing partition lexical generation differs")
        if self.lexical_index.receipt.ordered_index_document_ids != (
            self.manifest.ordered_index_document_ids
        ):
            raise ValueError("document routing partition lexical row identities differ")
        if tuple(item.input_id for item in self.embedding_inputs) != (
            self.manifest.ordered_index_document_ids
        ):
            raise ValueError("document routing partition learned row identities differ")


class DocumentRouteHit(_FrozenModel):
    document_id: str = Field(min_length=1, max_length=500)
    index_document_id: str = Field(min_length=1, max_length=500)
    native_rank: int = Field(ge=1, le=8)
    score: float = Field(allow_inf_nan=False)
    method: Literal["lexical_bm25"] = "lexical_bm25"
    disposition: RouteDisposition


class DocumentAllowlistDecision(_FrozenModel):
    profile_id: str = Field(min_length=1, max_length=300)
    profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    generation_id: str = Field(min_length=1, max_length=500)
    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    hits: tuple[DocumentRouteHit, ...] = Field(max_length=8)
    allowed_document_ids: tuple[str, ...] = Field(max_length=8)

    @model_validator(mode="after")
    def _allowlist_matches_hits(self) -> DocumentAllowlistDecision:
        if len(self.allowed_document_ids) != len(set(self.allowed_document_ids)):
            raise ValueError("document allowlist identities must be unique")
        hit_index_ids = tuple(hit.index_document_id for hit in self.hits)
        if len(hit_index_ids) != len(set(hit_index_ids)):
            raise ValueError("document route-hit identities must be unique")
        if tuple(hit.native_rank for hit in self.hits) != tuple(range(1, len(self.hits) + 1)):
            raise ValueError("document route-hit ranks must be contiguous")
        selected = tuple(
            hit.document_id for hit in self.hits if hit.disposition == RouteDisposition.allowed
        )
        if selected != self.allowed_document_ids:
            raise ValueError("document allowlist differs from its selected route hits")
        return self


class RoutedLocalCandidateAttribution(_FrozenModel):
    candidate_id: str = Field(min_length=1, max_length=500)
    source_leaf_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    route_kind: RoutedLocalKind
    native_rank: int = Field(ge=1, le=100_000)


class RoutedCapacityDecision(_FrozenModel):
    profile_id: str = Field(min_length=1, max_length=300)
    pre_assessment_capacity: int = Field(ge=1, le=20)
    semantic_input_ceiling: int = Field(ge=1, le=64)
    final_evidence_ceiling: int = Field(ge=1, le=64)
    protected_global_candidate_ids: tuple[str, ...] = Field(max_length=10)
    admitted_routed_local_candidate_ids: tuple[str, ...] = Field(max_length=10)
    retained_global_tail_candidate_ids: tuple[str, ...] = Field(max_length=20)
    selected_candidate_ids: tuple[str, ...] = Field(max_length=20)
    pruned_global_candidate_ids: tuple[str, ...] = Field(max_length=20)
    pruned_routed_local_candidate_ids: tuple[str, ...] = Field(max_length=20)

    @model_validator(mode="after")
    def _selected_pool_is_closed(self) -> RoutedCapacityDecision:
        expected = (
            *self.protected_global_candidate_ids,
            *self.admitted_routed_local_candidate_ids,
            *self.retained_global_tail_candidate_ids,
        )
        if expected != self.selected_candidate_ids:
            raise ValueError("selected pool differs from its capacity partitions")
        if len(expected) != len(set(expected)):
            raise ValueError("selected candidate identities must be unique")
        if set(expected) & set(self.pruned_global_candidate_ids):
            raise ValueError("selected candidates cannot also be pruned globally")
        if set(expected) & set(self.pruned_routed_local_candidate_ids):
            raise ValueError("selected candidates cannot also be pruned locally")
        if len(self.pruned_global_candidate_ids) != len(set(self.pruned_global_candidate_ids)):
            raise ValueError("pruned global candidate identities must be unique")
        if len(self.pruned_routed_local_candidate_ids) != len(
            set(self.pruned_routed_local_candidate_ids)
        ):
            raise ValueError("pruned routed-local candidate identities must be unique")
        if len(expected) > self.pre_assessment_capacity:
            raise ValueError("selected candidates exceed pre-assessment capacity")
        if self.semantic_input_ceiling < self.pre_assessment_capacity:
            raise ValueError("semantic-input ceiling is below pre-assessment capacity")
        if self.final_evidence_ceiling < self.pre_assessment_capacity:
            raise ValueError("final-evidence ceiling is below pre-assessment capacity")
        return self


class DocumentRoutingObservation(_FrozenModel):
    schema_version: Literal["ragi-document-routing-observation.v1"] = (
        "ragi-document-routing-observation.v1"
    )
    route_profile_id: str = Field(min_length=1, max_length=300)
    route_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    allowlist: DocumentAllowlistDecision
    routed_local_attribution: tuple[RoutedLocalCandidateAttribution, ...] = Field(max_length=20)
    capacity: RoutedCapacityDecision
    provider_dispatch_count: Literal[0] = 0
    deterministic_answer_stub_call_count: int = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _profile_bindings_are_closed(self) -> DocumentRoutingObservation:
        if (
            self.allowlist.profile_id != self.route_profile_id
            or self.allowlist.profile_digest != self.route_profile_digest
            or self.capacity.profile_id != self.route_profile_id
        ):
            raise ValueError("document routing observation profile bindings differ")
        return self


class ScopedRetrievalProvider(Protocol):
    name: str

    def retrieve(
        self,
        query: str,
        *,
        generation: GenerationRef,
    ) -> RetrievalObservation: ...

    def retrieve_scoped(
        self,
        query: str,
        *,
        generation: GenerationRef,
        allowed_document_ids: frozenset[str],
    ) -> RetrievalObservation: ...


class DeterministicRoutedAnswerStub:
    """Compose only selected exact source text after routed capacity pruning."""

    def __init__(self, *, stub_id: str) -> None:
        self.stub_id = stub_id
        self.call_count = 0
        self.last_query_digest: str | None = None
        self.last_evidence_ids: tuple[str, ...] = ()

    def compose(
        self,
        query: str,
        *,
        source_leaves: Sequence[SourceLeafRef],
        returned_text_by_evidence_id: Mapping[str, str],
    ) -> str:
        if not source_leaves:
            raise ValueError("deterministic answer stub requires selected source evidence")
        missing = sorted(
            source.evidence_id
            for source in source_leaves
            if source.evidence_id not in returned_text_by_evidence_id
        )
        if missing:
            raise ValueError(f"deterministic answer stub lacks source text: {missing}")
        self.call_count += 1
        self.last_query_digest = text_digest(query)
        self.last_evidence_ids = tuple(source.evidence_id for source in source_leaves)
        return "\n\n".join(
            f"{returned_text_by_evidence_id[source.evidence_id]} {source.citation_label}"
            for source in source_leaves
        )


def build_extract_document_routing_projections(
    leaves: Sequence[IndexedLeaf],
    *,
    document_titles: Mapping[str, str],
    access_scope_by_document: Mapping[str, tuple[str, ...]],
    profile: DocumentRoutingProfile = RAGI_DOCUMENT_ROUTING_PROVIDER_FREE_PHASE1,
) -> tuple[RepresentationArtifact, ...]:
    """Build deterministic routing-only document projections from authenticated leaves."""

    if not leaves:
        raise ValueError("document routing projection requires source leaves")
    generation_ids = {leaf.generation_id for leaf in leaves}
    if len(generation_ids) != 1:
        raise ValueError("document routing projection cannot mix corpus generations")
    grouped: dict[str, list[IndexedLeaf]] = {}
    for leaf in sorted(
        leaves, key=lambda item: (item.document_id, item.source_order, item.leaf_id)
    ):
        grouped.setdefault(leaf.document_id, []).append(leaf)
    missing_titles = sorted(set(grouped) - set(document_titles))
    missing_access = sorted(set(grouped) - set(access_scope_by_document))
    if missing_titles:
        raise ValueError(f"document routing projection lacks titles: {missing_titles}")
    if missing_access:
        raise ValueError(f"document routing projection lacks access scopes: {missing_access}")

    artifacts: list[RepresentationArtifact] = []
    specification = {
        "generator_id": profile.projection_generator_id,
        "maximum_projection_characters": profile.maximum_projection_characters,
        "ordering": "document-id-then-source-order-then-leaf-id",
        "content": "title-heading-path-routing-context-source-text-extractive",
    }
    specification_digest = canonical_digest(specification)
    for document_id, document_leaves in grouped.items():
        access_scope = access_scope_by_document[document_id]
        if not access_scope:
            raise ValueError("document routing projection requires an access scope")
        if len(access_scope) != len(set(access_scope)):
            raise ValueError("document routing access scope identities must be unique")
        parts = [document_titles[document_id].strip()]
        for leaf in document_leaves:
            if leaf.heading_path:
                parts.append(" > ".join(leaf.heading_path))
            if leaf.routing_context:
                parts.extend(leaf.routing_context)
            parts.append(leaf.text)
        projection_text = "\n\n".join(part for part in parts if part)
        projection_text = projection_text[: profile.maximum_projection_characters]
        if not projection_text:
            raise ValueError("document routing projection is empty")
        source_leaf_ids = tuple(leaf.leaf_id for leaf in document_leaves)
        input_digest = canonical_digest(
            {
                "document_id": document_id,
                "title": document_titles[document_id],
                "source_leaves": [
                    {
                        "leaf_id": leaf.leaf_id,
                        "content_digest": leaf.content_digest,
                        "heading_path": leaf.heading_path,
                        "routing_context": leaf.routing_context,
                    }
                    for leaf in document_leaves
                ],
                "access_scope": access_scope,
                "specification_digest": specification_digest,
            }
        )
        identity = canonical_digest(
            {
                "generation_id": document_leaves[0].generation_id,
                "document_id": document_id,
                "input_digest": input_digest,
                "content_digest": text_digest(projection_text),
                "specification_digest": specification_digest,
            }
        ).removeprefix("sha256:")[:32]
        artifacts.append(
            RepresentationArtifact(
                reference=DerivedRepresentationRef(
                    representation_id=f"representation:document-routing:{identity}",
                    generation_id=document_leaves[0].generation_id,
                    kind=RepresentationKind.contextual_text,
                    source_leaf_ids=list(source_leaf_ids),
                    content_digest=text_digest(projection_text),
                    input_digest=input_digest,
                    generator_type=profile.projection_generator_id,
                    generator_version="v1",
                    permitted_use=RepresentationUse.routing_only,
                    modality=RepresentationModality.text,
                    granularity=RepresentationGranularity.document,
                    taint_access_scope=list(access_scope),
                    specification_digest=specification_digest,
                ),
                retrieval_text=projection_text,
            )
        )
    return tuple(artifacts)


def document_routing_index(
    artifacts: Sequence[RepresentationArtifact],
    *,
    source_leaves: Mapping[str, IndexedLeaf],
) -> LocalIndexDocumentLexicalIndex:
    documents: list[LocalIndexDocument] = []
    for artifact in artifacts:
        if artifact.reference.permitted_use != RepresentationUse.routing_only:
            raise ValueError("document routing index accepts routing-only representations")
        if artifact.reference.granularity != RepresentationGranularity.document:
            raise ValueError("document routing index requires document granularity")
        missing_source_leaf_ids = sorted(
            set(artifact.reference.source_leaf_ids) - set(source_leaves)
        )
        if missing_source_leaf_ids:
            raise ValueError(
                "document routing representation does not close to known source leaves: "
                f"{missing_source_leaf_ids}"
            )
        closure_documents = {
            source_leaves[leaf_id].document_id for leaf_id in artifact.reference.source_leaf_ids
        }
        if len(closure_documents) != 1:
            raise ValueError("document routing representation does not close to one document")
        closure_generations = {
            source_leaves[leaf_id].generation_id for leaf_id in artifact.reference.source_leaf_ids
        }
        if closure_generations != {artifact.reference.generation_id}:
            raise ValueError("document routing representation source generation differs")
        documents.append(
            representation_index_document(
                artifact,
                source_leaves=dict(source_leaves),
            )
        )
    return LocalIndexDocumentLexicalIndex(documents)


def compile_document_routing_embedding_inputs(
    artifacts: Sequence[RepresentationArtifact],
    *,
    source_leaves: Mapping[str, IndexedLeaf],
    document_titles: Mapping[str, str],
    required_access_scope: frozenset[str],
) -> tuple[EmbeddingProjectionInput, ...]:
    """Adapt one routing-only access partition to the existing learned-index input."""

    if not required_access_scope:
        raise ValueError("document routing learned input requires an access partition")
    selected: list[RepresentationArtifact] = []
    for artifact in artifacts:
        reference = artifact.reference
        if reference.permitted_use != RepresentationUse.routing_only:
            raise ValueError("document routing learned input accepts routing-only artifacts")
        if (
            reference.kind != RepresentationKind.contextual_text
            or reference.granularity != RepresentationGranularity.document
        ):
            raise ValueError("document routing learned input requires document projections")
        access_scope = tuple(reference.taint_access_scope)
        if len(access_scope) != len(set(access_scope)):
            raise ValueError("document routing learned input repeats an access identity")
        if frozenset(access_scope) == required_access_scope:
            selected.append(artifact)
    if not selected:
        raise ValueError("document routing learned input has no artifact in the access partition")

    lexical = document_routing_index(selected, source_leaves=source_leaves)
    documents_by_representation = {
        document.representation_id: document for document in lexical.documents
    }
    inputs: list[EmbeddingProjectionInput] = []
    for artifact in selected:
        reference = artifact.reference
        document = documents_by_representation[reference.representation_id]
        title = document_titles.get(document.document_id, "")
        if not title or title != title.strip():
            raise ValueError("document routing learned input requires an exact document title")
        inputs.append(
            EmbeddingProjectionInput(
                input_id=document.index_document_id,
                generation_id=document.generation_id,
                document_id=document.document_id,
                representation_id=reference.representation_id,
                representation_kind=EmbeddingRepresentationKind.document_routing,
                document_title=title,
                heading_path=document.heading_path,
                routing_context=document.routing_context,
                content=document.text,
                content_digest=document.content_digest,
                source_leaf_ids=document.source_leaf_ids,
                access_scope=tuple(reference.taint_access_scope),
                source_order=document.source_order,
            )
        )
    return tuple(
        sorted(
            inputs,
            key=lambda item: (
                item.document_id,
                item.source_order,
                item.representation_id,
            ),
        )
    )


def build_document_routing_index_partition(
    artifacts: Sequence[RepresentationArtifact],
    *,
    source_leaves: Mapping[str, IndexedLeaf],
    document_titles: Mapping[str, str],
    required_access_scope: frozenset[str],
    corpus_manifest_digest: str,
    access_domain_digest: str,
    learned_projection_profile: EmbeddingProjectionProfile,
    profile: DocumentRoutingProfile = RAGI_DOCUMENT_ROUTING_PROVIDER_FREE_PHASE1,
) -> DocumentRoutingIndexPartition:
    """Build lexical and learned inputs from one immutable routing partition."""

    inputs = compile_document_routing_embedding_inputs(
        artifacts,
        source_leaves=source_leaves,
        document_titles=document_titles,
        required_access_scope=required_access_scope,
    )
    artifacts_by_representation = {
        artifact.reference.representation_id: artifact for artifact in artifacts
    }
    ordered_artifacts = tuple(
        artifacts_by_representation[item.representation_id] for item in inputs
    )
    lexical = document_routing_index(ordered_artifacts, source_leaves=source_leaves)
    specification_digest = canonical_digest(
        {
            "adapter_id": "ragi-document-routing-learned-input-adapter.v1",
            "route_profile": profile.model_dump(mode="json"),
            "learned_projection_profile": learned_projection_profile.model_dump(mode="json"),
        }
    )
    data = {
        "generation_id": inputs[0].generation_id,
        "corpus_manifest_digest": corpus_manifest_digest,
        "access_domain_digest": access_domain_digest,
        "access_scope": tuple(sorted(required_access_scope)),
        "access_scope_digest": canonical_digest(
            {"access_scope": tuple(sorted(required_access_scope))}
        ),
        "route_profile_id": profile.profile_id,
        "route_profile_digest": profile.profile_digest,
        "learned_projection_profile_digest": learned_projection_profile.digest,
        "ordered_representation_ids": tuple(item.representation_id for item in inputs),
        "ordered_index_document_ids": tuple(item.input_id for item in inputs),
        "source_leaf_closure_digest": canonical_digest([item.source_leaf_ids for item in inputs]),
        "projection_records_digest": canonical_digest(
            [artifact.reference.model_dump(mode="json") for artifact in ordered_artifacts]
        ),
        "embedding_input_records_digest": canonical_digest(
            [item.model_dump(mode="json") for item in inputs]
        ),
        "embedding_specification_record_digest": specification_digest,
    }
    manifest_digest = canonical_digest(
        {
            "schema_version": "ragi-document-routing-projection-manifest.v1",
            **data,
        }
    )
    manifest = DocumentRoutingProjectionManifest(
        manifest_id="document-routing-projection-manifest:"
        + manifest_digest.removeprefix("sha256:"),
        generation_id=inputs[0].generation_id,
        corpus_manifest_digest=corpus_manifest_digest,
        access_domain_digest=access_domain_digest,
        access_scope=tuple(sorted(required_access_scope)),
        access_scope_digest=canonical_digest(
            {"access_scope": tuple(sorted(required_access_scope))}
        ),
        route_profile_id=profile.profile_id,
        route_profile_digest=profile.profile_digest,
        learned_projection_profile_digest=learned_projection_profile.digest,
        ordered_representation_ids=tuple(item.representation_id for item in inputs),
        ordered_index_document_ids=tuple(item.input_id for item in inputs),
        source_leaf_closure_digest=canonical_digest([item.source_leaf_ids for item in inputs]),
        projection_records_digest=canonical_digest(
            [artifact.reference.model_dump(mode="json") for artifact in ordered_artifacts]
        ),
        embedding_input_records_digest=canonical_digest(
            [item.model_dump(mode="json") for item in inputs]
        ),
        embedding_specification_record_digest=specification_digest,
        manifest_digest=manifest_digest,
    )
    return DocumentRoutingIndexPartition(
        manifest=manifest,
        lexical_index=lexical,
        embedding_inputs=inputs,
    )


def select_document_allowlist(
    query: str,
    *,
    generation_id: str,
    index: LocalIndexDocumentLexicalIndex,
    profile: DocumentRoutingProfile = RAGI_DOCUMENT_ROUTING_PROVIDER_FREE_PHASE1,
) -> DocumentAllowlistDecision:
    if index.receipt.generation_id != generation_id:
        raise ValueError("document routing index belongs to another corpus generation")
    hits = index.search(query, top_k=profile.document_candidate_depth)
    documents_by_index_id = {document.index_document_id: document for document in index.documents}
    selected_document_ids: list[str] = []
    route_hits: list[DocumentRouteHit] = []
    for hit in hits:
        document_id = documents_by_index_id[hit.index_document_id].document_id
        selected = (
            document_id not in selected_document_ids
            and len(selected_document_ids) < profile.allowlist_depth
        )
        if selected:
            selected_document_ids.append(document_id)
        route_hits.append(
            DocumentRouteHit(
                document_id=document_id,
                index_document_id=hit.index_document_id,
                native_rank=hit.rank,
                score=hit.score,
                disposition=(
                    RouteDisposition.allowed if selected else RouteDisposition.below_allowlist_depth
                ),
            )
        )
    return DocumentAllowlistDecision(
        profile_id=profile.profile_id,
        profile_digest=profile.profile_digest,
        generation_id=generation_id,
        query_digest=text_digest(query),
        hits=tuple(route_hits),
        allowed_document_ids=tuple(selected_document_ids),
    )


def allocate_routed_local_capacity(
    *,
    global_candidate_ids: Sequence[str],
    routed_local_candidates: Sequence[RoutedLocalCandidateAttribution],
    profile: DocumentRoutingProfile = RAGI_DOCUMENT_ROUTING_PROVIDER_FREE_PHASE1,
    protected_global_candidate_ids: Sequence[str] | None = None,
    route_slot_ceilings: Mapping[RoutedLocalKind, int] | None = None,
    reallocate_unused_route_slots: bool = False,
) -> RoutedCapacityDecision:
    global_ids = tuple(dict.fromkeys(global_candidate_ids))
    protected = (
        global_ids[: profile.protected_global_original_slots]
        if protected_global_candidate_ids is None
        else tuple(protected_global_candidate_ids)
    )
    if (
        not protected
        or len(protected) > 10
        or len(protected) != len(set(protected))
        or tuple(identity for identity in global_ids if identity in set(protected)) != protected
    ):
        raise ValueError("protected global candidate identities are invalid")
    selected_ids = set(protected)
    routed_ids: list[str] = []
    pruned_routed_ids: list[str] = []
    representation_ceilings = dict(
        route_slot_ceilings
        or {
            RoutedLocalKind.paragraph_child_parent: profile.paragraph_slot_ceiling,
            RoutedLocalKind.structured_table: profile.structured_table_slot_ceiling,
        }
    )
    if (
        not representation_ceilings
        or any(limit < 0 for limit in representation_ceilings.values())
        or sum(representation_ceilings.values()) > profile.maximum_routed_local_slots
        or any(
            candidate.route_kind not in representation_ceilings
            for candidate in routed_local_candidates
        )
    ):
        raise ValueError("routed-local representation ceilings are invalid")
    representation_counts = {kind: 0 for kind in representation_ceilings}
    deferred: list[RoutedLocalCandidateAttribution] = []
    for candidate in routed_local_candidates:
        identity = candidate.candidate_id
        eligible = (
            identity not in selected_ids
            and len(routed_ids) < profile.maximum_routed_local_slots
            and representation_counts[candidate.route_kind]
            < representation_ceilings[candidate.route_kind]
            and len(protected) + len(routed_ids) < profile.pre_assessment_capacity
        )
        if eligible:
            routed_ids.append(identity)
            selected_ids.add(identity)
            representation_counts[candidate.route_kind] += 1
        elif identity not in selected_ids:
            deferred.append(candidate)
    if reallocate_unused_route_slots:
        for candidate in deferred:
            if (
                len(routed_ids) == profile.maximum_routed_local_slots
                or len(protected) + len(routed_ids) == profile.pre_assessment_capacity
            ):
                break
            if candidate.candidate_id not in selected_ids:
                routed_ids.append(candidate.candidate_id)
                selected_ids.add(candidate.candidate_id)
    pruned_routed_ids.extend(
        candidate.candidate_id
        for candidate in deferred
        if candidate.candidate_id not in selected_ids
    )
    remaining_capacity = profile.pre_assessment_capacity - len(selected_ids)
    retained_tail = tuple(
        identity for identity in global_ids[len(protected) :] if identity not in selected_ids
    )[:remaining_capacity]
    selected_ids.update(retained_tail)
    pruned_global = tuple(identity for identity in global_ids if identity not in selected_ids)
    selected = (*protected, *routed_ids, *retained_tail)
    return RoutedCapacityDecision(
        profile_id=profile.profile_id,
        pre_assessment_capacity=profile.pre_assessment_capacity,
        semantic_input_ceiling=profile.semantic_input_ceiling,
        final_evidence_ceiling=profile.final_evidence_ceiling,
        protected_global_candidate_ids=protected,
        admitted_routed_local_candidate_ids=tuple(routed_ids),
        retained_global_tail_candidate_ids=retained_tail,
        selected_candidate_ids=selected,
        pruned_global_candidate_ids=pruned_global,
        pruned_routed_local_candidate_ids=tuple(dict.fromkeys(pruned_routed_ids)),
    )


class DocumentRoutedRetrievalProvider:
    """Opt-in wrapper that preserves the baseline provider when routing is disabled."""

    def __init__(
        self,
        baseline_provider: ScopedRetrievalProvider,
        *,
        routing_index: LocalIndexDocumentLexicalIndex | None = None,
        routing_profile: DocumentRoutingProfile | None = None,
        answer_stub: DeterministicRoutedAnswerStub | None = None,
    ) -> None:
        if (routing_index is None) != (routing_profile is None):
            raise ValueError("routing index and profile must be supplied together")
        if (routing_profile is None) != (answer_stub is None):
            raise ValueError("routed development profile and answer stub must be supplied together")
        if (
            routing_profile is not None
            and answer_stub is not None
            and answer_stub.stub_id != routing_profile.deterministic_answer_stub_id
        ):
            raise ValueError("deterministic answer stub identity differs from routing profile")
        self.baseline_provider = baseline_provider
        self.routing_index = routing_index
        self.routing_profile = routing_profile
        self.answer_stub = answer_stub
        self.name = (
            baseline_provider.name
            if routing_profile is None
            else f"{baseline_provider.name}:document-routed"
        )

    def retrieve(
        self,
        query: str,
        *,
        generation: GenerationRef,
    ) -> RetrievalObservation:
        if self.routing_profile is None or self.routing_index is None or self.answer_stub is None:
            return self.baseline_provider.retrieve(query, generation=generation)
        generation_id = generation.generation_id
        allowlist = select_document_allowlist(
            query,
            generation_id=generation_id,
            index=self.routing_index,
            profile=self.routing_profile,
        )
        global_observation = self.baseline_provider.retrieve(query, generation=generation)
        _validate_retrieval_observation(
            global_observation,
            provider_name=self.baseline_provider.name,
            generation_id=generation_id,
        )
        if not allowlist.allowed_document_ids:
            return _with_document_routing_diagnostics(
                global_observation,
                provider_name=self.name,
                route_observation=DocumentRoutingObservation(
                    route_profile_id=self.routing_profile.profile_id,
                    route_profile_digest=self.routing_profile.profile_digest,
                    allowlist=allowlist,
                    routed_local_attribution=(),
                    capacity=allocate_routed_local_capacity(
                        global_candidate_ids=_candidate_ids(global_observation),
                        routed_local_candidates=(),
                        profile=self.routing_profile,
                    ),
                    deterministic_answer_stub_call_count=0,
                ),
            )
        local_observation = self.baseline_provider.retrieve_scoped(
            query,
            generation=generation,
            allowed_document_ids=frozenset(allowlist.allowed_document_ids),
        )
        _validate_retrieval_observation(
            local_observation,
            provider_name=self.baseline_provider.name,
            generation_id=generation_id,
            allowed_document_ids=frozenset(allowlist.allowed_document_ids),
        )
        local_attribution = _local_attribution(local_observation)
        capacity = allocate_routed_local_capacity(
            global_candidate_ids=_candidate_ids(global_observation),
            routed_local_candidates=local_attribution,
            profile=self.routing_profile,
        )
        local_source_by_id = {
            source.evidence_id: source for source in local_observation.source_leaves
        }
        admitted_local_sources = tuple(
            local_source_by_id[candidate_id]
            for candidate_id in capacity.admitted_routed_local_candidate_ids
            if candidate_id in local_source_by_id
        )
        answer_text = global_observation.answer_text
        answer_stub_call_count = 0
        if admitted_local_sources:
            answer_text = self.answer_stub.compose(
                query,
                source_leaves=admitted_local_sources,
                returned_text_by_evidence_id=(local_observation.returned_text_by_evidence_id),
            )
            answer_stub_call_count = 1
        route_observation = DocumentRoutingObservation(
            route_profile_id=self.routing_profile.profile_id,
            route_profile_digest=self.routing_profile.profile_digest,
            allowlist=allowlist,
            routed_local_attribution=local_attribution,
            capacity=capacity,
            deterministic_answer_stub_call_count=answer_stub_call_count,
        )
        return _merge_retrieval_observations(
            global_observation,
            local_observation,
            provider_name=self.name,
            route_observation=route_observation,
            answer_text=answer_text,
        )


def _candidate_ids(observation: RetrievalObservation) -> tuple[str, ...]:
    return tuple(source.evidence_id for source in observation.source_leaves)


def _validate_retrieval_observation(
    observation: RetrievalObservation,
    *,
    provider_name: str,
    generation_id: str,
    allowed_document_ids: frozenset[str] | None = None,
) -> None:
    if observation.provider_name != provider_name:
        raise ValueError("retrieval observation provider identity differs")
    wrong_generation = sorted(
        source.evidence_id
        for source in observation.source_leaves
        if source.generation_id != generation_id
    )
    if wrong_generation:
        raise ValueError(f"retrieval observation contains another generation: {wrong_generation}")
    if allowed_document_ids is not None:
        outside_scope = sorted(
            source.evidence_id
            for source in observation.source_leaves
            if source.document_id not in allowed_document_ids
        )
        if outside_scope:
            raise ValueError(f"scoped retrieval escaped its document allowlist: {outside_scope}")


def _local_attribution(
    observation: RetrievalObservation,
) -> tuple[RoutedLocalCandidateAttribution, ...]:
    route_by_leaf_id: dict[str, RoutedLocalKind] = {}
    routes = observation.diagnostics.get("selected_routes", ())
    if isinstance(routes, (tuple, list)):
        for route in routes:
            if not isinstance(route, dict):
                continue
            route_kind = route.get("route")
            leaf_id = route.get("source_leaf_id") or route.get("index_document_id")
            if isinstance(leaf_id, str):
                route_by_leaf_id[leaf_id] = (
                    RoutedLocalKind.structured_table
                    if route_kind == "source_leaf"
                    else RoutedLocalKind.paragraph_child_parent
                )
    return tuple(
        RoutedLocalCandidateAttribution(
            candidate_id=source.evidence_id,
            source_leaf_id=source.leaf_id,
            document_id=source.document_id,
            route_kind=route_by_leaf_id.get(
                source.leaf_id,
                RoutedLocalKind.paragraph_child_parent,
            ),
            native_rank=rank,
        )
        for rank, source in enumerate(observation.source_leaves, start=1)
    )


def _merge_retrieval_observations(
    global_observation: RetrievalObservation,
    local_observation: RetrievalObservation,
    *,
    provider_name: str,
    route_observation: DocumentRoutingObservation,
    answer_text: str,
) -> RetrievalObservation:
    source_by_candidate_id: dict[str, SourceLeafRef] = {}
    for source in (*global_observation.source_leaves, *local_observation.source_leaves):
        existing = source_by_candidate_id.get(source.evidence_id)
        if existing is not None and existing != source:
            raise ValueError("global and routed-local source identities conflict")
        source_by_candidate_id[source.evidence_id] = source
    selected_sources = tuple(
        source_by_candidate_id[candidate_id]
        for candidate_id in route_observation.capacity.selected_candidate_ids
    )
    selected_evidence_ids = {source.evidence_id for source in selected_sources}
    policy_by_evidence_id: dict[str, SourcePolicyRecord] = {}
    for policy in (
        *global_observation.source_policy_records,
        *local_observation.source_policy_records,
    ):
        existing_policy = policy_by_evidence_id.get(policy.evidence_id)
        if existing_policy is not None and existing_policy != policy:
            raise ValueError("global and routed-local source policy identities conflict")
        policy_by_evidence_id[policy.evidence_id] = policy
    text_by_evidence_id = dict(global_observation.returned_text_by_evidence_id)
    for evidence_id, text in local_observation.returned_text_by_evidence_id.items():
        existing_text = text_by_evidence_id.get(evidence_id)
        if existing_text is not None and existing_text != text:
            raise ValueError("global and routed-local returned source text conflicts")
        text_by_evidence_id[evidence_id] = text
    representation_by_leaf_id = {
        **global_observation.candidate_representation_id_by_source_leaf_id,
        **local_observation.candidate_representation_id_by_source_leaf_id,
    }
    return RetrievalObservation(
        provider_name=provider_name,
        source_leaves=selected_sources,
        answer_text=answer_text,
        diagnostics={
            **global_observation.diagnostics,
            "document_routing": route_observation.model_dump(mode="json"),
        },
        returned_text_by_evidence_id={
            evidence_id: text
            for evidence_id, text in text_by_evidence_id.items()
            if evidence_id in selected_evidence_ids
        },
        source_policy_records=tuple(
            policy_by_evidence_id[source.evidence_id]
            for source in selected_sources
            if source.evidence_id in policy_by_evidence_id
        ),
        retrieval_context=tuple(
            artifact
            for artifact in (
                *global_observation.retrieval_context,
                *local_observation.retrieval_context,
            )
            if artifact.reference.permitted_use != RepresentationUse.routing_only
        ),
        candidate_source_leaf_ids=tuple(source.leaf_id for source in selected_sources),
        candidate_representation_id_by_source_leaf_id={
            leaf_id: representation_id
            for leaf_id, representation_id in representation_by_leaf_id.items()
            if leaf_id in {source.leaf_id for source in selected_sources}
        },
    )


def _with_document_routing_diagnostics(
    retrieval_observation: RetrievalObservation,
    *,
    provider_name: str,
    route_observation: DocumentRoutingObservation,
) -> RetrievalObservation:
    return RetrievalObservation(
        provider_name=provider_name,
        source_leaves=retrieval_observation.source_leaves,
        answer_text=retrieval_observation.answer_text,
        diagnostics={
            **retrieval_observation.diagnostics,
            "document_routing": route_observation.model_dump(mode="json"),
        },
        returned_text_by_evidence_id=retrieval_observation.returned_text_by_evidence_id,
        source_policy_records=retrieval_observation.source_policy_records,
        retrieval_context=retrieval_observation.retrieval_context,
        candidate_source_leaf_ids=retrieval_observation.candidate_source_leaf_ids,
        candidate_representation_id_by_source_leaf_id=(
            retrieval_observation.candidate_representation_id_by_source_leaf_id
        ),
    )


__all__ = [
    "RAGI_DOCUMENT_ROUTING_PROVIDER_FREE_PHASE1",
    "DeterministicRoutedAnswerStub",
    "DocumentAllowlistDecision",
    "DocumentRouteHit",
    "DocumentRoutedRetrievalProvider",
    "DocumentRoutingIndexPartition",
    "DocumentRoutingObservation",
    "DocumentRoutingProfile",
    "DocumentRoutingProjectionManifest",
    "RouteDisposition",
    "RoutedCapacityDecision",
    "RoutedLocalCandidateAttribution",
    "RoutedLocalKind",
    "allocate_routed_local_capacity",
    "build_document_routing_index_partition",
    "build_extract_document_routing_projections",
    "compile_document_routing_embedding_inputs",
    "document_routing_index",
    "select_document_allowlist",
]
