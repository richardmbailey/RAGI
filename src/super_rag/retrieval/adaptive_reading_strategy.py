"""Bounded strategy selection over an authenticated document-routing allowlist."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.library.contracts import CorpusSnapshot
from super_rag.ragi.contracts import DocumentRoutingHardeningReadinessView
from super_rag.retrieval.context_inventory import (
    ContextInventoryManifest,
    InventoryAccountingDisposition,
)
from super_rag.retrieval.contracts import canonical_digest
from super_rag.retrieval.contracts.base import SHA256_PATTERN
from super_rag.retrieval.document_routing_shadow import DocumentRoutingShadowAllowlist
from super_rag.retrieval.hierarchical_reading import (
    HierarchicalReadingPlan,
    compile_hierarchical_reading_plan,
)
from super_rag.runner import RetrievalObservation


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AdaptiveReadingStrategyDisposition(StrEnum):
    admitted = "admitted"
    focused_fallback = "focused_fallback"


class ReadingStrategySizeClass(StrEnum):
    up_to_32k = "up_to_32k"
    up_to_96k = "up_to_96k"
    up_to_180k = "up_to_180k"
    over_180k = "over_180k"
    accounting_unavailable = "accounting_unavailable"


class OrdinaryHybridRouteAdmission(_FrozenModel):
    """Content-free admission derived from the protected ordinary retrieval prefix."""

    schema_version: Literal["ragi-ordinary-hybrid-route-admission.v1"] = (
        "ragi-ordinary-hybrid-route-admission.v1"
    )
    generation_id: str = Field(min_length=1, max_length=500)
    access_scope_digest: str = Field(pattern=SHA256_PATTERN)
    retrieval_profile_id: str = Field(min_length=1, max_length=300)
    retrieval_profile_digest: str = Field(pattern=SHA256_PATTERN)
    baseline_observation_digest: str = Field(pattern=SHA256_PATTERN)
    allowed_document_ids: tuple[str, ...] = Field(min_length=1, max_length=4)
    protected_global_preserved: Literal[True] = True
    admission_digest: str = Field(pattern=SHA256_PATTERN)

    @classmethod
    def create(cls, **values: object) -> OrdinaryHybridRouteAdmission:
        seed = {
            "schema_version": "ragi-ordinary-hybrid-route-admission.v1",
            **values,
            "protected_global_preserved": True,
        }
        seed.pop("admission_digest", None)
        return cls.model_validate(seed | {"admission_digest": canonical_digest(seed)})

    @model_validator(mode="after")
    def _admission_is_closed(self) -> OrdinaryHybridRouteAdmission:
        if len(self.allowed_document_ids) != len(set(self.allowed_document_ids)):
            raise ValueError("ordinary hybrid route repeats a document")
        expected = canonical_digest(
            self.model_dump(mode="json", exclude={"admission_digest"})
        )
        if self.admission_digest != expected:
            raise ValueError("ordinary hybrid route admission digest differs")
        return self


class ReadingStrategyDocumentMetadata(_FrozenModel):
    document_id: str = Field(min_length=1, max_length=300)
    document_record_digest: str = Field(pattern=SHA256_PATTERN)
    size_class: ReadingStrategySizeClass
    accounting_disposition: InventoryAccountingDisposition
    section_node_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=512)
    section_source_size_classes: tuple[ReadingStrategySizeClass, ...] = Field(
        default_factory=tuple, max_length=512
    )
    section_node_count: int = Field(ge=0, le=1_000_000)
    section_inventory_complete: bool
    source_unit_count: int = Field(ge=1, le=1_000_000)
    inventory_metadata_only: Literal[True] = True

    @model_validator(mode="after")
    def _section_projection_is_honest(self) -> ReadingStrategyDocumentMetadata:
        projected = len(self.section_node_ids)
        if self.section_inventory_complete != (projected == self.section_node_count):
            raise ValueError("section inventory completeness differs from its count")
        if not self.section_inventory_complete and projected != 512:
            raise ValueError("incomplete section inventory must fill its bounded prefix")
        if self.section_source_size_classes and len(self.section_source_size_classes) != projected:
            raise ValueError("section size metadata differs from projected sections")
        return self


class ReadingStrategyInventoryMetadata(_FrozenModel):
    schema_version: Literal[
        "ragi-reading-strategy-inventory-metadata.v1",
        "ragi-reading-strategy-inventory-metadata.v2",
    ] = "ragi-reading-strategy-inventory-metadata.v2"
    route_allowlist_digest: str = Field(pattern=SHA256_PATTERN)
    inventory_manifest_digest: str = Field(pattern=SHA256_PATTERN)
    documents: tuple[ReadingStrategyDocumentMetadata, ...] = Field(max_length=8)
    unavailable_document_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    inventory_metadata_only: Literal[True] = True
    metadata_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _metadata_is_authenticated(self) -> ReadingStrategyInventoryMetadata:
        document_ids = tuple(document.document_id for document in self.documents)
        all_ids = (*document_ids, *self.unavailable_document_ids)
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("strategy inventory metadata repeats a document")
        current = self.schema_version == "ragi-reading-strategy-inventory-metadata.v2"
        if any(
            current != bool(document.section_source_size_classes)
            for document in self.documents
            if document.section_node_ids
        ):
            raise ValueError("section size metadata differs from schema version")
        digest_payload = self.model_dump(mode="json", exclude={"metadata_digest"})
        if not current:
            for document in digest_payload["documents"]:
                document.pop("section_source_size_classes", None)
        if self.metadata_digest != canonical_digest(digest_payload):
            raise ValueError("strategy inventory metadata digest differs")
        return self


def _size_class(token_count: int | None) -> ReadingStrategySizeClass:
    if token_count is None:
        return ReadingStrategySizeClass.accounting_unavailable
    if token_count <= 32_000:
        return ReadingStrategySizeClass.up_to_32k
    if token_count <= 96_000:
        return ReadingStrategySizeClass.up_to_96k
    if token_count <= 180_000:
        return ReadingStrategySizeClass.up_to_180k
    return ReadingStrategySizeClass.over_180k


def build_reading_strategy_inventory_metadata(
    *,
    route_allowlist: DocumentRoutingShadowAllowlist | OrdinaryHybridRouteAdmission,
    inventory: ContextInventoryManifest,
) -> ReadingStrategyInventoryMetadata:
    """Project routed inventory facts without releasing source text as planner evidence."""

    route_digest = (
        route_allowlist.admission_digest
        if isinstance(route_allowlist, OrdinaryHybridRouteAdmission)
        else canonical_digest(route_allowlist.model_dump(mode="json"))
    )
    by_id = {document.document_id: document for document in inventory.documents}
    documents = tuple(
        ReadingStrategyDocumentMetadata(
            document_id=document_id,
            document_record_digest=by_id[document_id].record_digest,
            size_class=_size_class(by_id[document_id].token_count),
            accounting_disposition=inventory.accounting_disposition,
            section_node_ids=tuple(
                section.section_node_id for section in by_id[document_id].section_nodes[:512]
            ),
            section_source_size_classes=tuple(
                _size_class(section.token_count)
                for section in by_id[document_id].section_nodes[:512]
            ),
            section_node_count=len(by_id[document_id].section_nodes),
            section_inventory_complete=len(by_id[document_id].section_nodes) <= 512,
            source_unit_count=len(by_id[document_id].ordered_source_records),
        )
        for document_id in route_allowlist.allowed_document_ids
        if document_id in by_id
    )
    unavailable = tuple(
        document_id
        for document_id in route_allowlist.allowed_document_ids
        if document_id not in by_id
    )
    seed = {
        "schema_version": "ragi-reading-strategy-inventory-metadata.v2",
        "route_allowlist_digest": route_digest,
        "inventory_manifest_digest": inventory.manifest_digest,
        "documents": [document.model_dump(mode="json") for document in documents],
        "unavailable_document_ids": list(unavailable),
        "inventory_metadata_only": True,
    }
    return ReadingStrategyInventoryMetadata.model_validate(
        seed | {"metadata_digest": canonical_digest(seed)}
    )


class ReadingStrategyProposal(_FrozenModel):
    schema_version: Literal["ragi-reading-strategy-proposal.v1"] = (
        "ragi-reading-strategy-proposal.v1"
    )
    proposal_id: str = Field(min_length=1, max_length=500)
    request_id: str = Field(min_length=1, max_length=300)
    route_allowlist_digest: str = Field(pattern=SHA256_PATTERN)
    inventory_metadata_digest: str = Field(pattern=SHA256_PATTERN)
    candidate_document_ids: tuple[str, ...] = Field(min_length=1, max_length=4)
    strategy: Literal["adaptive_complete_or_hierarchical"]
    rationale_code: str = Field(min_length=1, max_length=200)
    inventory_metadata_only: Literal[True] = True
    proposal_digest: str = Field(pattern=SHA256_PATTERN)

    @classmethod
    def create(cls, **values: object) -> ReadingStrategyProposal:
        seed = {
            "schema_version": "ragi-reading-strategy-proposal.v1",
            **values,
            "inventory_metadata_only": True,
        }
        seed.pop("proposal_id", None)
        digest = canonical_digest(seed)
        return cls.model_validate(
            seed
            | {
                "proposal_id": "reading-strategy-proposal:" + digest.removeprefix("sha256:")[:48],
                "proposal_digest": digest,
            }
        )

    @model_validator(mode="after")
    def _proposal_is_bounded(self) -> ReadingStrategyProposal:
        if len(self.candidate_document_ids) != len(set(self.candidate_document_ids)):
            raise ValueError("reading strategy proposal repeats a document")
        if self.proposal_digest != canonical_digest(
            self.model_dump(mode="json", exclude={"proposal_id", "proposal_digest"})
        ):
            raise ValueError("reading strategy proposal digest differs")
        if self.proposal_id != (
            "reading-strategy-proposal:" + self.proposal_digest.removeprefix("sha256:")[:48]
        ):
            raise ValueError("reading strategy proposal identity differs")
        return self


class AdaptiveReadingStrategyDecision(_FrozenModel):
    schema_version: Literal["ragi-adaptive-reading-strategy-decision.v1"] = (
        "ragi-adaptive-reading-strategy-decision.v1"
    )
    decision_id: str = Field(min_length=1, max_length=500)
    request_id: str = Field(min_length=1, max_length=300)
    proposal_digest: str = Field(pattern=SHA256_PATTERN)
    route_allowlist_digest: str = Field(pattern=SHA256_PATTERN)
    routing_readiness_digest: str = Field(pattern=SHA256_PATTERN)
    inventory_manifest_digest: str = Field(pattern=SHA256_PATTERN)
    strategy_observation_digest: str = Field(pattern=SHA256_PATTERN)
    disposition: AdaptiveReadingStrategyDisposition
    reason_code: str = Field(min_length=1, max_length=200)
    routed_document_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=4)
    reading_plans: tuple[HierarchicalReadingPlan, ...] = Field(default_factory=tuple, max_length=4)
    protected_global_preserved: Literal[True] = True
    inventory_metadata_only: Literal[True] = True

    @model_validator(mode="after")
    def _decision_is_closed(self) -> AdaptiveReadingStrategyDecision:
        admitted = self.disposition == AdaptiveReadingStrategyDisposition.admitted
        if admitted != bool(self.reading_plans):
            raise ValueError("strategy disposition differs from its reading plans")
        if admitted and tuple(plan.document_id for plan in self.reading_plans) != (
            self.routed_document_ids
        ):
            raise ValueError("strategy reading plans differ from routed documents")
        if not admitted and self.routed_document_ids:
            raise ValueError("focused fallback cannot claim routed reading work")
        seed = self.model_dump(mode="json", exclude={"decision_id", "strategy_observation_digest"})
        digest = canonical_digest(seed)
        if self.strategy_observation_digest != digest:
            raise ValueError("strategy observation digest differs")
        if self.decision_id != "reading-strategy:" + digest.removeprefix("sha256:")[:48]:
            raise ValueError("strategy decision identity differs")
        return self


@dataclass(frozen=True, slots=True)
class AdaptiveReadingStrategyExecution:
    baseline_observation: RetrievalObservation
    decision: AdaptiveReadingStrategyDecision


def _decision(
    *,
    proposal: ReadingStrategyProposal,
    route_allowlist_digest: str,
    routing_readiness_digest: str,
    inventory_manifest_digest: str,
    disposition: AdaptiveReadingStrategyDisposition,
    reason_code: str,
    routed_document_ids: tuple[str, ...] = (),
    reading_plans: tuple[HierarchicalReadingPlan, ...] = (),
) -> AdaptiveReadingStrategyDecision:
    seed = {
        "schema_version": "ragi-adaptive-reading-strategy-decision.v1",
        "request_id": proposal.request_id,
        "proposal_digest": proposal.proposal_digest,
        "route_allowlist_digest": route_allowlist_digest,
        "routing_readiness_digest": routing_readiness_digest,
        "inventory_manifest_digest": inventory_manifest_digest,
        "disposition": disposition.value,
        "reason_code": reason_code,
        "routed_document_ids": list(routed_document_ids),
        "reading_plans": [plan.model_dump(mode="json") for plan in reading_plans],
        "protected_global_preserved": True,
        "inventory_metadata_only": True,
    }
    digest = canonical_digest(seed)
    return AdaptiveReadingStrategyDecision.model_validate(
        {
            "decision_id": "reading-strategy:" + digest.removeprefix("sha256:")[:48],
            "strategy_observation_digest": digest,
            **seed,
        }
    )


def select_adaptive_reading_strategy(
    *,
    baseline_observation: RetrievalObservation,
    proposal: ReadingStrategyProposal,
    route_allowlist: DocumentRoutingShadowAllowlist | OrdinaryHybridRouteAdmission,
    routing_readiness: DocumentRoutingHardeningReadinessView | None,
    snapshot: CorpusSnapshot,
    inventory: ContextInventoryManifest,
    question: str,
    maximum_input_tokens: int,
    maximum_scope_count: int,
    maximum_aggregate_input_tokens: int,
    maximum_source_units_per_scope: int,
    maximum_source_characters_per_scope: int,
    disclosure_allowed: bool,
    cancelled: bool,
) -> AdaptiveReadingStrategyExecution:
    """Validate one metadata proposal and preserve the focused route on any denial."""

    proposal = ReadingStrategyProposal.model_validate(proposal.model_dump(mode="python"))
    ordinary_route = isinstance(route_allowlist, OrdinaryHybridRouteAdmission)
    if ordinary_route:
        route_allowlist = OrdinaryHybridRouteAdmission.model_validate(
            route_allowlist.model_dump(mode="python")
        )
        if routing_readiness is not None:
            raise ValueError("ordinary hybrid admission does not use shadow readiness")
        route_digest = route_allowlist.admission_digest
        readiness_digest = canonical_digest(
            {
                "route_kind": "ordinary_hybrid",
                "admission_digest": route_allowlist.admission_digest,
                "state": "ready",
            }
        )
        route_generation_id = route_allowlist.generation_id
        route_access_scope_digest = route_allowlist.access_scope_digest
    else:
        route_allowlist = DocumentRoutingShadowAllowlist.model_validate(
            route_allowlist.model_dump(mode="python")
        )
        if routing_readiness is None:
            raise ValueError("document-routing shadow admission requires readiness")
        routing_readiness = DocumentRoutingHardeningReadinessView.model_validate(
            routing_readiness.model_dump(mode="python")
        )
        route_digest = canonical_digest(route_allowlist.model_dump(mode="json"))
        readiness_digest = canonical_digest(routing_readiness.model_dump(mode="json"))
        route_generation_id = route_allowlist.generation_id
        route_access_scope_digest = route_allowlist.access_scope_digest
    snapshot = CorpusSnapshot.model_validate(snapshot.model_dump(mode="python"))
    inventory = ContextInventoryManifest.model_validate(inventory.model_dump(mode="python"))

    def fallback(reason_code: str) -> AdaptiveReadingStrategyExecution:
        return AdaptiveReadingStrategyExecution(
            baseline_observation=baseline_observation,
            decision=_decision(
                proposal=proposal,
                route_allowlist_digest=route_digest,
                routing_readiness_digest=readiness_digest,
                inventory_manifest_digest=inventory.manifest_digest,
                disposition=AdaptiveReadingStrategyDisposition.focused_fallback,
                reason_code=reason_code,
            ),
        )

    if cancelled:
        return fallback("reading_strategy_cancelled")
    if routing_readiness is not None and routing_readiness.overall_state != "ready":
        return fallback(routing_readiness.limitation_code or "document_routing_hardening_not_ready")
    if proposal.route_allowlist_digest != route_digest:
        return fallback("proposal_route_identity_mismatch")
    if routing_readiness is not None and (
        routing_readiness.generation_id != route_generation_id
        or routing_readiness.generation_id != snapshot.generation.generation_id
    ):
        return fallback("routing_readiness_generation_mismatch")
    if routing_readiness is not None and (
        routing_readiness.access_scope_digest != route_access_scope_digest
        or routing_readiness.access_scope_digest != inventory.access_partition_digest
    ):
        return fallback("routing_readiness_access_partition_mismatch")
    if route_generation_id != snapshot.generation.generation_id:
        return fallback("route_generation_mismatch")
    if route_access_scope_digest != inventory.access_partition_digest:
        return fallback("route_access_partition_mismatch")
    if inventory.generation_id != snapshot.generation.generation_id:
        return fallback("inventory_generation_mismatch")
    expected_metadata = build_reading_strategy_inventory_metadata(
        route_allowlist=route_allowlist,
        inventory=inventory,
    )
    if proposal.inventory_metadata_digest != expected_metadata.metadata_digest:
        return fallback("proposal_inventory_metadata_identity_mismatch")
    if not (
        1 <= maximum_input_tokens <= 180_000
        and 1 <= maximum_scope_count <= 8
        and 1 <= maximum_aggregate_input_tokens <= 600_000
        and 1 <= maximum_source_units_per_scope <= 512
        and 1 <= maximum_source_characters_per_scope <= 180_000
    ):
        return fallback("reading_strategy_budget_policy_violation")
    allowed = set(route_allowlist.allowed_document_ids)
    if not set(proposal.candidate_document_ids).issubset(allowed):
        return fallback("proposal_outside_routed_allowlist")
    inventory_documents = {item.document_id for item in inventory.documents}
    if not set(proposal.candidate_document_ids).issubset(inventory_documents):
        return fallback("routed_document_inventory_unavailable")

    plans: list[HierarchicalReadingPlan] = []
    remaining_scopes = maximum_scope_count
    remaining_tokens = maximum_aggregate_input_tokens
    for document_id in proposal.candidate_document_ids:
        if remaining_scopes <= 0 or remaining_tokens <= 0:
            return fallback("aggregate_reader_budget_exhausted")
        plan = compile_hierarchical_reading_plan(
            request_id=proposal.request_id,
            question=question,
            snapshot=snapshot,
            inventory=inventory,
            document_id=document_id,
            maximum_input_tokens=maximum_input_tokens,
            maximum_scope_count=remaining_scopes,
            maximum_aggregate_input_tokens=remaining_tokens,
            maximum_source_units_per_scope=maximum_source_units_per_scope,
            maximum_source_characters_per_scope=maximum_source_characters_per_scope,
            candidate_enabled=True,
            disclosure_allowed=disclosure_allowed,
        )
        if not plan.complete_input_coverage:
            return fallback(plan.reason_code)
        plans.append(plan)
        remaining_scopes -= len(plan.scopes)
        remaining_tokens -= plan.aggregate_input_tokens

    decision = _decision(
        proposal=proposal,
        route_allowlist_digest=route_digest,
        routing_readiness_digest=readiness_digest,
        inventory_manifest_digest=inventory.manifest_digest,
        disposition=AdaptiveReadingStrategyDisposition.admitted,
        reason_code="routed_complete_reading_admitted",
        routed_document_ids=proposal.candidate_document_ids,
        reading_plans=tuple(plans),
    )
    return AdaptiveReadingStrategyExecution(baseline_observation, decision)


__all__ = [
    "AdaptiveReadingStrategyDecision",
    "AdaptiveReadingStrategyDisposition",
    "AdaptiveReadingStrategyExecution",
    "OrdinaryHybridRouteAdmission",
    "ReadingStrategyDocumentMetadata",
    "ReadingStrategyInventoryMetadata",
    "ReadingStrategyProposal",
    "ReadingStrategySizeClass",
    "build_reading_strategy_inventory_metadata",
    "select_adaptive_reading_strategy",
]
