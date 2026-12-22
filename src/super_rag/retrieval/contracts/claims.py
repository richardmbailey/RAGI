"""Atomic claim, verification-decision, and request-scoped claim-graph contracts."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, model_validator

from super_rag.retrieval.contracts.base import CanonicalContract


class ClaimType(StrEnum):
    definition = "definition"
    recommendation = "recommendation"
    threshold = "threshold"
    observation = "observation"
    comparison = "comparison"
    relationship = "relationship"
    absence = "absence"
    conflict = "conflict"
    limitation = "limitation"


class ClaimSupportStatus(StrEnum):
    accepted = "accepted"
    partial = "partial"
    contradicted = "contradicted"
    unsupported = "unsupported"
    uncertain = "uncertain"


class VerificationCheckStatus(StrEnum):
    passed = "passed"
    failed = "failed"
    unresolved = "unresolved"
    not_applicable = "not_applicable"


class ClaimRisk(StrEnum):
    ordinary = "ordinary"
    high_impact = "high_impact"


class ClaimGraphEdgeType(StrEnum):
    dependency = "dependency"
    comparison = "comparison"
    contradiction = "contradiction"
    scope = "scope"
    temporal = "temporal"
    source_family = "source_family"


class ClaimGraphEdge(CanonicalContract):
    edge_id: str = Field(min_length=1, max_length=300)
    edge_type: ClaimGraphEdgeType
    source_claim_id: str = Field(min_length=1, max_length=300)
    target_claim_id: str = Field(min_length=1, max_length=300)
    evidence_ids: list[str] = Field(default_factory=list, max_length=500)
    reason: str = Field(min_length=1, max_length=4_000)

    @model_validator(mode="after")
    def _edge_is_not_self_referential(self) -> ClaimGraphEdge:
        if self.source_claim_id == self.target_claim_id:
            raise ValueError("claim graph edges cannot be self-referential")
        return self


class ClaimQualifiers(CanonicalContract):
    population: str | None = Field(default=None, max_length=2_000)
    intervention_or_exposure: str | None = Field(default=None, max_length=2_000)
    comparator: str | None = Field(default=None, max_length=2_000)
    outcome: str | None = Field(default=None, max_length=2_000)
    time: str | None = Field(default=None, max_length=2_000)
    jurisdiction: str | None = Field(default=None, max_length=2_000)
    modality: str | None = Field(default=None, max_length=500)
    recommendation_strength: str | None = Field(default=None, max_length=500)
    uncertainty: str | None = Field(default=None, max_length=2_000)
    other: dict[str, str] = Field(default_factory=dict, max_length=100)

    @property
    def declared_values(self) -> tuple[str, ...]:
        values = (
            self.population,
            self.intervention_or_exposure,
            self.comparator,
            self.outcome,
            self.time,
            self.jurisdiction,
            self.modality,
            self.recommendation_strength,
            self.uncertainty,
            *self.other.values(),
        )
        return tuple(value for value in values if value is not None)


class ClaimVerificationCheck(CanonicalContract):
    check_id: str = Field(min_length=1, max_length=200)
    status: VerificationCheckStatus
    reason: str = Field(min_length=1, max_length=4_000)
    evidence_ids: list[str] = Field(default_factory=list, max_length=500)
    hard_gate: bool = False


class AtomicClaim(CanonicalContract):
    claim_id: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=20_000)
    claim_type: ClaimType = ClaimType.observation
    source_evidence_ids: list[str] = Field(default_factory=list, max_length=500)
    source_span_ids: list[str] = Field(default_factory=list, max_length=500)
    requirement_ids: list[str] = Field(default_factory=list, max_length=100)
    premise_claim_ids: list[str] = Field(default_factory=list, max_length=100)
    qualifiers: ClaimQualifiers = Field(default_factory=ClaimQualifiers)
    unsupported_requirements: list[str] = Field(default_factory=list, max_length=100)
    unresolved_references: list[str] = Field(default_factory=list, max_length=100)
    contradiction_evidence_ids: list[str] = Field(default_factory=list, max_length=500)
    extraction_assurance_needs: list[str] = Field(default_factory=list, max_length=100)
    prohibited_generalisations: list[str] = Field(default_factory=list, max_length=100)
    risk: ClaimRisk = ClaimRisk.ordinary
    exact_quote: str | None = Field(default=None, max_length=20_000)

    @model_validator(mode="after")
    def _claim_has_typed_support(self) -> AtomicClaim:
        if not (self.source_evidence_ids or self.premise_claim_ids):
            raise ValueError("material claims require evidence or verified premises")
        unknown_contradictions = sorted(
            set(self.contradiction_evidence_ids) - set(self.source_evidence_ids)
        )
        if unknown_contradictions:
            raise ValueError(
                "contradiction evidence must also be declared as source evidence: "
                f"{unknown_contradictions}"
            )
        if self.claim_type == ClaimType.absence and not self.qualifiers.population:
            raise ValueError("absence claims require an explicit population or bounded scope")
        return self


class ClaimSupportDecision(CanonicalContract):
    claim_id: str = Field(min_length=1, max_length=300)
    status: ClaimSupportStatus
    source_evidence_ids: list[str] = Field(default_factory=list, max_length=500)
    source_leaf_ids: list[str] = Field(default_factory=list, max_length=500)
    premise_claim_ids: list[str] = Field(default_factory=list, max_length=100)
    checks: list[ClaimVerificationCheck] = Field(default_factory=list, max_length=100)
    reasons: list[str] = Field(default_factory=list, max_length=100)
    verifier_versions: list[str] = Field(min_length=1, max_length=20)
    semantic_verifier_used: bool = False

    @model_validator(mode="after")
    def _decision_is_consistent(self) -> ClaimSupportDecision:
        references = [*self.source_evidence_ids, *self.premise_claim_ids]
        if self.status == ClaimSupportStatus.accepted and not references:
            raise ValueError("accepted claim decisions require evidence references")
        if self.status != ClaimSupportStatus.accepted and not self.reasons:
            raise ValueError("non-accepted claim decisions require reasons")
        hard_failures = [
            check
            for check in self.checks
            if check.hard_gate and check.status == VerificationCheckStatus.failed
        ]
        if self.status == ClaimSupportStatus.accepted and hard_failures:
            raise ValueError("a deterministic hard failure cannot be accepted")
        return self


class VerifiedClaimGraph(CanonicalContract):
    claims: list[AtomicClaim] = Field(default_factory=list, max_length=500)
    support_decisions: list[ClaimSupportDecision] = Field(default_factory=list, max_length=500)
    available_source_evidence_ids: list[str] = Field(default_factory=list, max_length=1_000)
    edges: list[ClaimGraphEdge] = Field(default_factory=list, max_length=2_000)

    @property
    def verified_claim_ids(self) -> list[str]:
        accepted = {
            decision.claim_id
            for decision in self.support_decisions
            if decision.status == ClaimSupportStatus.accepted
        }
        return [claim.claim_id for claim in self.claims if claim.claim_id in accepted]

    @model_validator(mode="after")
    def _validate_graph(self) -> VerifiedClaimGraph:
        claim_ids = [claim.claim_id for claim in self.claims]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("verified claim graph contains duplicate claim IDs")
        decision_ids = [decision.claim_id for decision in self.support_decisions]
        if len(decision_ids) != len(set(decision_ids)):
            raise ValueError("verified claim graph contains duplicate support decisions")
        missing_decisions = sorted(set(claim_ids) - set(decision_ids))
        if missing_decisions:
            raise ValueError(f"missing support decisions for claims: {missing_decisions}")
        unknown_decisions = sorted(set(decision_ids) - set(claim_ids))
        if unknown_decisions:
            raise ValueError(f"support decisions reference unknown claims: {unknown_decisions}")
        known = set(claim_ids)
        available = set(self.available_source_evidence_ids)
        claims_by_id = {claim.claim_id: claim for claim in self.claims}
        for claim in self.claims:
            unknown = sorted(set(claim.premise_claim_ids) - known)
            if unknown:
                raise ValueError(f"claim {claim.claim_id} has unknown premises: {unknown}")
            unknown_sources = sorted(set(claim.source_evidence_ids) - available)
            if unknown_sources:
                raise ValueError(
                    f"claim {claim.claim_id} references unknown source evidence: {unknown_sources}"
                )
        for decision in self.support_decisions:
            claim = claims_by_id[decision.claim_id]
            if not set(decision.source_evidence_ids).issubset(claim.source_evidence_ids):
                raise ValueError(
                    f"support decision for {claim.claim_id} introduces undeclared source evidence"
                )
            if not set(decision.source_leaf_ids).issubset(available):
                raise ValueError(
                    f"support decision for {claim.claim_id} introduces unknown source leaves"
                )
            if not set(decision.premise_claim_ids).issubset(claim.premise_claim_ids):
                raise ValueError(
                    f"support decision for {claim.claim_id} introduces undeclared premises"
                )
        edge_ids = [edge.edge_id for edge in self.edges]
        if len(edge_ids) != len(set(edge_ids)):
            raise ValueError("verified claim graph contains duplicate edge IDs")
        for edge in self.edges:
            if edge.source_claim_id not in known or edge.target_claim_id not in known:
                raise ValueError("claim graph edge references an unknown claim")
            if not set(edge.evidence_ids).issubset(available):
                raise ValueError("claim graph edge references unknown evidence")
        self._raise_for_cycles()
        return self

    def _raise_for_cycles(self) -> None:
        dependencies = {claim.claim_id: set(claim.premise_claim_ids) for claim in self.claims}
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(claim_id: str) -> None:
            if claim_id in visited:
                return
            if claim_id in visiting:
                raise ValueError(f"verified claim graph cycle detected at {claim_id}")
            visiting.add(claim_id)
            for dependency_id in dependencies[claim_id]:
                visit(dependency_id)
            visiting.remove(claim_id)
            visited.add(claim_id)

        for claim_id in dependencies:
            visit(claim_id)


__all__ = [
    "AtomicClaim",
    "ClaimGraphEdge",
    "ClaimGraphEdgeType",
    "ClaimQualifiers",
    "ClaimRisk",
    "ClaimSupportDecision",
    "ClaimSupportStatus",
    "ClaimType",
    "ClaimVerificationCheck",
    "VerificationCheckStatus",
    "VerifiedClaimGraph",
]
