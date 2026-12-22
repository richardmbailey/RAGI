"""Stable public exports for the canonical Super-RAG contract family."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from super_rag.retrieval.contracts.answer import (
    AnswerAuditReport,
    AnswerBinding,
    AnswerPlan,
    AnswerPlanItem,
    AnswerPlanItemKind,
    AnswerSentence,
    AuditFinding,
    AuditSeverity,
    ContextBundle,
    ContextBundleItem,
    ContextItemRole,
    DisclosureDecision,
    DisclosureKind,
)
from super_rag.retrieval.contracts.base import (
    CANONICAL_SCHEMA_VERSION,
    CanonicalContract,
    canonical_digest,
    canonical_json_bytes,
    text_digest,
)
from super_rag.retrieval.contracts.claims import (
    AtomicClaim,
    ClaimGraphEdge,
    ClaimGraphEdgeType,
    ClaimQualifiers,
    ClaimRisk,
    ClaimSupportDecision,
    ClaimSupportStatus,
    ClaimType,
    ClaimVerificationCheck,
    VerificationCheckStatus,
    VerifiedClaimGraph,
)
from super_rag.retrieval.contracts.evidence import (
    AdmittedEvidenceItem,
    CanonicalHopEvidence,
    DerivedRepresentationRef,
    ExtractionAssurance,
    FigureInterpretationEvidence,
    FigureObservation,
    FigureReadResponse,
    ReferencedFigureCaptionDiscoveryOriginBindingV2,
    ReferencedFigureObservation,
    ReferencedFigureObservationEvidence,
    ReferencedFigureObservationEvidenceV2,
    ReferencedFigureObservationOriginBinding,
    ReferencedFigureObservationSourceBinding,
    ReferencedFigureObservationSourceBindingV2,
    RepresentationGranularity,
    RepresentationKind,
    RepresentationModality,
    RepresentationUse,
    RetrievalCandidate,
    RetrievalLane,
    SourceLeafRef,
    referenced_figure_observation_evidence_id,
    referenced_figure_observation_evidence_v2_id,
    render_figure_interpretation,
)
from super_rag.retrieval.contracts.identifiers import (
    CanonicalIdentifier,
    GenerationRef,
    IdentifierKind,
)
from super_rag.retrieval.contracts.outcomes import (
    RequestRoute,
    TerminalOutcome,
    TerminalOutcomeKind,
)
from super_rag.retrieval.contracts.planning import (
    CanonicalPlan,
    CanonicalSourceScope,
    EvidenceKind,
    MultiHopStrategy,
    PlanHop,
    ReasoningPlan,
)
from super_rag.retrieval.contracts.requirements import (
    AnswerRequirement,
    AnswerRequirementPlanning,
    CitationDecision,
    ClaimRequirementBinding,
    DocumentRetrievalScope,
    ExactSourceSpan,
    QuestionRequirementPlan,
    RelationSupport,
    RequirementAmbiguity,
    RequirementGrounding,
    RequirementKind,
    RequirementOrigin,
    RequirementResolution,
    RequirementSpanBinding,
    RequirementTaskRole,
    RetrievalObligation,
    RetrievalObligationMateriality,
    RetrievalPlanDefect,
    RetrievalPlanDefectKind,
)
from super_rag.retrieval.contracts.runtime import (
    CanonicalRequest,
    CanonicalRun,
    EvidenceSet,
    validate_versioned_payload,
)
from super_rag.retrieval.contracts.status import (
    CanonicalTerminalStatus,
    CoverageStatus,
    ProvenanceDecision,
    SemanticUsability,
    SufficiencyStatus,
)

_CONTRACT_MODELS: dict[str, type[BaseModel]] = {
    model.__name__: model
    for model in (
        AdmittedEvidenceItem,
        AnswerAuditReport,
        AnswerBinding,
        AnswerPlan,
        AnswerPlanItem,
        AnswerSentence,
        AnswerRequirement,
        AtomicClaim,
        ClaimGraphEdge,
        ClaimQualifiers,
        ClaimVerificationCheck,
        AuditFinding,
        CanonicalHopEvidence,
        CanonicalIdentifier,
        CanonicalPlan,
        CanonicalRequest,
        CanonicalRun,
        CanonicalSourceScope,
        ClaimSupportDecision,
        ContextBundle,
        ContextBundleItem,
        ExactSourceSpan,
        DerivedRepresentationRef,
        DisclosureDecision,
        GenerationRef,
        PlanHop,
        RetrievalCandidate,
        EvidenceSet,
        ReferencedFigureObservationEvidence,
        SourceLeafRef,
        QuestionRequirementPlan,
        RetrievalObligation,
        RetrievalPlanDefect,
        RequirementGrounding,
        RequirementSpanBinding,
        ClaimRequirementBinding,
        TerminalOutcome,
        VerifiedClaimGraph,
    )
}


def parse_canonical_contract(name: str, payload: Mapping[str, Any]) -> BaseModel:
    model = _CONTRACT_MODELS.get(name)
    if model is None:
        raise ValueError(f"unsupported canonical contract type: {name!r}")
    version = payload.get("schema_version")
    if version != CANONICAL_SCHEMA_VERSION:
        raise ValueError(
            "unsupported Super-RAG schema version: "
            f"expected {CANONICAL_SCHEMA_VERSION!r}, got {version!r}"
        )
    return model.model_validate(payload)


def canonical_contract_models() -> Mapping[str, type[BaseModel]]:
    """Return a defensive copy of the supported schema-dispatch registry."""

    return dict(_CONTRACT_MODELS)


__all__ = [
    "CANONICAL_SCHEMA_VERSION",
    "AdmittedEvidenceItem",
    "AnswerAuditReport",
    "AnswerBinding",
    "AnswerPlan",
    "AnswerPlanItem",
    "AnswerPlanItemKind",
    "AnswerRequirement",
    "AnswerRequirementPlanning",
    "AnswerSentence",
    "AtomicClaim",
    "AuditFinding",
    "AuditSeverity",
    "CanonicalContract",
    "CanonicalHopEvidence",
    "CanonicalIdentifier",
    "CanonicalPlan",
    "CanonicalRequest",
    "CanonicalRun",
    "CanonicalSourceScope",
    "CanonicalTerminalStatus",
    "CitationDecision",
    "ClaimGraphEdge",
    "ClaimGraphEdgeType",
    "ClaimQualifiers",
    "ClaimRequirementBinding",
    "ClaimRisk",
    "ClaimSupportDecision",
    "ClaimSupportStatus",
    "ClaimType",
    "ClaimVerificationCheck",
    "ContextBundle",
    "ContextBundleItem",
    "ContextItemRole",
    "CoverageStatus",
    "DerivedRepresentationRef",
    "DisclosureDecision",
    "DisclosureKind",
    "DocumentRetrievalScope",
    "EvidenceKind",
    "EvidenceSet",
    "ExactSourceSpan",
    "ExtractionAssurance",
    "FigureInterpretationEvidence",
    "FigureObservation",
    "FigureReadResponse",
    "GenerationRef",
    "IdentifierKind",
    "MultiHopStrategy",
    "PlanHop",
    "ProvenanceDecision",
    "QuestionRequirementPlan",
    "ReasoningPlan",
    "ReferencedFigureCaptionDiscoveryOriginBindingV2",
    "ReferencedFigureObservation",
    "ReferencedFigureObservationEvidence",
    "ReferencedFigureObservationEvidenceV2",
    "ReferencedFigureObservationOriginBinding",
    "ReferencedFigureObservationSourceBinding",
    "ReferencedFigureObservationSourceBindingV2",
    "RelationSupport",
    "RepresentationGranularity",
    "RepresentationKind",
    "RepresentationModality",
    "RepresentationUse",
    "RequestRoute",
    "RequirementAmbiguity",
    "RequirementGrounding",
    "RequirementKind",
    "RequirementOrigin",
    "RequirementResolution",
    "RequirementSpanBinding",
    "RequirementTaskRole",
    "RetrievalCandidate",
    "RetrievalLane",
    "RetrievalObligation",
    "RetrievalObligationMateriality",
    "RetrievalPlanDefect",
    "RetrievalPlanDefectKind",
    "SemanticUsability",
    "SourceLeafRef",
    "SufficiencyStatus",
    "TerminalOutcome",
    "TerminalOutcomeKind",
    "VerificationCheckStatus",
    "VerifiedClaimGraph",
    "canonical_contract_models",
    "canonical_digest",
    "canonical_json_bytes",
    "parse_canonical_contract",
    "referenced_figure_observation_evidence_id",
    "referenced_figure_observation_evidence_v2_id",
    "render_figure_interpretation",
    "text_digest",
    "validate_versioned_payload",
]
