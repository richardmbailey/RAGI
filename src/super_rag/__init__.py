"""Canonical contracts and deterministic runtime primitives for Super-RAG."""

from super_rag.contracts import (
    CANONICAL_SCHEMA_VERSION,
    CanonicalRequest,
    CanonicalRun,
    EvidenceSet,
    GenerationRef,
    PlanHop,
    ReasoningPlan,
    RequestRoute,
    SourceLeafRef,
    TerminalOutcome,
    TerminalOutcomeKind,
    canonical_digest,
    canonical_json_bytes,
    validate_versioned_payload,
)

__all__ = [
    "CANONICAL_SCHEMA_VERSION",
    "CanonicalRequest",
    "CanonicalRun",
    "EvidenceSet",
    "GenerationRef",
    "PlanHop",
    "ReasoningPlan",
    "RequestRoute",
    "SourceLeafRef",
    "TerminalOutcome",
    "TerminalOutcomeKind",
    "canonical_digest",
    "canonical_json_bytes",
    "validate_versioned_payload",
]
