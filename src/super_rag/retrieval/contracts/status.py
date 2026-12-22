"""Independent evidence and outcome decision dimensions."""

from enum import StrEnum


class ProvenanceDecision(StrEnum):
    verified = "verified"
    partial = "partial"
    rejected = "rejected"
    quarantined = "quarantined"


class SemanticUsability(StrEnum):
    directly_usable = "directly_usable"
    partially_usable = "partially_usable"
    not_usable = "not_usable"
    unclear = "unclear"


class CoverageStatus(StrEnum):
    complete = "complete"
    partial = "partial"
    missing = "missing"
    not_applicable = "not_applicable"


class SufficiencyStatus(StrEnum):
    sufficient = "sufficient"
    partial = "partial"
    conflicting = "conflicting"
    insufficient = "insufficient"
    unknown = "unknown"


class CanonicalTerminalStatus(StrEnum):
    complete = "complete"
    partial = "partial"
    insufficient = "insufficient"
    refused = "refused"
    security_blocked = "security_blocked"
    unavailable = "unavailable"
    error = "error"


__all__ = [
    "CanonicalTerminalStatus",
    "CoverageStatus",
    "ProvenanceDecision",
    "SemanticUsability",
    "SufficiencyStatus",
]
