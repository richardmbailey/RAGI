"""Fail-closed source provenance, access, hash, and direct-relevance admission."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import IntEnum, StrEnum

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from super_rag.retrieval.contracts import (
    AdmittedEvidenceItem,
    CoverageStatus,
    EvidenceKind,
    ExtractionAssurance,
    ProvenanceDecision,
    RetrievalCandidate,
    SemanticUsability,
    SourceLeafRef,
    text_digest,
)


class AccessClass(StrEnum):
    public = "public"
    restricted = "restricted"
    private = "private"


class DocumentStatus(StrEnum):
    active = "active"
    draft = "draft"
    superseded = "superseded"
    withdrawn = "withdrawn"
    quarantined = "quarantined"


class SourceAuthority(IntEnum):
    untrusted = 0
    secondary = 1
    primary = 2
    authoritative = 3


class SourceAuthorityBasis(StrEnum):
    """Auditable reason for a document's assigned authority level."""

    local_unassessed = "local_unassessed"
    operator_registered = "operator_registered"
    verified_registry = "verified_registry"
    benchmark_fixture = "benchmark_fixture"


class TemporalMetadataBasis(StrEnum):
    """Auditable origin of document-level temporal metadata."""

    embedded_document_metadata = "embedded_document_metadata"
    exact_source_statement = "exact_source_statement"
    operator_registered = "operator_registered"
    verified_registry = "verified_registry"
    benchmark_fixture = "benchmark_fixture"


class DocumentLineageBasis(StrEnum):
    """Auditable origin of a document-series or replacement relation."""

    embedded_document_metadata = "embedded_document_metadata"
    exact_source_statement = "exact_source_statement"
    operator_registered = "operator_registered"
    verified_registry = "verified_registry"
    benchmark_fixture = "benchmark_fixture"


class DirectRelevance(StrEnum):
    relevant = "relevant"
    partial = "partial"
    not_relevant = "not_relevant"
    not_assessed = "not_assessed"


class AdmissionRejectionCode(StrEnum):
    unknown_source_leaf = "unknown_source_leaf"
    wrong_generation = "wrong_generation"
    registry_identity_mismatch = "registry_identity_mismatch"
    access_denied = "access_denied"
    inactive_document = "inactive_document"
    insufficient_authority = "insufficient_authority"
    source_hash_mismatch = "source_hash_mismatch"
    returned_text_hash_mismatch = "returned_text_hash_mismatch"
    semantically_irrelevant = "semantically_irrelevant"


class SourcePolicyRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=200)
    document_id: str = Field(min_length=1, max_length=300)
    content_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    access_class: AccessClass = AccessClass.public
    document_status: DocumentStatus = DocumentStatus.active
    source_authority: SourceAuthority = SourceAuthority.secondary
    authority_basis: SourceAuthorityBasis = SourceAuthorityBasis.local_unassessed
    published_at: AwareDatetime | None = None
    publication_time_basis: TemporalMetadataBasis | None = None
    effective_from: AwareDatetime | None = None
    effective_until: AwareDatetime | None = None
    effective_time_basis: TemporalMetadataBasis | None = None
    source_series_id: str | None = Field(default=None, min_length=1, max_length=500)
    replaces_document_id: str | None = Field(default=None, min_length=1, max_length=300)
    lineage_basis: DocumentLineageBasis | None = None
    evidence_kinds: frozenset[EvidenceKind] = frozenset({EvidenceKind.other})
    partial_document: bool = False
    permits_absence_claims: bool = False

    @field_validator("published_at", "effective_from", "effective_until", mode="after")
    @classmethod
    def _normalize_temporal_instants(cls, value: datetime | None) -> datetime | None:
        return value.astimezone(UTC) if value is not None else None

    @model_validator(mode="after")
    def _partial_document_cannot_prove_absence(self) -> SourcePolicyRecord:
        if self.partial_document and self.permits_absence_claims:
            raise ValueError("partial documents cannot be configured to prove absence")
        if (
            self.source_authority >= SourceAuthority.primary
            and self.authority_basis == SourceAuthorityBasis.local_unassessed
        ):
            raise ValueError("high source authority requires an explicit authority basis")
        if self.published_at is not None and self.publication_time_basis is None:
            raise ValueError("publication time requires a provenance basis")
        if self.published_at is None and self.publication_time_basis is not None:
            raise ValueError("publication basis requires a publication time")
        has_effective_time = self.effective_from is not None or self.effective_until is not None
        if has_effective_time and self.effective_time_basis is None:
            raise ValueError("effective time requires a provenance basis")
        if not has_effective_time and self.effective_time_basis is not None:
            raise ValueError("effective basis requires an effective time")
        if (
            self.effective_from is not None
            and self.effective_until is not None
            and self.effective_until <= self.effective_from
        ):
            raise ValueError("effective_until must be after effective_from")
        if self.replaces_document_id is not None and self.source_series_id is None:
            raise ValueError("replacement requires a source series")
        if self.source_series_id is not None and self.lineage_basis is None:
            raise ValueError("source series requires a lineage basis")
        if self.source_series_id is None and self.lineage_basis is not None:
            raise ValueError("lineage basis requires a source series")
        if self.replaces_document_id == self.document_id:
            raise ValueError("a document cannot replace itself")
        return self


class RequestAdmissionPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1, max_length=200)
    generation_id: str = Field(min_length=1, max_length=200)
    allowed_access_classes: frozenset[AccessClass] = frozenset({AccessClass.public})
    allowed_document_ids: frozenset[str] = frozenset()
    minimum_authority: SourceAuthority = SourceAuthority.secondary
    allow_unverified_extraction: bool = False
    minimum_query_term_overlap: float = Field(default=0.2, ge=0.0, le=1.0)


class CandidateAdmissionDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str = Field(min_length=1, max_length=300)
    source_leaf_ids: tuple[str, ...]
    provenance: ProvenanceDecision
    usability: SemanticUsability
    direct_relevance: DirectRelevance
    rejection_codes: tuple[AdmissionRejectionCode, ...] = ()
    diagnostics: tuple[str, ...] = ()


class EvidenceAdmissionReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1, max_length=200)
    generation_id: str = Field(min_length=1, max_length=200)
    decisions: tuple[CandidateAdmissionDecision, ...]
    admitted_items: tuple[AdmittedEvidenceItem, ...]
    rejected_candidate_ids: tuple[str, ...]
    partially_usable_candidate_ids: tuple[str, ...]


_TOKEN = re.compile(r"[\w'-]+", flags=re.UNICODE)
_STOP_TERMS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "say",
        "the",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def relevance_terms(text: str) -> frozenset[str]:
    """Return the normalized lexical terms used to compare a question with a source."""
    return frozenset(
        _stem(token.casefold())
        for token in _TOKEN.findall(text)
        if len(token) > 1 and token.casefold() not in _STOP_TERMS
    )


def _stem(token: str) -> str:
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-1]
    if len(token) > 4 and token.endswith("s"):
        return token[:-1]
    return token


_QUESTION_AUXILIARIES = frozenset({"did", "do", "was", "were"})
_SIMPLE_QUESTION = re.compile(
    r"(?:what|when|where|which|why|who|how|does|do|did|was|were)\b[^.!?\"“”]*\??",
    re.IGNORECASE,
)


def assess_direct_relevance(
    *,
    query: str,
    returned_text: str,
    minimum_overlap: float,
) -> DirectRelevance:
    query_terms = relevance_terms(query)
    text_terms = relevance_terms(returned_text)
    if not query_terms or not text_terms:
        return DirectRelevance.not_assessed
    shared = query_terms & text_terms
    # Only narrow lexical admission on a single question. A zero threshold
    # deliberately leaves relevance to the semantic reader. Keep acronyms,
    # quoted terms and compound questions outside this heuristic.
    if (
        minimum_overlap > 0
        and shared
        and shared <= _QUESTION_AUXILIARIES
        and query_terms - _QUESTION_AUXILIARIES
        and _SIMPLE_QUESTION.fullmatch(query.strip())
        and not any(word.isupper() and word.casefold() in shared for word in _TOKEN.findall(query))
    ):
        return DirectRelevance.not_relevant
    overlap = len(shared) / len(query_terms)
    if overlap >= minimum_overlap:
        return DirectRelevance.relevant
    if overlap > 0:
        return DirectRelevance.partial
    return DirectRelevance.not_relevant


def admit_retrieval_candidates(
    *,
    query: str,
    policy: RequestAdmissionPolicy,
    candidates: tuple[RetrievalCandidate, ...] | list[RetrievalCandidate],
    source_leaves: tuple[SourceLeafRef, ...] | list[SourceLeafRef],
    source_policy_records: tuple[SourcePolicyRecord, ...] | list[SourcePolicyRecord],
    returned_text_by_candidate_id: dict[str, str],
) -> EvidenceAdmissionReport:
    leaves = {leaf.evidence_id: leaf for leaf in source_leaves}
    records = {record.evidence_id: record for record in source_policy_records}
    if len(leaves) != len(source_leaves):
        raise ValueError("source-leaf inputs contain duplicate evidence IDs")
    if len(records) != len(source_policy_records):
        raise ValueError("source policy records contain duplicate evidence IDs")
    candidate_ids = [candidate.candidate_id for candidate in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("candidate inputs contain duplicate candidate IDs")
    unknown_texts = sorted(set(returned_text_by_candidate_id) - set(candidate_ids))
    if unknown_texts:
        raise ValueError(f"returned text references unknown candidates: {unknown_texts}")

    decisions: list[CandidateAdmissionDecision] = []
    accepted_by_leaf: dict[str, list[tuple[RetrievalCandidate, CandidateAdmissionDecision]]] = {}
    for candidate in candidates:
        codes: list[AdmissionRejectionCode] = []
        diagnostics: list[str] = []
        candidate_leaves: list[SourceLeafRef] = []
        candidate_records: list[SourcePolicyRecord] = []
        for leaf_id in candidate.source_leaf_ids:
            leaf = leaves.get(leaf_id)
            record = records.get(leaf_id)
            if leaf is None or record is None:
                codes.append(AdmissionRejectionCode.unknown_source_leaf)
                continue
            candidate_leaves.append(leaf)
            candidate_records.append(record)
            if (
                candidate.generation_id != policy.generation_id
                or leaf.generation_id != policy.generation_id
            ):
                codes.append(AdmissionRejectionCode.wrong_generation)
            if (
                record.generation_id != leaf.generation_id
                or record.document_id != leaf.document_id
                or record.evidence_id != leaf.evidence_id
            ):
                codes.append(AdmissionRejectionCode.registry_identity_mismatch)
            if record.content_digest != leaf.content_digest:
                codes.append(AdmissionRejectionCode.source_hash_mismatch)
            if record.access_class not in policy.allowed_access_classes:
                codes.append(AdmissionRejectionCode.access_denied)
            if record.document_status != DocumentStatus.active:
                codes.append(AdmissionRejectionCode.inactive_document)
            if record.source_authority < policy.minimum_authority:
                codes.append(AdmissionRejectionCode.insufficient_authority)
            if policy.allowed_document_ids and leaf.document_id not in policy.allowed_document_ids:
                codes.append(AdmissionRejectionCode.access_denied)

        returned_text = returned_text_by_candidate_id.get(candidate.candidate_id)
        if returned_text is None:
            codes.append(AdmissionRejectionCode.returned_text_hash_mismatch)
            relevance = DirectRelevance.not_assessed
        else:
            returned_digest = text_digest(returned_text)
            declared_digest = candidate.diagnostics.get("returned_text_digest")
            if declared_digest != returned_digest:
                codes.append(AdmissionRejectionCode.returned_text_hash_mismatch)
            if any(leaf.content_digest != returned_digest for leaf in candidate_leaves):
                codes.append(AdmissionRejectionCode.returned_text_hash_mismatch)
            if codes:
                relevance = DirectRelevance.not_assessed
            else:
                relevance = assess_direct_relevance(
                    query=query,
                    returned_text=returned_text,
                    minimum_overlap=policy.minimum_query_term_overlap,
                )
                if relevance == DirectRelevance.not_relevant:
                    codes.append(AdmissionRejectionCode.semantically_irrelevant)

        codes = list(dict.fromkeys(codes))
        if codes:
            provenance = ProvenanceDecision.rejected
            usability = SemanticUsability.not_usable
        else:
            assurances = {leaf.extraction_assurance for leaf in candidate_leaves}
            if (
                ExtractionAssurance.unverified in assurances
                and not policy.allow_unverified_extraction
            ):
                provenance = ProvenanceDecision.partial
                usability = SemanticUsability.partially_usable
                diagnostics.append("unverified_extraction")
            else:
                provenance = ProvenanceDecision.verified
                usability = (
                    SemanticUsability.directly_usable
                    if relevance == DirectRelevance.relevant
                    else SemanticUsability.partially_usable
                )
        decision = CandidateAdmissionDecision(
            candidate_id=candidate.candidate_id,
            source_leaf_ids=tuple(candidate.source_leaf_ids),
            provenance=provenance,
            usability=usability,
            direct_relevance=relevance,
            rejection_codes=tuple(codes),
            diagnostics=tuple(diagnostics),
        )
        decisions.append(decision)
        if provenance != ProvenanceDecision.rejected:
            for leaf_id in candidate.source_leaf_ids:
                accepted_by_leaf.setdefault(leaf_id, []).append((candidate, decision))

    admitted: list[AdmittedEvidenceItem] = []
    for leaf_id, accepted in sorted(accepted_by_leaf.items()):
        direct = any(
            decision.direct_relevance == DirectRelevance.relevant
            and decision.provenance == ProvenanceDecision.verified
            for _, decision in accepted
        )
        partial = any(
            decision.usability == SemanticUsability.partially_usable for _, decision in accepted
        )
        admitted.append(
            AdmittedEvidenceItem(
                evidence_id=leaf_id,
                generation_id=policy.generation_id,
                source_leaf_ids=[leaf_id],
                candidate_ids=sorted(candidate.candidate_id for candidate, _ in accepted),
                provenance=(
                    ProvenanceDecision.partial
                    if partial and not direct
                    else ProvenanceDecision.verified
                ),
                usability=(
                    SemanticUsability.directly_usable
                    if direct
                    else SemanticUsability.partially_usable
                ),
                coverage=(CoverageStatus.complete if direct else CoverageStatus.partial),
                warnings=([] if direct else ["candidate_requires_cautious_use"]),
            )
        )

    rejected = tuple(
        decision.candidate_id
        for decision in decisions
        if decision.provenance == ProvenanceDecision.rejected
    )
    partially_usable = tuple(
        decision.candidate_id
        for decision in decisions
        if decision.usability == SemanticUsability.partially_usable
    )
    return EvidenceAdmissionReport(
        request_id=policy.request_id,
        generation_id=policy.generation_id,
        decisions=tuple(decisions),
        admitted_items=tuple(admitted),
        rejected_candidate_ids=rejected,
        partially_usable_candidate_ids=partially_usable,
    )


__all__ = [
    "AccessClass",
    "AdmissionRejectionCode",
    "CandidateAdmissionDecision",
    "DirectRelevance",
    "DocumentLineageBasis",
    "DocumentStatus",
    "EvidenceAdmissionReport",
    "RequestAdmissionPolicy",
    "SourceAuthority",
    "SourceAuthorityBasis",
    "SourcePolicyRecord",
    "TemporalMetadataBasis",
    "admit_retrieval_candidates",
    "assess_direct_relevance",
]
