"""Conservative atomic-claim construction and layered support verification."""

from __future__ import annotations

import re
import unicodedata
from enum import IntEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from super_rag.retrieval.admission import SourcePolicyRecord
from super_rag.retrieval.contracts.base import canonical_digest
from super_rag.retrieval.contracts.claims import (
    AtomicClaim,
    ClaimQualifiers,
    ClaimRisk,
    ClaimSupportDecision,
    ClaimSupportStatus,
    ClaimType,
    ClaimVerificationCheck,
    VerificationCheckStatus,
    VerifiedClaimGraph,
)
from super_rag.retrieval.contracts.evidence import ExtractionAssurance, SourceLeafRef

DETERMINISTIC_CLAIM_VERIFIER_VERSION = "claim-deterministic.v1"
EXTRACTIVE_CLAIM_BUILDER_VERSION = "claim-extractive.v1"
MODAL_STRENGTH_VERIFIER_VERSION = "modal-strength-deterministic.v1"

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
_BROKEN_PROSE_PARAGRAPH_BOUNDARY = re.compile(
    r"(?<=[A-Za-z.!?])[^\S\r\n]*\r?\n[^\S\r\n]*\r?\n[^\S\r\n]*(?=[a-z])"
)
_NON_TERMINAL_ABBREVIATIONS = frozenset(
    {
        "ch",
        "dr",
        "eq",
        "eqs",
        "fig",
        "figs",
        "i.e",
        "mr",
        "mrs",
        "ms",
        "no",
        "nos",
        "prof",
        "ref",
        "refs",
        "sec",
        "secs",
        "st",
        "vs",
        "e.g",
    }
)
_CITATION = re.compile(r"\s*\[[^\]\n]{1,500}\]\s*")
_NUMBER = re.compile(
    r"(?<![\w.])(?:\d{1,4}(?:[-\u2013]\d{1,4})|\d+(?:[.,]\d+)?%?)(?![\w.])"
)
_DATE = re.compile(
    r"\b(?:19|20)\d{2}\b|\b\d{1,2}[/-]\d{1,2}[/-](?:\d{2}|\d{4})\b",
    flags=re.IGNORECASE,
)
_UNIT = re.compile(
    r"(?<!\w)(?:mg|g|kg|ml|l|cm|mm|km|m|s|ms|hours?|days?|weeks?|months?|years?|%)(?!\w)",
    flags=re.IGNORECASE,
)
_NEGATIONS = frozenset({"no", "not", "never", "none", "without", "neither", "nor"})
_MODAL_RANK = {
    "may": 1,
    "might": 1,
    "could": 1,
    "can": 2,
    "should": 3,
    "recommended": 3,
    "recommend": 3,
    "must": 4,
    "required": 4,
    "shall": 4,
}
_TOKEN = re.compile(r"[\w%'-]+", flags=re.UNICODE)


class _AssuranceRank(IntEnum):
    unverified = 0
    verified = 1
    cross_checked = 2
    human_reviewed = 3


_ASSURANCE = {
    ExtractionAssurance.unverified: _AssuranceRank.unverified,
    ExtractionAssurance.verified: _AssuranceRank.verified,
    ExtractionAssurance.cross_checked: _AssuranceRank.cross_checked,
    ExtractionAssurance.human_reviewed: _AssuranceRank.human_reviewed,
}


class ClaimEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_leaf: SourceLeafRef
    source_text: str = Field(min_length=1, max_length=1_000_000)
    source_policy: SourcePolicyRecord


class SemanticClaimDecision(BaseModel):
    """A bounded semantic proposal. Deterministic gates remain authoritative."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: str = Field(min_length=1, max_length=300)
    status: ClaimSupportStatus
    evidence_ids: tuple[str, ...]
    reasons: tuple[str, ...] = Field(min_length=1, max_length=100)
    verifier_version: str = Field(min_length=1, max_length=200)


class ModalStrengthAssessment(BaseModel):
    """Auditable result for the deterministic modality-strength hard gate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    applicable: bool
    supported: bool
    claim_terms: tuple[str, ...] = Field(max_length=100)
    evidence_terms: tuple[str, ...] = Field(max_length=100)
    claim_rank: int = Field(ge=0, le=4)
    evidence_rank: int = Field(ge=0, le=4)
    check: ClaimVerificationCheck
    verifier_version: str = Field(min_length=1, max_length=200)


class SemanticClaimVerifier(Protocol):
    def assess(
        self,
        *,
        claim: AtomicClaim,
        evidence: tuple[ClaimEvidence, ...],
        contradiction_evidence: tuple[ClaimEvidence, ...],
    ) -> SemanticClaimDecision: ...


def build_extractive_claims(
    *,
    evidence: tuple[ClaimEvidence, ...] | list[ClaimEvidence],
) -> tuple[AtomicClaim, ...]:
    """Build stable claims from exact source sentences, never from hidden reasoning."""

    claims: list[AtomicClaim] = []
    seen: set[tuple[str, str]] = set()
    for item in sorted(evidence, key=lambda value: value.source_leaf.evidence_id):
        for position, sentence in enumerate(_split_sentences(item.source_text), start=1):
            normalized = _normalize_space(sentence)
            if not normalized:
                continue
            dedupe_key = (item.source_leaf.evidence_id, normalized.casefold())
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            identity = canonical_digest(
                {
                    "builder": EXTRACTIVE_CLAIM_BUILDER_VERSION,
                    "evidence_id": item.source_leaf.evidence_id,
                    "position": position,
                    "text": normalized,
                }
            ).removeprefix("sha256:")[:32]
            claims.append(
                AtomicClaim(
                    claim_id=f"claim:{identity}",
                    text=normalized,
                    claim_type=_classify_claim(normalized),
                    source_evidence_ids=[item.source_leaf.evidence_id],
                    qualifiers=ClaimQualifiers(
                        population=(
                            f"document:{item.source_leaf.document_id}"
                            if _classify_claim(normalized) == ClaimType.absence
                            else None
                        ),
                        modality=_infer_modality(item),
                        recommendation_strength=_recommendation_strength(normalized),
                    ),
                    risk=(
                        ClaimRisk.high_impact
                        if item.source_policy.evidence_kinds
                        and item.source_leaf.extraction_assurance
                        == ExtractionAssurance.unverified
                        else ClaimRisk.ordinary
                    ),
                )
            )
    return tuple(claims)


def verify_claim_graph(
    *,
    claims: tuple[AtomicClaim, ...] | list[AtomicClaim],
    evidence: tuple[ClaimEvidence, ...] | list[ClaimEvidence],
    semantic_verifier: SemanticClaimVerifier | None = None,
) -> VerifiedClaimGraph:
    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    if len(evidence_by_id) != len(evidence):
        raise ValueError("claim verification evidence contains duplicate evidence IDs")
    decisions = [
        verify_atomic_claim(
            claim=claim,
            evidence_by_id=evidence_by_id,
            semantic_verifier=semantic_verifier,
        )
        for claim in claims
    ]
    return VerifiedClaimGraph(
        claims=list(claims),
        support_decisions=decisions,
        available_source_evidence_ids=sorted(evidence_by_id),
    )


def verify_atomic_claim(
    *,
    claim: AtomicClaim,
    evidence_by_id: dict[str, ClaimEvidence],
    semantic_verifier: SemanticClaimVerifier | None = None,
) -> ClaimSupportDecision:
    selected = tuple(
        evidence_by_id[evidence_id]
        for evidence_id in claim.source_evidence_ids
        if evidence_id in evidence_by_id
    )
    missing = sorted(set(claim.source_evidence_ids) - set(evidence_by_id))
    checks = _deterministic_checks(claim, selected, missing)
    hard_failures = [
        check
        for check in checks
        if check.hard_gate and check.status == VerificationCheckStatus.failed
    ]
    unresolved = [check for check in checks if check.status == VerificationCheckStatus.unresolved]
    semantic_used = False
    versions = [DETERMINISTIC_CLAIM_VERIFIER_VERSION]
    reasons: list[str] = []

    if hard_failures:
        status = (
            ClaimSupportStatus.contradicted
            if claim.contradiction_evidence_ids
            else ClaimSupportStatus.unsupported
        )
        reasons.extend(f"{check.check_id}:{check.reason}" for check in hard_failures)
    elif unresolved and semantic_verifier is not None:
        contradiction_items = tuple(
            evidence_by_id[evidence_id]
            for evidence_id in claim.contradiction_evidence_ids
            if evidence_id in evidence_by_id
        )
        proposal = semantic_verifier.assess(
            claim=claim,
            evidence=selected,
            contradiction_evidence=contradiction_items,
        )
        _validate_semantic_proposal(claim, proposal)
        semantic_used = True
        versions.append(proposal.verifier_version)
        status = proposal.status
        reasons.extend(proposal.reasons)
    elif unresolved:
        status = ClaimSupportStatus.uncertain
        reasons.extend(f"{check.check_id}:{check.reason}" for check in unresolved)
    else:
        status = ClaimSupportStatus.accepted

    if claim.unsupported_requirements or claim.unresolved_references:
        if status == ClaimSupportStatus.accepted:
            status = ClaimSupportStatus.partial
        reasons.extend(f"unsupported_requirement:{value}" for value in claim.unsupported_requirements)
        reasons.extend(f"unresolved_reference:{value}" for value in claim.unresolved_references)
    if claim.contradiction_evidence_ids and status == ClaimSupportStatus.accepted:
        status = ClaimSupportStatus.contradicted
        reasons.append("declared_contradiction_requires_resolution")

    return ClaimSupportDecision(
        claim_id=claim.claim_id,
        status=status,
        source_evidence_ids=list(claim.source_evidence_ids),
        source_leaf_ids=[item.source_leaf.evidence_id for item in selected],
        premise_claim_ids=list(claim.premise_claim_ids),
        checks=checks,
        reasons=reasons,
        verifier_versions=versions,
        semantic_verifier_used=semantic_used,
    )


def _deterministic_checks(
    claim: AtomicClaim,
    evidence: tuple[ClaimEvidence, ...],
    missing_evidence_ids: list[str],
) -> list[ClaimVerificationCheck]:
    evidence_ids = [item.source_leaf.evidence_id for item in evidence]
    combined = "\n".join(item.source_text for item in evidence)
    normalized_claim = _normalize_for_match(claim.text)
    normalized_evidence = _normalize_for_match(combined)
    checks = [
        _check(
            "citation_identity",
            not missing_evidence_ids and bool(evidence),
            "every cited evidence ID was admitted"
            if not missing_evidence_ids and evidence
            else f"missing admitted evidence IDs: {missing_evidence_ids}",
            evidence_ids,
            hard=True,
        ),
        _check(
            "direct_text_support",
            bool(normalized_claim) and normalized_claim in normalized_evidence,
            "the normalized claim occurs in its cited source text"
            if normalized_claim and normalized_claim in normalized_evidence
            else "the claim is not an exact extractive proposition from its cited evidence",
            evidence_ids,
            hard=False,
            unresolved_on_failure=True,
        ),
        _feature_check("numbers_and_ranges", _NUMBER, claim.text, combined, evidence_ids),
        _feature_check("units", _UNIT, claim.text, combined, evidence_ids),
        _feature_check("dates", _DATE, claim.text, combined, evidence_ids),
        _negation_check(claim.text, combined, evidence_ids),
        _modal_check(claim.text, combined, evidence_ids),
        _qualifier_check(claim, combined, evidence_ids),
        _absence_scope_check(claim, evidence),
        _quote_check(claim, combined, evidence_ids),
        _structure_check(claim, evidence),
        _assurance_check(claim, evidence),
    ]
    return checks


def _check(
    check_id: str,
    passed: bool,
    reason: str,
    evidence_ids: list[str],
    *,
    hard: bool,
    unresolved_on_failure: bool = False,
) -> ClaimVerificationCheck:
    status = VerificationCheckStatus.passed if passed else VerificationCheckStatus.failed
    if not passed and unresolved_on_failure:
        status = VerificationCheckStatus.unresolved
    return ClaimVerificationCheck(
        check_id=check_id,
        status=status,
        reason=reason,
        evidence_ids=evidence_ids,
        hard_gate=hard,
    )


def _feature_check(
    check_id: str,
    pattern: re.Pattern[str],
    claim_text: str,
    evidence_text: str,
    evidence_ids: list[str],
) -> ClaimVerificationCheck:
    claim_values = {_normalize_token(value) for value in pattern.findall(claim_text)}
    if not claim_values:
        return ClaimVerificationCheck(
            check_id=check_id,
            status=VerificationCheckStatus.not_applicable,
            reason=f"the claim contains no {check_id.replace('_', ' ')}",
            evidence_ids=evidence_ids,
            hard_gate=True,
        )
    evidence_values = {_normalize_token(value) for value in pattern.findall(evidence_text)}
    missing = sorted(claim_values - evidence_values)
    return _check(
        check_id,
        not missing,
        "all values occur in the cited evidence" if not missing else f"missing values: {missing}",
        evidence_ids,
        hard=True,
    )


def _negation_check(
    claim_text: str,
    evidence_text: str,
    evidence_ids: list[str],
) -> ClaimVerificationCheck:
    claim_negation = _NEGATIONS & set(_tokens(claim_text))
    if not claim_negation:
        return ClaimVerificationCheck(
            check_id="negation",
            status=VerificationCheckStatus.not_applicable,
            reason="the claim contains no explicit negation",
            evidence_ids=evidence_ids,
            hard_gate=True,
        )
    missing = sorted(claim_negation - set(_tokens(evidence_text)))
    return _check(
        "negation",
        not missing,
        "claim negation is present in the evidence" if not missing else f"missing negation: {missing}",
        evidence_ids,
        hard=True,
    )


def _modal_check(
    claim_text: str,
    evidence_text: str,
    evidence_ids: list[str],
) -> ClaimVerificationCheck:
    return assess_modal_strength(
        claim_text=claim_text,
        evidence_text=evidence_text,
        evidence_ids=tuple(evidence_ids),
    ).check


def assess_modal_strength(
    *,
    claim_text: str,
    evidence_text: str,
    evidence_ids: tuple[str, ...] | list[str] = (),
) -> ModalStrengthAssessment:
    """Compare controlled modal strength without making a semantic inference."""

    claim_terms = tuple(dict.fromkeys(token for token in _tokens(claim_text) if token in _MODAL_RANK))
    evidence_terms = tuple(
        dict.fromkeys(token for token in _tokens(evidence_text) if token in _MODAL_RANK)
    )
    claim_rank = max((_MODAL_RANK[token] for token in claim_terms), default=0)
    evidence_rank = max((_MODAL_RANK[token] for token in evidence_terms), default=0)
    bounded_evidence_ids = list(evidence_ids)
    if claim_rank == 0:
        check = ClaimVerificationCheck(
            check_id="modal_and_recommendation_strength",
            status=VerificationCheckStatus.not_applicable,
            reason="the claim contains no controlled modal or recommendation term",
            evidence_ids=bounded_evidence_ids,
            hard_gate=True,
        )
        return ModalStrengthAssessment(
            applicable=False,
            supported=True,
            claim_terms=claim_terms,
            evidence_terms=evidence_terms,
            claim_rank=claim_rank,
            evidence_rank=evidence_rank,
            check=check,
            verifier_version=MODAL_STRENGTH_VERIFIER_VERSION,
        )

    supported = claim_rank <= evidence_rank
    check = _check(
        "modal_and_recommendation_strength",
        supported,
        "the claim does not strengthen the source modality"
        if supported
        else "the claim is stronger than its cited evidence",
        bounded_evidence_ids,
        hard=True,
    )
    return ModalStrengthAssessment(
        applicable=True,
        supported=supported,
        claim_terms=claim_terms,
        evidence_terms=evidence_terms,
        claim_rank=claim_rank,
        evidence_rank=evidence_rank,
        check=check,
        verifier_version=MODAL_STRENGTH_VERIFIER_VERSION,
    )


def _qualifier_check(
    claim: AtomicClaim,
    evidence_text: str,
    evidence_ids: list[str],
) -> ClaimVerificationCheck:
    missing = [
        value
        for value in claim.qualifiers.declared_values
        if _normalize_for_match(value) not in _normalize_for_match(evidence_text)
        and not value.startswith("document:")
        and value
        not in {
            claim.qualifiers.modality,
            claim.qualifiers.recommendation_strength,
        }
    ]
    return _check(
        "typed_qualifiers",
        not missing,
        "declared qualifiers occur in the cited evidence"
        if not missing
        else f"qualifiers not found in evidence: {missing}",
        evidence_ids,
        hard=True,
    )


def _quote_check(
    claim: AtomicClaim,
    evidence_text: str,
    evidence_ids: list[str],
) -> ClaimVerificationCheck:
    if claim.exact_quote is None:
        return ClaimVerificationCheck(
            check_id="exact_quotation",
            status=VerificationCheckStatus.not_applicable,
            reason="the claim does not declare an exact quotation",
            evidence_ids=evidence_ids,
            hard_gate=True,
        )
    passed = claim.exact_quote in evidence_text
    return _check(
        "exact_quotation",
        passed,
        "the exact quotation occurs in the cited evidence"
        if passed
        else "the declared quotation is not verbatim in the cited evidence",
        evidence_ids,
        hard=True,
    )


def _absence_scope_check(
    claim: AtomicClaim,
    evidence: tuple[ClaimEvidence, ...],
) -> ClaimVerificationCheck:
    if claim.claim_type != ClaimType.absence:
        return ClaimVerificationCheck(
            check_id="absence_scope",
            status=VerificationCheckStatus.not_applicable,
            reason="the claim is not an absence claim",
            evidence_ids=[item.source_leaf.evidence_id for item in evidence],
            hard_gate=True,
        )
    passed = bool(evidence) and all(
        not item.source_policy.partial_document
        and item.source_policy.permits_absence_claims
        for item in evidence
    )
    return _check(
        "absence_scope",
        passed,
        "the complete cited source is approved to support bounded absence"
        if passed
        else "partial or unapproved evidence cannot support an absence claim",
        [item.source_leaf.evidence_id for item in evidence],
        hard=True,
    )


def _structure_check(
    claim: AtomicClaim,
    evidence: tuple[ClaimEvidence, ...],
) -> ClaimVerificationCheck:
    modality = (claim.qualifiers.modality or "").casefold()
    if modality not in {"table", "visual", "formula"}:
        return ClaimVerificationCheck(
            check_id="structured_evidence_binding",
            status=VerificationCheckStatus.not_applicable,
            reason="the claim does not depend on table, visual, or formula evidence",
            evidence_ids=[item.source_leaf.evidence_id for item in evidence],
            hard_gate=True,
        )
    if modality == "visual":
        passed = all(item.source_leaf.region_ids for item in evidence)
        reason = "every visual claim has a source-region binding"
    else:
        passed = all(item.source_leaf.element_ids for item in evidence)
        reason = "every structured claim has a source-element binding"
    return _check(
        "structured_evidence_binding",
        passed,
        reason if passed else "structured evidence is missing its required source binding",
        [item.source_leaf.evidence_id for item in evidence],
        hard=True,
    )


def _assurance_check(
    claim: AtomicClaim,
    evidence: tuple[ClaimEvidence, ...],
) -> ClaimVerificationCheck:
    required = (
        _AssuranceRank.cross_checked
        if claim.risk == ClaimRisk.high_impact
        or (claim.qualifiers.modality or "").casefold() in {"table", "visual", "formula"}
        else _AssuranceRank.verified
    )
    passed = bool(evidence) and all(
        _ASSURANCE[item.source_leaf.extraction_assurance] >= required for item in evidence
    )
    return _check(
        "extraction_assurance",
        passed,
        "extraction assurance meets the claim policy"
        if passed
        else "extraction assurance is below the claim policy",
        [item.source_leaf.evidence_id for item in evidence],
        hard=True,
    )


def _validate_semantic_proposal(
    claim: AtomicClaim,
    proposal: SemanticClaimDecision,
) -> None:
    if proposal.claim_id != claim.claim_id:
        raise ValueError("semantic verifier returned a decision for another claim")
    if not set(proposal.evidence_ids).issubset(claim.source_evidence_ids):
        raise ValueError("semantic verifier widened the claim evidence scope")
    if proposal.status not in {
        ClaimSupportStatus.accepted,
        ClaimSupportStatus.partial,
        ClaimSupportStatus.contradicted,
        ClaimSupportStatus.unsupported,
        ClaimSupportStatus.uncertain,
    }:
        raise ValueError("semantic verifier returned an invalid support status")


def _split_sentences(text: str) -> tuple[str, ...]:
    bounded: list[str] = []
    paragraph_safe_parts = _BROKEN_PROSE_PARAGRAPH_BOUNDARY.split(text.strip())
    parts = (
        sentence
        for paragraph_part in paragraph_safe_parts
        for sentence in _split_on_true_sentence_boundaries(paragraph_part)
    )
    for part in parts:
        remaining = part.strip()
        while len(remaining) > 20_000:
            boundary = remaining.rfind(" ", 0, 20_001)
            if boundary < 1:
                boundary = 20_000
            bounded.append(remaining[:boundary].strip())
            remaining = remaining[boundary:].strip()
        if remaining:
            bounded.append(remaining)
    return tuple(bounded)


def _split_on_true_sentence_boundaries(text: str) -> tuple[str, ...]:
    """Split sentences without treating common scholarly abbreviations as stops."""

    parts: list[str] = []
    start = 0
    for match in _SENTENCE_BOUNDARY.finditer(text):
        prefix = text[start : match.start()].rstrip()
        abbreviation = re.search(r"([A-Za-z](?:[A-Za-z.]*)?)\.$", prefix)
        if abbreviation is not None:
            token = abbreviation.group(1).casefold().rstrip(".")
            if token in _NON_TERMINAL_ABBREVIATIONS or (
                len(token) == 1 and token.isalpha()
            ):
                continue
        parts.append(text[start : match.start()])
        start = match.end()
    parts.append(text[start:])
    return tuple(parts)


def _classify_claim(text: str) -> ClaimType:
    lowered = text.casefold()
    if any(term in lowered for term in ("recommend", "should", "must", "shall")):
        return ClaimType.recommendation
    if any(term in lowered for term in ("threshold", "cut-off", "cutoff", "at least", "more than")):
        return ClaimType.threshold
    if any(term in lowered for term in ("defined as", "means ", " is a ", " is an ")):
        return ClaimType.definition
    if any(term in lowered for term in ("compared with", "higher than", "lower than", "versus")):
        return ClaimType.comparison
    if any(term in lowered for term in ("associated with", "related to", "correlat")):
        return ClaimType.relationship
    if lowered.startswith("no ") or any(
        term in lowered for term in ("no evidence", "was not found", "none ")
    ):
        return ClaimType.absence
    if any(term in lowered for term in ("conflict", "disagree", "inconsistent")):
        return ClaimType.conflict
    if any(term in lowered for term in ("limitation", "limited by", "cannot establish")):
        return ClaimType.limitation
    return ClaimType.observation


def _infer_modality(item: ClaimEvidence) -> str:
    kinds = {kind.value for kind in item.source_policy.evidence_kinds}
    if "table" in kinds:
        return "table"
    if "formula" in kinds:
        return "formula"
    if "figure" in kinds:
        return "visual"
    return "text"


def _recommendation_strength(text: str) -> str | None:
    rank = max((_MODAL_RANK.get(token, 0) for token in _tokens(text)), default=0)
    return {0: None, 1: "conditional", 2: "permitted", 3: "recommended", 4: "required"}[rank]


def _normalize_space(text: str) -> str:
    return " ".join(text.strip().split())


def _normalize_for_match(text: str) -> str:
    without_citations = _CITATION.sub(" ", text)
    normalized = unicodedata.normalize("NFKC", without_citations).casefold()
    return " ".join(normalized.split()).strip(" .")


def _normalize_token(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold().replace(",", "")


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(token.casefold() for token in _TOKEN.findall(text))


__all__ = [
    "DETERMINISTIC_CLAIM_VERIFIER_VERSION",
    "EXTRACTIVE_CLAIM_BUILDER_VERSION",
    "MODAL_STRENGTH_VERIFIER_VERSION",
    "ClaimEvidence",
    "ModalStrengthAssessment",
    "SemanticClaimDecision",
    "SemanticClaimVerifier",
    "assess_modal_strength",
    "build_extractive_claims",
    "verify_atomic_claim",
    "verify_claim_graph",
]
