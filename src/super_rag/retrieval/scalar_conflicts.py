"""High-precision scalar conflict detection within authenticated revisions."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from super_rag.retrieval.admission import SourcePolicyRecord
from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.sufficiency import ContradictionRecord, EvidenceRequirement

SCALAR_CONFLICT_DETECTOR_VERSION = "scalar-revision-conflict.v1"

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_TOKEN = re.compile(r"[\w'-]+", re.UNICODE)
_NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?:\s*%)?(?![\w.])")
_COMPOUND_NUMBER = re.compile(
    r"\d+(?:\.\d+)?\s*(?:[-\u2013:/]|\bto\b)\s*\d+(?:\.\d+)?",
    re.IGNORECASE,
)
_APPROXIMATION = re.compile(
    r"\b(?:about|approximately|approx\.?|nearly|roughly|around|over|under|"
    r"more\s+than|less\s+than|at\s+least|at\s+most|up\s+to)\b",
    re.IGNORECASE,
)
_UNIT = re.compile(
    r"^\s*(mg|g|kg|ml|l|mm|cm|m|km|seconds?|minutes?|hours?|days?|weeks?|"
    r"months?|years?|seats?|percent|percentage\s+points?)\b",
    re.IGNORECASE,
)


class ScalarConflictReason(StrEnum):
    scalar_revision_changed = "scalar_revision_changed"
    scalar_value_unchanged = "scalar_value_unchanged"
    lexical_frames_differ = "lexical_frames_differ"
    units_differ = "units_differ"
    ineligible_scalar_sentence = "ineligible_scalar_sentence"
    no_query_material_observations = "no_query_material_observations"
    ambiguous_document_observations = "ambiguous_document_observations"
    incomplete_revision_observations = "incomplete_revision_observations"
    no_complete_revision_chain = "no_complete_revision_chain"
    missing_source_text = "missing_source_text"


class ScalarObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str = Field(min_length=1, max_length=300)
    document_id: str = Field(min_length=1, max_length=300)
    source_series_id: str = Field(min_length=1, max_length=500)
    sentence_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    lexical_frame: str = Field(min_length=1, max_length=20_000)
    canonical_value: str = Field(min_length=1, max_length=200)
    unit: str = Field(min_length=1, max_length=100)


class ScalarConflictReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    detector_version: str = SCALAR_CONFLICT_DETECTOR_VERSION
    requirement_id: str = Field(min_length=1, max_length=300)
    observations: tuple[ScalarObservation, ...]
    contradictions: tuple[ContradictionRecord, ...]
    reasons: tuple[ScalarConflictReason, ...] = Field(min_length=1, max_length=100)


def detect_scalar_revision_conflicts(
    *,
    requirement: EvidenceRequirement,
    source_policy_records: tuple[SourcePolicyRecord, ...] | list[SourcePolicyRecord],
    source_text_by_evidence_id: dict[str, str],
) -> ScalarConflictReport:
    """Detect only exact scalar-frame changes inside closed replacement chains."""

    if not requirement.required_terms:
        raise ValueError("scalar conflict detection requires explicit required terms")
    evidence_ids = [record.evidence_id for record in source_policy_records]
    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("source policy records contain duplicate evidence IDs")
    unknown_text = sorted(set(source_text_by_evidence_id) - set(evidence_ids))
    if unknown_text:
        raise ValueError(f"source text references unknown evidence IDs: {unknown_text}")

    policies = tuple(
        sorted(
            (
                record
                for record in source_policy_records
                if not requirement.allowed_document_ids
                or record.document_id in requirement.allowed_document_ids
            ),
            key=lambda record: record.evidence_id,
        )
    )
    reasons: set[ScalarConflictReason] = set()
    observations: list[ScalarObservation] = []
    saw_material_sentence = False
    required_terms = {term.casefold() for term in requirement.required_terms}

    for policy in policies:
        text = source_text_by_evidence_id.get(policy.evidence_id)
        if text is None:
            reasons.add(ScalarConflictReason.missing_source_text)
            continue
        if text_digest(text) != policy.content_digest:
            raise ValueError(f"source text digest mismatch: {policy.evidence_id}")
        if not (requirement.evidence_kinds & policy.evidence_kinds):
            continue
        for sentence in _SENTENCE_BOUNDARY.split(text):
            if not sentence.strip():
                continue
            terms = {token.casefold() for token in _TOKEN.findall(sentence)}
            if not required_terms.issubset(terms):
                continue
            saw_material_sentence = True
            observation = _extract_observation(sentence=sentence, policy=policy)
            if observation is None:
                reasons.add(ScalarConflictReason.ineligible_scalar_sentence)
            else:
                observations.append(observation)

    if not saw_material_sentence:
        reasons.add(ScalarConflictReason.no_query_material_observations)

    if not saw_material_sentence:
        return ScalarConflictReport(
            requirement_id=requirement.requirement_id,
            observations=tuple(sorted(observations, key=lambda item: item.evidence_id)),
            contradictions=(),
            reasons=tuple(sorted(reasons, key=lambda reason: reason.value)),
        )

    by_document: dict[str, list[ScalarObservation]] = {}
    for observation in observations:
        by_document.setdefault(observation.document_id, []).append(observation)
    ambiguous_documents = {
        document_id for document_id, items in by_document.items() if len(items) != 1
    }
    if ambiguous_documents:
        reasons.add(ScalarConflictReason.ambiguous_document_observations)

    contradictions: list[ContradictionRecord] = []
    complete_chain_seen = False
    for series_id, series_policies in _series_groups(policies).items():
        chain = _linear_document_chain(series_policies)
        if chain is None or len(chain) < 2:
            continue
        complete_chain_seen = True
        chain_observations: list[ScalarObservation] = []
        for document_id in chain:
            document_observations = by_document.get(document_id, [])
            if len(document_observations) != 1:
                break
            chain_observations.append(document_observations[0])
        if len(chain_observations) != len(chain):
            reasons.add(ScalarConflictReason.incomplete_revision_observations)
            continue
        units = {item.unit for item in chain_observations}
        if len(units) != 1:
            reasons.add(ScalarConflictReason.units_differ)
            continue
        frames = {item.lexical_frame for item in chain_observations}
        if len(frames) != 1:
            reasons.add(ScalarConflictReason.lexical_frames_differ)
            continue
        values = {item.canonical_value for item in chain_observations}
        if len(values) == 1:
            reasons.add(ScalarConflictReason.scalar_value_unchanged)
            continue
        evidence = tuple(sorted(item.evidence_id for item in chain_observations))
        identity = canonical_digest(
            {
                "detector_version": SCALAR_CONFLICT_DETECTOR_VERSION,
                "requirement_id": requirement.requirement_id,
                "series_id": series_id,
                "evidence_ids": evidence,
                "values": sorted(values),
                "frame": next(iter(frames)),
                "unit": next(iter(units)),
            }
        ).removeprefix("sha256:")[:32]
        contradictions.append(
            ContradictionRecord(
                contradiction_id=f"contradiction:scalar:{identity}",
                requirement_id=requirement.requirement_id,
                evidence_ids=evidence,
                reason="Authenticated revisions state different exact scalar values in the same lexical frame.",
            )
        )
        reasons.add(ScalarConflictReason.scalar_revision_changed)

    if not complete_chain_seen:
        reasons.add(ScalarConflictReason.no_complete_revision_chain)
    if not reasons:
        reasons.add(ScalarConflictReason.no_query_material_observations)
    return ScalarConflictReport(
        requirement_id=requirement.requirement_id,
        observations=tuple(sorted(observations, key=lambda item: item.evidence_id)),
        contradictions=tuple(sorted(contradictions, key=lambda item: item.contradiction_id)),
        reasons=tuple(sorted(reasons, key=lambda reason: reason.value)),
    )


def _extract_observation(
    *,
    sentence: str,
    policy: SourcePolicyRecord,
) -> ScalarObservation | None:
    if policy.source_series_id is None:
        return None
    if _COMPOUND_NUMBER.search(sentence) or _APPROXIMATION.search(sentence):
        return None
    matches = list(_NUMBER.finditer(sentence))
    if len(matches) != 1:
        return None
    match = matches[0]
    raw = match.group(0).replace(",", "").replace(" ", "")
    numeric = raw.removesuffix("%")
    if numeric.isdigit() and len(numeric) == 4 and 1000 <= int(numeric) <= 2100:
        return None
    if raw.endswith("%"):
        unit = "%"
    else:
        unit_match = _UNIT.match(sentence[match.end() :])
        if unit_match is None:
            return None
        unit = " ".join(unit_match.group(1).casefold().split())
    try:
        value = format(Decimal(numeric).normalize(), "f")
    except InvalidOperation:
        return None
    frame = " ".join(
        (sentence[: match.start()] + " <scalar> " + sentence[match.end() :]).casefold().split()
    )
    return ScalarObservation(
        evidence_id=policy.evidence_id,
        document_id=policy.document_id,
        source_series_id=policy.source_series_id,
        sentence_digest=text_digest(sentence.strip()),
        lexical_frame=frame,
        canonical_value=value,
        unit=unit,
    )


def _series_groups(
    policies: tuple[SourcePolicyRecord, ...],
) -> dict[str, tuple[SourcePolicyRecord, ...]]:
    grouped: dict[str, list[SourcePolicyRecord]] = {}
    for policy in policies:
        if policy.source_series_id is not None:
            grouped.setdefault(policy.source_series_id, []).append(policy)
    return {
        series_id: tuple(sorted(items, key=lambda item: item.evidence_id))
        for series_id, items in sorted(grouped.items())
    }


def _linear_document_chain(
    policies: tuple[SourcePolicyRecord, ...],
) -> tuple[str, ...] | None:
    by_document: dict[str, SourcePolicyRecord] = {}
    for policy in policies:
        existing = by_document.get(policy.document_id)
        if existing is not None and (
            existing.source_series_id != policy.source_series_id
            or existing.replaces_document_id != policy.replaces_document_id
            or existing.lineage_basis != policy.lineage_basis
        ):
            return None
        by_document[policy.document_id] = policy
    if not by_document:
        return None
    successors: dict[str, str] = {}
    roots: list[str] = []
    for document_id, policy in by_document.items():
        target = policy.replaces_document_id
        if target is None:
            roots.append(document_id)
            continue
        if target not in by_document or target in successors:
            return None
        successors[target] = document_id
    if len(roots) != 1:
        return None
    chain: list[str] = []
    seen: set[str] = set()
    cursor: str | None = roots[0]
    while cursor is not None:
        if cursor in seen:
            return None
        seen.add(cursor)
        chain.append(cursor)
        cursor = successors.get(cursor)
    if len(chain) != len(by_document):
        return None
    return tuple(chain)


__all__ = [
    "SCALAR_CONFLICT_DETECTOR_VERSION",
    "ScalarConflictReason",
    "ScalarConflictReport",
    "ScalarObservation",
    "detect_scalar_revision_conflicts",
]
