"""Deterministic resolution of authenticated current-version contradictions."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from super_rag.retrieval.admission import SourceAuthority, SourcePolicyRecord
from super_rag.retrieval.sufficiency import ContradictionRecord


class TemporalQueryScope(StrEnum):
    current_state = "current_state"
    historical = "historical"
    unspecified = "unspecified"


class TemporalResolutionStatus(StrEnum):
    resolved_current_revision = "resolved_current_revision"
    unresolved = "unresolved"


class TemporalResolutionReason(StrEnum):
    resolved_to_terminal_revision = "resolved_to_terminal_revision"
    query_is_historical = "query_is_historical"
    query_temporal_scope_unspecified = "query_temporal_scope_unspecified"
    unknown_conflict_evidence = "unknown_conflict_evidence"
    inconsistent_document_policy = "inconsistent_document_policy"
    insufficient_source_authority = "insufficient_source_authority"
    unequal_source_authority = "unequal_source_authority"
    missing_source_series = "missing_source_series"
    multiple_source_series = "multiple_source_series"
    incomplete_replacement_chain = "incomplete_replacement_chain"
    terminal_revision_missing_conflict_evidence = "terminal_revision_missing_conflict_evidence"
    missing_publication_time = "missing_publication_time"
    non_monotonic_publication_time = "non_monotonic_publication_time"
    terminal_published_after_query_time = "terminal_published_after_query_time"
    terminal_not_effective_at_query_time = "terminal_not_effective_at_query_time"


class TemporalConflictResolution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    contradiction_id: str = Field(min_length=1, max_length=300)
    status: TemporalResolutionStatus
    selected_document_id: str | None = Field(default=None, max_length=300)
    selected_evidence_ids: tuple[str, ...] = ()
    superseded_evidence_ids: tuple[str, ...] = ()
    reasons: tuple[TemporalResolutionReason, ...] = Field(min_length=1, max_length=20)


_DOCUMENT_POLICY_FIELDS = (
    "generation_id",
    "document_id",
    "source_authority",
    "authority_basis",
    "published_at",
    "publication_time_basis",
    "effective_from",
    "effective_until",
    "effective_time_basis",
    "source_series_id",
    "replaces_document_id",
    "lineage_basis",
)


def resolve_temporal_contradiction(
    *,
    contradiction: ContradictionRecord,
    source_policy_records: tuple[SourcePolicyRecord, ...] | list[SourcePolicyRecord],
    query_scope: TemporalQueryScope,
    query_time: datetime,
) -> TemporalConflictResolution:
    """Select a terminal revision only when every temporal safety gate passes."""

    if query_time.tzinfo is None or query_time.utcoffset() is None:
        raise ValueError("query_time must be timezone-aware")
    normalized_query_time = query_time.astimezone(UTC)
    if query_scope == TemporalQueryScope.historical:
        return _unresolved(contradiction, TemporalResolutionReason.query_is_historical)
    if query_scope == TemporalQueryScope.unspecified:
        return _unresolved(
            contradiction,
            TemporalResolutionReason.query_temporal_scope_unspecified,
        )

    by_evidence = {policy.evidence_id: policy for policy in source_policy_records}
    if len(by_evidence) != len(source_policy_records):
        raise ValueError("source policy records contain duplicate evidence IDs")
    conflict_policies = [
        by_evidence[evidence_id]
        for evidence_id in contradiction.evidence_ids
        if evidence_id in by_evidence
    ]
    if len(conflict_policies) != len(contradiction.evidence_ids):
        return _unresolved(
            contradiction,
            TemporalResolutionReason.unknown_conflict_evidence,
        )

    grouped: dict[str, list[SourcePolicyRecord]] = {}
    for policy in source_policy_records:
        grouped.setdefault(policy.document_id, []).append(policy)
    representatives: dict[str, SourcePolicyRecord] = {}
    for document_id, policies in grouped.items():
        first = policies[0]
        if any(not _same_document_policy(first, policy) for policy in policies[1:]):
            if document_id in {policy.document_id for policy in conflict_policies}:
                return _unresolved(
                    contradiction,
                    TemporalResolutionReason.inconsistent_document_policy,
                )
            continue
        representatives[document_id] = first

    conflict_documents = {
        policy.document_id: representatives[policy.document_id] for policy in conflict_policies
    }
    series_values = {policy.source_series_id for policy in conflict_documents.values()}
    if None in series_values:
        return _unresolved(
            contradiction,
            TemporalResolutionReason.missing_source_series,
        )
    if len(series_values) != 1:
        return _unresolved(
            contradiction,
            TemporalResolutionReason.multiple_source_series,
        )
    series_id = next(iter(series_values))
    assert series_id is not None

    series_documents: dict[str, SourcePolicyRecord] = {}
    for document_id, policies in grouped.items():
        if not any(policy.source_series_id == series_id for policy in policies):
            continue
        representative = representatives.get(document_id)
        if representative is None:
            return _unresolved(
                contradiction,
                TemporalResolutionReason.inconsistent_document_policy,
            )
        series_documents[document_id] = representative

    terminal_id = _terminal_document_id(series_documents)
    if terminal_id is None:
        return _unresolved(
            contradiction,
            TemporalResolutionReason.incomplete_replacement_chain,
        )
    ancestors = _ancestor_ids(terminal_id, series_documents)
    if ancestors is None or not set(conflict_documents).issubset(ancestors):
        return _unresolved(
            contradiction,
            TemporalResolutionReason.incomplete_replacement_chain,
        )
    if terminal_id not in conflict_documents:
        return _unresolved(
            contradiction,
            TemporalResolutionReason.terminal_revision_missing_conflict_evidence,
        )

    chain_policies = [series_documents[document_id] for document_id in ancestors]
    if any(policy.source_authority < SourceAuthority.primary for policy in chain_policies):
        return _unresolved(
            contradiction,
            TemporalResolutionReason.insufficient_source_authority,
        )
    if len({policy.source_authority for policy in chain_policies}) != 1:
        return _unresolved(
            contradiction,
            TemporalResolutionReason.unequal_source_authority,
        )
    if any(policy.published_at is None for policy in chain_policies):
        return _unresolved(
            contradiction,
            TemporalResolutionReason.missing_publication_time,
        )
    if not _publication_order_is_monotonic(series_documents):
        return _unresolved(
            contradiction,
            TemporalResolutionReason.non_monotonic_publication_time,
        )

    terminal = series_documents[terminal_id]
    assert terminal.published_at is not None
    if terminal.published_at > normalized_query_time:
        return _unresolved(
            contradiction,
            TemporalResolutionReason.terminal_published_after_query_time,
        )
    if (
        terminal.effective_from is not None and normalized_query_time < terminal.effective_from
    ) or (
        terminal.effective_until is not None and normalized_query_time >= terminal.effective_until
    ):
        return _unresolved(
            contradiction,
            TemporalResolutionReason.terminal_not_effective_at_query_time,
        )

    selected = tuple(
        sorted(
            policy.evidence_id for policy in conflict_policies if policy.document_id == terminal_id
        )
    )
    if not selected:
        return _unresolved(
            contradiction,
            TemporalResolutionReason.terminal_revision_missing_conflict_evidence,
        )
    superseded = tuple(
        sorted(
            policy.evidence_id for policy in conflict_policies if policy.document_id != terminal_id
        )
    )
    return TemporalConflictResolution(
        contradiction_id=contradiction.contradiction_id,
        status=TemporalResolutionStatus.resolved_current_revision,
        selected_document_id=terminal_id,
        selected_evidence_ids=selected,
        superseded_evidence_ids=superseded,
        reasons=(TemporalResolutionReason.resolved_to_terminal_revision,),
    )


def _same_document_policy(
    left: SourcePolicyRecord,
    right: SourcePolicyRecord,
) -> bool:
    return all(getattr(left, field) == getattr(right, field) for field in _DOCUMENT_POLICY_FIELDS)


def _terminal_document_id(
    documents: dict[str, SourcePolicyRecord],
) -> str | None:
    replaced: set[str] = set()
    successor_count: dict[str, int] = {}
    for document in documents.values():
        target = document.replaces_document_id
        if target is None:
            continue
        target_policy = documents.get(target)
        if target_policy is None or target_policy.source_series_id != document.source_series_id:
            return None
        replaced.add(target)
        successor_count[target] = successor_count.get(target, 0) + 1
        if successor_count[target] > 1:
            return None
    terminals = sorted(set(documents) - replaced)
    return terminals[0] if len(terminals) == 1 else None


def _ancestor_ids(
    terminal_id: str,
    documents: dict[str, SourcePolicyRecord],
) -> tuple[str, ...] | None:
    ancestors: list[str] = []
    seen: set[str] = set()
    cursor_id: str | None = terminal_id
    while cursor_id is not None:
        if cursor_id in seen:
            return None
        cursor = documents.get(cursor_id)
        if cursor is None:
            return None
        seen.add(cursor_id)
        ancestors.append(cursor_id)
        cursor_id = cursor.replaces_document_id
    if len(ancestors) != len(documents):
        return None
    return tuple(ancestors)


def _publication_order_is_monotonic(
    documents: dict[str, SourcePolicyRecord],
) -> bool:
    for document in documents.values():
        target_id = document.replaces_document_id
        if target_id is None:
            continue
        target = documents[target_id]
        if (
            document.published_at is None
            or target.published_at is None
            or document.published_at <= target.published_at
        ):
            return False
    return True


def _unresolved(
    contradiction: ContradictionRecord,
    reason: TemporalResolutionReason,
) -> TemporalConflictResolution:
    return TemporalConflictResolution(
        contradiction_id=contradiction.contradiction_id,
        status=TemporalResolutionStatus.unresolved,
        reasons=(reason,),
    )


__all__ = [
    "TemporalConflictResolution",
    "TemporalQueryScope",
    "TemporalResolutionReason",
    "TemporalResolutionStatus",
    "resolve_temporal_contradiction",
]
