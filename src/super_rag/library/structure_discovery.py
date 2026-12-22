"""Bounded, non-evidential discovery over authenticated corpus structure."""

from __future__ import annotations

import re

from super_rag.library.contracts import CorpusSnapshot
from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.query_planning import (
    StructureDiscoveryRecord,
    StructureRecordKind,
)

_TOKEN = re.compile(r"[^\W_]+", flags=re.UNICODE)


def discover_structure_records(
    *,
    snapshot: CorpusSnapshot,
    user_query: str,
    allowed_access_scope: frozenset[str],
    allowed_document_ids: frozenset[str] = frozenset(),
    limit: int = 12,
) -> tuple[StructureDiscoveryRecord, ...]:
    """Return relevant titles and headings without treating them as answer evidence."""

    if allowed_access_scope != frozenset({"public"}):
        raise ValueError("the local corpus currently exposes only the public access scope")
    if not 1 <= limit <= 12:
        raise ValueError("structure discovery limit must be between one and twelve")
    permitted_documents = allowed_document_ids or frozenset(
        item.document_id for item in snapshot.documents
    )
    if not permitted_documents <= {item.document_id for item in snapshot.documents}:
        raise ValueError("structure discovery widened beyond the pinned document scope")
    query_terms = _terms(user_query)
    candidates: dict[tuple[str, StructureRecordKind, str], tuple[int, str | None]] = {}
    for document in snapshot.documents:
        if document.document_id not in permitted_documents:
            continue
        candidates[(
            document.document_id,
            StructureRecordKind.document_title,
            document.original_name,
        )] = (0, None)
    for leaf in snapshot.leaves:
        if leaf.document_id not in permitted_documents:
            continue
        labels = list(leaf.heading_path)
        if leaf.modality == "heading":
            labels.append(leaf.text)
        for label in labels:
            normalized = " ".join(label.split())[:2_000]
            if not normalized:
                continue
            key = (leaf.document_id, StructureRecordKind.heading, normalized)
            previous = candidates.get(key)
            if previous is None or leaf.source_order < previous[0]:
                candidates[key] = (leaf.source_order, leaf.leaf_id)
    ranked = sorted(
        candidates.items(),
        key=lambda item: (
            -len(query_terms & _terms(item[0][2])),
            item[1][0],
            item[0][0],
            item[0][2].casefold(),
        ),
    )[:limit]
    records = []
    for (document_id, kind, label), (_source_order, source_leaf_id) in ranked:
        identity = canonical_digest(
            {
                "generation_id": snapshot.generation.generation_id,
                "document_id": document_id,
                "source_leaf_id": source_leaf_id,
                "kind": kind,
                "label_digest": text_digest(label),
            }
        ).removeprefix("sha256:")[:32]
        records.append(
            StructureDiscoveryRecord(
                record_id=f"structure-record:{identity}",
                generation_id=snapshot.generation.generation_id,
                document_id=document_id,
                source_leaf_id=source_leaf_id,
                kind=kind,
                label=label,
                label_digest=text_digest(label),
                access_scope=tuple(sorted(allowed_access_scope)),
            )
        )
    return tuple(records)


def _terms(value: str) -> set[str]:
    return {token.casefold() for token in _TOKEN.findall(value) if len(token) > 1}


__all__ = ["discover_structure_records"]
