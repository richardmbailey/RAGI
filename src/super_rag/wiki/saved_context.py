"""Carry the selected saved documents' exact context through history fusion."""

from __future__ import annotations

from dataclasses import replace

from super_rag.retrieval.contracts import GenerationRef, text_digest
from super_rag.runner import RetrievalObservation
from super_rag.runtime.providers import (
    ProviderExecutionError,
    RetrievalObservationLike,
    adapt_provider_observation,
)


def retain_saved_context(
    ranked: RetrievalObservation,
    saved: RetrievalObservationLike | None,
    *,
    generation: GenerationRef,
    query: str,
) -> RetrievalObservation:
    """Keep parent representations and their source closure outside the ranking.

    A memory hit alone cannot select a fresh parent. Context can only follow
    a fresh candidate that survived fusion, in the same version and document.
    """
    if saved is None or not (
        saved.retrieval_context
        or saved.candidate_representation_id_by_source_leaf_id
        or saved.candidate_source_leaf_ids
    ):
        return ranked
    adapt_provider_observation(saved, generation=generation, query=query)
    if not saved.retrieval_context:
        return ranked

    by_leaf = {item.leaf_id: item for item in saved.source_leaves}
    if len(by_leaf) != len(saved.source_leaves):
        raise ProviderExecutionError("duplicate saved context leaf")
    candidates = set(saved.candidate_source_leaf_ids) or set(by_leaf)
    selected = {item.leaf_id: item for item in ranked.source_leaves}
    origins = candidates.intersection(selected)
    for key in origins:
        if selected[key] != by_leaf[key]:
            raise ProviderExecutionError("history and fresh saved source identities differ")
    mapping = saved.candidate_representation_id_by_source_leaf_id
    context = []
    required: set[str] = set()
    for artifact in saved.retrieval_context:
        reference = artifact.reference
        keys = set(reference.source_leaf_ids)
        if not keys <= by_leaf.keys() or len({by_leaf[k].document_id for k in keys}) != 1:
            raise ProviderExecutionError("saved parent exceeds the scope of one document")
        if any(
            parent == reference.representation_id and leaf not in keys
            for leaf, parent in mapping.items()
        ):
            raise ProviderExecutionError("saved candidate does not occur in its parent")
        if keys.intersection(origins):
            context.append(artifact)
            required.update(keys)
    if not context:
        return ranked

    texts = dict(ranked.returned_text_by_evidence_id)
    records = {p.evidence_id: p for p in ranked.source_policy_records}
    fresh = {p.evidence_id: p for p in saved.source_policy_records}
    leaves = list(ranked.source_leaves)
    for leaf in saved.source_leaves:
        if leaf.leaf_id not in required:
            continue
        key = leaf.evidence_id
        text = saved.returned_text_by_evidence_id[key]
        policy = fresh[key]
        if (
            leaf.generation_id != policy.generation_id
            or leaf.document_id != policy.document_id
            or leaf.content_digest != policy.content_digest
            or leaf.content_digest != text_digest(text)
        ):
            raise ProviderExecutionError("saved parent is missing its exact source binding")
        if key in texts or leaf.leaf_id in selected:
            if (
                selected.get(leaf.leaf_id) != leaf
                or texts.get(key) != text
                or records.get(key) != policy
            ):
                raise ProviderExecutionError("conflicting saved context binding")
            continue
        leaves.append(leaf)
        texts[key] = text
        records[key] = policy

    return replace(
        ranked,
        source_leaves=tuple(leaves),
        returned_text_by_evidence_id=texts,
        source_policy_records=tuple(records[item.evidence_id] for item in leaves),
        retrieval_context=tuple(context),
        candidate_source_leaf_ids=tuple(selected),
        candidate_representation_id_by_source_leaf_id={
            k: parent for k, parent in mapping.items() if k in origins
        },
    )


def keep_required_companions(
    ordered: list[str],
    saved: RetrievalObservationLike | None,
    *,
    limit: int,
) -> list[str]:
    """If fusion would split a mandatory hit group, reserve its slots together."""
    if saved is None:
        return ordered[:limit]
    required: dict[str, list[str]] = {}
    candidates = set(saved.candidate_source_leaf_ids)
    docs = {
        leaf.evidence_id: leaf.document_id
        for leaf in saved.source_leaves
        if not candidates or leaf.leaf_id in candidates
    }
    for kind in ("split_prose_required_evidence_ids", "table_required_evidence_ids"):
        for origin, companions in saved.diagnostics.get(kind, {}).items():
            if origin not in docs:
                continue
            for other in companions:
                # Supporting context never becomes a hit. Admission and
                # the reader's required-source check still apply downstream.
                if other in docs:
                    if docs[other] != docs[origin]:
                        raise ProviderExecutionError(
                            "required saved companion belongs to another document"
                        )
                    required.setdefault(origin, []).append(other)
    if not required or len(ordered) <= limit:
        return ordered[:limit]
    selected: set[str] = set()
    for hit in ordered:
        if len(selected) >= limit:
            break
        pending = [hit]
        group: set[str] = set()
        while pending:
            item = pending.pop()
            if item not in group and item not in selected:
                group.add(item)
                pending.extend(required.get(item, ()))
        if len(group) + len(selected) <= limit:
            selected.update(group)
    return [item for item in ordered if item in selected]
