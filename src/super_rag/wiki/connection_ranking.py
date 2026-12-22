"""Reorder at most one current original on the first retrieval of a related question."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from super_rag.retrieval import passage_target
from super_rag.retrieval.contracts import text_digest
from super_rag.wiki.admission import normalize_query
from super_rag.wiki.contracts import (
    AnswerSemanticsCompatibilityIdentity,
    WikiReuseDecision,
    WikiReuseOutcome,
    WikiRevision,
)
from super_rag.wiki.retrieval import CurrentSourceState, audit_exact_memory_revision
from super_rag.wiki.verified_connection import PARTNER, REFERENCE, TRIGGER

if TYPE_CHECKING:
    from super_rag.runtime.executor import RunnerRequest
    from super_rag.wiki.memory import _AnswerMemoryLaneResult


@dataclass(frozen=True)
class Preference:
    anchor: str
    partner: str
    method: Literal["search", "reference"]
    question_digest: str
    reversible: bool = False


_COMMON = frozenset(
    "the who why how its any was has are had did for and can when what whom where "
    "whose which there were they does this that with from have only their about would "
    "could should into".split()
)


def _terms(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[^\W\d_]+", text.casefold())
        if len(word) >= 3 and word not in _COMMON
    }


def _identifiers(text: str) -> list[str]:
    """Keep dates, initials and complete compound names including short suffixes."""
    words = re.findall(r"\w+(?:[./:\u2010-\u2014\u2212\-]\w+)*", text.casefold())
    if (
        len(words) > 1
        and words[0] in {"in", "at", "on", "to", "of"}
        and words[1] in {"which", "what"}
    ):
        words = words[1:]
    return [word for word in words if len(word) <= 2 or not word.isalpha()]


def _related(previous: str, question: str, left: str, right: str) -> bool:
    """A ranking filter only. Both the subject and an attribute must carry over."""
    old, new = _terms(previous), _terms(question)
    first, second = _terms(left), _terms(right)
    subject = (old & first) - second
    attribute = (old & second) - first

    return bool(
        old <= new
        and _identifiers(previous) == _identifiers(question)
        and len(subject) >= 2
        and attribute & new
        and not new - (old | first | second)
        and passage_target.preserves_references(question, left)
        and passage_target.preserves_references(question, right)
    )


def _candidate(
    question: str,
    revision: WikiRevision,
    states: dict[str, CurrentSourceState],
) -> Preference | None:
    if (
        len(revision.claim_bindings) != 2
        or len(revision.citation_bindings) != 2
        or len(revision.answer_unit_bindings) != 1
        or not revision.question_requirement_plan
        or len(revision.question_requirement_plan.requirements) != 1
    ):
        return None
    by_id = {
        c.evidence_ids[0]: c.verifier_versions[-1]
        for c in revision.claim_bindings
        if len(c.evidence_ids) == 1
        and c.verifier_versions[:-1]
        == ["semantic-claim-extraction.v1", "semantic-factual-review.v1"]
    }
    if len(by_id) != 2 or set(by_id) != set(revision.answer_unit_bindings[0].evidence_ids):
        return None
    if (
        set(by_id) != {c.evidence_id for c in revision.citation_bindings}
        or len({c.document_id for c in revision.citation_bindings}) != 2
        or any(c.source_leaf_id != c.evidence_id for c in revision.citation_bindings)
    ):
        return None
    if any(
        key not in states
        or states[key].source_leaf.evidence_id != key
        or text_digest(states[key].source_text) != states[key].source_leaf.content_digest
        or states[key].source_leaf.source_modality in {"heading", "publication_details"}
        for key in by_id
    ):
        return None
    claims = {claim.evidence_ids[0]: claim.claim_text for claim in revision.claim_bindings}
    a, b = by_id
    directions = []
    method: Literal["search", "reference"]
    if set(by_id.values()) == {TRIGGER, PARTNER}:
        directions = [(a, b) if by_id[a] == TRIGGER else (b, a)]
        method = "search"
    elif set(by_id.values()) == {REFERENCE}:
        directions = [(a, b), (b, a)]
        method = "reference"
    else:
        return None
    viable = [
        Preference(left, right, method, text_digest(question))
        for left, right in directions
        if _related(
            revision.normalized_query, question, states[left].source_text, states[right].source_text
        )
        and _related(revision.normalized_query, question, claims[left], claims[right])
    ]
    if len(viable) == 2:
        # The two quotes share the same unique code and either could be the
        # subject. Only a fresh top result can decide which side to follow.
        return replace(viable[0], reversible=True)
    return viable[0] if viable else None


def choose(
    *,
    request: RunnerRequest,
    memory: _AnswerMemoryLaneResult,
    predecisions: Sequence[tuple[Any, WikiRevision, WikiReuseDecision]],
    semantics: AnswerSemanticsCompatibilityIdentity,
    profile_digest: str | None,
    graph_allows: Callable[[WikiRevision], bool],
    now: str,
) -> Preference | None:
    """Only consider both members of one authenticated, surviving revision."""
    plan = request.question_requirement_plan
    if (
        not request.passage_informed_search
        or not request.passage_fresh_enabled
        or not request.semantic_authoritative
        or not profile_digest
        or not request.semantic_pipeline_profile_id
        or not request.pinned_scope_digest
        or not memory.origins
        or not plan
        or plan.query_digest != text_digest(request.user_query)
        or len(plan.requirements) != 1
        or not plan.requirements[0].material
        or plan.retrieval_scope.value != "focused"
        or any(
            decision.query_equivalent or normalize_query(request.user_query) == rev.normalized_query
            for _, rev, decision in predecisions
        )
    ):
        return None
    states = {state.source_leaf.evidence_id: state for state in memory.states}
    options = set()
    for _, revision, decision in predecisions:
        if request.cancellation.cancelled:
            return None
        if (
            decision.outcome != WikiReuseOutcome.augment_rag
            or not decision.source_rehydrated
            or not decision.disclosure_passed
            or revision.semantic_pipeline_profile_digest != profile_digest
            or revision.semantic_pipeline_profile_id != request.semantic_pipeline_profile_id
            or revision.corpus_generation_id != request.generation.generation_id
            or revision.corpus_manifest_digest != request.generation.manifest_digest
            or revision.revision_id not in memory.candidate_revision_ids
        ):
            continue
        originals = {
            o.evidence_id
            for o in memory.origins
            if o.revision_id == revision.revision_id and o.decision_id == decision.decision_id
        }
        if len(originals) != 2 or originals != set(decision.current_source_leaf_ids):
            continue
        pair = _candidate(request.user_query, revision, states)
        if pair is None or originals != {pair.anchor, pair.partner}:
            continue
        # Check the old revision against its own question. This cannot classify the
        # new question as equivalent, reuse its answer or change the reader.
        proof = audit_exact_memory_revision(
            revision=revision,
            query=revision.normalized_query,
            requested_answer_shape=semantics.effective_answer_shape,
            generation_id=request.generation.generation_id,
            manifest_digest=request.generation.manifest_digest,
            source_states=states,
            current_answer_semantics=semantics,
            tenant_scope=request.tenant_scope,
            allowed_access_scope=request.allowed_access_scope,
            now=now,
            disclosure_passed=decision.disclosure_passed,
        )
        if proof.passed and graph_allows(revision):
            options.add(pair)
        if len(options) > 1:
            return None
    return next(iter(options), None)


def prioritize(
    ordered: list[str],
    pair: Preference | None,
    *,
    query: str,
    fresh_ranks: dict[str, int],
    reader_limit: int,
    obligations: dict[str, tuple[str, ...]],
    saved_diagnostics: dict[str, Any] | None,
) -> tuple[list[str], dict[str, Any]]:
    """Change just the final reading place within the existing candidate list."""
    if pair is None or text_digest(query) != pair.question_digest or reader_limit < 3:
        return ordered, {}

    def fresh(key: str) -> bool:
        return fresh_ranks.get(key, 6) <= 5 and key in ordered[: min(5, reader_limit - 1)]

    if pair.reversible and not fresh(pair.anchor) and fresh(pair.partner):
        pair = replace(pair, anchor=pair.partner, partner=pair.anchor)
    if not fresh(pair.anchor) or pair.partner not in ordered:
        return ordered, {}
    rank = ordered.index(pair.partner) + 1
    if rank <= reader_limit:
        return ordered, dict(state="already_visible", method=pair.method)
    if any(
        group and group[0] == ordered[reader_limit - 1] for group in obligations.values()
    ) or any(
        (saved_diagnostics or {}).get(key)
        for key in ("table_required_evidence_ids", "split_prose_required_evidence_ids")
    ):
        return ordered, {}
    result = ordered.copy()
    result.insert(reader_limit - 1, result.pop(rank - 1))
    return result, dict(
        state="promoted", method=pair.method, previous_rank=rank, reader_rank=reader_limit
    )
