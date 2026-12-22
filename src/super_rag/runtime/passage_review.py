"""Link permitted originals from one search wave. Keep generated text out of review."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from super_rag.retrieval import passage_target
from super_rag.retrieval.claim_verification import ClaimEvidence
from super_rag.retrieval.contracts import (
    CanonicalPlan,
    CoverageStatus,
    SourceLeafRef,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.passage_search import (
    PASSAGE_LIMIT,
    InformationNeed,
    PassageDecision,
    RankedPassage,
    SearchConnection,
)
from super_rag.retrieval.sufficiency import (
    CoverageReport,
    EvidenceRequirement,
    RequirementCoverageState,
    SemanticRequirementCoverageState,
    SufficiencyDecision,
)
from super_rag.runtime.profiles import ChatExecutionPolicy
from super_rag.runtime.providers import AdaptedProviderResult
from super_rag.semantic.contracts import SemanticTaskKind

if TYPE_CHECKING:
    from super_rag.retrieval.semantic_answer_slice import SemanticVerticalAnswer


def saved_metadata(result: AdaptedProviderResult) -> Mapping[str, Any]:
    """The history adapter wraps fresh saved-search groups separately from memory."""
    if result.provider_name == "saved-project-search":
        return result.diagnostics
    if (
        result.provider_name == "ragi-current-source-lane-union"
        and result.diagnostics.get("lane") == "current_raw_source_union"
    ):
        fresh = result.diagnostics.get("fresh_provider_diagnostics")
        if isinstance(fresh, dict):
            saved = fresh.get("saved-project-search")
            if isinstance(saved, dict):
                return saved
    return {}


def eligibility(
    *,
    preserved: bool,
    limited: bool,
    semantic: bool,
    fresh: bool,
    available: bool,
    paper_pending: bool,
    remaining_rounds: int,
    search_available: bool,
    coverage: CoverageReport,
) -> str:
    if preserved:
        return "preserved_answer"
    if limited:
        return "input_limit"
    if not fresh:
        return "no_fresh_search"
    if not (semantic and available):
        return "unavailable"
    if paper_pending:
        return "required_document_priority"
    if remaining_rounds <= 0:
        return "round_limit"
    if remaining_rounds == 1 and coverage.overall != CoverageStatus.complete:
        return "gap_priority"
    if not search_available:
        return "search_limit"
    return "pending"


def release_tasks(
    coverage: CoverageReport,
    claim_attempts: int,
    *,
    decomposed_scopes: int = 0,
) -> tuple[SemanticTaskKind, ...]:
    """Allow an ordinary gap correction as well as review of any new passages."""
    recovery = (
        ()
        if coverage.overall == CoverageStatus.complete
        else (SemanticTaskKind.follow_up, SemanticTaskKind.evidence_assessment)
    )
    return (
        SemanticTaskKind.evidence_assessment,  # Review of the additional results.
        *recovery,
        # Each possible document branch needs its full lease even if it
        # eventually uses fewer calls. Preserve the combined assessment too.
        *(SemanticTaskKind.evidence_assessment for _ in range(3 * decomposed_scopes)),
        SemanticTaskKind.evidence_assessment,
        *(SemanticTaskKind.claim_extraction for _ in range(max(1, claim_attempts))),
        SemanticTaskKind.answer_draft,
        SemanticTaskKind.factual_review,
        SemanticTaskKind.usefulness_review,
    )


def search_needs(
    plan: CanonicalPlan,
    requirements: tuple[EvidenceRequirement, ...],
    coverage: CoverageReport,
    decision: SufficiencyDecision | None = None,
) -> tuple[InformationNeed, ...]:
    questions = {h.hop_id: h.question for h in plan.hops}
    covered = {
        item.requirement_id
        for item in coverage.requirements
        if item.state == RequirementCoverageState.covered
    }
    reviewed = {
        row.requirement_id: row.evidence_ids
        for row in (
            decision.requirement_findings if decision and decision.semantic_assessor_used else ()
        )
        if row.state
        in {
            SemanticRequirementCoverageState.covered,
            SemanticRequirementCoverageState.qualified,
            SemanticRequirementCoverageState.missing_recoverable,
        }
    }
    return tuple(
        InformationNeed(
            r.requirement_id,
            questions[r.hop_id],
            tuple(sorted(r.allowed_document_ids)),
            r.requirement_id in covered,
            reviewed.get(r.requirement_id, ()),
        )
        for r in requirements
        if r.hop_id in questions
    )


def active_originals(evidence: Sequence[ClaimEvidence]) -> dict[str, RankedPassage]:
    return {
        item.source_leaf.evidence_id: RankedPassage(
            item.source_leaf.evidence_id, item.source_leaf.document_id, item.source_text
        )
        for item in evidence
        if item.source_leaf.source_modality != "publication_details"
    }


def discovery_sources(
    evidence: Sequence[ClaimEvidence],
    initial: tuple[str, ...],
    required: Mapping[str, tuple[str, ...]],
    inspected: Mapping[str, str],
) -> tuple[RankedPassage, ...]:
    """Project the initial provider order through the current admission and temporal checks."""
    sources = active_originals(evidence)
    return tuple(
        replace(sources[key], already_read=key in inspected)
        for key in initial
        if key in sources and all(i in sources for i in required.get(key, ()))
    )[:PASSAGE_LIMIT]


def summary(decision: PassageDecision) -> dict[str, Any]:
    return dict(
        state=decision.state,
        inspected=decision.inspected,
        excerpts=decision.excerpts,
        proposals=len(decision.links),
        rejections=decision.rejections,
        links=[],
    )


def _terms(text: str) -> set[str]:
    return {t for t in re.findall(r"\w+", text.casefold()) if len(t) > 2 or t.isnumeric()}


def uninspected_partners(
    connections: tuple[SearchConnection, ...],
    groups: tuple[tuple[str, ...], ...],
    originals: Mapping[str, RankedPassage],
    inspected: Mapping[str, str],
    earlier: frozenset[str],
) -> tuple[tuple[str, ...], ...]:
    """Include a repeated hit only if the reader missed that exact partner."""

    def matched(link: SearchConnection, key: str) -> bool:
        row = originals.get(key)
        return (
            row is not None
            and key not in inspected
            and key != link.source_id
            and link.source_id in originals
            and (not link.follow_up.document_ids or row.document_id in link.follow_up.document_ids)
            and (link.method == "associative" or passage_target.exact(link.cue, row.text))
        )

    return tuple(
        tuple(key for key in group if key not in earlier or matched(link, key))
        for link, group in zip(connections, groups, strict=True)
    )


def order_connections(
    *,
    question: str,
    connections: tuple[SearchConnection, ...],
    groups: tuple[tuple[str, ...], ...],
    originals: Mapping[str, RankedPassage],
    trace: dict[str, Any],
    earlier_ids: frozenset[str] = frozenset(),
) -> tuple[tuple[str, ...], ...]:
    """Use the question and the focused search as two views of each provider ranking.

    A second source may share no terms with the original question. Keep the provider's
    semantic rank in the score and reserve a place for the partner before final review.
    The existing semantic assessor still decides relevance, conflict and sufficiency.
    """
    result = []
    trace["links"] = []
    targets = _terms(question)
    for link, group in zip(connections, groups, strict=True):
        focus = _terms(link.follow_up.query)
        eligible = [
            i
            for i in group
            if i in originals
            and link.source_id in originals
            and i != link.source_id
            and (
                not link.follow_up.document_ids
                or originals[i].document_id in link.follow_up.document_ids
            )
            and (link.method == "associative" or passage_target.preserves_references(link.cue, originals[i].text))
        ]
        terms = {i: _terms(originals[i].text) for i in eligible}

        contributions = {
            pos: 1 / (1 + rank / 4)
            + len(terms[pos] & focus) / max(1, len(focus))
            + len(terms[pos] & targets) / max(1, len(targets))
            for rank, pos in enumerate(eligible)
        }
        priority = {
            key: (
                link.relation in {"entity", "missing_link", "terminology"}
                and passage_target.exact(link.cue, originals[key].text),
                contributions[key],
            )
            for key in eligible
        }
        ranked = tuple(sorted(eligible, key=priority.__getitem__, reverse=True))
        result.append(ranked)
        if ranked and link.source_id in originals:
            trace["links"].append(
                dict(
                    source=link.source_id,
                    source_digest=text_digest(originals[link.source_id].text),
                    cue_digest=link.cue_digest,
                    relation=link.relation,
                    method=link.method,
                    prior_candidates=tuple(key for key in ranked if key in earlier_ids),
                    promoted=(),
                    newly_reviewed=(),
                    reason_digest=text_digest(link.reason),
                    query_digest=text_digest(link.follow_up.query.casefold().strip()),
                    need=link.follow_up.requirement_ids[0],
                    results=ranked,
                    result_digests=tuple(text_digest(originals[key].text) for key in ranked),
                    trigger_reviewed=False,
                    reviewed=(),
                )
            )
    trace["state"] = "admitted" if any(result) else "no_active_evidence"
    return tuple(result)


def note_review(
    trace: dict[str, Any], supplied: Mapping[str, str], suppressed: tuple[str, ...]
) -> None:
    """A route is useful for inspection only while both originals remain current."""
    active = []
    for link in trace.get("links", ()):
        if link["source"] in suppressed:
            continue
        included = [
            (key, digest)
            for key, digest in zip(link["results"], link["result_digests"], strict=True)
            if key not in suppressed
        ]
        if not included:
            continue
        link["results"] = tuple(v for v, _ in included)
        link["result_digests"] = tuple(h for _, h in included)
        link["trigger_reviewed"] = link["source"] in supplied
        link["reviewed"] = tuple(v for v, _ in included if v in supplied)
        prior = set(link.get("prior_candidates", ()))
        link["prior_candidates"] = tuple(v for v in link["results"] if v in prior)
        link["promoted"] = tuple(v for v in link["reviewed"] if v in prior)
        link["newly_reviewed"] = tuple(v for v in link["reviewed"] if v not in prior)
        active.append(link)
    if trace.get("state") in ("admitted", "reviewed", "not_retained"):
        trace["links"] = active
        trace["state"] = "reviewed" if any(link["reviewed"] for link in active) else "not_retained"


def receipt(
    policy: ChatExecutionPolicy | None,
    trace: Mapping[str, Any] | None,
    evidence_ids: Sequence[str],
    *,
    preserved: bool,
    answer_released: bool,
) -> dict[str, Any] | None:
    """Record routing and final source use separately. Neither establishes a true inference."""
    if policy is None or not (policy.passage_informed_search or policy.passage_search_skipped):
        return None
    if preserved:
        return {"state": "preserved_answer" if answer_released else "withheld_answer"}
    if policy.passage_search_skipped:
        return {"state": policy.passage_search_skipped}
    if not trace:
        return {"state": "not_reached"}
    data = {
        key: trace[key]
        for key in ("state", "inspected", "excerpts", "proposals", "rejections")
        if key in trace
    }
    # A withheld answer can still expose originals for inspection.
    data["answer_released"] = answer_released
    cited = set(evidence_ids) if answer_released else set()
    links = []
    for link in trace.get("links", ()):
        record = {
            key: link[key]
            for key in (
                "source",
                "source_digest",
                "cue_digest",
                "relation",
                "reason_digest",
                "query_digest",
                "results",
                "result_digests",
                "trigger_reviewed",
                "reviewed",
            )
        }
        record.update({k: link[k] for k in ("method", "promoted", "newly_reviewed") if k in link})
        record.update(
            need_digest=text_digest(link["need"]),
            trigger_cited=link["source"] in cited,
            cited=tuple(key for key in link["results"] if key in cited),
        )
        links.append(record)
    data["links"] = links
    return data


_SKIPPED = {
    "preserved_answer": "skipped because Chat reused a verified answer",
    "withheld_answer": "did not run. Chat withheld the earlier answer after checking it again",
    "settings_unavailable": "skipped because Settings could not be read",
    "no_model": "requires a reasoning model",
    "no_fresh_search": "skipped because fresh retrieval is disabled",
    "input_limit": "skipped because the evidence reached the input limit",
    "required_document_priority": "skipped to search required documents first",
    "round_limit": "skipped because no search round remained",
    "gap_priority": "skipped to search for missing evidence first",
    "search_limit": "skipped because the search budget was spent",
    "reserve": "skipped to leave enough time and model calls for answer checks",
    "no_batch": "could not assemble a permitted set of passages within the input limit",
    "unavailable": "was unavailable",
    "timed_out": "ran out of time while looking for clues",
    "invalid_output": "could not validate the suggested searches",
    "rejected": "found no safe, distinct search to run",
    "no_lead": "found no further lead",
    "no_new_evidence": "ran and found no new permitted passages",
    "no_active_evidence": "found no additional current evidence",
    "not_retained": "ran, but no new pair of passages was retained in the final review",
}


def processing_notes(data: Mapping[str, Any] | None) -> tuple[str, ...]:
    if not data:
        return ()
    if data["state"] == "reviewed":
        reviewed = {key for link in data["links"] for key in link["reviewed"]}
        cited = {key for link in data["links"] for key in link["cited"]}
        noun = "passage" if len(reviewed) == 1 else "passages"
        result = (
            f"The answer cited {len(cited & reviewed)} of them."
            if data.get("answer_released")
            else "Chat withheld the answer."
        )
        return (
            f"Passage-informed search added {len(reviewed)} {noun} to the final review. {result}",
        )
    return (f"Passage-informed search {_SKIPPED.get(data['state'], 'did not finish')}.",)


def joint_quote_digest(
    answer: SemanticVerticalAnswer,
    aliases: Mapping[str, str],
    leaves: Sequence[SourceLeafRef],
    *,
    originals: Mapping[str, str] | None = None,
) -> str | None:
    """Bind two quoted claims to the exact originals while the reader has them.

    Admission recomputes the same identity without reading or storing the text.
    Excerpts that cannot be checked against a whole leaf confer no preference.
    """
    if len(answer.assurance_bindings) != 1:
        return None
    (unit,) = answer.assurance_bindings
    if len(unit.claim_aliases) != 2 or len(unit.evidence_aliases) != 2:
        return None
    by_id = {leaf.evidence_id: leaf for leaf in leaves}
    proofs = []
    for claim in answer.claims.claims:
        if claim.claim_alias not in unit.claim_aliases:
            continue
        if len(claim.evidence_aliases) != 1:
            return None
        (alias,) = claim.evidence_aliases
        leaf = by_id.get(aliases.get(alias, ""))
        if leaf is None:
            return None
        if originals is not None:
            text = originals.get(alias, "")
            if claim.exact_quote not in text or text_digest(text) != leaf.content_digest:
                return None
        proofs.append(
            (
                leaf.generation_id,
                leaf.document_id,
                leaf.evidence_id,
                leaf.content_digest,
                claim.model_dump(mode="json"),
            )
        )
    if len(proofs) != 2:
        return None
    return canonical_digest([unit.model_dump(mode="json"), proofs])
