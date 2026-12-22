"""A previous answer can earn a preference for re-reading two current originals.

The two versions below describe different roles in one verified search. A
joint reference needs no generated lead. Neither path can authorise an answer.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from super_rag.retrieval import linked_answer, passage_target
from super_rag.retrieval.contracts import text_digest
from super_rag.runtime.passage_review import joint_quote_digest

if TYPE_CHECKING:
    from super_rag.runtime.executor import DeterministicRunResult

TRIGGER = "semantic-passage-trigger.v1"
PARTNER = "semantic-passage-partner.v1"
REFERENCE = "semantic-joint-reference.v1"


class _Search(BaseModel):
    """Only a current, directed observation can earn search credit."""

    model_config = ConfigDict(strict=True)

    need: str
    source: str
    source_digest: str
    trigger_reviewed: Literal[True]
    cue_digest: str
    relation: Literal["entity", "missing_link", "terminology"]
    method: Literal["model", "identifier"]
    reviewed: tuple[str, ...]
    results: tuple[str, ...]
    result_digests: tuple[str, ...]

    @field_validator("reviewed", "results", "result_digests", mode="before")
    @classmethod
    def restore_json_sequence(cls, value: object) -> object:
        # The diagnostic dictionary loses tuple types in a saved JSON run.
        # Convert only the container. Pydantic still checks each strict string.
        return tuple(value) if type(value) is list else value


def _same_name(left: str, right: str, digest: str) -> bool:
    # Compare the hash of a short, shared name with the planner's original
    # literal. Never keep the phrase or infer a relation from capitalisation.
    words = list(re.finditer(r"[^\W\d_]+", left))
    for pos, start in enumerate(words):
        if not start[0].istitle():
            continue
        for end in words[pos + 1 : pos + 4]:
            if end[0].istitle():
                name = left[start.start() : end.end()]
                if (
                    len(name) <= 160
                    and all(part.isalpha() for part in name.split())
                    and text_digest(name) == digest
                    and passage_target.exact(name, left)
                    and passage_target.exact(name, right)
                ):
                    return True
    return False


def _joint_unit(result: DeterministicRunResult) -> dict[str, str]:
    """Require complete agreement on one unit, one need and both source-bound facts."""
    answer = result.semantic_answer
    run = result.canonical_run
    plan = result.question_requirement_plan
    if answer is None or run is None or plan is None:
        return {}
    pack = answer.evidence_pack
    factual = answer.factual_review
    review = answer.usefulness_review
    if (
        not answer.audit_passed
        or answer.terminal_outcome != "completed"
        or answer.answer_text != result.terminal_outcome.answer_text
        or answer.checkpoint_recovery_decision
        or answer.shortfalls
        or answer.evidence_limitations != answer.draft.limitations
        or len(plan.requirements) != 1
        or not plan.requirements[0].material
        or plan.query_digest != text_digest(run.request.user_query)
        or pack.question_digest != plan.query_digest
        or pack.requirement_aliases != ("R1",)
        or pack.unresolved_requirement_aliases
        or len(pack.requirement_coverage) != 1
        or pack.requirement_coverage[0].state != "covered"
        or pack.requirement_coverage[0].requirement_alias != "R1"
        or len(answer.draft.units) != 1
        or sorted(note.limitation_index for note in review.limitation_findings)
        != list(range(len(answer.draft.limitations)))
        or any(note.kind != "scope_note" for note in review.limitation_findings)
        or len(answer.assurance_bindings) != 1
        or not factual.accepted
        or len(factual.unit_reviews) != 1
        or review.action != "accept"
        or review.gap_classification != "none"
        or review.missing_requirement_aliases
        or len(review.requirement_findings) != 1
    ):
        return {}
    (unit,) = answer.draft.units
    (check,) = factual.unit_reviews
    (finding,) = review.requirement_findings
    (binding,) = answer.assurance_bindings
    used = set(unit.claim_aliases)
    if (
        len(used) != 2
        or unit.requirement_aliases != ("R1",)
        or unit.unit_kind != "direct_answer"
        or check.unit_index != 0
        or check.decision != "supported"
        or check.required_qualification
        or finding.requirement_alias != "R1"
        or finding.decision != "fulfilled"
        or used.intersection(finding.supported_but_unused_claim_aliases)
        or used.intersection(review.supported_but_unused_claim_aliases)
        or set(binding.evidence_aliases).intersection(review.omitted_evidence_aliases)
        or binding.unit_index != 0
        or binding.answer_text != unit.text
        or binding.answer_text_digest != text_digest(unit.text)
        or not binding.factual_review_accepted
        or binding.factual_review_decision != "supported"
        or binding.factual_review_invocation_digest not in answer.invocation_digests
        or binding.evidence_pack_digest != pack.pack_digest
        or any(
            set(items) != used or len(items) != 2
            for items in (
                unit.claim_aliases,
                check.claim_aliases,
                finding.used_claim_aliases,
                binding.claim_aliases,
            )
        )
    ):
        return {}
    receipt = result.provider_diagnostics.get("semantic_answer")
    if (
        not isinstance(receipt, dict)
        or receipt.get("release_checkpoint_digest") != answer.release_checkpoint_digest
    ):
        return {}
    stamp = receipt.get("joint_quote_digest")
    if not stamp or stamp != joint_quote_digest(
        answer,
        result.semantic_evidence_id_by_alias,
        run.evidence.source_leaves,
    ):
        return {}
    quotes = {}
    for claim in answer.claims.claims:
        if claim.claim_alias not in used:
            continue
        if (
            len(claim.evidence_aliases) != 1
            or claim.requirement_aliases != ("R1",)
            or claim.claim_type not in {"fact", "relation", "definition"}
            or linked_answer.qualifications_for_identity(claim)
        ):
            return {}
        (alias,) = claim.evidence_aliases
        if (
            alias not in binding.evidence_aliases
            or alias not in pack.requirement_coverage[0].evidence_aliases
        ):
            return {}
        evidence = result.semantic_evidence_id_by_alias.get(alias)
        if not evidence:
            return {}
        quotes[evidence] = claim.exact_quote
    if (
        len(quotes) != 2
        or len(binding.evidence_aliases) != 2
        or set(quotes) != set(result.terminal_outcome.evidence_ids)
    ):
        return {}
    return quotes


def verified_roles(result: DeterministicRunResult, profile_digest: str | None) -> dict[str, str]:
    """Called only after disclosure, complete publication and Wiki admission checks."""
    run = result.canonical_run
    plan = result.question_requirement_plan
    trace = result.provider_diagnostics.get("passage_search")
    if (
        not profile_digest
        or run is None
        or plan is None
        or not isinstance(trace, dict)
        or trace.get("state") not in ("reviewed", "no_lead")
        or type(trace.get("excerpts")) is not int
        or trace["excerpts"] != 0
        or type(trace.get("inspected")) is not int
        or not 1 <= trace["inspected"] <= 20
        or type(trace.get("proposals")) is not int
    ):
        return {}
    quotes = _joint_unit(result)
    leaves = {
        leaf.evidence_id: leaf for leaf in run.evidence.source_leaves if leaf.evidence_id in quotes
    }
    if len(leaves) != 2 or len({leaf.document_id for leaf in leaves.values()}) != 2:
        return {}
    left, right = quotes.values()
    code = passage_target.shared_reference(left, right)
    if trace["state"] == "no_lead":
        if (
            code
            and trace.get("links") == []
            and trace.get("proposals") == 0
            and not trace.get("rejections")
            and trace.get("inspected", 0) in range(2, 21)
        ):
            return dict.fromkeys(quotes, REFERENCE)
        return {}
    links = trace.get("links")
    if (
        not isinstance(links, (list, tuple))
        or len(links) != 1
        or trace["proposals"] != 1
        or not isinstance(links[0], dict)
        or links[0].get("trigger_reviewed") is not True
    ):
        return {}
    try:
        link = _Search.model_validate(links[0])
    except ValidationError:
        return {}
    if (
        link.source not in quotes
        or link.need != plan.requirements[0].requirement_id
        or link.source_digest != leaves[link.source].content_digest
        or len(link.results) != len(link.result_digests)
    ):
        return {}
    (other,) = quotes.keys() - {link.source}
    if (
        other not in link.reviewed
        or link.results.count(other) != 1
        or link.result_digests[link.results.index(other)] != leaves[other].content_digest
    ):
        return {}
    if (code and text_digest(code) == link.cue_digest) or (
        link.method == "model" and _same_name(left, right, link.cue_digest)
    ):
        return {link.source: TRIGGER, other: PARTNER}
    return {}
