"""Instructions for ordinary answers supported by more than one original source."""

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from super_rag.retrieval.contracts import canonical_digest

if TYPE_CHECKING:
    from super_rag.retrieval.contracts import CanonicalRun

    from .factual_review_v1 import SemanticFactualReviewProposal
    from .semantic_answer_slice import (
        SemanticAnswerDraftProposal,
        SemanticClaimProposal,
        SemanticUsefulnessReviewProposal,
        SemanticVerticalAnswer,
    )

DRAFT_VERSION = "semantic-answer-draft-prompt.v5-linked.3"
RELEASE_VERSION = "semantic-release-review-prompt.v5-linked.3"
USEFULNESS_VERSION = "semantic-usefulness-review-prompt.v5-linked.3"

# Only a change in the checks required for release changes this identity.
# Model versions, budgets and prompt phrasing are intentionally excluded.
RELEASE_POLICY = "ragi-verified-answer-release.linked.v2"


def release_digest(
    run: "CanonicalRun", answer: "SemanticVerticalAnswer", sources: dict[str, str],
) -> str:
    """Bind a completed linked review to the actual question, sources and release."""
    proof = answer.linked_review_invocation
    if (
        not proof or proof not in answer.invocation_digests
        or not any(b.factual_review_invocation_digest == proof for b in answer.assurance_bindings)
        or answer.terminal_outcome != "completed" or answer.checkpoint_recovery_decision is not None
        or not answer.audit_passed or not answer.factual_review.accepted
        or run.outcome.answer_text != answer.answer_text or run.outcome.kind.value != "completed"
        or run.outcome.request_id != run.request.request_id
        or answer.evidence_pack.question_digest
        != "sha256:" + hashlib.sha256(run.request.user_query.encode("utf-8")).hexdigest()
    ):
        raise ValueError("The answer lacks a matching completed linked review.")
    return canonical_digest([
        RELEASE_POLICY, run.model_dump(mode="json"), sources, answer.model_dump(mode="json"),
    ])


DRAFT_RULE = """
REQUESTED VALUE
Use the original question to identify exactly what the user asks about each subject.
Planning examples cannot change that request. An intermediate fact can identify
the right record while leaving the requested value unknown. Cite useful steps,
then give the requested result if the evidence establishes it. Otherwise explain
what remains unresolved.

LINKED FACTS
For a factual question, give the answer and show the short chain of facts that
establishes it in the cited text. Check that each step refers to the same subject,
identifier, version, conditions and direction of the relationship. Bind every
necessary premise in claim_aliases. For an ordinary factual unit use direct_answer,
derived_explanation_kind=null, premise_claim_aliases=[] and derivation_description=null.
Reserve conditional_procedure for a requested proposal in an explanation unit.

Use limitations for real evidence gaps and relevant qualifications. Several sources
may jointly settle the question even when none states the conclusion alone. In that
case explain the connection in the cited answer and leave limitations empty unless
a real constraint remains. Preserve exceptions and uncertainty. A similar name,
a related fact or an assumed link cannot supply a missing premise.
"""


def qualifications_for_identity(claim: "SemanticClaimProposal") -> tuple[str, ...]:
    """Ignore only an explicit supporting role for the one bound source.

    Compare already validated claims without changing their recorded wording or roles.
    """
    if len(claim.evidence_aliases) == 1 and claim.qualifiers == (
        f"role:{claim.evidence_aliases[0]}:supporting",
    ):
        return ()
    return claim.qualifiers


def review_rule(count: int, *, factual: bool = False) -> str:
    indexes = json.dumps(list(range(count)))
    unit_check = (
        """
For factual_review, check every unit in order. A direct answer is material. Approve
a cited unit only if you checked every claim it uses and found the whole unit
supported. In that case list all those claim aliases in its unit_review. If you
require a qualification, quote it exactly as it appears in the unit. If the unit
omits it, reject that unit and specify the required revision.
"""
        if factual
        else ""
    )
    return (
        unit_check
        + f"""
FINAL CHECKS ON THIS DRAFT
Required limitation indexes: {indexes}
Return exactly {count} entries in limitation_findings, each required limitation_index
once. Check every qualification even if the answer looks complete. Bind each
material_gap or same_evidence_gap to its requirement_aliases. A source_claim needs
its approved claim_aliases and a cited rewrite. Never assume a scope_note.

REQUESTED VALUE
Compare the actual conclusion with the original question. For each part check
which fact about which subject the user asked for. An accurate intermediate fact
alone cannot fulfil a request for a different value, even if it fits an example
in the plan. Credit that step only for what it establishes. A cited statement
that a record leaves a value unknown can answer a question about that record.

Check every premise, including identity, direction, time, scope and exceptions.
A conclusion can follow from linked claims together. No single passage has to state
it if the cited facts fully establish it. Confirm each necessary link independently
and include every claim of a linked direct answer in used_claim_aliases for its
requirements. If a link is missing or contradicted,
identify it and preserve the uncertainty. A shared word cannot prove a link.

Choose the action after assessing coverage. When the answer is supported and all
requirements are fulfilled with no missing or unresolved issue, use accept.
Use publish_partial only for a genuinely incomplete answer with a useful supported
part. List exactly the unfulfilled requirements in missing_requirement_aliases.
A separate scope note alone leaves a complete answer complete.
"""
    )


def correction(reason: str, actual: tuple[int, ...], expected: int) -> tuple[str, ...]:
    if reason == "incomplete_limitation_review":
        return (
            f"The last limitation_findings used indexes {list(actual)}. "
            f"Supply exactly one bound judgement for each index in {list(range(expected))}. "
            "Check the claim and requirement aliases of each finding. "
            "A reason written elsewhere cannot replace the judgement.",
        )
    if reason == "unnecessary_partial_publication":
        return (
            "You chose publish_partial but marked all requirements fulfilled. Reassess "
            "the actual answer. Identify and bind each missing part if there is one. "
            "If all requirements and checks are satisfied choose accept.",
        )
    return ()


@dataclass(frozen=True)
class Qualification:
    claims: frozenset[str]
    requirements: frozenset[str]
    text: str | None


def missing_qualifications(
    draft: "SemanticAnswerDraftProposal",
    review: "SemanticFactualReviewProposal",
    conditions: set[Qualification],
    *,
    source_keys: tuple[frozenset[str], ...] | None = None,
) -> tuple[int, ...]:
    """Keep required wording with the cited claims for every revision of the same need."""
    # Only reuse constraints across revisions of this answer. Sibling units can
    # share a premise without inheriting each other's conditions on the first pass.
    earlier = tuple(conditions)
    missing: set[int] = set()
    named: set[int] = set()
    candidates: dict[int, tuple[frozenset[str], frozenset[str], str]] = {}
    for row, unit in zip(review.unit_reviews, draft.units, strict=True):
        # The optional second pass carries the same conditions across renumbered
        # claims using their original quotations. Never mix the two key spaces.
        claims = (frozenset(unit.claim_aliases) if source_keys is None
                  else source_keys[row.unit_index])
        requirements = frozenset(unit.requirement_aliases)
        wording = (row.required_qualification or "").strip()
        if wording or row.decision == "supported_with_qualification":
            # An empty field cannot establish the restriction, nor can a
            # later unqualified approval of the same assertion resolve it.
            conditions.add(Qualification(claims, requirements, wording or None))
        if not review.accepted and not (
            review.retained_set_releaseable and row.unit_index in review.retained_unit_indexes
        ):
            continue
        candidates[row.unit_index] = (claims, requirements, unit.text)
        if (row.decision == "supported_with_qualification" and not wording) or (
            wording and wording not in unit.text
        ):
            missing.add(row.unit_index)
        elif row.decision == "supported_with_qualification":
            named.add(row.unit_index)

    for prior in earlier:
        # Keep the condition on the combined conclusion. A separate statement
        # of just one premise may be true without the conclusion's limitation.
        related = {
            i
            for i, (claims, needs, _) in candidates.items()
            if prior.claims & claims and prior.requirements & needs
        }
        full = {i for i in related if prior.claims <= candidates[i][0]}
        if prior.text is None:
            missing.update((full or related) - named)
        else:
            missing.update(i for i in full or related if prior.text not in candidates[i][2])
    return tuple(sorted(missing))


def may_correct_bindings(
    draft: "SemanticAnswerDraftProposal",
    review: "SemanticFactualReviewProposal",
) -> bool:
    """A structural correction must never override rejection, contradiction or a condition."""
    return (
        review.accepted
        and not review.unsupported_unit_indexes
        and all(
            row.decision == "supported"
            and not row.required_qualification
            and row.unit_index < len(draft.units)
            and set(row.claim_aliases) <= set(draft.units[row.unit_index].claim_aliases)
            for row in review.unit_reviews
        )
    )


def incomplete_units(
    draft: "SemanticAnswerDraftProposal",
    review: "SemanticFactualReviewProposal",
) -> tuple[int, ...]:
    """Only an explicitly supported set with every cited premise can be released."""
    if [row.unit_index for row in review.unit_reviews] != list(range(len(draft.units))):
        return tuple(range(len(draft.units)))
    return tuple(
        row.unit_index
        for row, unit in zip(review.unit_reviews, draft.units, strict=True)
        if (
            review.accepted
            or (review.retained_set_releaseable and row.unit_index in review.retained_unit_indexes)
        )
        and (
            row.decision not in {"supported", "supported_with_qualification"}
            or set(row.claim_aliases) != set(unit.claim_aliases)
            or len(row.claim_aliases) != len(set(row.claim_aliases))
        )
    )


def missing_direct_premises(
    draft: "SemanticAnswerDraftProposal",
    review: "SemanticUsefulnessReviewProposal",
) -> tuple[int, ...]:
    """Do not give full credit to a linked unit after checking just one of its premises."""
    if review.action not in {"accept", "publish_partial", "retrieve_named_gap"}:
        return ()
    checked = {
        row.requirement_alias: set(row.used_claim_aliases)
        for row in review.requirement_findings
        if row.decision in {"fulfilled", "partly_fulfilled", "explicitly_unspecified", "under_explained", "conditional_result"}
    }
    return tuple(
        index
        for index, unit in enumerate(draft.units)
        if unit.unit_kind == "direct_answer"
        and len(unit.claim_aliases) > 1
        and set(unit.requirement_aliases) & checked.keys()
        and set(unit.claim_aliases)
        - {claim for alias in unit.requirement_aliases for claim in checked.get(alias, ())}
    )
