"""Describe a failed review using only the identifiers of the unchanged submission.

These functions can request another decision. They never write a finding or
supply the verdict. In particular a citation label is not a publication name.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from super_rag.retrieval import linked_answer
from super_rag.retrieval.contracts.base import canonical_digest
from super_rag.retrieval.identification_support import contains_mention

if TYPE_CHECKING:
    from super_rag.retrieval.everyday_review_v1 import ExplicitUncertaintyReleaseReview
    from super_rag.retrieval.factual_review_v1 import SemanticFactualReviewProposal
    from super_rag.retrieval.semantic_answer_slice import (
        SemanticAnswerDraftProposal,
        SemanticAnswerDraftUnit,
        SemanticAnswerSliceEvidence,
        SemanticClaimProposal,
        SemanticUsefulnessReviewProposal,
    )


@dataclass(frozen=True)
class JointCorrection:
    reasons: tuple[str, ...]
    indexes: tuple[int, ...]
    prompt: str


def _visible(text: str) -> str:
    return " ".join(text.split())


def _sentences(text: str) -> set[str]:
    parts = re.split(r"(?<=[.!?\u3002\uff01\uff1f])\s+|\n\s*\n", text)
    return {_visible(piece) for piece in parts if piece.strip()}


def _statements(text: str) -> set[str]:
    """Look for a rejected standalone statement, never a word or a quoted substring."""
    normal = _visible(text)
    return {normal, *_sentences(normal), *_sentences(text)}


def _support(
    unit: SemanticAnswerDraftUnit, claims: Mapping[str, SemanticClaimProposal]
) -> set[str]:
    # Claims can be renumbered on expansion. Compare the bound quotations
    # and original source identifiers within this fixed evidence pack.
    return {
        canonical_digest([_visible(claims[key].exact_quote), source])
        for key in unit.claim_aliases
        for source in claims[key].evidence_aliases
    }


def _submission(
    draft: SemanticAnswerDraftProposal, claims: Mapping[str, SemanticClaimProposal]
) -> str:
    return canonical_digest(
        [
            [
                [
                    _visible(unit.text),
                    sorted(unit.requirement_aliases),
                    sorted(_support(unit, claims)),
                ]
                for unit in draft.units
            ],
            [_visible(note) for note in draft.limitations],
        ]
    )


@dataclass
class Objections:
    """Keep concrete objections for the lifetime of a single answer and evidence pack."""

    units: dict[str, set[str]] = field(default_factory=dict)
    notes: set[str] = field(default_factory=set)
    revisions: set[str] = field(default_factory=set)
    gaps: dict[str, set[str]] = field(default_factory=dict)
    rewrites: list[set[str]] = field(default_factory=list)
    corrected: bool = False
    source_conditions: set[linked_answer.Qualification] = field(default_factory=set)

    def missing_qualifications(
        self,
        draft: SemanticAnswerDraftProposal,
        claims: Mapping[str, SemanticClaimProposal],
        review: SemanticFactualReviewProposal,
    ) -> tuple[int, ...]:
        """Recheck by quotation as well as alias, including when revising qualified text."""
        return linked_answer.missing_qualifications(
            draft,
            review,
            self.source_conditions,
            source_keys=tuple(frozenset(_support(unit, claims)) for unit in draft.units),
        )

    def rejected(
        self,
        draft: SemanticAnswerDraftProposal,
        claims: Mapping[str, SemanticClaimProposal],
        review: SemanticFactualReviewProposal,
    ) -> None:
        self.revisions.add(_submission(draft, claims))
        rejected = set(review.unsupported_unit_indexes)
        rejected.update(
            row.unit_index
            for row in review.unit_reviews
            if row.decision in {"unsupported", "contradicted", "ambiguous"}
        )
        # An unlocated rejection leaves no individually cleared statement.
        # Changing an unrelated unit cannot clear it.
        for i, unit in enumerate(draft.units):
            if not rejected or i in rejected:
                support = _support(unit, claims)
                for statement in _statements(unit.text):
                    self.units.setdefault(statement, set()).update(support)

    @staticmethod
    def _contributions(
        draft: SemanticAnswerDraftProposal,
        claims: Mapping[str, SemanticClaimProposal],
        alias: str | None,
    ) -> set[str]:
        # Track each statement with each bound source. Dropping or reordering
        # earlier citations cannot turn a known shortfall into a new answer.
        return {
            canonical_digest([statement, source])
            for unit in draft.units
            if alias is None or alias in unit.requirement_aliases
            for source in _support(unit, claims)
            for statement in _sentences(_visible(unit.text))
        }

    def remember_gaps(
        self,
        draft: SemanticAnswerDraftProposal,
        claims: Mapping[str, SemanticClaimProposal],
        review: SemanticUsefulnessReviewProposal,
        material: set[str],
        *,
        reviewed_for_revision: bool = False,
    ) -> None:
        """A revision that merely removes another unit supplies no new answer to a gap."""
        gaps = set(review.missing_requirement_aliases)
        gaps.update(
            row.requirement_alias
            for row in review.requirement_findings
            if row.decision != "fulfilled"
        )
        for finding in review.limitation_findings:
            if finding.kind not in {"material_gap", "same_evidence_gap"}:
                continue
            if (
                finding.limitation_index >= len(draft.limitations)
                or not finding.requirement_aliases
            ):
                gaps.update(material)
            else:
                gaps.update(finding.requirement_aliases)
        if (
            original_conflict(review)
            or review.action in {"reject_invalid", "insufficient_evidence"}
            or not gaps.issubset(material)
        ):
            gaps.update(material)
        elif not gaps and review.action in {
            "recompose_same_evidence",
            "expand_claims_same_evidence",
        }:
            # A closed review can request a clearer answer while marking every
            # individual need fulfilled. Require a real change somewhere, without
            # inventing a separate shortfall for each part that already passed.
            if (
                reviewed_for_revision
                and {row.requirement_alias for row in review.requirement_findings} == material
            ):
                self.rewrites.append(self._contributions(draft, claims, None))
            else:
                gaps.update(material)
        for alias in material & gaps:
            self.gaps.setdefault(alias, set()).update(self._contributions(draft, claims, alias))

    def remaining_gaps(
        self,
        draft: SemanticAnswerDraftProposal,
        claims: Mapping[str, SemanticClaimProposal],
    ) -> set[str]:
        return {
            alias
            for alias, old in self.gaps.items()
            if self._contributions(draft, claims, alias) <= old
        }

    def needs_revision(
        self,
        draft: SemanticAnswerDraftProposal,
        claims: Mapping[str, SemanticClaimProposal],
        review: SemanticUsefulnessReviewProposal,
    ) -> None:
        self.revisions.add(_submission(draft, claims))
        for row in review.limitation_findings:
            if row.kind != "source_claim":
                continue
            if 0 <= row.limitation_index < len(draft.limitations):
                self.notes.update(_statements(draft.limitations[row.limitation_index]))
            else:
                for note in draft.limitations:
                    self.notes.update(_statements(note))

    def repeated(
        self, draft: SemanticAnswerDraftProposal, claims: Mapping[str, SemanticClaimProposal]
    ) -> bool:
        if not self.revisions:
            return False
        if _submission(draft, claims) in self.revisions:
            return True
        if self.rewrites:
            current = self._contributions(draft, claims, None)
            if any(current <= earlier for earlier in self.rewrites):
                return True
        if any(
            statement in self.notes or statement in self.units
            for note in draft.limitations
            for statement in _statements(note)
        ):
            return True
        return any(
            statement in self.units and _support(unit, claims) <= self.units[statement]
            for unit in draft.units
            for statement in _statements(unit.text)
        )


def unresolved_approval(review: SemanticUsefulnessReviewProposal) -> bool:
    return any(
        row.decision == "fulfilled" and getattr(row, "unresolved_question", None) is not None
        for row in review.requirement_findings
    )


def conflicting_approval(
    draft: SemanticAnswerDraftProposal,
    facts: SemanticFactualReviewProposal,
) -> bool:
    """An approval cannot override its own warning or an unknown retained unit."""
    return facts.accepted and (
        any(code != "none" for code in facts.finding_codes)
        or any(index < 0 or index >= len(draft.units) for index in facts.retained_unit_indexes)
        or (not facts.retained_set_releaseable and bool(facts.retained_set_release_reasons))
    )


def conflicting_action(review: SemanticUsefulnessReviewProposal) -> bool:
    """Check actions that could otherwise leave a publishable fallback."""
    if unresolved_approval(review):
        return True
    if review.action in {"accept", "publish_partial"}:
        return bool(review.repair_instructions) or review.gap_classification == "ambiguous_scope"
    if review.action == "retrieve_named_gap":
        # A failed search can release a supported partial answer. The
        # unanswered part must be identified consistently before doing so.
        unresolved = {
            row.requirement_alias
            for row in review.requirement_findings
            if row.decision != "fulfilled"
        }
        return (
            not unresolved
            or unresolved != set(review.missing_requirement_aliases)
            or review.gap_classification == "ambiguous_scope"
        )
    # Clarification is a planning decision. At this stage the reviewer
    # cannot authorise release and cannot move the job back to planning.
    return review.action == "clarify_scope"


def original_conflict(review: SemanticUsefulnessReviewProposal) -> bool:
    """Check the review before the application converts a gap into a request for sources."""
    return (
        conflicting_action(review)
        or (review.action == "accept" and review.gap_classification != "none")
        or (review.action == "retrieve_named_gap" and bool(review.repair_instructions))
    )


def can_shorten(review: SemanticUsefulnessReviewProposal | None) -> bool:
    """Only a consistent decision permits a fresh assessment of a retained subset."""
    return bool(
        review is not None
        and review.action in {"accept", "publish_partial", "retrieve_named_gap"}
        and not original_conflict(review)
        and not any(
            row.kind in {"source_claim", "same_evidence_gap"} for row in review.limitation_findings
        )
    )


def positive_findings(review: SemanticUsefulnessReviewProposal) -> bool:
    """Never invite a new approval in place of a substantive adverse finding."""
    return (
        review.action in {"accept", "publish_partial"}
        and review.gap_classification == "none"
        and not unresolved_approval(review)
        and not review.omitted_evidence_aliases
        and not review.repair_instructions
        and all(row.decision == "fulfilled" for row in review.requirement_findings)
        and all(row.kind == "scope_note" for row in review.limitation_findings)
        and not review.long_form_finding
        and not review.movement_findings
    )


def linked_correction(
    draft: SemanticAnswerDraftProposal,
    review: ExplicitUncertaintyReleaseReview,
) -> JointCorrection | None:
    """Keep the existing linked writer's single binding recheck unchanged when the study is off."""
    incomplete = linked_answer.incomplete_units(draft, review.factual_review)
    if (
        not incomplete
        or not linked_answer.may_correct_bindings(draft, review.factual_review)
        or review.usefulness_review.action not in {"accept", "publish_partial"}
    ):
        return None
    return JointCorrection(
        ("incomplete_unit_review",),
        incomplete,
        f"\nRecheck units {list(incomplete)}. Their review did not account for every "
        "cited premise. Check every unit again against the originals. Reject the "
        "unit if any claim is unsupported or the relationship is uncertain.",
    )


def joint_correction(
    draft: SemanticAnswerDraftProposal,
    review: ExplicitUncertaintyReleaseReview,
    claims: Mapping[str, SemanticClaimProposal],
    evidence: Mapping[str, SemanticAnswerSliceEvidence],
    *,
    question: str,
) -> JointCorrection | None:
    """Distinguish an omitted check or a source identifier from an actual outlet.

    An unknown attribution, a mixed set, any claimed credit support, or even
    a possible reference to the identifier as a name needs the usual validation.
    """
    facts = review.factual_review
    if (
        not linked_answer.may_correct_bindings(draft, facts)
        or conflicting_approval(draft, facts)
        or review.usefulness_review.missing_requirement_aliases
        or not positive_findings(review.usefulness_review)
    ):
        return None
    incomplete = linked_answer.incomplete_units(draft, facts)
    labels: dict[int, set[tuple[str, str]]] = {}
    for row in facts.unit_reviews:
        for credit in row.publication_credits:
            alias = credit.report_evidence
            claim = credit.report_claim
            if (
                credit.credit_claim is not None
                or credit.credit_evidence is not None
                or credit.asserted_role != "publisher"
                or credit.evidence_role != "publisher"
                or credit.outlet.strip() not in {alias, f"Source {alias}"}
                or alias not in evidence
                or claim not in row.claim_aliases
                or claim not in claims
                or alias not in claims[claim].evidence_aliases
            ):
                return None
            labels.setdefault(row.unit_index, set()).add((claim, alias))
    if not (incomplete or labels):
        return None
    if labels:
        text = [
            question,
            *(u.text for u in draft.units),
            *draft.limitations,
            *(e.source_text for e in evidence.values()),
            *(c.text for c in claims.values()),
        ]
        if any(
            contains_mention(t, alias)
            for alias in {e for pairs in labels.values() for _, e in pairs}
            for t in text
        ):
            return None

    reasons = (("incomplete_unit_review",) if incomplete else ()) + (
        ("invalid_evidence_role",) if labels else ()
    )
    indexes = tuple(sorted(set(incomplete) | labels.keys()))
    instructions = [
        "\nCHECK THE PREVIOUS REVIEW",
        "Review the same draft from scratch against the supplied sources. Return the complete factual "
        "and usefulness reviews. Preserve every exception. Reject unsupported facts or links.",
    ]
    if incomplete:
        roster = [row.unit_index for row in facts.unit_reviews]
        instructions.append(
            f"The unit review was incomplete. It listed {roster}. Return unit_reviews for "
            f"{list(range(len(draft.units)))} in order, once each. Check every cited premise."
        )
    for index in indexes:
        unit = draft.units[index]
        instructions.append(f"Check unit {index} with claims {', '.join(unit.claim_aliases)}.")
        if index in labels:
            pairs = ", ".join(f"{claim} / {alias}" for claim, alias in sorted(labels[index]))
            instructions.append(
                f"For {pairs} the reviewer recorded a source identifier as publisher. "
                "Check who, if anyone, the answer credits."
            )
    if labels:
        instructions.append(
            "A source identifier alone gives no publishing credit. Return publication_credits=[] "
            "for a unit with no attribution. Record every actual or implied outlet or interviewer "
            "credit. Reject it unless the bound quotations establish that role for this report."
        )
    instructions.append(
        f"Check each limitation once at indexes {list(range(len(draft.limitations)))}. "
        "An uncited factual statement needs a cited rewrite. Check the requested result "
        "and choose an action consistent with the individual findings."
    )
    return JointCorrection(reasons, indexes, "\n".join(instructions))


def usefulness_correction(
    review: SemanticUsefulnessReviewProposal,
    draft: SemanticAnswerDraftProposal,
    bindings: Mapping[str, list[str]],
    material: set[str],
    approved: set[str],
) -> tuple[str, ...]:
    """Name exact discrepancies. No free text or unknown alias from a failed review is replayed."""
    roster = list(range(len(draft.limitations)))
    counts = Counter(row.limitation_index for row in review.limitation_findings)
    unbound = sorted(
        {
            row.limitation_index
            for row in review.limitation_findings
            if row.limitation_index not in roster
            or set(row.claim_aliases) - approved
            or set(row.requirement_aliases) - material
        }
    )
    lines = [
        "CHECK THE PREVIOUS REVIEW",
        f"Previous action {review.action}. Give one limitation_findings entry for each index in {roster}. "
        f"Previous indexes missing {[i for i in roster if not counts[i]]}, "
        f"duplicate {sorted(i for i, n in counts.items() if n > 1)}, unbound {unbound}.",
        "Review the actual words of each note. A scope_note only states the limits of this evidence. "
        "For a source_claim name its approved claims and request a cited rewrite. Bind any "
        "material_gap or same_evidence_gap to the affected requirements.",
    ]
    for alias in sorted(material):
        rows = [item for item in review.requirement_findings if item.requirement_alias == alias]
        facts = bindings.get(alias, [])
        used = [c for item in rows for c in item.used_claim_aliases if c in approved]
        unused = set(review.supported_but_unused_claim_aliases)
        for item in rows:
            unused.update(item.supported_but_unused_claim_aliases)
        lines.append(
            f"{alias} had {len(rows)} findings. Draft claims {facts}. Previously counted {used}. "
            f"Outside this draft requirement {sorted(set(used) - set(facts))}. "
            f"Also marked unused {sorted(set(used) & unused)}."
        )
        if not facts:
            lines.append(
                f"{alias} has no bound draft claim. Supply its finding with used_claim_aliases=[] "
                "and explain the gap. Request a rewrite if the available claims answer it."
            )
    lines.extend(
        (
            "Check the requested value and every necessary link against the originals. "
            "Account for all premises of each linked direct answer across its requirements. "
            "For each requirement use only its own draft claims. List each used claim once "
            "and never also as unused.",
            "Use accept only if all material requirements are fulfilled and no gap remains. "
            "Use publish_partial only for a useful, incomplete answer. Its missing_requirement_aliases "
            "must list exactly the requirements that are not fulfilled. For explicitly_unspecified "
            "bind a verified claim that establishes the uncertainty. Silence alone cannot do that. "
            "If the draft is wrong or incomplete, identify the problem. Never weaken a finding to fit an action.",
        )
    )
    return tuple(lines)
