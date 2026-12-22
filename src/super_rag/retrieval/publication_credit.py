"""Verify that a claimed outlet role and the reported fact have visible support in the same document."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from super_rag.retrieval.citation_windows import citation_windows, unique_quote_span
from super_rag.retrieval.identification_support import contains_mention

if TYPE_CHECKING:
    from super_rag.retrieval.semantic_answer_slice import (
        SemanticAnswerDraftProposal,
        SemanticAnswerSliceEvidence,
        SemanticClaimProposal,
        SemanticFactualReviewProposal,
    )


class OutletRoleReview(BaseModel):
    """The asserted outlet role and the role actually established by the cited quote."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    outlet: str = Field(min_length=1, max_length=500)
    asserted_role: Literal["publisher", "editorial", "interviewer"]
    evidence_role: Literal["publisher", "editorial", "interviewer", "mentioned", "unclear"]


class PublicationCreditReview(OutletRoleReview):
    report_claim: str = Field(pattern=r"^C[0-9]{1,3}$")
    report_evidence: str = Field(pattern=r"^E[0-9]{1,4}$")
    credit_claim: str | None = Field(default=None, pattern=r"^C[0-9]{1,3}$")
    credit_evidence: str | None = Field(default=None, pattern=r"^E[0-9]{1,4}$")
    context_quote: str | None = Field(
        default=None, min_length=1, max_length=4000, exclude_if=lambda value: value is None,
    )


class OverbroadCreditLimitation(BaseModel):
    """A public limitation that understates the evidence of an outlet's role."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    limitation_index: int = Field(ge=0, le=19)
    reason: str = Field(min_length=1, max_length=1000)


def publication_display_ranges(
    draft: SemanticAnswerDraftProposal,
    claims: dict[str, SemanticClaimProposal],
    evidence: dict[str, SemanticAnswerSliceEvidence],
    *,
    non_material: tuple[int, ...] = (),
) -> dict[str, tuple[tuple[int, int], ...]]:
    quotes_by_source: dict[str, set[str]] = {}
    for index, unit in enumerate(draft.units):
        if index in non_material:
            continue
        for alias in unit.claim_aliases:
            for source in claims[alias].evidence_aliases:
                quotes_by_source.setdefault(source, set()).add(claims[alias].exact_quote)
    return {
        alias: citation_windows(evidence[alias].source_text, tuple(quotes))
        for alias, quotes in quotes_by_source.items()
    }


def publication_display_context(
    draft: SemanticAnswerDraftProposal,
    claims: dict[str, SemanticClaimProposal],
    evidence: dict[str, SemanticAnswerSliceEvidence],
) -> dict[str, str | list[str]]:
    """Show clipped passages verbatim and refer to whole source blocks already in the prompt."""
    context = {}
    for alias, ranges in publication_display_ranges(draft, claims, evidence).items():
        source = evidence[alias].source_text
        context[alias] = (
            "Entire supplied source block" if ranges == ((0, len(source)),)
            else [source[start:end] for start, end in ranges]
        )
    return context


def close_publication_credits(
    review: SemanticFactualReviewProposal,
    draft: SemanticAnswerDraftProposal,
    claims: dict[str, SemanticClaimProposal],
    evidence: dict[str, SemanticAnswerSliceEvidence],
    *,
    earlier_wording: bool = False,
) -> SemanticFactualReviewProposal:
    """Require the report and its explicit credit to survive the public citation projection."""
    reasons = []
    for finding in review.overbroad_credit_limitations:
        if finding.limitation_index < len(draft.limitations):
            reasons.append(
                f"Revise limitation {finding.limitation_index} about publication credit. {finding.reason} "
                "Preserve the supported attribution and qualify only the unverified role."
            )
        else:
            reasons.append("Recheck the public limitations. The publication review named a nonexistent limitation.")

    if not reasons and not any(item.publication_credits for item in review.unit_reviews):
        return review
    display_ranges = publication_display_ranges(
        draft, claims, evidence,
        non_material=tuple(item.unit_index for item in review.unit_reviews if item.decision == "non_material"),
    )

    def displayed(quote: str, source_alias: str) -> bool:
        span = unique_quote_span(evidence[source_alias].source_text, quote)
        return span is not None and any(
            left <= span[0] and span[1] <= right for left, right in display_ranges.get(source_alias, ())
        )

    units = list(review.unit_reviews)
    rejected = set(review.unsupported_unit_indexes)
    for item in review.unit_reviews:
        unit = draft.units[item.unit_index]
        bound = set(item.claim_aliases).intersection(unit.claim_aliases)
        failures = []
        for credit in item.publication_credits:
            report_source = evidence.get(credit.report_evidence)
            credit_source = evidence.get(credit.credit_evidence) if credit.credit_evidence else None
            context = credit.context_quote
            if context is None and credit.credit_claim in bound:
                context = claims[credit.credit_claim].exact_quote
            verified = (
                item.decision != "non_material"
                and credit.credit_claim in bound and credit.report_claim in bound
                and report_source is not None and credit_source is not None
                and (report_source.evidence_alias == credit_source.evidence_alias or (
                    report_source.document_id != "document:unattributed"
                    and report_source.document_id == credit_source.document_id
                    and report_source.generation_id is not None
                    and report_source.generation_id == credit_source.generation_id
                ))
                and contains_mention(unit.text, credit.outlet)
                and credit.report_evidence in claims[credit.report_claim].evidence_aliases
                and credit.credit_evidence in claims[credit.credit_claim].evidence_aliases
                and context is not None and contains_mention(context, credit.outlet)
                and displayed(context, credit_source.evidence_alias)
                and displayed(claims[credit.report_claim].exact_quote, report_source.evidence_alias)
                and displayed(claims[credit.credit_claim].exact_quote, credit_source.evidence_alias)
            )
            if verified and credit.asserted_role == credit.evidence_role:
                continue
            # Only suggest the substantive claim if it was actually bound to this unit.
            preserve = claims[credit.report_claim].text if credit.report_claim in bound else unit.text
            repair = (
                f"Describe the outlet's editorial role at the level supported by this passage: {context}"
                if verified and credit.evidence_role == "editorial"
                else "Remove only that attribution." if earlier_wording else "Remove only the unsupported attribution."
            )
            failures.append(
                f"The bound citations did not verify {credit.outlet!r} as {credit.asserted_role} "
                f"of this report. {repair} Preserve the supported substance "
                f"and its claim bindings from this passage: {preserve[:500]}"
            )
        if failures:
            rejected.add(item.unit_index)
            units[item.unit_index] = item.model_copy(update={
                "decision": "unsupported", "reasons": (*failures, *item.reasons)[:20],
            })
            reasons.extend(failures)
    if not reasons:
        return review
    retained = {}
    if review.overbroad_credit_limitations:
        # A retained subset would carry the same public limitations into its checkpoint.
        retained = {"retained_unit_indexes": (), "retained_set_releaseable": False,
                    "retained_set_release_reasons": ("The public limitation needs revision.",)}
    return review.model_copy(update={
        **retained, "accepted": False, "unit_reviews": tuple(units),
        "unsupported_unit_indexes": tuple(sorted(rejected)), "reasons": (*reasons, *review.reasons)[:100],
    })
