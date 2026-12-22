"""Close an identification against independently inventoried clues and approved claims."""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class IdentificationRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_alias: str = Field(pattern=r"^R[1-8]$")
    indispensable_clues: tuple[Annotated[str, Field(min_length=1, max_length=2000)], ...] = Field(max_length=20)


class IdentificationClueReview(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    clue: str = Field(min_length=1, max_length=2000)
    verdict: Literal["same_entity", "unlinked", "missing", "contradicted"]
    # Ordered path from the named candidate to the fact satisfying this clue.
    claim_path: tuple[str, ...] = Field(max_length=20)
    # Each entry must occur in both adjacent source claims.
    connecting_mentions: tuple[str, ...] = Field(max_length=19)


class IdentificationUnitReview(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_alias: str = Field(pattern=r"^R[1-8]$")
    unit_index: int = Field(ge=0, le=99)
    candidate: str | None = Field(max_length=500)
    clues: tuple[IdentificationClueReview, ...] = Field(max_length=20)


def contains_mention(text: str, mention: str) -> bool:
    value = mention.strip().casefold()
    if not value:
        return False
    start = r"(?<!\w)" if value[0].isalnum() else ""
    end = r"(?!\w)" if value[-1].isalnum() else ""
    return re.search(start + re.escape(value) + end, text.casefold()) is not None


def identification_supported(
    finding: IdentificationUnitReview,
    indispensable_clues: tuple[str, ...],
    unit_text: str,
    approved_quotes: dict[str, str],
) -> bool:
    """Semantic reviewers judge meanings and co-reference; code closes their references."""
    if finding.candidate is None:
        return not finding.clues
    name = finding.candidate.strip()
    if not contains_mention(unit_text, name):
        return False
    supplied = {item.clue for item in finding.clues}
    if not supplied or not set(indispensable_clues) <= supplied or len(supplied) != len(finding.clues):
        return False
    for clue in finding.clues:
        if clue.verdict != "same_entity" or not clue.claim_path:
            return False
        if len(clue.connecting_mentions) != len(clue.claim_path) - 1:
            return False
        if len(set(clue.claim_path)) != len(clue.claim_path) or set(clue.claim_path) - approved_quotes.keys():
            return False
        quotes = [approved_quotes[key] for key in clue.claim_path]
        if not contains_mention(quotes[0], name):
            return False
        for i, mention in enumerate(clue.connecting_mentions):
            if not contains_mention(quotes[i], mention) or not contains_mention(quotes[i + 1], mention):
                return False
    return True


INVENTORY_RULE = """
In identification_requirements return one row for every material answer requirement.
When the user asks which entity satisfies a combination of clues, record each
indispensable clue, including clues with no supporting source. Derive the
clues from the request before checking candidates. Exclude incidental detail that
does not distinguish the requested entity. Give other requirements an empty indispensable_clues array.
Select source spans for the clues and for links establishing that they refer to
the same entity. Shared wording alone cannot establish identity.
"""

DRAFT_RULE = """
When identifying an entity from clues, name it only if the approved claims establish
every indispensable clue for the same entity. Bind the identifying unit to every
claim needed for the connection. If a necessary fact or link is missing, say that
the available evidence does not establish the identity. Do not suggest a candidate
even tentatively. Keep independent answers and supported incidental qualifications.
Write independent requests in separate units where practical. Put a withheld
identification in a limitation or partial_answer_note unit.
"""

REVIEW_RULE = """
For each inventoried requirement, assess every bound draft unit in identification_reviews.
Also assess any identifying unit you discover independently. Give the candidate name
exactly as it appears in the answer and source, including a tentative suggestion.
Use null and an empty clues array only if this unit makes no identification or suggestion.
For each named candidate, copy every indispensable clue from the inventory verbatim,
adding any overlooked indispensable clue. Judge whether the cited records connect that
clue to this very entity. For same_entity give an ordered path of approved claim aliases
bound to the unit, beginning with the candidate's name and ending with the source of
the clue. A single claim may establish both. For each successive pair quote the shared
identifying mention and verify from context it refers to the same thing in both records.
Homonyms and unrelated co-occurrences do not establish identity. Report missing,
contradicted or unlinked clues explicitly. Reject the unit and request revision if any
indispensable clue lacks this support. A caveat cannot rescue a named guess.
"""


# Scoped to questions asking for one entity that satisfies multiple substantive clues.
IdentityVerdict = Literal["unresolved_link", "established", "established_credit_uncertain"]
IdentityPassageRole = Literal["unresolved_answer", "clue_fact", "suggested_identity", "independent"]


class UnresolvedIdentityReview(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_alias: str = Field(pattern=r"^R[1-8]$")
    unit_roles: tuple[IdentityPassageRole, ...] = Field(max_length=100)
    limitation_roles: tuple[IdentityPassageRole, ...] = Field(max_length=20)
    opening_quote: str = Field(max_length=2000)


def communicates_unresolved_identity(
    review: UnresolvedIdentityReview,
    units: tuple[tuple[str, tuple[str, ...]], ...],
    limitation_count: int,
    retained: tuple[int, ...],
) -> bool:
    """Check the visible order, completeness and scope of the independent semantic labels."""
    if len(review.unit_roles) != len(units) or len(review.limitation_roles) != limitation_count:
        return False
    if any(index < 0 or index >= len(units) for index in retained):
        return False
    if "suggested_identity" in review.limitation_roles:
        return False
    relevant = [index for index in retained if review.unit_roles[index] != "independent"
                or review.requirement_alias in units[index][1]]
    if not relevant or any(review.unit_roles[index] == "suggested_identity" for index in relevant):
        return False
    first = relevant[0]
    return (review.unit_roles[first] == "unresolved_answer"
            and review.requirement_alias in units[first][1]
            and bool(review.opening_quote.strip())
            and units[first][0].lstrip().startswith(review.opening_quote.strip()))


ASSESSMENT_RULE = """
For each requirement set identity_verdict to null unless the user is identifying one
entity from multiple substantive clues. Judge those clues together even if the plan
separates them. Use unresolved_link when an indispensable fact or the connection to
the same entity is missing. Describe that specific gap in gap_description. Use
established when the substantive clues establish one entity, and
established_credit_uncertain when they do so but a requested reporting credit is
uncertain. An uncertain publication credit alone does not make the identity unresolved.
"""

EVERYDAY_DRAFT_RULE = """
Use the following assessed identity decisions. For unresolved_link, begin the answer
to that requirement by saying the evidence cannot identify the requested entity and
explaining the missing connection. Then give supported facts, naming people or
organisations under the individual clues they satisfy. A clue-level match must never
be suggested as a candidate for the combined question, including in limitations.
For established_credit_uncertain answer the identification from approved claims and
qualify the uncertain credit separately. Assessment is guidance, never a factual source.
"""

EVERYDAY_REVIEW_RULE = """
Return unresolved_identity_reviews for exactly the requirements marked unresolved_link
below. For each, classify EVERY unit and EVERY draft limitation in their displayed
order. Use suggested_identity for any suggestion, even tentative or partial, that
a named entity answers the combined question. This label takes precedence over all
others. Use unresolved_answer when the passage directly says the combined identity
cannot be established, clue_fact for named or unnamed facts confined to a particular
clue, and independent for unrelated content. Copy the opening words that directly
state the unresolved identity into opening_quote, or use an empty string if absent.
Keep the unresolved conclusion ahead of clue-specific background.
"""
