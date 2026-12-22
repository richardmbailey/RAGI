"""Production review contract and prompts used by the earlier everyday writer."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from super_rag.retrieval import factual_review_v1
from super_rag.retrieval.semantic_answer_slice import (
    ExplicitUncertaintyUsefulnessReview,
    SemanticReleaseReviewProposal,
)


class OutletRoleReview(BaseModel):
    """The asserted outlet role and the role actually established by the cited quote."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    outlet: str = Field(min_length=1, max_length=500)
    asserted_role: Literal["publisher", "interviewer"]
    evidence_role: Literal["publisher", "interviewer", "mentioned", "unclear"]


class PublicationCreditReview(OutletRoleReview):
    report_claim: str = Field(pattern=r"^C[0-9]{1,3}$")
    report_evidence: str = Field(pattern=r"^E[0-9]{1,4}$")
    credit_claim: str | None = Field(default=None, pattern=r"^C[0-9]{1,3}$")
    credit_evidence: str | None = Field(default=None, pattern=r"^E[0-9]{1,4}$")


class SemanticUnitFactualReview(factual_review_v1.SemanticUnitFactualReview):
    publication_credits: tuple[PublicationCreditReview, ...] = Field(
        default=(), max_length=20, exclude_if=lambda credits: not credits,
    )


class SemanticFactualReviewProposal(factual_review_v1.SemanticFactualReviewProposal):
    unit_reviews: tuple[SemanticUnitFactualReview, ...] = Field(default_factory=tuple, max_length=100)

class ExplicitUncertaintyReleaseReview(SemanticReleaseReviewProposal):
    factual_review: SemanticFactualReviewProposal
    usefulness_review: ExplicitUncertaintyUsefulnessReview  # type: ignore[assignment]


PUBLICATION_CLAIM_RULE = """If the requested answer attributes a report to a publication, retain the substantive
passage and the exact publication credit from that document when both exist. For a
requested interview credit, retain the passage identifying who conducted the interview.
"""

PUBLICATION_DRAFT_RULE = """A named publication or interviewer credit needs a bound claim explicitly establishing
that role for this particular report. Keep the underlying facts and omit the outlet
attribution if that role is unclear. A quoted outlet or document title is insufficient.
"""

PUBLICATION_REVIEW_RULE = """In each unit review, inventory every express or implied assertion that a named outlet
published/reported a story or conducted an interview in publication_credits. Use []
for other units. Give the outlet name, asserted_role, and the report_claim and
report_evidence for the substantive fact being attributed. Independently judge the
role the credit quotation assigns that outlet in relation to this very document.
Use evidence_role publisher only for an explicit publication credit, interviewer for
an interview credit, mentioned for a quoted or referenced outlet, and unclear otherwise.
Give credit_claim and credit_evidence only for the unit's own bound evidence, or null.
A title, filename, another edition's credit or an unbound mention cannot establish
the publisher. If a credit fails, preserve the substantive answer in revision.
"""
