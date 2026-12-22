"""Original factual-review wire types used by the versioned native pilot."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SemanticUnitFactualReview(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    unit_index: int = Field(ge=0, le=99)
    decision: str = Field(
        pattern=(
            r"^(supported|supported_with_qualification|unsupported|contradicted|"
            r"ambiguous|non_material)$"
        )
    )
    claim_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    reasons: tuple[str, ...] = Field(min_length=1, max_length=20)
    required_qualification: str | None = Field(default=None, max_length=2_000)



class SemanticFactualReviewProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    accepted: bool
    unsupported_unit_indexes: tuple[int, ...] = Field(default_factory=tuple, max_length=100)
    finding_codes: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    reasons: tuple[str, ...] = Field(min_length=1, max_length=100)
    unit_reviews: tuple[SemanticUnitFactualReview, ...] = Field(
        default_factory=tuple,
        max_length=100,
    )
    retained_unit_indexes: tuple[int, ...] = Field(default_factory=tuple, max_length=100)
    retained_set_releaseable: bool = False
    retained_set_release_reasons: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=20,
    )

    @model_validator(mode="after")
    def _acceptance_matches_findings(self) -> SemanticFactualReviewProposal:
        if self.accepted and self.unsupported_unit_indexes:
            raise ValueError("accepted factual review cannot identify unsupported units")
        if self.retained_set_releaseable and not self.retained_set_release_reasons:
            raise ValueError("releaseable retained set requires semantic review reasons")
        if len(self.retained_unit_indexes) != len(set(self.retained_unit_indexes)):
            raise ValueError("factual review retained unit indexes must be unique")
        return self
