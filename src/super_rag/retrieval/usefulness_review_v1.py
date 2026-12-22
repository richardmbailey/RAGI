"""Combined review format for semantic profiles v82 through v87."""

from pydantic import BaseModel, ConfigDict, Field

MAXIMUM_SEMANTIC_CLAIMS = 64


class SemanticUsefulnessRequirementFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_alias: str = Field(pattern=r"^R[1-8]$")
    decision: str = Field(
        pattern=r"^(fulfilled|partly_fulfilled|under_explained|unsupported|omitted|not_answerable)$"
    )
    used_claim_aliases: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=MAXIMUM_SEMANTIC_CLAIMS,
    )
    supported_but_unused_claim_aliases: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=MAXIMUM_SEMANTIC_CLAIMS,
    )
    reasons: tuple[str, ...] = Field(min_length=1, max_length=20)


class SemanticLongFormMovementFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    movement_alias: str = Field(pattern=r"^M[1-8]$")
    decision: str = Field(
        pattern=r"^(fulfilled|underdeveloped|unsupported|omitted|not_answerable)$"
    )
    used_unit_indexes: tuple[int, ...] = Field(default_factory=tuple, max_length=100)
    reasons: tuple[str, ...] = Field(min_length=1, max_length=20)


class SemanticLongFormReviewFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    opening: str = Field(pattern=r"^(fulfilled|underdeveloped|unsupported|missing)$")
    synthesis: str = Field(pattern=r"^(fulfilled|underdeveloped|unsupported|missing)$")
    final_judgement: str = Field(
        pattern=r"^(fulfilled|underdeveloped|overconfident|unsupported|missing)$"
    )
    padding: str = Field(pattern=r"^(none|repetitive|ornamental|formulaic)$")
    overall_depth: str = Field(
        pattern=r"^(long_form_complete|underdeveloped|proportionate_narrow|unsupported)$"
    )
    reasons: tuple[str, ...] = Field(min_length=1, max_length=20)


class SemanticUsefulnessReviewProposal(BaseModel):
    """A non-authoritative review of whether a supported answer is useful."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: str = Field(
        pattern=(
            r"^(accept|recompose_same_evidence|retrieve_named_gap|clarify_scope|"
            r"expand_claims_same_evidence|publish_partial|insufficient_evidence|"
            r"reject_invalid)$"
        )
    )
    missing_requirement_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    requirement_findings: tuple[SemanticUsefulnessRequirementFinding, ...] = Field(
        default_factory=tuple,
        max_length=8,
    )
    supported_but_unused_claim_aliases: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=MAXIMUM_SEMANTIC_CLAIMS,
    )
    omitted_evidence_aliases: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=24,
    )
    gap_classification: str = Field(
        default="none",
        pattern=r"^(none|same_evidence|new_retrieval|corpus_absent|ambiguous_scope)$",
    )
    repair_instructions: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    reasons: tuple[str, ...] = Field(min_length=1, max_length=100)
    movement_findings: tuple[SemanticLongFormMovementFinding, ...] = Field(
        default_factory=tuple,
        max_length=8,
        exclude_if=lambda value: not value,
    )
    long_form_finding: SemanticLongFormReviewFinding | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
