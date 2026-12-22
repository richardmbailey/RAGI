"""Question requirements, exact source spans, and claim-allocation contracts."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, model_validator

from super_rag.retrieval.answer_detail import (
    AdaptiveContextMode,
    AnswerDetailPreference,
    LongFormAnswerArchitecture,
)
from super_rag.retrieval.contracts.base import SHA256_PATTERN, CanonicalContract


class RequirementKind(StrEnum):
    requested_item = "requested_item"
    relation = "relation"
    comparison_axis = "comparison_axis"
    list_slot = "list_slot"
    answer_shape = "answer_shape"


class CitationDecision(StrEnum):
    required = "citation_required"
    not_required = "citation_not_required"
    unresolved = "unresolved"


class RelationSupport(StrEnum):
    relevant_only = "relevant_only"
    supports = "supports"
    contradicts = "contradicts"
    absent = "absent"
    unresolved = "unresolved"


class RequirementResolution(StrEnum):
    supported = "supported"
    contradicted = "contradicted"
    absent = "absent"
    unresolved = "unresolved"


class RequirementOrigin(StrEnum):
    explicit_query = "explicit_query"
    inferred_query_intent = "inferred_query_intent"
    structure_discovered = "structure_discovered"


class RequirementTaskRole(StrEnum):
    """Use recommendation when deciding which options meet the user's criteria, including a
    requirement that evaluates a condition for each option. Use direct for a factual lookup."""
    recommendation = "recommendation"
    direct = "direct"
    definition = "definition"
    method = "method"
    comparison = "comparison"
    example = "example"
    limitation = "limitation"
    interpretation = "interpretation"
    prerequisite = "prerequisite"


class RequirementAmbiguity(StrEnum):
    clear = "clear"
    bounded = "bounded"
    material = "material"


class DocumentRetrievalScope(StrEnum):
    focused = "focused"
    document_complete = "document_complete"


class RetrievalObligationMateriality(StrEnum):
    material = "material"
    enriching = "enriching"


class RetrievalPlanDefectKind(StrEnum):
    missing_obligation = "missing_obligation"
    grouped_obligation = "grouped_obligation"
    redundant_obligation = "redundant_obligation"
    invalid_binding = "invalid_binding"
    invalid_anchor = "invalid_anchor"
    over_limit = "over_limit"
    other = "other"


class RetrievalObligation(CanonicalContract):
    obligation_id: str = Field(min_length=1, max_length=300)
    proposal_alias: str = Field(pattern=r"^O[1-8]$")
    parent_requirement_ids: list[str] = Field(min_length=1, max_length=8)
    evidence_need: str = Field(min_length=1, max_length=2_000)
    completion_criterion: str = Field(min_length=1, max_length=2_000)
    query_expansions: list[str] = Field(min_length=1, max_length=4)
    materiality: RetrievalObligationMateriality
    explicit_question_subject: bool
    question_anchor: str | None = Field(
        default=None,
        min_length=1,
        max_length=500,
        exclude_if=lambda value: value is None,
    )
    slot: int = Field(ge=1, le=8)

    @model_validator(mode="after")
    def _explicit_subject_has_anchor(self) -> RetrievalObligation:
        if self.explicit_question_subject != (self.question_anchor is not None):
            raise ValueError(
                "an explicit-question-subject obligation requires exactly one question anchor"
            )
        return self


class RetrievalPlanDefect(CanonicalContract):
    kind: RetrievalPlanDefectKind
    obligation_aliases: list[str] = Field(default_factory=list, max_length=8)
    requirement_aliases: list[str] = Field(default_factory=list, max_length=8)
    description: str = Field(min_length=1, max_length=2_000)
    revision_instruction: str = Field(min_length=1, max_length=2_000)


class AnswerRequirementPlanning(CanonicalContract):
    origin: RequirementOrigin
    task_role: RequirementTaskRole = RequirementTaskRole.direct
    expected_contribution: str = Field(min_length=1, max_length=2_000)
    materiality_reason: str | None = Field(
        default=None,
        max_length=2_000,
        exclude_if=lambda value: value is None,
    )
    evidence_needed: str | None = Field(
        default=None,
        max_length=2_000,
        exclude_if=lambda value: value is None,
    )
    dependency_requirement_ids: list[str] = Field(default_factory=list, max_length=8)
    discovery_record_ids: list[str] = Field(default_factory=list, max_length=12)
    semantic_aliases: list[str] = Field(default_factory=list, max_length=4)
    allowed_document_ids: list[str] = Field(default_factory=list, max_length=100)
    allowed_evidence_kinds: list[str] = Field(default_factory=lambda: ["other"], max_length=20)
    allowed_modalities: list[str] = Field(default_factory=list, max_length=20)
    allowed_granularities: list[str] = Field(default_factory=list, max_length=20)
    completion_criterion: str = Field(min_length=1, max_length=2_000)
    ambiguity: RequirementAmbiguity = RequirementAmbiguity.clear
    max_query_lanes: int = Field(default=2, ge=1, le=4)
    earliest_retrieval_round: int = Field(default=1, ge=1, le=2)

    @model_validator(mode="after")
    def _origin_has_coherent_discovery(self) -> AnswerRequirementPlanning:
        if self.origin == RequirementOrigin.structure_discovered:
            if not self.discovery_record_ids:
                raise ValueError("structure-discovered requirements require structure records")
        elif self.discovery_record_ids:
            raise ValueError("only structure-discovered requirements can cite structure records")
        return self


class AnswerRequirement(CanonicalContract):
    requirement_id: str = Field(min_length=1, max_length=300)
    kind: RequirementKind
    query_anchor: str = Field(min_length=1, max_length=2_000)
    requested_value: str = Field(min_length=1, max_length=2_000)
    relation: str | None = Field(default=None, max_length=2_000)
    comparison_axis: str | None = Field(default=None, max_length=2_000)
    slot: int = Field(ge=1, le=500)
    material: bool = True
    citation_decision: CitationDecision = CitationDecision.required
    planning: AnswerRequirementPlanning | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def _kind_has_required_detail(self) -> AnswerRequirement:
        if self.kind == RequirementKind.relation and self.relation is None:
            raise ValueError("relation requirements require a relation")
        if self.kind == RequirementKind.comparison_axis and self.comparison_axis is None:
            raise ValueError("comparison-axis requirements require an axis")
        return self


class QuestionRequirementPlan(CanonicalContract):
    @property
    def complete_read_restricts_search(self) -> bool:
        """A complete-read target is not a global filter for mixed reading modes."""
        return (
            self.retrieval_scope == DocumentRetrievalScope.document_complete
            and AdaptiveContextMode.focused_passages not in self.adaptive_context_modes
        )

    plan_id: str = Field(min_length=1, max_length=300)
    query_digest: str = Field(pattern=SHA256_PATTERN)
    answer_shape: str = Field(min_length=1, max_length=4_000)
    retrieval_scope: DocumentRetrievalScope = DocumentRetrievalScope.focused
    requirements: list[AnswerRequirement] = Field(min_length=1, max_length=500)
    retrieval_obligations: list[RetrievalObligation] = Field(
        default_factory=list,
        max_length=8,
        exclude_if=lambda value: not value,
    )
    retrieval_plan_defects: list[RetrievalPlanDefect] = Field(
        default_factory=list,
        max_length=20,
        exclude_if=lambda value: not value,
    )
    max_material_claims: int = Field(default=50, ge=1, le=500)
    max_output_characters: int = Field(default=50_000, ge=1, le=100_000)
    planner_version: str = Field(min_length=1, max_length=200)
    proposal_version: str = Field(min_length=1, max_length=200)
    answer_contract_version: str | None = Field(
        default=None,
        max_length=200,
        exclude_if=lambda value: value is None,
    )
    answer_contract_digest: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
        exclude_if=lambda value: value is None,
    )
    answer_contract_review_digest: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
        exclude_if=lambda value: value is None,
    )
    user_goal: str | None = Field(
        default=None,
        max_length=4_000,
        exclude_if=lambda value: value is None,
    )
    scope_and_depth: str | None = Field(
        default=None,
        max_length=4_000,
        exclude_if=lambda value: value is None,
    )
    organization_guidance: str | None = Field(
        default=None,
        max_length=4_000,
        exclude_if=lambda value: value is None,
    )
    requested_answer_detail: AnswerDetailPreference | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    effective_answer_detail: AnswerDetailPreference | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    answer_detail_policy_id: str | None = Field(
        default=None,
        max_length=200,
        exclude_if=lambda value: value is None,
    )
    answer_detail_resolution_reason: str | None = Field(
        default=None,
        max_length=2_000,
        exclude_if=lambda value: value is None,
    )
    long_form_architecture: LongFormAnswerArchitecture | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    long_form_architecture_digest: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
        exclude_if=lambda value: value is None,
    )
    adaptive_context_modes: tuple[AdaptiveContextMode, ...] = Field(
        default_factory=tuple,
        max_length=5,
        exclude_if=lambda value: not value,
    )
    adaptive_context_document_ids: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=8,
        exclude_if=lambda value: not value,
    )
    adaptive_context_section_labels: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=16,
        exclude_if=lambda value: not value,
    )
    decomposed_scope_reading_required: bool = Field(
        default=False,
        exclude_if=lambda value: not value,
    )

    @model_validator(mode="after")
    def _requirements_are_unique(self) -> QuestionRequirementPlan:
        identifiers = [item.requirement_id for item in self.requirements]
        slots = [item.slot for item in self.requirements]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("requirement plan contains duplicate identifiers")
        if len(slots) != len(set(slots)):
            raise ValueError("requirement plan contains duplicate slots")
        obligation_ids = [item.obligation_id for item in self.retrieval_obligations]
        obligation_aliases = [item.proposal_alias for item in self.retrieval_obligations]
        obligation_slots = [item.slot for item in self.retrieval_obligations]
        if len(obligation_ids) != len(set(obligation_ids)):
            raise ValueError("retrieval obligation identifiers must be unique")
        if len(obligation_aliases) != len(set(obligation_aliases)):
            raise ValueError("retrieval obligation aliases must be unique")
        if len(obligation_slots) != len(set(obligation_slots)):
            raise ValueError("retrieval obligation slots must be unique")
        known_requirements = set(identifiers)
        if any(
            set(item.parent_requirement_ids) - known_requirements
            for item in self.retrieval_obligations
        ):
            raise ValueError("retrieval obligation binds an unknown requirement")
        detail_values = (
            self.requested_answer_detail,
            self.effective_answer_detail,
            self.answer_detail_policy_id,
        )
        if any(item is not None for item in detail_values) and any(
            item is None for item in detail_values
        ):
            raise ValueError("answer-detail identity must be recorded as one complete bundle")
        if self.answer_detail_resolution_reason is not None and (
            self.requested_answer_detail is None
            or self.effective_answer_detail is None
            or self.requested_answer_detail == self.effective_answer_detail
        ):
            raise ValueError(
                "an answer-detail resolution reason is allowed only when semantic intent overrides the request"
            )
        if self.long_form_architecture is not None and (
            self.effective_answer_detail != AnswerDetailPreference.expanded
        ):
            raise ValueError(
                "a long-form architecture is allowed only for effective Expanded detail"
            )
        if (self.long_form_architecture is None) != (
            self.long_form_architecture_digest is None
        ):
            raise ValueError(
                "long-form architecture and digest must be recorded together"
            )
        if self.long_form_architecture is not None and (
            self.long_form_architecture.digest != self.long_form_architecture_digest
        ):
            raise ValueError("long-form architecture digest does not match its content")
        if len(self.adaptive_context_modes) != len(set(self.adaptive_context_modes)):
            raise ValueError("adaptive context modes must be unique")
        if len(self.adaptive_context_document_ids) != len(
            set(self.adaptive_context_document_ids)
        ):
            raise ValueError("adaptive context document identities must be unique")
        if len(self.adaptive_context_section_labels) != len(
            set(self.adaptive_context_section_labels)
        ):
            raise ValueError("adaptive context section labels must be unique")
        if self.decomposed_scope_reading_required and (
            AdaptiveContextMode.multi_scope not in self.adaptive_context_modes
        ):
            raise ValueError("decomposed scope reading requires multi-scope context")
        return self


class ExactSourceSpan(CanonicalContract):
    span_id: str = Field(min_length=1, max_length=300)
    evidence_id: str = Field(min_length=1, max_length=300)
    start_character: int = Field(ge=0)
    end_character: int = Field(gt=0)
    text_digest: str = Field(pattern=SHA256_PATTERN)
    requirement_ids: list[str] = Field(min_length=1, max_length=100)
    relation_support: RelationSupport

    @model_validator(mode="after")
    def _span_is_forward(self) -> ExactSourceSpan:
        if self.end_character <= self.start_character:
            raise ValueError("source spans must have positive width")
        return self


class RequirementSpanBinding(CanonicalContract):
    requirement_id: str = Field(min_length=1, max_length=300)
    resolution: RequirementResolution
    supporting_span_ids: list[str] = Field(default_factory=list, max_length=500)
    contradicting_span_ids: list[str] = Field(default_factory=list, max_length=500)
    citation_decision: CitationDecision

    @model_validator(mode="after")
    def _resolution_has_coherent_spans(self) -> RequirementSpanBinding:
        if self.resolution == RequirementResolution.supported and not self.supporting_span_ids:
            raise ValueError("supported requirements require a supporting span")
        if self.resolution == RequirementResolution.contradicted and not self.contradicting_span_ids:
            raise ValueError("contradicted requirements require a contradictory span")
        if set(self.supporting_span_ids) & set(self.contradicting_span_ids):
            raise ValueError("a source span cannot both support and contradict one requirement")
        return self


class ClaimRequirementBinding(CanonicalContract):
    claim_id: str = Field(min_length=1, max_length=300)
    requirement_ids: list[str] = Field(min_length=1, max_length=100)
    span_ids: list[str] = Field(min_length=1, max_length=500)
    citation_decision: CitationDecision


class RequirementGrounding(CanonicalContract):
    requirement_plan: QuestionRequirementPlan
    spans: list[ExactSourceSpan] = Field(default_factory=list, max_length=5_000)
    requirement_bindings: list[RequirementSpanBinding] = Field(max_length=500)
    claim_bindings: list[ClaimRequirementBinding] = Field(default_factory=list, max_length=500)
    unresolved_requirement_ids: list[str] = Field(default_factory=list, max_length=500)
    duplicate_requirement_ids: list[str] = Field(default_factory=list, max_length=500)

    @model_validator(mode="after")
    def _references_are_closed(self) -> RequirementGrounding:
        requirement_ids = {
            item.requirement_id for item in self.requirement_plan.requirements
        }
        binding_ids = [item.requirement_id for item in self.requirement_bindings]
        if set(binding_ids) != requirement_ids or len(binding_ids) != len(set(binding_ids)):
            raise ValueError("requirement grounding must bind every requirement exactly once")
        span_ids = [item.span_id for item in self.spans]
        if len(span_ids) != len(set(span_ids)):
            raise ValueError("requirement grounding contains duplicate source spans")
        known_spans = set(span_ids)
        known_claims: set[str] = set()
        for requirement_binding in self.requirement_bindings:
            if not set(
                requirement_binding.supporting_span_ids
                + requirement_binding.contradicting_span_ids
            ) <= known_spans:
                raise ValueError("requirement binding references an unknown source span")
        for claim_binding in self.claim_bindings:
            if claim_binding.claim_id in known_claims:
                raise ValueError("requirement grounding contains duplicate claim bindings")
            known_claims.add(claim_binding.claim_id)
            if not set(claim_binding.requirement_ids) <= requirement_ids:
                raise ValueError("claim binding references an unknown requirement")
            if not set(claim_binding.span_ids) <= known_spans:
                raise ValueError("claim binding references an unknown source span")
        if not set(self.unresolved_requirement_ids) <= requirement_ids:
            raise ValueError("unresolved list references an unknown requirement")
        if not set(self.duplicate_requirement_ids) <= requirement_ids:
            raise ValueError("duplicate list references an unknown requirement")
        return self


__all__ = [
    "AnswerRequirement",
    "AnswerRequirementPlanning",
    "CitationDecision",
    "ClaimRequirementBinding",
    "ExactSourceSpan",
    "QuestionRequirementPlan",
    "RelationSupport",
    "RequirementAmbiguity",
    "RequirementGrounding",
    "RequirementKind",
    "RequirementOrigin",
    "RequirementResolution",
    "RequirementSpanBinding",
    "RequirementTaskRole",
    "RetrievalObligation",
    "RetrievalObligationMateriality",
    "RetrievalPlanDefect",
    "RetrievalPlanDefectKind",
]
