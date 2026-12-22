"""Versioned answer-detail and adaptive-context contracts.

The semantic provider may propose answer depth and reading scope through these
contracts.  It never receives authority to resolve source identities, disclose
content, spend a budget, join results, or publish an answer.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts.base import canonical_digest

_SHA256_PATTERN = r"^sha256:[0-9a-f]{64}$"
_REQUIREMENT_ALIASES = frozenset(f"R{index}" for index in range(1, 9))
_MOVEMENT_ALIASES = frozenset(f"M{index}" for index in range(1, 9))


class _FrozenContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AnswerDetailPreference(StrEnum):
    brief = "brief"
    standard = "standard"
    expanded = "expanded"


class LongFormDisposition(StrEnum):
    """Whether Expanded should become sustained analysis for this question."""

    long_form = "long_form"
    proportionate_narrow = "proportionate_narrow"


class LongFormMovement(_FrozenContract):
    """One source-neutral movement in an Expanded answer architecture."""

    alias: str = Field(pattern=r"^M[1-8]$")
    purpose: str = Field(min_length=1, max_length=1_000)
    requirement_aliases: tuple[str, ...] = Field(min_length=1, max_length=8)
    dependency_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=7)
    development_goal: str = Field(min_length=1, max_length=1_500)
    relationship_goal: str = Field(min_length=1, max_length=1_500)

    @model_validator(mode="after")
    def _aliases_are_closed(self) -> LongFormMovement:
        if len(self.requirement_aliases) != len(set(self.requirement_aliases)):
            raise ValueError("long-form movement requirement aliases must be unique")
        if len(self.dependency_aliases) != len(set(self.dependency_aliases)):
            raise ValueError("long-form movement dependencies must be unique")
        if any(alias not in _REQUIREMENT_ALIASES for alias in self.requirement_aliases):
            raise ValueError("long-form movements must use closed R1-R8 requirement aliases")
        if any(alias not in _MOVEMENT_ALIASES for alias in self.dependency_aliases):
            raise ValueError("long-form movements must use closed M1-M8 dependency aliases")
        if self.alias in self.dependency_aliases:
            raise ValueError("a long-form movement cannot depend on itself")
        return self


class LongFormConclusionContract(_FrozenContract):
    """Source-neutral requirements for the answer's concluding section."""

    synthesis_goal: str = Field(min_length=1, max_length=1_500)
    robust_judgement_goal: str = Field(min_length=1, max_length=1_500)
    conditional_judgement_goal: str = Field(min_length=1, max_length=1_500)
    unresolved_goal: str = Field(min_length=1, max_length=1_500)


class LongFormAnswerArchitecture(_FrozenContract):
    """A bounded source-neutral plan for a successor Expanded answer."""

    schema_version: Literal["ragi-long-form-answer-architecture.v1"] = (
        "ragi-long-form-answer-architecture.v1"
    )
    disposition: LongFormDisposition
    reason: str = Field(min_length=1, max_length=1_500)
    opening_goal: str = Field(min_length=1, max_length=1_500)
    movements: tuple[LongFormMovement, ...] = Field(min_length=1, max_length=8)
    proportionate_requirement_aliases: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=8,
    )
    limited_requirement_aliases: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=8,
    )
    conclusion: LongFormConclusionContract

    @model_validator(mode="after")
    def _architecture_is_closed(self) -> LongFormAnswerArchitecture:
        aliases = [movement.alias for movement in self.movements]
        if len(aliases) != len(set(aliases)):
            raise ValueError("long-form movement aliases must be unique")
        seen: set[str] = set()
        for movement in self.movements:
            unknown_or_later = set(movement.dependency_aliases) - seen
            if unknown_or_later:
                raise ValueError(
                    "long-form movement dependencies must name earlier movements"
                )
            seen.add(movement.alias)
        for label, values in (
            ("proportionate", self.proportionate_requirement_aliases),
            ("limited", self.limited_requirement_aliases),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"{label} long-form requirement aliases must be unique")
            if any(alias not in _REQUIREMENT_ALIASES for alias in values):
                raise ValueError(
                    f"{label} long-form requirements must use closed R1-R8 aliases"
                )
        if set(self.proportionate_requirement_aliases) & set(
            self.limited_requirement_aliases
        ):
            raise ValueError(
                "a long-form requirement cannot be both proportionate and limited"
            )
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class LongFormArchitectureDiagnostic(_FrozenContract):
    """A log-safe summary which never exposes the architecture prose."""

    schema_version: Literal["ragi-long-form-architecture-diagnostic.v1"] = (
        "ragi-long-form-architecture-diagnostic.v1"
    )
    architecture_digest: str = Field(pattern=_SHA256_PATTERN)
    disposition: LongFormDisposition
    movement_count: int = Field(ge=1, le=8)
    represented_requirement_count: int = Field(ge=0, le=8)
    limited_requirement_count: int = Field(ge=0, le=8)


class AnswerDetailPolicy(_FrozenContract):
    policy_id: str = Field(min_length=1, max_length=200)
    preference: AnswerDetailPreference
    semantic_guidance: str = Field(min_length=1, max_length=4_000)
    maximum_output_characters: int = Field(ge=1, le=100_000)
    maximum_reader_context_characters: int = Field(ge=1, le=500_000)
    maximum_optional_context_characters: int = Field(ge=0, le=500_000)
    maximum_context_expansion_rounds: int = Field(ge=0, le=2)
    maximum_decomposed_scopes: int = Field(default=4, ge=1, le=8)
    correctness_reserve: Literal["shared-trust-floor.v1"] = "shared-trust-floor.v1"


class RemoteContextDisclosurePolicy(_FrozenContract):
    policy_id: str = Field(min_length=1, max_length=200)
    allowed_access_scopes: tuple[str, ...] = Field(min_length=1, max_length=16)
    focused_passages_allowed: bool = True
    complete_sections_allowed: bool
    complete_documents_allowed: bool
    maximum_remote_context_characters: int = Field(ge=1, le=500_000)

    @model_validator(mode="after")
    def _access_scopes_are_unique(self) -> RemoteContextDisclosurePolicy:
        if len(self.allowed_access_scopes) != len(set(self.allowed_access_scopes)):
            raise ValueError("remote context disclosure scopes must be unique")
        return self


class AnswerDetailPolicyBundle(_FrozenContract):
    bundle_id: str = Field(min_length=1, max_length=200)
    default_preference: Literal[AnswerDetailPreference.standard] = (
        AnswerDetailPreference.standard
    )
    policies: dict[AnswerDetailPreference, AnswerDetailPolicy]
    remote_context_disclosure: RemoteContextDisclosurePolicy

    @model_validator(mode="after")
    def _inventory_is_closed(self) -> AnswerDetailPolicyBundle:
        expected = set(AnswerDetailPreference)
        if set(self.policies) != expected:
            raise ValueError("answer-detail policy must define every closed preference")
        if any(key != policy.preference for key, policy in self.policies.items()):
            raise ValueError("answer-detail policy key does not match its preference")
        if len({policy.policy_id for policy in self.policies.values()}) != len(expected):
            raise ValueError("answer-detail policy identifiers must be unique")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))

    def policy_for(self, preference: AnswerDetailPreference) -> AnswerDetailPolicy:
        return self.policies[preference]


ADAPTIVE_ANSWER_DETAIL_POLICY_V1 = AnswerDetailPolicyBundle(
    bundle_id="ragi-adaptive-answer-detail-policy.v1",
    policies={
        AnswerDetailPreference.brief: AnswerDetailPolicy(
            policy_id="ragi-answer-detail-brief.v1",
            preference=AnswerDetailPreference.brief,
            semantic_guidance=(
                "Give the smallest direct source-grounded explanation that fulfils the "
                "user's material goal. Preserve any qualification, boundary, conflict, "
                "or mechanism whose omission would mislead. Read broadly when needed; "
                "brief controls the response, not the care taken with evidence."
            ),
            maximum_output_characters=12_000,
            maximum_reader_context_characters=180_000,
            maximum_optional_context_characters=60_000,
            maximum_context_expansion_rounds=1,
        ),
        AnswerDetailPreference.standard: AnswerDetailPolicy(
            policy_id="ragi-answer-detail-standard.v1",
            preference=AnswerDetailPreference.standard,
            semantic_guidance=(
                "Give a proportionate, complete source-grounded answer. Lead with the "
                "direct response, explain the relationships needed for understanding, "
                "and include useful formal detail, examples, or limitations when they "
                "materially improve the answer. Avoid padding and tangents."
            ),
            maximum_output_characters=30_000,
            maximum_reader_context_characters=180_000,
            maximum_optional_context_characters=120_000,
            maximum_context_expansion_rounds=1,
        ),
        AnswerDetailPreference.expanded: AnswerDetailPolicy(
            policy_id="ragi-answer-detail-expanded.v1",
            preference=AnswerDetailPreference.expanded,
            semantic_guidance=(
                "Give the fullest useful source-grounded explanation supported by the "
                "corpus. Develop material mechanisms, formal details, examples, "
                "comparisons, implications, qualifications, and limitations when they "
                "advance the user's goal. Remove repetition, ornamental background, and "
                "unsupported model knowledge."
            ),
            maximum_output_characters=60_000,
            maximum_reader_context_characters=180_000,
            maximum_optional_context_characters=120_000,
            maximum_context_expansion_rounds=2,
        ),
    },
    remote_context_disclosure=RemoteContextDisclosurePolicy(
        policy_id="ragi-public-service-context-disclosure.v1",
        allowed_access_scopes=("public",),
        focused_passages_allowed=True,
        complete_sections_allowed=True,
        complete_documents_allowed=True,
        maximum_remote_context_characters=180_000,
    ),
)


LONG_FORM_EXPANDED_POLICY_ID = "ragi-answer-detail-expanded-long-form.v1"
LONG_FORM_ANSWER_DETAIL_BUNDLE_ID = "ragi-adaptive-answer-detail-policy.v2"

LONG_FORM_ANSWER_DETAIL_POLICY_V2 = AnswerDetailPolicyBundle(
    bundle_id=LONG_FORM_ANSWER_DETAIL_BUNDLE_ID,
    policies={
        AnswerDetailPreference.brief: ADAPTIVE_ANSWER_DETAIL_POLICY_V1.policies[
            AnswerDetailPreference.brief
        ],
        AnswerDetailPreference.standard: ADAPTIVE_ANSWER_DETAIL_POLICY_V1.policies[
            AnswerDetailPreference.standard
        ],
        AnswerDetailPreference.expanded: AnswerDetailPolicy(
            policy_id=LONG_FORM_EXPANDED_POLICY_ID,
            preference=AnswerDetailPreference.expanded,
            semantic_guidance=(
                "Answer the question directly at the beginning, establish a clear organising "
                "framework, and develop every important dimension through sustained "
                "source-grounded analysis. Explain mechanisms and relationships, compare "
                "alternatives and why their differences matter, and examine interactions, "
                "dependencies, limitations, uncertainty, and disagreement. Draw the analysis "
                "together in a substantial conclusion and finish with a balanced judgement "
                "that distinguishes robust conclusions from conditional and unresolved ones. "
                "Qualifying difficult questions commonly warrant approximately 1,500 to 3,000 "
                "words, but narrow questions must remain proportionate. Never add repetition, "
                "ornamental background, unsupported model knowledge, or text solely to reach a "
                "length target."
            ),
            maximum_output_characters=60_000,
            maximum_reader_context_characters=180_000,
            maximum_optional_context_characters=120_000,
            maximum_context_expansion_rounds=2,
        ),
    },
    remote_context_disclosure=ADAPTIVE_ANSWER_DETAIL_POLICY_V1.remote_context_disclosure,
)


def answer_detail_requires_long_form_architecture(
    *,
    policy_bundle: AnswerDetailPolicyBundle,
    effective_preference: AnswerDetailPreference,
) -> bool:
    """Return whether this immutable policy identity requires the new architecture."""

    return (
        policy_bundle.bundle_id == LONG_FORM_ANSWER_DETAIL_BUNDLE_ID
        and effective_preference is AnswerDetailPreference.expanded
    )


class AdaptiveContextMode(StrEnum):
    focused_passages = "focused_passages"
    structural_neighborhood = "structural_neighborhood"
    section_complete = "section_complete"
    document_complete = "document_complete"
    multi_scope = "multi_scope"


class AdaptiveContextScopeProposal(_FrozenContract):
    schema_version: Literal["ragi-adaptive-context-scope-proposal.v1"] = (
        "ragi-adaptive-context-scope-proposal.v1"
    )
    request_id: str = Field(min_length=1, max_length=300)
    semantic_profile_id: str = Field(min_length=1, max_length=300)
    corpus_generation_id: str = Field(min_length=1, max_length=300)
    access_scope_digest: str = Field(pattern=_SHA256_PATTERN)
    disclosure_policy_digest: str = Field(pattern=_SHA256_PATTERN)
    provider_identity_digest: str = Field(pattern=_SHA256_PATTERN)
    requested_modes: tuple[AdaptiveContextMode, ...] = Field(min_length=1, max_length=5)
    target_document_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    target_section_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=16)
    requirement_aliases: tuple[str, ...] = Field(min_length=1, max_length=8)
    rationale: str = Field(min_length=1, max_length=2_000)
    stopping_criterion: str = Field(min_length=1, max_length=2_000)
    authoritative: Literal[False] = False

    @model_validator(mode="after")
    def _proposal_is_closed(self) -> AdaptiveContextScopeProposal:
        if len(self.requested_modes) != len(set(self.requested_modes)):
            raise ValueError("adaptive context modes must be unique")
        if len(self.target_document_ids) != len(set(self.target_document_ids)):
            raise ValueError("adaptive context document identities must be unique")
        if len(self.target_section_ids) != len(set(self.target_section_ids)):
            raise ValueError("adaptive context section identities must be unique")
        if any(
            len(alias) != 2 or not alias.startswith("R") or not alias[1].isdigit()
            for alias in self.requirement_aliases
        ):
            raise ValueError("adaptive context requirements must use closed R1-R8 aliases")
        if AdaptiveContextMode.section_complete in self.requested_modes and not (
            self.target_section_ids
        ):
            raise ValueError("complete-section scope requires an authenticated section identity")
        if AdaptiveContextMode.document_complete in self.requested_modes and not (
            self.target_document_ids
        ):
            raise ValueError("complete-document scope requires an authenticated document identity")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class ResolvedContextScope(_FrozenContract):
    schema_version: Literal["ragi-resolved-context-scope.v1"] = (
        "ragi-resolved-context-scope.v1"
    )
    scope_id: str = Field(min_length=1, max_length=300)
    proposal_digest: str = Field(pattern=_SHA256_PATTERN)
    mode: AdaptiveContextMode
    document_ids: tuple[str, ...] = Field(min_length=1, max_length=8)
    section_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=16)
    representation_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    evidence_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    source_characters: int = Field(ge=0, le=500_000)
    disclosed_characters: int = Field(ge=0, le=500_000)
    complete_relative_to_generation: bool

    @model_validator(mode="after")
    def _disclosure_is_bounded(self) -> ResolvedContextScope:
        if self.disclosed_characters > self.source_characters:
            raise ValueError("disclosed context cannot exceed the resolved source scope")
        if self.mode == AdaptiveContextMode.section_complete and not self.section_ids:
            raise ValueError("resolved complete-section scope requires section identities")
        return self


class StructuralContextEnvelope(_FrozenContract):
    schema_version: Literal["ragi-structural-context-envelope.v1"] = (
        "ragi-structural-context-envelope.v1"
    )
    envelope_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=300)
    anchor_representation_id: str = Field(min_length=1, max_length=300)
    ordered_representation_ids: tuple[str, ...] = Field(min_length=1, max_length=32)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100)
    relation_kinds: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    extraction_quality_flags: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    visual_pixels_inspected: Literal[False] = False

    @model_validator(mode="after")
    def _anchor_is_present(self) -> StructuralContextEnvelope:
        if self.anchor_representation_id not in self.ordered_representation_ids:
            raise ValueError("structural envelope must contain its anchor")
        if len(self.ordered_representation_ids) != len(set(self.ordered_representation_ids)):
            raise ValueError("structural envelope representations must be unique")
        return self


class SourceScopeWorkItem(_FrozenContract):
    schema_version: Literal["ragi-source-scope-work-item.v1"] = (
        "ragi-source-scope-work-item.v1"
    )
    work_item_id: str = Field(min_length=1, max_length=300)
    request_id: str = Field(min_length=1, max_length=300)
    semantic_profile_id: str = Field(min_length=1, max_length=300)
    corpus_generation_id: str = Field(min_length=1, max_length=300)
    access_scope_digest: str = Field(pattern=_SHA256_PATTERN)
    disclosure_policy_digest: str = Field(pattern=_SHA256_PATTERN)
    provider_identity_digest: str = Field(pattern=_SHA256_PATTERN)
    stable_ordinal: int = Field(ge=1, le=8)
    mode: AdaptiveContextMode
    document_id: str = Field(min_length=1, max_length=300)
    section_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=16)
    requirement_aliases: tuple[str, ...] = Field(min_length=1, max_length=8)
    obligation_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    evidence_aliases: tuple[str, ...] = Field(min_length=1, max_length=500)
    estimated_context_characters: int = Field(ge=1, le=500_000)
    budget_lease_id: str = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def _aliases_are_unique(self) -> SourceScopeWorkItem:
        for name, values in (
            ("requirements", self.requirement_aliases),
            ("obligations", self.obligation_aliases),
            ("evidence", self.evidence_aliases),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"scope work {name} must be unique")
        return self


class SourceScopeEvidenceDossier(_FrozenContract):
    schema_version: Literal["ragi-source-scope-evidence-dossier.v1"] = (
        "ragi-source-scope-evidence-dossier.v1"
    )
    dossier_id: str = Field(min_length=1, max_length=300)
    work_item: SourceScopeWorkItem
    covered_requirement_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    candidate_evidence_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    qualifying_evidence_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    conflicting_evidence_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    missing_aspects: tuple[str, ...] = Field(default_factory=tuple, max_length=16)
    structural_follow_up_representation_ids: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=32,
    )

    @model_validator(mode="after")
    def _dossier_is_source_closed(self) -> SourceScopeEvidenceDossier:
        allowed = set(self.work_item.evidence_aliases)
        candidate = set(self.candidate_evidence_aliases)
        if candidate - allowed:
            raise ValueError("scope dossier contains evidence outside its work item")
        if set(self.qualifying_evidence_aliases) - candidate:
            raise ValueError("qualifying evidence must be present in the candidate set")
        if set(self.conflicting_evidence_aliases) - candidate:
            raise ValueError("conflicting evidence must be present in the candidate set")
        if set(self.covered_requirement_aliases) - set(self.work_item.requirement_aliases):
            raise ValueError("scope dossier covers an unassigned requirement")
        return self


class ContextScopeJoinRecord(_FrozenContract):
    schema_version: Literal["ragi-context-scope-join.v1"] = "ragi-context-scope-join.v1"
    request_id: str = Field(min_length=1, max_length=300)
    work_item_ids: tuple[str, ...] = Field(min_length=1, max_length=8)
    dossier_ids: tuple[str, ...] = Field(min_length=1, max_length=8)
    qualifying_evidence_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    conflicting_evidence_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    missing_aspects: tuple[str, ...] = Field(default_factory=tuple, max_length=128)

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


def stable_join_scope_dossiers(
    *,
    request_id: str,
    expected_work_items: tuple[SourceScopeWorkItem, ...],
    dossiers: tuple[SourceScopeEvidenceDossier, ...],
) -> ContextScopeJoinRecord:
    """Validate and join scope dossiers independently of completion order."""

    expected_by_id = {item.work_item_id: item for item in expected_work_items}
    if len(expected_by_id) != len(expected_work_items):
        raise ValueError("scope join expected duplicate work identities")
    received_by_id = {item.work_item.work_item_id: item for item in dossiers}
    if len(received_by_id) != len(dossiers):
        raise ValueError("scope join received duplicate dossiers")
    if set(received_by_id) != set(expected_by_id):
        raise ValueError("scope join did not receive the exact admitted work set")

    ordered = sorted(expected_work_items, key=lambda item: item.stable_ordinal)
    if [item.stable_ordinal for item in ordered] != list(range(1, len(ordered) + 1)):
        raise ValueError("scope join ordinals must be contiguous")
    selected: list[SourceScopeEvidenceDossier] = []
    for expected in ordered:
        dossier = received_by_id[expected.work_item_id]
        if dossier.work_item.request_id != request_id:
            raise ValueError("scope dossier belongs to a foreign request")
        if dossier.work_item != expected:
            raise ValueError("scope dossier work identity does not match admission")
        selected.append(dossier)

    def unique(values: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(values))

    return ContextScopeJoinRecord(
        request_id=request_id,
        work_item_ids=tuple(item.work_item.work_item_id for item in selected),
        dossier_ids=tuple(item.dossier_id for item in selected),
        qualifying_evidence_aliases=unique(
            tuple(alias for item in selected for alias in item.qualifying_evidence_aliases)
        ),
        conflicting_evidence_aliases=unique(
            tuple(alias for item in selected for alias in item.conflicting_evidence_aliases)
        ),
        missing_aspects=unique(
            tuple(aspect for item in selected for aspect in item.missing_aspects)
        ),
    )


class DerivedExplanationUnit(_FrozenContract):
    schema_version: Literal["ragi-derived-explanation-unit.v1"] = (
        "ragi-derived-explanation-unit.v1"
    )
    unit_alias: str = Field(pattern=r"^D[1-9][0-9]?$" )
    kind: Literal["illustration", "analogy", "substitution", "calculation", "inference"]
    premise_claim_aliases: tuple[str, ...] = Field(min_length=1, max_length=16)
    derivation_description: str = Field(min_length=1, max_length=2_000)
    answer_text: str = Field(min_length=1, max_length=8_000)


class AnswerExpansionRequest(_FrozenContract):
    schema_version: Literal["ragi-answer-expansion-request.v1"] = (
        "ragi-answer-expansion-request.v1"
    )
    request_id: str = Field(min_length=1, max_length=300)
    predecessor_request_id: str = Field(min_length=1, max_length=300)
    predecessor_answer_digest: str = Field(pattern=_SHA256_PATTERN)
    requested_preference: AnswerDetailPreference
    corpus_generation_id: str = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def _request_is_new(self) -> AnswerExpansionRequest:
        if self.request_id == self.predecessor_request_id:
            raise ValueError("answer expansion must create a new request identity")
        return self


class AnswerExpansionLineage(_FrozenContract):
    schema_version: Literal["ragi-answer-expansion-lineage.v1"] = (
        "ragi-answer-expansion-lineage.v1"
    )
    predecessor_request_id: str = Field(min_length=1, max_length=300)
    predecessor_answer_digest: str = Field(pattern=_SHA256_PATTERN)
    evidence_revalidated: bool
    reused_current_evidence: bool
    additional_retrieval_performed: bool


class ContextBudgetDisposition(StrEnum):
    admitted = "admitted"
    reduced = "reduced"
    rejected = "rejected"


class ContextBudgetDecision(_FrozenContract):
    schema_version: Literal["ragi-context-budget-decision.v1"] = (
        "ragi-context-budget-decision.v1"
    )
    decision_id: str = Field(min_length=1, max_length=300)
    request_id: str = Field(min_length=1, max_length=300)
    disposition: ContextBudgetDisposition
    requested_characters: int = Field(ge=0, le=500_000)
    admitted_characters: int = Field(ge=0, le=500_000)
    maximum_characters: int = Field(ge=0, le=500_000)
    reason_code: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def _decision_is_bounded(self) -> ContextBudgetDecision:
        if self.admitted_characters > self.requested_characters:
            raise ValueError("admitted context cannot exceed requested context")
        if self.admitted_characters > self.maximum_characters:
            raise ValueError("admitted context cannot exceed the policy maximum")
        if self.disposition == ContextBudgetDisposition.admitted and (
            self.admitted_characters != self.requested_characters
        ):
            raise ValueError("an admitted context decision must admit the full request")
        if self.disposition == ContextBudgetDisposition.rejected and self.admitted_characters:
            raise ValueError("a rejected context decision cannot admit content")
        return self


def decide_remote_context_disclosure(
    *,
    request_id: str,
    modes: tuple[AdaptiveContextMode, ...],
    access_scopes: frozenset[str],
    requested_characters: int,
    policy: RemoteContextDisclosurePolicy,
) -> ContextBudgetDecision:
    """Apply profile-owned remote disclosure authority without interpreting text."""

    reason_code = "within_remote_context_policy"
    allowed_scopes = set(policy.allowed_access_scopes)
    if not access_scopes.issubset(allowed_scopes):
        reason_code = "access_scope_not_permitted_for_remote_context"
    elif AdaptiveContextMode.document_complete in modes and not (
        policy.complete_documents_allowed
    ):
        reason_code = "complete_document_remote_disclosure_disabled"
    elif AdaptiveContextMode.section_complete in modes and not (
        policy.complete_sections_allowed
    ):
        reason_code = "complete_section_remote_disclosure_disabled"
    elif AdaptiveContextMode.focused_passages in modes and not (
        policy.focused_passages_allowed
    ):
        reason_code = "focused_passage_remote_disclosure_disabled"
    if reason_code != "within_remote_context_policy":
        return ContextBudgetDecision(
            decision_id=f"context-budget:{canonical_digest([request_id, reason_code])[-24:]}",
            request_id=request_id,
            disposition=ContextBudgetDisposition.rejected,
            requested_characters=requested_characters,
            admitted_characters=0,
            maximum_characters=policy.maximum_remote_context_characters,
            reason_code=reason_code,
        )
    admitted = min(requested_characters, policy.maximum_remote_context_characters)
    return ContextBudgetDecision(
        decision_id=f"context-budget:{canonical_digest([request_id, admitted])[-24:]}",
        request_id=request_id,
        disposition=(
            ContextBudgetDisposition.admitted
            if admitted == requested_characters
            else ContextBudgetDisposition.reduced
        ),
        requested_characters=requested_characters,
        admitted_characters=admitted,
        maximum_characters=policy.maximum_remote_context_characters,
        reason_code=(
            reason_code
            if admitted == requested_characters
            else "reduced_to_remote_context_ceiling"
        ),
    )


__all__ = [
    "ADAPTIVE_ANSWER_DETAIL_POLICY_V1",
    "LONG_FORM_ANSWER_DETAIL_BUNDLE_ID",
    "LONG_FORM_ANSWER_DETAIL_POLICY_V2",
    "LONG_FORM_EXPANDED_POLICY_ID",
    "AdaptiveContextMode",
    "AdaptiveContextScopeProposal",
    "AnswerDetailPolicy",
    "AnswerDetailPolicyBundle",
    "AnswerDetailPreference",
    "AnswerExpansionLineage",
    "AnswerExpansionRequest",
    "ContextBudgetDecision",
    "ContextBudgetDisposition",
    "ContextScopeJoinRecord",
    "DerivedExplanationUnit",
    "LongFormAnswerArchitecture",
    "LongFormArchitectureDiagnostic",
    "LongFormConclusionContract",
    "LongFormDisposition",
    "LongFormMovement",
    "RemoteContextDisclosurePolicy",
    "ResolvedContextScope",
    "SourceScopeEvidenceDossier",
    "SourceScopeWorkItem",
    "StructuralContextEnvelope",
    "answer_detail_requires_long_form_architecture",
    "decide_remote_context_disclosure",
    "stable_join_scope_dossiers",
]
