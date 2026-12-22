"""Fail-closed effort profiles over the same atomic-claim answer path."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import RetrievalLane
from super_rag.retrieval.direct_scientific_answers import modes as direct_modes
from super_rag.retrieval.passage_order import Presentation
from super_rag.runtime.budget import RequestBudget


class EffortMode(StrEnum):
    fast = "fast"
    standard = "standard"
    thorough = "thorough"


ChatEffort = Literal[EffortMode.standard, EffortMode.thorough]
PassageSearchSkip = Literal["settings_unavailable", "no_model", "no_fresh_search"]


class ChatStudyOptions(BaseModel):
    """Local development choices. No request field can opt into an experiment."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    associative_mode: Literal["off", "fixed", "search", "activation"] = Field(
        default="off", exclude_if=lambda value: value == "off",
    )

    answer_verification: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)

    evidence_context: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)

    scientific_synthesis: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)

    direct_answer: direct_modes.Method = Field(
        default="off", exclude_if=lambda value: value == "off",
    )
    # For a controlled first draft only. Digests can narrow the authenticated
    # selection, never add a new source or supply text.
    direct_order: tuple[Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")], ...] = Field(
        default=(), max_length=64, exclude_if=lambda value: not value,
    )

    @model_validator(mode="after")
    def _context_requires_verified_retrieval(self) -> ChatStudyOptions:
        if self.direct_order and (
            self.direct_answer != "capture" or len(set(self.direct_order)) != len(self.direct_order)
        ):
            raise ValueError("a matched subset requires a distinct, unpublished first reading")
        if self.direct_answer != "off" and (
            not self.answer_verification or self.associative_evidence or self.evidence_context
            or self.scientific_synthesis or self.passage_order != "identifier"
            or self.surrounding_prose or self.focused_review_correction
        ):
            raise ValueError("direct answers require isolated ordinary retrieval")
        if self.scientific_synthesis and (not self.evidence_context or self.associative_mode == "fixed"):
            raise ValueError("scientific synthesis requires the registered evidence method")
        if self.evidence_context and (
            not self.answer_verification or (self.associative_evidence and not self.scientific_synthesis)
            or self.passage_order != "identifier" or self.surrounding_prose
            or self.focused_review_correction
        ):
            raise ValueError("evidence context requires verified ordinary retrieval")
        return self

    @property
    def isolated_study(self) -> bool:
        return self.associative_evidence or self.answer_verification

    def study_digest(self) -> str | None:
        if self.direct_answer != "off":
            from super_rag.retrieval.direct_scientific_answers.writer import (
                contract_digest as direct_digest,
            )

            return direct_digest(self.direct_answer, self.direct_order)
        if self.scientific_synthesis:
            from super_rag.retrieval.scientific_synthesis.policy import (
                contract_digest as synthesis_digest,
            )

            return synthesis_digest(self.associative_mode)
        if self.evidence_context:
            from super_rag.retrieval.evidence_context.policy import (
                contract_digest as context_digest,
            )

            return context_digest()
        if self.answer_verification:
            from super_rag.retrieval.answer_verification.review import (
                contract_digest as review_digest,
            )

            return review_digest(self.associative_mode)
        if self.associative_evidence:
            from super_rag.retrieval.associative_evidence.policy import contract_digest

            return contract_digest()
        return None

    @property
    def associative_evidence(self) -> bool:
        return self.associative_mode != "off"

    passage_order: Presentation = Field(default="identifier", exclude_if=lambda v: v == "identifier")
    surrounding_prose: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    focused_review_correction: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)


class ChatExecutionPolicy(ChatStudyOptions):
    """A question's actual Chat limits, frozen before the worker starts."""

    full_text_chat: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    # Missing on historical questions and when the preference could not be read.
    additional_scientific_review: bool | None = Field(
        default=None, strict=True, exclude_if=lambda value: value is None,
    )
    evidence_policy_digest: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$", exclude_if=lambda value: value is None,
    )
    evidence_reader_digest: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$", exclude_if=lambda value: value is None,
    )
    semantic_wall_seconds: int | None = Field(
        default=None, strict=True, ge=60, le=3_600, exclude_if=lambda value: value is None,
    )
    passage_informed_search: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value,
    )
    passage_search_skipped: PassageSearchSkip | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    requested_effort: ChatEffort
    effective_effort: ChatEffort
    policy_version: Literal["ragi-chat-effort.v1"] = "ragi-chat-effort.v1"
    evidence_lane_profile_id: str = Field(min_length=1, max_length=200)
    budget: RequestBudget
    retrieval_depth: int = Field(ge=1, le=20)
    retrieval_profile_id: str | None = None
    retrieval_profile_digest: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    configured_search_methods: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _pin_question_reader(self) -> ChatExecutionPolicy:
        if self.additional_scientific_review is not None and not self.full_text_chat:
            raise ValueError("additional scientific review requires full-text Chat")
        if self.full_text_chat and self.direct_answer != "primary":
            raise ValueError("main Chat requires direct full-text review")
        if self.isolated_study != (self.evidence_reader_digest is not None) or (
            self.isolated_study != (self.evidence_policy_digest is not None)
        ):
            raise ValueError("the evidence reader must be pinned exactly when in use")
        if (self.evidence_context or self.direct_answer != "off") and (
            self.passage_informed_search or self.evidence_policy_digest != self.study_digest()
        ):
            raise ValueError("the evidence context policy changed")
        return self


def chat_execution_policy(
    *, effort: ChatEffort, base_budget: RequestBudget, retrieval_depth: int,
    semantic_wall_seconds: int | None = None, passage_informed_search: bool = False,
    passage_search_skipped: PassageSearchSkip | None = None,
    study: ChatStudyOptions | None = None, evidence_reader_digest: str | None = None,
    full_text_chat: bool = False, additional_scientific_review: bool | None = None,
    evidence_lane_profile_id: str, retrieval_profile_id: str | None = None,
    retrieval_profile_digest: str | None = None, configured_search_methods: tuple[str, ...] = (),
) -> ChatExecutionPolicy:
    """Give Thorough more reading and corrective search within the configured time and reserve."""
    if effort == EffortMode.thorough:
        base_budget = base_budget.model_copy(update={
            "max_retrieval_rounds": max(4, base_budget.max_retrieval_rounds),
        })
        retrieval_depth = min(20, retrieval_depth + 4)
    if full_text_chat and semantic_wall_seconds is not None:
        # The source preparation allowance must accommodate the selected Chat time.
        base_budget = base_budget.model_copy(update={
            "total_ms": max(base_budget.total_ms, semantic_wall_seconds * 1000),
        })
    evidence_policy_digest = study.study_digest() if study else None
    return ChatExecutionPolicy(
        full_text_chat=full_text_chat, additional_scientific_review=additional_scientific_review,
        answer_verification=bool(study and study.answer_verification),
        evidence_context=bool(study and study.evidence_context),
        scientific_synthesis=bool(study and study.scientific_synthesis),
        direct_answer=study.direct_answer if study else "off",
        direct_order=study.direct_order if study else (),
        associative_mode=study.associative_mode if study else "off",
        evidence_policy_digest=evidence_policy_digest,
        evidence_reader_digest=evidence_reader_digest,
        passage_order=study.passage_order if study else "identifier",
        surrounding_prose=study.surrounding_prose if study else False,
        focused_review_correction=study.focused_review_correction if study else False,
        semantic_wall_seconds=semantic_wall_seconds,
        requested_effort=effort, effective_effort=effort,
        evidence_lane_profile_id=evidence_lane_profile_id,
        budget=base_budget, retrieval_depth=20 if passage_informed_search else retrieval_depth,
        passage_informed_search=passage_informed_search, passage_search_skipped=passage_search_skipped,
        retrieval_profile_id=retrieval_profile_id,
        retrieval_profile_digest=retrieval_profile_digest,
        configured_search_methods=configured_search_methods,
    )


class QuestionClass(StrEnum):
    direct_fact = "direct_fact"
    exact_identifier = "exact_identifier"
    numeric_threshold = "numeric_threshold"
    comparison = "comparison"
    multi_hop = "multi_hop"
    reasoning_intensive = "reasoning_intensive"
    relational = "relational"
    visual = "visual"
    table = "table"
    unknown = "unknown"


class BudgetFailureAction(StrEnum):
    escalate = "escalate"
    return_limitation = "return_limitation"


class EffortProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: EffortMode
    budget: RequestBudget
    enabled_lanes: frozenset[RetrievalLane]
    atomic_claims_required: bool = True
    answer_audit_required: bool = True
    disclosure_required: bool = True
    profile_version: str = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def _all_effort_modes_keep_hard_gates(self) -> EffortProfile:
        if not (
            self.atomic_claims_required and self.answer_audit_required and self.disclosure_required
        ):
            raise ValueError("every effort profile requires claims, answer audit, and disclosure")
        if RetrievalLane.lexical not in self.enabled_lanes:
            raise ValueError("every effort profile retains the lexical baseline lane")
        return self


class RoutePromotionPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    profiles: dict[EffortMode, EffortProfile]
    automatic_thorough_classes: frozenset[QuestionClass] = frozenset(
        {
            QuestionClass.multi_hop,
            QuestionClass.reasoning_intensive,
            QuestionClass.relational,
        }
    )
    fast_limitation_classes: frozenset[QuestionClass] = frozenset(
        {QuestionClass.visual, QuestionClass.table, QuestionClass.comparison}
    )
    budget_failure_action: BudgetFailureAction = BudgetFailureAction.return_limitation
    policy_version: str = Field(default="route-promotion.v1", min_length=1)

    @model_validator(mode="after")
    def _all_profiles_exist(self) -> RoutePromotionPolicy:
        if set(self.profiles) != set(EffortMode):
            raise ValueError("route policy requires fast, standard, and thorough profiles")
        if any(mode != profile.mode for mode, profile in self.profiles.items()):
            raise ValueError("route policy profile keys must match their effort modes")
        return self


class EffortSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requested_mode: EffortMode
    selected_mode: EffortMode
    question_classes: tuple[QuestionClass, ...]
    auto_escalated: bool
    limitation_required: bool
    reasons: tuple[str, ...]
    profile: EffortProfile


def reference_route_policy() -> RoutePromotionPolicy:
    return RoutePromotionPolicy(
        profiles={
            EffortMode.fast: EffortProfile(
                mode=EffortMode.fast,
                budget=RequestBudget(
                    total_ms=10_000,
                    synthesis_reserve_ms=3_000,
                    max_retrieval_rounds=1,
                    retrieval_concurrency=2,
                ),
                enabled_lanes=frozenset({RetrievalLane.lexical, RetrievalLane.dense}),
                profile_version="effort-fast.v1",
            ),
            EffortMode.standard: EffortProfile(
                mode=EffortMode.standard,
                budget=RequestBudget(),
                enabled_lanes=frozenset(
                    {
                        RetrievalLane.lexical,
                        RetrievalLane.dense,
                        RetrievalLane.graph,
                        RetrievalLane.table,
                        RetrievalLane.visual,
                    }
                ),
                profile_version="effort-standard.v1",
            ),
            EffortMode.thorough: EffortProfile(
                mode=EffortMode.thorough,
                budget=RequestBudget(
                    total_ms=90_000,
                    synthesis_reserve_ms=15_000,
                    max_retrieval_rounds=4,
                    retrieval_concurrency=4,
                ),
                enabled_lanes=frozenset(RetrievalLane),
                profile_version="effort-thorough.v1",
            ),
        }
    )


def select_effort_profile(
    *,
    requested_mode: EffortMode,
    question_classes: tuple[QuestionClass, ...],
    policy: RoutePromotionPolicy,
) -> EffortSelection:
    if not question_classes:
        raise ValueError("effort selection requires at least one question class")
    classes = frozenset(question_classes)
    selected = requested_mode
    auto_escalated = False
    limitation = False
    reasons: list[str] = []
    if classes & policy.automatic_thorough_classes and requested_mode != EffortMode.thorough:
        selected = EffortMode.thorough
        auto_escalated = True
        reasons.append("complex_question_auto_escalated_to_thorough")
    elif requested_mode == EffortMode.fast and classes & policy.fast_limitation_classes:
        if policy.budget_failure_action == BudgetFailureAction.escalate:
            selected = EffortMode.standard
            auto_escalated = True
            reasons.append("fast_budget_incompatible_auto_escalated_to_standard")
        else:
            limitation = True
            reasons.append("fast_budget_cannot_safely_cover_question_class")
    else:
        reasons.append("requested_effort_profile_is_compatible")
    return EffortSelection(
        requested_mode=requested_mode,
        selected_mode=selected,
        question_classes=question_classes,
        auto_escalated=auto_escalated,
        limitation_required=limitation,
        reasons=tuple(reasons),
        profile=policy.profiles[selected],
    )


__all__ = [
    "BudgetFailureAction",
    "EffortMode",
    "EffortProfile",
    "EffortSelection",
    "QuestionClass",
    "RoutePromotionPolicy",
    "reference_route_policy",
    "select_effort_profile",
]
