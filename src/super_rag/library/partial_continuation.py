"""Content-safe partial-answer checkpoints and deterministic exact-repeat selection."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.answer_detail import AnswerDetailPreference
from super_rag.retrieval.contracts import QuestionRequirementPlan, canonical_digest

PARTIAL_CONTINUATION_PROFILE_ID: Literal[
    "ragi-partial-continuation-qualification.v1"
] = "ragi-partial-continuation-qualification.v1"
PARTIAL_CONTINUATION_CANDIDATE_LIMIT = 8
PARTIAL_CONTINUATION_MAXIMUM_LINEAGE_DEPTH = 3


def partial_continuation_discovery_key(
    *,
    question_digest: str,
    requested_answer_detail: AnswerDetailPreference,
    library_namespace_digest: str,
    access_scope_digest: str,
) -> str:
    """Build the content-free exact-repeat lookup identity."""

    return canonical_digest(
        {
            "schema_version": "ragi-partial-continuation-discovery.v1",
            "question_digest": question_digest,
            "requested_answer_detail": requested_answer_detail.value,
            "library_namespace_digest": library_namespace_digest,
            "access_scope_digest": access_scope_digest,
        }
    )


class PartialContinuationRejection(StrEnum):
    no_partial_predecessor = "no_partial_predecessor"
    source_generation_changed = "source_generation_changed"
    answer_detail_changed = "answer_detail_changed"
    access_scope_changed = "access_scope_changed"
    profile_changed = "profile_changed"
    contract_changed = "contract_changed"
    predecessor_corrupt = "predecessor_corrupt"
    lineage_limit_reached = "lineage_limit_reached"
    no_material_progress = "no_material_progress"


class ContinuationEvidenceBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str = Field(min_length=1, max_length=300)
    source_leaf_id: str = Field(min_length=1, max_length=300)
    document_id: str = Field(min_length=1, max_length=300)
    content_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    requirement_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)


class PartialContinuationIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    requested_answer_detail: AnswerDetailPreference
    library_namespace_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    access_scope_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    corpus_generation_id: str = Field(min_length=1, max_length=300)
    corpus_manifest_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    corpus_root_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    application_profile_id: str = Field(min_length=1, max_length=500)
    application_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    retrieval_profile_id: str = Field(min_length=1, max_length=300)
    evidence_lane_profile_id: str = Field(min_length=1, max_length=300)
    semantic_profile_id: str = Field(min_length=1, max_length=300)
    semantic_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    integrated_profile_id: str = Field(min_length=1, max_length=300)
    integrated_profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    answer_contract_version: str = Field(min_length=1, max_length=200)
    answer_contract_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    answer_contract_review_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @property
    def discovery_key(self) -> str:
        return partial_continuation_discovery_key(
            question_digest=self.question_digest,
            requested_answer_detail=self.requested_answer_detail,
            library_namespace_digest=self.library_namespace_digest,
            access_scope_digest=self.access_scope_digest,
        )


class PartialAnswerWorkingCheckpoint(BaseModel):
    """A partial run's reusable, content-safe state; answer prose is deliberately absent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi-partial-working-checkpoint.v1"] = (
        "ragi-partial-working-checkpoint.v1"
    )
    profile_id: Literal["ragi-partial-continuation-qualification.v1"] = (
        PARTIAL_CONTINUATION_PROFILE_ID
    )
    checkpoint_id: str = Field(min_length=1, max_length=300)
    discovery_key: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    predecessor_message_id: str = Field(min_length=1, max_length=300)
    predecessor_request_id: str = Field(min_length=1, max_length=300)
    predecessor_run_id: str = Field(min_length=1, max_length=300)
    predecessor_checkpoint_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    identity: PartialContinuationIdentity
    question_plan: QuestionRequirementPlan
    evidence_bindings: tuple[ContinuationEvidenceBinding, ...] = Field(
        default_factory=tuple, max_length=600
    )
    covered_requirement_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    unresolved_requirement_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    shortfall_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=200)
    corrective_retrieval_count: int = Field(default=0, ge=0, le=3)
    lineage_depth: int = Field(default=1, ge=1, le=PARTIAL_CONTINUATION_MAXIMUM_LINEAGE_DEPTH)
    created_at: str = Field(min_length=1, max_length=100)
    checkpoint_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _checkpoint_is_closed(self) -> PartialAnswerWorkingCheckpoint:
        if self.discovery_key != self.identity.discovery_key:
            raise ValueError("partial checkpoint discovery identity differs")
        if self.question_plan.query_digest != self.identity.question_digest:
            raise ValueError("partial checkpoint plan belongs to another question")
        if self.question_plan.answer_contract_digest != self.identity.answer_contract_digest:
            raise ValueError("partial checkpoint plan contract differs")
        if (
            self.question_plan.answer_contract_review_digest
            != self.identity.answer_contract_review_digest
        ):
            raise ValueError("partial checkpoint plan review differs")
        evidence_ids = [item.evidence_id for item in self.evidence_bindings]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("partial checkpoint contains duplicate evidence")
        requirement_ids = {item.requirement_id for item in self.question_plan.requirements}
        covered = set(self.covered_requirement_ids)
        unresolved = set(self.unresolved_requirement_ids)
        if covered & unresolved or not (covered | unresolved) <= requirement_ids:
            raise ValueError("partial checkpoint requirement coverage is invalid")
        if any(set(item.requirement_ids) - requirement_ids for item in self.evidence_bindings):
            raise ValueError("partial checkpoint evidence binds an unknown requirement")
        payload = self.model_dump(mode="json", exclude={"checkpoint_digest"})
        if self.checkpoint_digest != canonical_digest(payload):
            raise ValueError("partial checkpoint digest differs")
        return self

    @classmethod
    def create(cls, **values: object) -> PartialAnswerWorkingCheckpoint:
        payload = dict(values)
        payload.setdefault("schema_version", "ragi-partial-working-checkpoint.v1")
        payload.setdefault("profile_id", PARTIAL_CONTINUATION_PROFILE_ID)
        prototype = cls.model_construct(
            **payload,  # type: ignore[arg-type]
            checkpoint_digest="sha256:" + "0" * 64,
        )
        normalized = prototype.model_dump(mode="json", exclude={"checkpoint_digest"})
        normalized["checkpoint_digest"] = canonical_digest(normalized)
        return cls.model_validate(normalized)


class PartialContinuationDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    checkpoint_id: str
    accepted: bool
    reason: PartialContinuationRejection | None = None
    retained_evidence_count: int = Field(ge=0)
    retained_covered_requirement_count: int = Field(ge=0, le=8)


class PartialContinuationSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    selected: PartialAnswerWorkingCheckpoint | None = None
    decisions: tuple[PartialContinuationDecision, ...]


def select_partial_continuation(
    *,
    candidates: tuple[PartialAnswerWorkingCheckpoint, ...],
    current_identity: PartialContinuationIdentity,
    current_evidence_by_id: dict[str, ContinuationEvidenceBinding],
) -> PartialContinuationSelection:
    """Authenticate at most eight candidates and select by retained supported coverage."""

    decisions: list[PartialContinuationDecision] = []
    accepted: list[tuple[PartialAnswerWorkingCheckpoint, int, int]] = []
    for candidate in candidates[:PARTIAL_CONTINUATION_CANDIDATE_LIMIT]:
        reason = _qualification_rejection(candidate, current_identity)
        retained = tuple(
            binding
            for binding in candidate.evidence_bindings
            if current_evidence_by_id.get(binding.evidence_id) == binding
        )
        retained_requirement_ids = {
            requirement_id for item in retained for requirement_id in item.requirement_ids
        }
        retained_covered = len(
            retained_requirement_ids & set(candidate.covered_requirement_ids)
        )
        if reason is None and candidate.evidence_bindings and not retained:
            reason = PartialContinuationRejection.source_generation_changed
        decisions.append(
            PartialContinuationDecision(
                checkpoint_id=candidate.checkpoint_id,
                accepted=reason is None,
                reason=reason,
                retained_evidence_count=len(retained),
                retained_covered_requirement_count=retained_covered,
            )
        )
        if reason is None:
            accepted.append((candidate, retained_covered, len(retained)))
    if not accepted:
        return PartialContinuationSelection(selected=None, decisions=tuple(decisions))
    accepted.sort(
        key=lambda item: (
            item[1],
            item[2],
            -len(item[0].unresolved_requirement_ids),
            item[0].created_at,
            item[0].checkpoint_id,
        ),
        reverse=True,
    )
    return PartialContinuationSelection(selected=accepted[0][0], decisions=tuple(decisions))


def _qualification_rejection(
    checkpoint: PartialAnswerWorkingCheckpoint,
    current: PartialContinuationIdentity,
) -> PartialContinuationRejection | None:
    prior = checkpoint.identity
    if checkpoint.lineage_depth >= PARTIAL_CONTINUATION_MAXIMUM_LINEAGE_DEPTH:
        return PartialContinuationRejection.lineage_limit_reached
    if prior.requested_answer_detail != current.requested_answer_detail:
        return PartialContinuationRejection.answer_detail_changed
    if (
        prior.library_namespace_digest != current.library_namespace_digest
        or prior.access_scope_digest != current.access_scope_digest
    ):
        return PartialContinuationRejection.access_scope_changed
    if (
        prior.corpus_generation_id != current.corpus_generation_id
        or prior.corpus_manifest_digest != current.corpus_manifest_digest
        or prior.corpus_root_digest != current.corpus_root_digest
    ):
        return PartialContinuationRejection.source_generation_changed
    if (
        prior.application_profile_id != current.application_profile_id
        or prior.application_profile_digest != current.application_profile_digest
        or prior.retrieval_profile_id != current.retrieval_profile_id
        or prior.evidence_lane_profile_id != current.evidence_lane_profile_id
        or prior.semantic_profile_id != current.semantic_profile_id
        or prior.semantic_profile_digest != current.semantic_profile_digest
        or prior.integrated_profile_id != current.integrated_profile_id
        or prior.integrated_profile_digest != current.integrated_profile_digest
    ):
        return PartialContinuationRejection.profile_changed
    if (
        prior.answer_contract_version != current.answer_contract_version
        or prior.answer_contract_digest != current.answer_contract_digest
        or prior.answer_contract_review_digest != current.answer_contract_review_digest
    ):
        return PartialContinuationRejection.contract_changed
    return None


__all__ = [
    "PARTIAL_CONTINUATION_CANDIDATE_LIMIT",
    "PARTIAL_CONTINUATION_MAXIMUM_LINEAGE_DEPTH",
    "PARTIAL_CONTINUATION_PROFILE_ID",
    "ContinuationEvidenceBinding",
    "PartialAnswerWorkingCheckpoint",
    "PartialContinuationDecision",
    "PartialContinuationIdentity",
    "PartialContinuationRejection",
    "PartialContinuationSelection",
    "partial_continuation_discovery_key",
    "select_partial_continuation",
]
