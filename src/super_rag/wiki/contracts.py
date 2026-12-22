"""Strict contracts for verified wiki revisions, generations, and reuse."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval import linked_answer
from super_rag.retrieval.answer_detail import LONG_FORM_EXPANDED_POLICY_ID
from super_rag.retrieval.contracts.base import (
    SHA256_PATTERN,
    CanonicalContract,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.contracts.requirements import QuestionRequirementPlan

ANSWER_SEMANTICS_COMPATIBILITY_SCHEMA_VERSION: Final[
    Literal["ragi-answer-semantics-compatibility.v1"]
] = (
    "ragi-answer-semantics-compatibility.v1"
)
ANSWER_SEMANTICS_COMPATIBILITY_POLICY_VERSION: Final[
    Literal["wiki-answer-semantics-compatibility.v1"]
] = (
    "wiki-answer-semantics-compatibility.v1"
)
ANSWER_CONTRACT_SEMANTICS_POLICY_VERSION = "ragi-answer-contract-semantics.v1"
FACTUAL_SUPPORT_POLICY_VERSION = "ragi-factual-support.v2"
VERIFIED_ANSWER_RELEASE_POLICY_VERSION = "ragi-verified-answer-release.v1"
CITATION_ASSURANCE_POLICY_VERSION = "ragi-citation-assurance.v1"
SOURCE_GROUNDED_ANSWER_STANDARD_VERSION = "ragi-source-grounded-answer-standard.v1"
WIKI_GENERATION_POLICY_VERSION = "wiki-generation.v2"
WIKI_STORAGE_GENERATION: Final[Literal["wiki-storage.v2"]] = "wiki-storage.v2"
EXACT_MEMORY_AUDIT_VERSION: Final[Literal["wiki-exact-memory-audit.v2"]] = (
    "wiki-exact-memory-audit.v2"
)
EXACT_ANSWER_CANDIDATE_POLICY_VERSION: Final[
    Literal["wiki-exact-answer-candidate.v1"]
] = "wiki-exact-answer-candidate.v1"


class ExactAnswerCandidateOutcome(StrEnum):
    candidate_found = "candidate_found"
    not_eligible = "not_eligible"
    cancelled = "cancelled"


class ExactAnswerCandidateReason(StrEnum):
    candidate_found = "candidate_found"
    no_active_wiki = "no_active_wiki"
    no_candidate = "no_candidate"
    shortcut_disabled = "shortcut_disabled"
    cancelled = "cancelled"
    identity_missing = "identity_missing"
    logical_body_changed = "logical_body_changed"
    answer_shape_changed = "answer_shape_changed"
    answer_detail_changed = "answer_detail_changed"
    answer_detail_policy_changed = "answer_detail_policy_changed"
    answer_contract_policy_changed = "answer_contract_policy_changed"
    factual_support_policy_changed = "factual_support_policy_changed"
    release_policy_changed = "release_policy_changed"
    citation_assurance_policy_changed = "citation_assurance_policy_changed"
    semantic_standard_changed = "semantic_standard_changed"


class ExactAnswerCandidateDecision(BaseModel):
    """Content-safe result of the cheap lookup that precedes full reuse authorization."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi-exact-answer-candidate-decision.v1"] = (
        "ragi-exact-answer-candidate-decision.v1"
    )
    policy_version: Literal["wiki-exact-answer-candidate.v1"] = (
        EXACT_ANSWER_CANDIDATE_POLICY_VERSION
    )
    outcome: ExactAnswerCandidateOutcome
    reason_code: ExactAnswerCandidateReason
    normalized_query_digest: str = Field(pattern=SHA256_PATTERN)
    requested_answer_detail: Literal["brief", "standard", "expanded"]
    logical_body_id: str = Field(min_length=1, max_length=300)
    compatibility_identity_digest: str = Field(pattern=SHA256_PATTERN)
    candidate_revision_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=300,
        exclude_if=lambda value: value is None,
    )
    inspected_revision_count: int = Field(ge=0, le=1_000_000)
    decision_digest: str = Field(pattern=SHA256_PATTERN)

    @classmethod
    def create(cls, **values: object) -> ExactAnswerCandidateDecision:
        payload = {
            "schema_version": "ragi-exact-answer-candidate-decision.v1",
            "policy_version": EXACT_ANSWER_CANDIDATE_POLICY_VERSION,
            **values,
        }
        payload.pop("decision_digest", None)
        if payload.get("candidate_revision_id") is None:
            payload.pop("candidate_revision_id", None)
        return cls.model_validate({**payload, "decision_digest": canonical_digest(payload)})

    @model_validator(mode="after")
    def _decision_is_closed(self) -> ExactAnswerCandidateDecision:
        payload = self.model_dump(mode="json", exclude={"decision_digest"})
        if self.decision_digest != canonical_digest(payload):
            raise ValueError("exact-answer candidate decision digest differs")
        found = self.outcome == ExactAnswerCandidateOutcome.candidate_found
        if found != (self.reason_code == ExactAnswerCandidateReason.candidate_found):
            raise ValueError("exact-answer candidate outcome and reason differ")
        if found != (self.candidate_revision_id is not None):
            raise ValueError("only a found exact-answer candidate identifies a revision")
        cancelled = self.outcome == ExactAnswerCandidateOutcome.cancelled
        if cancelled != (self.reason_code == ExactAnswerCandidateReason.cancelled):
            raise ValueError("exact-answer cancellation outcome and reason differ")
        return self


class AnswerSemanticsCompatibilityReason(StrEnum):
    compatible = "compatible"
    identity_missing = "identity_missing"
    unsupported_version = "unsupported_version"
    logical_body_changed = "logical_body_changed"
    answer_shape_changed = "answer_shape_changed"
    answer_detail_changed = "answer_detail_changed"
    answer_detail_policy_changed = "answer_detail_policy_changed"
    answer_contract_policy_changed = "answer_contract_policy_changed"
    factual_support_policy_changed = "factual_support_policy_changed"
    release_policy_changed = "release_policy_changed"
    citation_assurance_policy_changed = "citation_assurance_policy_changed"
    semantic_standard_changed = "semantic_standard_changed"


class AnswerSemanticsCompatibilityIdentity(BaseModel):
    """Stable answer-meaning identity that excludes sampled and operational state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi-answer-semantics-compatibility.v1"] = (
        ANSWER_SEMANTICS_COMPATIBILITY_SCHEMA_VERSION
    )
    policy_version: Literal["wiki-answer-semantics-compatibility.v1"] = (
        ANSWER_SEMANTICS_COMPATIBILITY_POLICY_VERSION
    )
    logical_body_id: str = Field(min_length=1, max_length=300)
    effective_answer_shape: str = Field(min_length=1, max_length=500)
    effective_answer_detail: Literal["brief", "standard", "expanded"]
    answer_detail_policy_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        exclude_if=lambda value: value is None,
    )
    answer_contract_policy_version: str = Field(min_length=1, max_length=300)
    factual_support_policy_version: str = Field(min_length=1, max_length=300)
    release_policy_version: str = Field(min_length=1, max_length=300)
    citation_assurance_policy_version: str = Field(min_length=1, max_length=300)
    semantic_standard_version: str = Field(min_length=1, max_length=300)
    identity_digest: str = Field(pattern=SHA256_PATTERN)

    @classmethod
    def create(cls, **values: object) -> AnswerSemanticsCompatibilityIdentity:
        payload = {
            "schema_version": ANSWER_SEMANTICS_COMPATIBILITY_SCHEMA_VERSION,
            "policy_version": ANSWER_SEMANTICS_COMPATIBILITY_POLICY_VERSION,
            **values,
        }
        payload.pop("identity_digest", None)
        if payload.get("answer_detail_policy_id") is None:
            payload.pop("answer_detail_policy_id", None)
        return cls.model_validate(
            {**payload, "identity_digest": canonical_digest(payload)}
        )

    @model_validator(mode="after")
    def _digest_is_canonical(self) -> AnswerSemanticsCompatibilityIdentity:
        payload = self.model_dump(mode="json", exclude={"identity_digest"})
        if self.identity_digest != canonical_digest(payload):
            raise ValueError("answer semantics compatibility digest differs")
        return self

    def compare(
        self,
        current: AnswerSemanticsCompatibilityIdentity,
    ) -> tuple[AnswerSemanticsCompatibilityReason, ...]:
        comparisons = (
            (
                self.logical_body_id,
                current.logical_body_id,
                AnswerSemanticsCompatibilityReason.logical_body_changed,
            ),
            (
                self.effective_answer_shape,
                current.effective_answer_shape,
                AnswerSemanticsCompatibilityReason.answer_shape_changed,
            ),
            (
                self.effective_answer_detail,
                current.effective_answer_detail,
                AnswerSemanticsCompatibilityReason.answer_detail_changed,
            ),
            (
                self.answer_detail_policy_id,
                current.answer_detail_policy_id,
                AnswerSemanticsCompatibilityReason.answer_detail_policy_changed,
            ),
            (
                self.answer_contract_policy_version,
                current.answer_contract_policy_version,
                AnswerSemanticsCompatibilityReason.answer_contract_policy_changed,
            ),
            (
                self.factual_support_policy_version,
                current.factual_support_policy_version,
                AnswerSemanticsCompatibilityReason.factual_support_policy_changed,
            ),
            (
                self.release_policy_version,
                current.release_policy_version,
                AnswerSemanticsCompatibilityReason.release_policy_changed,
            ),
            (
                self.citation_assurance_policy_version,
                current.citation_assurance_policy_version,
                AnswerSemanticsCompatibilityReason.citation_assurance_policy_changed,
            ),
            (
                self.semantic_standard_version,
                current.semantic_standard_version,
                AnswerSemanticsCompatibilityReason.semantic_standard_changed,
            ),
        )
        reasons = tuple(reason for stored, active, reason in comparisons if stored != active)
        return reasons or (AnswerSemanticsCompatibilityReason.compatible,)


class ExactMemoryAudit(BaseModel):
    """Deterministic proof that an immutable verified answer remains reusable."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    revision_id: str = Field(min_length=1, max_length=300)
    evidence_ids: tuple[str, ...]
    reasons: tuple[str, ...]
    stored_answer_semantics_digest: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
    )
    current_answer_semantics_digest: str = Field(pattern=SHA256_PATTERN)
    auditor_version: Literal["wiki-exact-memory-audit.v2"] = EXACT_MEMORY_AUDIT_VERSION

    @model_validator(mode="after")
    def _outcome_matches_reasons(self) -> ExactMemoryAudit:
        if self.passed and self.reasons:
            raise ValueError("passing exact-memory audit cannot carry rejection reasons")
        if not self.passed and not self.reasons:
            raise ValueError("failed exact-memory audit requires a rejection reason")
        if self.passed and self.stored_answer_semantics_digest is None:
            raise ValueError("passing exact-memory audit requires the stored identity")
        return self


def answer_release_policy(*, linked_answer_review: bool) -> str:
    return linked_answer.RELEASE_POLICY if linked_answer_review else VERIFIED_ANSWER_RELEASE_POLICY_VERSION


def current_answer_semantics_compatibility(
    *,
    logical_body_id: str,
    effective_answer_shape: str,
    effective_answer_detail: Literal["brief", "standard", "expanded"],
    answer_detail_policy_id: str | None = None,
    linked_answer_review: bool = False,
) -> AnswerSemanticsCompatibilityIdentity:
    """Build the current stable answer-meaning identity from explicit policy versions."""

    compatibility_policy_id = (
        answer_detail_policy_id
        if answer_detail_policy_id == LONG_FORM_EXPANDED_POLICY_ID
        else None
    )
    return AnswerSemanticsCompatibilityIdentity.create(
        logical_body_id=logical_body_id,
        effective_answer_shape=effective_answer_shape,
        effective_answer_detail=effective_answer_detail,
        answer_detail_policy_id=compatibility_policy_id,
        answer_contract_policy_version=ANSWER_CONTRACT_SEMANTICS_POLICY_VERSION,
        factual_support_policy_version=FACTUAL_SUPPORT_POLICY_VERSION,
        release_policy_version=answer_release_policy(linked_answer_review=linked_answer_review),
        citation_assurance_policy_version=CITATION_ASSURANCE_POLICY_VERSION,
        semantic_standard_version=SOURCE_GROUNDED_ANSWER_STANDARD_VERSION,
    )


class WikiRevisionStatus(StrEnum):
    active = "active"
    superseded = "superseded"
    withdrawn = "withdrawn"
    expired = "expired"
    quarantined = "quarantined"


class WikiAdmissionStatus(StrEnum):
    accepted = "accepted"
    rejected = "rejected"


class WikiFreshnessStatus(StrEnum):
    current = "current"
    source_changed = "source_changed"
    expired = "expired"
    withdrawn = "withdrawn"
    access_incompatible = "access_incompatible"
    superseded = "superseded"
    conflicting = "conflicting"


class WikiReuseOutcome(StrEnum):
    direct_reuse = "direct_reuse"
    augment_rag = "augment_rag"
    hint_only = "hint_only"
    ignore = "ignore"


class WikiClaimBinding(CanonicalContract):
    claim_id: str = Field(min_length=1, max_length=300)
    claim_text: str = Field(min_length=1, max_length=20_000)
    evidence_ids: list[str] = Field(min_length=1, max_length=500)
    source_leaf_ids: list[str] = Field(min_length=1, max_length=500)
    source_content_digests: dict[str, str] = Field(min_length=1, max_length=500)
    verifier_versions: list[str] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def _claim_sources_are_closed(self) -> WikiClaimBinding:
        if set(self.source_leaf_ids) != set(self.source_content_digests):
            raise ValueError("wiki claim hashes must cover every source leaf exactly")
        if not set(self.evidence_ids).issubset(self.source_leaf_ids):
            raise ValueError("wiki claim evidence must resolve to its source leaves")
        if any(not digest.startswith("sha256:") or len(digest) != 71 for digest in self.source_content_digests.values()):
            raise ValueError("wiki claim source hashes must be SHA-256 identities")
        return self


class WikiCitationBinding(CanonicalContract):
    evidence_id: str = Field(min_length=1, max_length=300)
    source_leaf_id: str = Field(min_length=1, max_length=300)
    document_id: str = Field(min_length=1, max_length=300)
    citation_label: str = Field(min_length=1, max_length=2_000)
    source_content_digest: str = Field(pattern=SHA256_PATTERN)


class WikiAnswerUnitBinding(CanonicalContract):
    """Clean verified answer unit and its ordered evidence identities."""

    unit_index: int = Field(ge=0, le=99)
    unit_text: str = Field(min_length=1, max_length=8_000)
    unit_digest: str = Field(pattern=SHA256_PATTERN)
    evidence_ids: list[str] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _unit_is_closed(self) -> WikiAnswerUnitBinding:
        if text_digest(self.unit_text) != self.unit_digest:
            raise ValueError("wiki answer unit text digest differs")
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("wiki answer unit repeats evidence")
        return self


class WikiKnowledgeBodyComponentRoots(CanonicalContract):
    corpus: str = Field(pattern=SHA256_PATTERN)
    sources: str = Field(pattern=SHA256_PATTERN)
    retrieval_artifacts: str = Field(pattern=SHA256_PATTERN)
    wiki: str = Field(pattern=SHA256_PATTERN)
    question_graph: str = Field(pattern=SHA256_PATTERN)
    sealed_provenance: str = Field(pattern=SHA256_PATTERN)


class WikiKnowledgeBodyProvenance(CanonicalContract):
    body_id: str = Field(pattern=r"^knowledge-body:[0-9a-f]{32}$")
    working_instance_id: str = Field(pattern=r"^knowledge-body-instance:[0-9a-f]{32}$")
    base_saved_body_version_id: str | None = Field(
        default=None,
        pattern=r"^knowledge-body-version:[0-9a-f]{32}$",
    )
    parent_version_id: str | None = Field(
        default=None,
        pattern=r"^knowledge-body-version:[0-9a-f]{32}$",
    )
    active_epoch: int = Field(ge=1)
    mutation_sequence: int = Field(ge=0)
    component_roots: WikiKnowledgeBodyComponentRoots


class WikiSealedAuditRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi-wiki-sealed-audit.v1"] = "ragi-wiki-sealed-audit.v1"
    revision_id: str = Field(min_length=1, max_length=300)
    audit_report_id: str = Field(min_length=1, max_length=300)
    originating_request_id: str = Field(min_length=1, max_length=300)
    corpus_generation_id: str = Field(min_length=1, max_length=300)
    corpus_manifest_digest: str = Field(pattern=SHA256_PATTERN)
    disclosure_decision_id: str = Field(min_length=1, max_length=300)
    citation_bindings: list[WikiCitationBinding] = Field(min_length=1, max_length=1_000)
    knowledge_body_provenance: WikiKnowledgeBodyProvenance | None = None


class WikiRevision(CanonicalContract):
    revision_id: str = Field(min_length=1, max_length=300)
    entry_id: str = Field(min_length=1, max_length=300)
    title: str = Field(min_length=1, max_length=500)
    aliases: list[str] = Field(default_factory=list, max_length=100)
    answer_text: str = Field(min_length=1, max_length=100_000)
    normalized_query: str = Field(min_length=1, max_length=20_000)
    query_digest: str = Field(pattern=SHA256_PATTERN)
    answer_shape: str = Field(min_length=1, max_length=500)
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
    semantic_pipeline_profile_id: str | None = Field(
        default=None,
        max_length=300,
        exclude_if=lambda value: value is None,
    )
    semantic_pipeline_profile_digest: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
        exclude_if=lambda value: value is None,
    )
    integrated_profile_digest: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
        exclude_if=lambda value: value is None,
    )
    answer_contract_planner_prompt_version: str | None = Field(
        default=None,
        max_length=300,
        exclude_if=lambda value: value is None,
    )
    question_requirement_plan: QuestionRequirementPlan | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    answer_semantics_compatibility: AnswerSemanticsCompatibilityIdentity | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    claim_bindings: list[WikiClaimBinding] = Field(default_factory=list, max_length=500)
    citation_bindings: list[WikiCitationBinding] = Field(default_factory=list, max_length=1_000)
    answer_unit_bindings: list[WikiAnswerUnitBinding] = Field(
        default_factory=list,
        max_length=100,
    )
    limitations: list[str] = Field(default_factory=list, max_length=500)
    conflicts: list[str] = Field(default_factory=list, max_length=500)
    originating_request_id: str = Field(min_length=1, max_length=300)
    answer_binding_id: str = Field(min_length=1, max_length=300)
    corpus_generation_id: str = Field(min_length=1, max_length=200)
    corpus_manifest_digest: str = Field(pattern=SHA256_PATTERN)
    access_scope: list[str] = Field(min_length=1, max_length=100)
    tenant_scope: str = Field(min_length=1, max_length=300)
    verified_at: str = Field(min_length=1, max_length=100)
    expires_at: str = Field(min_length=1, max_length=100)
    audit_report_id: str = Field(min_length=1, max_length=300)
    disclosure_decision_id: str = Field(min_length=1, max_length=300)
    sealed_audit_relative_path: str | None = Field(default=None, max_length=1_000)
    knowledge_body_provenance: WikiKnowledgeBodyProvenance | None = None
    status: WikiRevisionStatus = WikiRevisionStatus.active
    legal_deletion: bool = False
    supersedes_revision_id: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _revision_bindings_are_closed(self) -> WikiRevision:
        if self.sealed_audit_relative_path is not None:
            path = self.sealed_audit_relative_path
            if (
                not path.startswith("sealed-audit/question-records/")
                or not path.endswith(".json")
                or ".." in path.split("/")
                or "\\" in path
            ):
                raise ValueError("wiki sealed-audit path must be confined")
        if (
            self.knowledge_body_provenance is not None
            and self.answer_semantics_compatibility is not None
            and self.knowledge_body_provenance.body_id
            != self.answer_semantics_compatibility.logical_body_id
        ):
            raise ValueError("wiki body provenance differs from semantic compatibility")
        if self.status == WikiRevisionStatus.active and not (
            self.claim_bindings and self.citation_bindings
        ):
            raise ValueError("active wiki revisions require claim and citation bindings")
        if self.legal_deletion and (
            self.status != WikiRevisionStatus.withdrawn
            or self.claim_bindings
            or self.citation_bindings
            or self.answer_unit_bindings
        ):
            raise ValueError("legal-deletion tombstones must be withdrawn and contain no bindings")
        claim_ids = [item.claim_id for item in self.claim_bindings]
        citation_ids = [item.evidence_id for item in self.citation_bindings]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("wiki revision contains duplicate claim bindings")
        if len(citation_ids) != len(set(citation_ids)):
            raise ValueError("wiki revision contains duplicate citation bindings")
        available = set(citation_ids)
        unknown = sorted(
            {
                evidence_id
                for claim in self.claim_bindings
                for evidence_id in claim.evidence_ids
                if evidence_id not in available
            }
        )
        if unknown:
            raise ValueError(f"wiki claims reference missing citations: {unknown}")
        if self.answer_unit_bindings:
            indexes = [item.unit_index for item in self.answer_unit_bindings]
            if indexes != list(range(len(indexes))):
                raise ValueError("wiki answer unit indexes must be contiguous")
            unknown_unit_evidence = sorted(
                {
                    evidence_id
                    for unit in self.answer_unit_bindings
                    for evidence_id in unit.evidence_ids
                    if evidence_id not in available
                }
            )
            if unknown_unit_evidence:
                raise ValueError(
                    f"wiki answer units reference missing citations: {unknown_unit_evidence}"
                )
        if self.query_digest != _query_digest(self.normalized_query):
            raise ValueError("wiki query digest does not match the normalized query")
        if self.question_requirement_plan is not None:
            plan = self.question_requirement_plan
            if plan.answer_contract_digest != self.answer_contract_digest:
                raise ValueError("stored answer contract digest is inconsistent")
            if plan.answer_contract_review_digest != self.answer_contract_review_digest:
                raise ValueError("stored answer contract review digest is inconsistent")
        if (
            self.answer_semantics_compatibility is not None
            and self.answer_semantics_compatibility.effective_answer_shape != self.answer_shape
        ):
            raise ValueError("stored answer semantics shape is inconsistent")
        if self.status == WikiRevisionStatus.active and self.answer_semantics_compatibility is None:
            raise ValueError("active current-generation revision requires answer semantics")
        if self.question_requirement_plan is not None and (
            self.answer_semantics_compatibility is not None
        ):
            effective_detail = (
                self.question_requirement_plan.effective_answer_detail.value
                if self.question_requirement_plan.effective_answer_detail is not None
                else "standard"
            )
            if self.answer_semantics_compatibility.effective_answer_detail != effective_detail:
                raise ValueError("stored answer semantics detail is inconsistent")
        return self


class WikiEntry(CanonicalContract):
    entry_id: str = Field(min_length=1, max_length=300)
    title: str = Field(min_length=1, max_length=500)
    aliases: list[str] = Field(default_factory=list, max_length=100)
    active_revision_id: str = Field(min_length=1, max_length=300)
    revision_ids: list[str] = Field(min_length=1, max_length=10_000)
    tenant_scope: str = Field(min_length=1, max_length=300)
    access_scope: list[str] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _active_revision_is_known(self) -> WikiEntry:
        if self.active_revision_id not in self.revision_ids:
            raise ValueError("wiki entry active revision is not in its revision history")
        return self


class WikiAdmissionDecision(CanonicalContract):
    decision_id: str = Field(min_length=1, max_length=300)
    status: WikiAdmissionStatus
    originating_request_id: str = Field(min_length=1, max_length=300)
    revision_id: str | None = Field(default=None, max_length=300)
    reasons: list[str] = Field(min_length=1, max_length=100)
    policy_version: str = Field(min_length=1, max_length=200)
    decided_at: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _decision_payload_matches_status(self) -> WikiAdmissionDecision:
        if self.status == WikiAdmissionStatus.accepted and self.revision_id is None:
            raise ValueError("accepted wiki admission requires a revision ID")
        if self.status == WikiAdmissionStatus.rejected and self.revision_id is not None:
            raise ValueError("rejected wiki admission cannot publish a revision")
        return self


class WikiGenerationManifest(CanonicalContract):
    storage_generation: Literal["wiki-storage.v2"] = WIKI_STORAGE_GENERATION
    generation_id: str = Field(min_length=1, max_length=300)
    sequence: int = Field(ge=1)
    predecessor_generation_id: str | None = Field(default=None, max_length=300)
    created_at: str = Field(min_length=1, max_length=100)
    entry_revision_ids: dict[str, str] = Field(default_factory=dict, max_length=100_000)
    entry_revision_history: dict[str, list[str]] = Field(default_factory=dict, max_length=100_000)
    file_digests: dict[str, str] = Field(min_length=1, max_length=200_000)
    source_corpus_generation_ids: list[str] = Field(default_factory=list, max_length=10_000)
    policy_version: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def _active_revisions_are_in_history(self) -> WikiGenerationManifest:
        if set(self.entry_revision_ids) != set(self.entry_revision_history):
            raise ValueError("wiki manifest history must cover every active entry")
        for entry_id, revision_id in self.entry_revision_ids.items():
            history = self.entry_revision_history[entry_id]
            if revision_id not in history:
                raise ValueError("active wiki revision is absent from entry history")
        return self


class WikiMutationReceipt(CanonicalContract):
    transaction_id: str = Field(min_length=1, max_length=300)
    actor: str = Field(min_length=1, max_length=300)
    authority: str = Field(min_length=1, max_length=300)
    predecessor_generation_id: str | None = Field(default=None, max_length=300)
    successor_generation_id: str = Field(min_length=1, max_length=300)
    changed_entry_ids: list[str] = Field(default_factory=list, max_length=100_000)
    manifest_digest: str = Field(pattern=SHA256_PATTERN)
    activated_at: str = Field(min_length=1, max_length=100)
    policy_version: str = Field(min_length=1, max_length=200)


class WikiCandidate(CanonicalContract):
    candidate_id: str = Field(min_length=1, max_length=300)
    wiki_generation_id: str = Field(min_length=1, max_length=300)
    entry_id: str = Field(min_length=1, max_length=300)
    revision_id: str = Field(min_length=1, max_length=300)
    title: str = Field(min_length=1, max_length=500)
    rank: int = Field(ge=1)
    score: float = Field(ge=0, allow_inf_nan=False)
    originating_claim_ids: list[str] = Field(min_length=1, max_length=500)
    source_leaf_ids: list[str] = Field(min_length=1, max_length=1_000)
    source_content_digests: dict[str, str] = Field(min_length=1, max_length=1_000)
    corpus_generation_id: str = Field(min_length=1, max_length=200)
    freshness: WikiFreshnessStatus
    tenant_scope: str = Field(min_length=1, max_length=300)
    access_scope: list[str] = Field(min_length=1, max_length=100)


class WikiReuseDecision(CanonicalContract):
    decision_id: str = Field(min_length=1, max_length=300)
    candidate_id: str = Field(min_length=1, max_length=300)
    outcome: WikiReuseOutcome
    query_equivalent: bool
    source_rehydrated: bool
    disclosure_passed: bool
    reasons: list[str] = Field(min_length=1, max_length=100)
    current_source_leaf_ids: list[str] = Field(default_factory=list, max_length=1_000)
    policy_version: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def _direct_reuse_is_strict(self) -> WikiReuseDecision:
        if self.outcome == WikiReuseOutcome.direct_reuse and not (
            self.query_equivalent and self.source_rehydrated and self.disclosure_passed
        ):
            raise ValueError("direct wiki reuse requires equivalence, rehydration, and disclosure")
        return self


def _query_digest(normalized_query: str) -> str:
    return text_digest(normalized_query)


def wiki_revision_id_for_payload(payload: Mapping[str, Any]) -> str:
    content = dict(payload)
    content.pop("revision_id", None)
    content.setdefault("schema_version", "super-rag.v1")
    content.setdefault("status", WikiRevisionStatus.active.value)
    content.setdefault("legal_deletion", False)
    return wiki_revision_id_for_revision(
        WikiRevision.model_validate({"revision_id": "wiki-revision:pending", **content})
    )


def wiki_revision_id_for_revision(revision: WikiRevision) -> str:
    """Derive the content identity after validating the revision once."""
    normalized = revision.model_dump(mode="json", exclude={"revision_id"})
    return (
        "wiki-revision:"
        + canonical_digest(normalized).removeprefix("sha256:")[:48]
    )


_WIKI_CONTRACT_MODELS: dict[str, type[BaseModel]] = {
    model.__name__: model
    for model in (
        AnswerSemanticsCompatibilityIdentity,
        ExactAnswerCandidateDecision,
        ExactMemoryAudit,
        WikiAdmissionDecision,
        WikiAnswerUnitBinding,
        WikiCandidate,
        WikiCitationBinding,
        WikiClaimBinding,
        WikiEntry,
        WikiGenerationManifest,
        WikiKnowledgeBodyComponentRoots,
        WikiKnowledgeBodyProvenance,
        WikiMutationReceipt,
        WikiReuseDecision,
        WikiRevision,
        WikiSealedAuditRecord,
    )
}


def wiki_contract_models() -> Mapping[str, type[BaseModel]]:
    return dict(_WIKI_CONTRACT_MODELS)


def parse_wiki_contract(name: str, payload: Mapping[str, Any]) -> BaseModel:
    model = _WIKI_CONTRACT_MODELS.get(name)
    if model is None:
        raise ValueError(f"unsupported wiki contract type: {name!r}")
    return model.model_validate(payload)


__all__ = [
    "ANSWER_CONTRACT_SEMANTICS_POLICY_VERSION",
    "ANSWER_SEMANTICS_COMPATIBILITY_POLICY_VERSION",
    "ANSWER_SEMANTICS_COMPATIBILITY_SCHEMA_VERSION",
    "CITATION_ASSURANCE_POLICY_VERSION",
    "EXACT_ANSWER_CANDIDATE_POLICY_VERSION",
    "EXACT_MEMORY_AUDIT_VERSION",
    "FACTUAL_SUPPORT_POLICY_VERSION",
    "SOURCE_GROUNDED_ANSWER_STANDARD_VERSION",
    "VERIFIED_ANSWER_RELEASE_POLICY_VERSION",
    "WIKI_GENERATION_POLICY_VERSION",
    "WIKI_STORAGE_GENERATION",
    "AnswerSemanticsCompatibilityIdentity",
    "AnswerSemanticsCompatibilityReason",
    "ExactAnswerCandidateDecision",
    "ExactAnswerCandidateOutcome",
    "ExactAnswerCandidateReason",
    "ExactMemoryAudit",
    "WikiAdmissionDecision",
    "WikiAdmissionStatus",
    "WikiAnswerUnitBinding",
    "WikiCandidate",
    "WikiCitationBinding",
    "WikiClaimBinding",
    "WikiEntry",
    "WikiFreshnessStatus",
    "WikiGenerationManifest",
    "WikiKnowledgeBodyComponentRoots",
    "WikiKnowledgeBodyProvenance",
    "WikiMutationReceipt",
    "WikiReuseDecision",
    "WikiReuseOutcome",
    "WikiRevision",
    "WikiRevisionStatus",
    "WikiSealedAuditRecord",
    "current_answer_semantics_compatibility",
    "parse_wiki_contract",
    "wiki_contract_models",
    "wiki_revision_id_for_payload",
    "wiki_revision_id_for_revision",
]
