"""Content-safe provenance for verified-Wiki contribution to one answer."""

from __future__ import annotations

from enum import StrEnum
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts.base import SHA256_PATTERN, canonical_digest

ANSWER_MEMORY_EVIDENCE_ORIGIN_SCHEMA_VERSION: Final[
    Literal["ragi-answer-memory-evidence-origin.v1"]
] = "ragi-answer-memory-evidence-origin.v1"
WIKI_CONTRIBUTION_SCHEMA_VERSION: Final[Literal["ragi-wiki-contribution.v2"]] = (
    "ragi-wiki-contribution.v2"
)


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EvidenceRootOrigin(StrEnum):
    wiki_graph = "wiki_graph"
    fresh = "fresh"
    partial_continuation = "partial_continuation"
    unattributed = "unattributed"


class EvidenceImmediateOrigin(StrEnum):
    exact_answer_memory = "exact_answer_memory"
    answer_memory = "answer_memory"
    question_graph = "question_graph"
    fresh_retrieval = "fresh_retrieval"
    internal_reference = "internal_reference"
    partial_continuation = "partial_continuation"
    unattributed = "unattributed"


class WikiCandidateContribution(_FrozenModel):
    candidate_id: str = Field(min_length=1, max_length=300)
    outcome: Literal["direct_reuse", "augment_rag", "hint_only", "ignore"]
    reasons: tuple[str, ...] = Field(min_length=1, max_length=100)


class AnswerMemoryEvidenceOrigin(_FrozenModel):
    """Text-free proof that one current raw source arrived from answer memory."""

    schema_version: Literal["ragi-answer-memory-evidence-origin.v1"] = (
        ANSWER_MEMORY_EVIDENCE_ORIGIN_SCHEMA_VERSION
    )
    evidence_id: str = Field(min_length=1, max_length=500)
    source_leaf_id: str = Field(min_length=1, max_length=500)
    source_content_digest: str = Field(pattern=SHA256_PATTERN)
    revision_id: str = Field(min_length=1, max_length=300)
    decision_id: str = Field(min_length=1, max_length=300)
    binding_digest: str = Field(pattern=SHA256_PATTERN)
    source_rehydrated: Literal[True] = True
    answer_prose_used_as_evidence: Literal[False] = False
    origin_digest: str = Field(pattern=SHA256_PATTERN)

    @classmethod
    def create(cls, **values: object) -> AnswerMemoryEvidenceOrigin:
        payload = {
            "schema_version": ANSWER_MEMORY_EVIDENCE_ORIGIN_SCHEMA_VERSION,
            "source_rehydrated": True,
            "answer_prose_used_as_evidence": False,
            **values,
        }
        payload.pop("origin_digest", None)
        return cls.model_validate({**payload, "origin_digest": canonical_digest(payload)})

    @model_validator(mode="after")
    def _origin_is_current_and_canonical(self) -> AnswerMemoryEvidenceOrigin:
        if self.evidence_id != self.source_leaf_id:
            raise ValueError("answer-memory evidence must retain source-leaf identity")
        payload = self.model_dump(mode="json", exclude={"origin_digest"})
        if self.origin_digest != canonical_digest(payload):
            raise ValueError("answer-memory evidence origin digest differs")
        return self


class AnswerMemoryBindingRejection(_FrozenModel):
    """Content-safe reason one stored binding could not enter answer memory."""

    revision_id: str = Field(min_length=1, max_length=300)
    decision_id: str = Field(min_length=1, max_length=300)
    source_leaf_id: str = Field(min_length=1, max_length=500)
    reasons: tuple[str, ...] = Field(min_length=1, max_length=50)
    rejection_digest: str = Field(pattern=SHA256_PATTERN)

    @classmethod
    def create(cls, **values: object) -> AnswerMemoryBindingRejection:
        payload = dict(values)
        payload.pop("rejection_digest", None)
        return cls.model_validate({**payload, "rejection_digest": canonical_digest(payload)})

    @model_validator(mode="after")
    def _rejection_is_canonical(self) -> AnswerMemoryBindingRejection:
        if len(self.reasons) != len(set(self.reasons)):
            raise ValueError("answer-memory rejection reasons must be unique")
        payload = self.model_dump(mode="json", exclude={"rejection_digest"})
        if self.rejection_digest != canonical_digest(payload):
            raise ValueError("answer-memory binding rejection digest differs")
        return self


class EvidenceContributionLineage(_FrozenModel):
    evidence_id: str = Field(min_length=1, max_length=500)
    immediate_origins: tuple[EvidenceImmediateOrigin, ...] = Field(
        min_length=1,
        max_length=10,
    )
    root_origins: tuple[EvidenceRootOrigin, ...] = Field(min_length=1, max_length=4)
    provider_names: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    reference_path_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=20)

    @model_validator(mode="after")
    def _lineage_is_unique_and_coherent(self) -> EvidenceContributionLineage:
        for values, label in (
            (self.immediate_origins, "immediate origins"),
            (self.root_origins, "root origins"),
            (self.provider_names, "provider names"),
            (self.reference_path_ids, "reference paths"),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"evidence contribution {label} must be unique")
        if (
            EvidenceImmediateOrigin.exact_answer_memory in self.immediate_origins
            or EvidenceImmediateOrigin.answer_memory in self.immediate_origins
            or EvidenceImmediateOrigin.question_graph in self.immediate_origins
        ) and EvidenceRootOrigin.wiki_graph not in self.root_origins:
            raise ValueError("wiki immediate evidence requires a wiki root origin")
        if (
            EvidenceImmediateOrigin.fresh_retrieval in self.immediate_origins
            and EvidenceRootOrigin.fresh not in self.root_origins
        ):
            raise ValueError("fresh immediate evidence requires a fresh root origin")
        return self


class WikiContributionObservation(_FrozenModel):
    """Explain observed Wiki/source routing without persisting source or answer text."""

    schema_version: Literal[
        "ragi-wiki-contribution.v1",
        "ragi-wiki-contribution.v2",
    ] = WIKI_CONTRIBUTION_SCHEMA_VERSION
    wiki_generation_id: str | None = Field(default=None, max_length=300)
    question_graph_generation_id: str | None = Field(default=None, max_length=300)
    answer_memory_enabled: bool
    graph_routing_enabled: bool
    fresh_retrieval_enabled: bool
    exact_memory_shortcut_enabled: bool
    candidates: tuple[WikiCandidateContribution, ...] = Field(
        default_factory=tuple,
        max_length=100,
    )
    matched_question_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    routed_candidate_evidence_ids: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=10_000,
    )
    routed_surviving_evidence_ids: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=10_000,
    )
    fresh_candidate_evidence_ids: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=10_000,
    )
    admitted_evidence_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=1_000)
    final_used_evidence_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=1_000)
    lineages: tuple[EvidenceContributionLineage, ...] = Field(
        default_factory=tuple,
        max_length=10_000,
    )
    answer_memory_origins: tuple[AnswerMemoryEvidenceOrigin, ...] = Field(
        default_factory=tuple,
        max_length=1_000,
    )
    answer_memory_candidate_revision_ids: tuple[str, ...] = Field(
        default_factory=tuple, max_length=100
    )
    answer_memory_candidate_evidence_ids: tuple[str, ...] = Field(
        default_factory=tuple, max_length=10_000
    )
    answer_memory_surviving_evidence_ids: tuple[str, ...] = Field(
        default_factory=tuple, max_length=10_000
    )
    answer_memory_binding_rejections: tuple[AnswerMemoryBindingRejection, ...] = Field(
        default_factory=tuple, max_length=10_000
    )
    answer_memory_diagnostics: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    answer_memory_lane_policy_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    lane_fusion_policy_version: str | None = Field(default=None, max_length=200)
    exact_reused_revision_id: str | None = Field(default=None, max_length=300)
    exact_reused_answer_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    explicitly_skipped_stages: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    previous_answer_prose_used_as_new_evidence: Literal[False] = False
    routed_only_final_count: int = Field(ge=0)
    fresh_only_final_count: int = Field(ge=0)
    shared_final_count: int = Field(ge=0)
    unattributed_final_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _sets_counts_and_shortcut_are_closed(self) -> WikiContributionObservation:
        if self.schema_version == "ragi-wiki-contribution.v1" and (
            self.answer_memory_origins
            or self.answer_memory_candidate_revision_ids
            or self.answer_memory_candidate_evidence_ids
            or self.answer_memory_surviving_evidence_ids
            or self.answer_memory_binding_rejections
            or self.answer_memory_diagnostics
            or self.answer_memory_lane_policy_digest is not None
            or self.lane_fusion_policy_version is not None
            or any(
                EvidenceImmediateOrigin.answer_memory in lineage.immediate_origins
                for lineage in self.lineages
            )
        ):
            raise ValueError("v1 Wiki contribution cannot claim v2 answer-memory origins")
        collections = (
            (self.candidates, "candidate IDs", lambda item: item.candidate_id),
            (self.matched_question_ids, "matched question IDs", lambda item: item),
            (
                self.routed_candidate_evidence_ids,
                "routed evidence IDs",
                lambda item: item,
            ),
            (
                self.routed_surviving_evidence_ids,
                "surviving routed evidence IDs",
                lambda item: item,
            ),
            (
                self.fresh_candidate_evidence_ids,
                "fresh evidence IDs",
                lambda item: item,
            ),
            (self.admitted_evidence_ids, "admitted evidence IDs", lambda item: item),
            (self.final_used_evidence_ids, "final evidence IDs", lambda item: item),
            (self.lineages, "lineage evidence IDs", lambda item: item.evidence_id),
            (
                self.answer_memory_origins,
                "answer-memory origin IDs",
                lambda item: item.origin_digest,
            ),
            (
                self.answer_memory_candidate_revision_ids,
                "answer-memory candidate revisions",
                lambda item: item,
            ),
            (
                self.answer_memory_candidate_evidence_ids,
                "answer-memory candidate evidence IDs",
                lambda item: item,
            ),
            (
                self.answer_memory_surviving_evidence_ids,
                "answer-memory surviving evidence IDs",
                lambda item: item,
            ),
            (
                self.answer_memory_binding_rejections,
                "answer-memory rejection IDs",
                lambda item: item.rejection_digest,
            ),
            (self.answer_memory_diagnostics, "answer-memory diagnostics", lambda item: item),
            (self.explicitly_skipped_stages, "skipped stages", lambda item: item),
        )
        for values, label, key in collections:
            keyed = [key(item) for item in values]
            if len(keyed) != len(set(keyed)):
                raise ValueError(f"wiki contribution {label} must be unique")
        admitted = set(self.admitted_evidence_ids)
        final = set(self.final_used_evidence_ids)
        if not set(self.routed_surviving_evidence_ids).issubset(self.routed_candidate_evidence_ids):
            raise ValueError("surviving routed evidence must be a routed candidate")
        if not final.issubset(admitted):
            raise ValueError("final-used Wiki contribution evidence must be admitted")
        lineage_by_id = {item.evidence_id: item for item in self.lineages}
        if set(item.evidence_id for item in self.answer_memory_origins) - admitted:
            raise ValueError("answer-memory origin evidence must be admitted")
        if not set(self.answer_memory_surviving_evidence_ids).issubset(
            self.answer_memory_candidate_evidence_ids
        ):
            raise ValueError("answer-memory survivors must be candidates")
        answer_memory_revision_ids = set(self.answer_memory_candidate_revision_ids)
        answer_memory_candidate_ids = set(self.answer_memory_candidate_evidence_ids)
        answer_memory_survivor_ids = set(self.answer_memory_surviving_evidence_ids)
        if (self.answer_memory_lane_policy_digest is None) != (
            self.lane_fusion_policy_version is None
        ):
            raise ValueError("answer-memory lane and fusion policies must be recorded together")
        if (
            self.answer_memory_candidate_revision_ids
            or self.answer_memory_candidate_evidence_ids
            or self.answer_memory_surviving_evidence_ids
            or self.answer_memory_binding_rejections
            or self.answer_memory_origins
        ) and self.lane_fusion_policy_version is None:
            raise ValueError("answer-memory contribution requires a fusion policy")
        if (
            self.answer_memory_candidate_revision_ids
            or self.answer_memory_candidate_evidence_ids
            or self.answer_memory_surviving_evidence_ids
            or self.answer_memory_binding_rejections
            or self.answer_memory_origins
        ) and self.answer_memory_lane_policy_digest is None:
            raise ValueError("answer-memory contribution requires an authenticated lane policy")
        if any(
            item.revision_id not in answer_memory_revision_ids
            or item.source_leaf_id not in answer_memory_candidate_ids
            for item in self.answer_memory_binding_rejections
        ):
            raise ValueError("answer-memory rejection must refer to assessed candidates")
        if any(
            item.revision_id not in answer_memory_revision_ids
            or item.evidence_id not in answer_memory_survivor_ids
            for item in self.answer_memory_origins
        ):
            raise ValueError("answer-memory origin must refer to an assessed survivor")
        if set(item.evidence_id for item in self.answer_memory_origins) != (
            set(self.answer_memory_surviving_evidence_ids) & admitted
        ):
            raise ValueError("answer-memory origins must cover every admitted survivor")
        for origin in self.answer_memory_origins:
            lineage = lineage_by_id.get(origin.evidence_id)
            if (
                lineage is None
                or EvidenceImmediateOrigin.answer_memory not in lineage.immediate_origins
            ):
                raise ValueError("answer-memory origin requires answer-memory lineage")
        if final - set(lineage_by_id):
            raise ValueError("every final-used evidence item requires contribution lineage")
        counts = {origin: 0 for origin in ("routed", "fresh", "shared", "unattributed")}
        for evidence_id in self.final_used_evidence_ids:
            roots = set(lineage_by_id[evidence_id].root_origins)
            routed = EvidenceRootOrigin.wiki_graph in roots
            fresh = EvidenceRootOrigin.fresh in roots
            if routed and fresh:
                counts["shared"] += 1
            elif routed:
                counts["routed"] += 1
            elif fresh:
                counts["fresh"] += 1
            else:
                counts["unattributed"] += 1
        expected_counts = (
            counts["routed"],
            counts["fresh"],
            counts["shared"],
            counts["unattributed"],
        )
        if expected_counts != (
            self.routed_only_final_count,
            self.fresh_only_final_count,
            self.shared_final_count,
            self.unattributed_final_count,
        ):
            raise ValueError("Wiki contribution final origin counts do not reconcile")
        exact_outcomes = [item for item in self.candidates if item.outcome == "direct_reuse"]
        if self.exact_reused_revision_id is not None:
            if (
                not self.exact_memory_shortcut_enabled
                or len(exact_outcomes) != 1
                or self.exact_reused_answer_digest is None
                or self.fresh_candidate_evidence_ids
            ):
                raise ValueError("exact Wiki contribution shortcut is not closed")
        elif self.exact_reused_answer_digest is not None:
            raise ValueError("exact answer digest requires a reused revision")
        return self


__all__ = [
    "ANSWER_MEMORY_EVIDENCE_ORIGIN_SCHEMA_VERSION",
    "WIKI_CONTRIBUTION_SCHEMA_VERSION",
    "AnswerMemoryBindingRejection",
    "AnswerMemoryEvidenceOrigin",
    "EvidenceContributionLineage",
    "EvidenceImmediateOrigin",
    "EvidenceRootOrigin",
    "WikiCandidateContribution",
    "WikiContributionObservation",
]
