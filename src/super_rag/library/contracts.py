"""Durable contracts for the local document library and question sessions."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

from super_rag.library.partial_continuation import PartialAnswerWorkingCheckpoint
from super_rag.library.publication import (
    PublicationTime,
    SourcePublication,
    compare_publication_times,
)
from super_rag.retrieval.admission import (
    DocumentLineageBasis,
    SourceAuthority,
    SourceAuthorityBasis,
    TemporalMetadataBasis,
)
from super_rag.retrieval.answer_detail import (
    AdaptiveContextMode,
    AnswerDetailPreference,
)
from super_rag.retrieval.contracts import (
    GenerationRef,
    QuestionRequirementPlan,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.internal_reference_contracts import ReferenceRecoveryDiagnostic
from super_rag.retrieval.local_index import IndexedLeaf
from super_rag.retrieval.semantic_answer_slice import (
    CheckpointRecoveryAction,
    CheckpointRecoveryDecision,
)
from super_rag.retrieval.structural_context import StructuralContextRecoveryRecord
from super_rag.runtime.profiles import ChatExecutionPolicy
from super_rag.semantic.contracts import SemanticDecisionRecord
from super_rag.semantic.runtime import SemanticCallRecord
from super_rag.wiki.contracts import (
    AnswerSemanticsCompatibilityIdentity,
    ExactAnswerCandidateDecision,
    ExactMemoryAudit,
)
from super_rag.wiki.contribution import WikiContributionObservation
from super_rag.wiki.routing_contracts import RoutingSafetyScope


class _FrozenRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StoredDocument(_FrozenRecord):
    publication: SourcePublication | None = Field(default=None, exclude_if=lambda value: value is None)
    raw_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    document_id: str = Field(min_length=1, max_length=300)
    document_version: str = Field(min_length=1, max_length=300)
    original_name: str = Field(min_length=1, max_length=500)
    artifact_directory: str = Field(min_length=1, max_length=1_000)
    reconstruction_id: str = Field(min_length=1, max_length=500)
    ingested_at: str = Field(min_length=1, max_length=100)
    source_authority: SourceAuthority = SourceAuthority.secondary
    authority_basis: SourceAuthorityBasis = SourceAuthorityBasis.local_unassessed
    published_at: AwareDatetime | None = None
    publication_time_basis: TemporalMetadataBasis | None = None
    effective_from: AwareDatetime | None = None
    effective_until: AwareDatetime | None = None
    effective_time_basis: TemporalMetadataBasis | None = None
    source_series_id: str | None = Field(default=None, min_length=1, max_length=500)
    replaces_document_id: str | None = Field(default=None, min_length=1, max_length=300)
    lineage_basis: DocumentLineageBasis | None = None

    @field_validator("published_at", "effective_from", "effective_until", mode="after")
    @classmethod
    def _normalize_temporal_instants(cls, value: datetime | None) -> datetime | None:
        return value.astimezone(UTC) if value is not None else None

    @model_validator(mode="after")
    def _high_authority_has_a_basis(self) -> StoredDocument:
        if (
            self.source_authority >= SourceAuthority.primary
            and self.authority_basis == SourceAuthorityBasis.local_unassessed
        ):
            raise ValueError("high source authority requires an explicit authority basis")
        if self.published_at is not None and self.publication_time_basis is None:
            raise ValueError("publication time requires a provenance basis")
        if self.published_at is not None and self.publication is not None and self.publication.published_at is not None:
            policy_time = PublicationTime.from_value(self.published_at.isoformat(timespec="microseconds"))
            if compare_publication_times(policy_time, self.publication.published_at) in {"before", "after"}:
                raise ValueError("registered publication time conflicts with the document's policy timestamp")
        if self.published_at is None and self.publication_time_basis is not None:
            raise ValueError("publication basis requires a publication time")
        has_effective_time = self.effective_from is not None or self.effective_until is not None
        if has_effective_time and self.effective_time_basis is None:
            raise ValueError("effective time requires a provenance basis")
        if not has_effective_time and self.effective_time_basis is not None:
            raise ValueError("effective basis requires an effective time")
        if (
            self.effective_from is not None
            and self.effective_until is not None
            and self.effective_until <= self.effective_from
        ):
            raise ValueError("effective_until must be after effective_from")
        if self.replaces_document_id is not None and self.source_series_id is None:
            raise ValueError("replacement requires a source series")
        if self.source_series_id is not None and self.lineage_basis is None:
            raise ValueError("source series requires a lineage basis")
        if self.source_series_id is None and self.lineage_basis is not None:
            raise ValueError("lineage basis requires a source series")
        if self.replaces_document_id == self.document_id:
            raise ValueError("a document cannot replace itself")
        return self


class ParagraphArtifactRef(_FrozenRecord):
    """Authenticated, minimal references to immutable paragraph artifacts."""

    schema_version: Literal["super-rag-paragraph-artifact-ref.v1"] = (
        "super-rag-paragraph-artifact-ref.v1"
    )
    document_id: str = Field(min_length=1, max_length=300)
    # This is the creation generation of the immutable bundle. Later append-only
    # corpus generations may retain the same authenticated reference unchanged.
    source_generation_id: str = Field(min_length=1, max_length=200)
    document_ir_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    structure_id: str = Field(min_length=1, max_length=500)
    structure_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    structure_relative_path: str = Field(min_length=1, max_length=1_000)
    bundle_id: str = Field(min_length=1, max_length=500)
    bundle_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    bundle_relative_path: str = Field(min_length=1, max_length=1_000)
    profile_id: str = Field(min_length=1, max_length=200)
    profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    declared_language: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def _paths_are_contained_json_files(self) -> ParagraphArtifactRef:
        for path in (self.structure_relative_path, self.bundle_relative_path):
            candidate = Path(path)
            if candidate.is_absolute() or ".." in candidate.parts or candidate.suffix != ".json":
                raise ValueError("paragraph artifact reference must be a contained JSON path")
        return self


def validate_document_lineage(documents: tuple[StoredDocument, ...]) -> None:
    """Require every declared source series to be one closed linear chain."""

    by_id = {document.document_id: document for document in documents}
    if len(by_id) != len(documents):
        raise ValueError("a corpus snapshot cannot contain duplicate documents")
    successor_counts: dict[str, int] = {}
    by_series: dict[str, list[StoredDocument]] = {}
    for document in documents:
        if document.source_series_id is not None:
            by_series.setdefault(document.source_series_id, []).append(document)
        target_id = document.replaces_document_id
        if target_id is None:
            continue
        target = by_id.get(target_id)
        if target is None:
            raise ValueError("replacement target is outside the authenticated corpus")
        if target.source_series_id != document.source_series_id:
            raise ValueError("replacement target belongs to another source series")
        successor_counts[target_id] = successor_counts.get(target_id, 0) + 1
        if successor_counts[target_id] > 1:
            raise ValueError("a source-series version cannot have multiple replacements")

    for series_id, members in by_series.items():
        for member in members:
            seen: set[str] = set()
            cursor = member
            while cursor.replaces_document_id is not None:
                if cursor.document_id in seen:
                    raise ValueError("source-series replacement graph contains a cycle")
                seen.add(cursor.document_id)
                cursor = by_id[cursor.replaces_document_id]
        roots = [member for member in members if member.replaces_document_id is None]
        if len(members) > 1 and len(roots) != 1:
            raise ValueError(f"source series {series_id!r} must have exactly one root")


class CorpusSnapshot(_FrozenRecord):
    schema_version: Literal[
        "super-rag-library-corpus.v1",
        "super-rag-library-corpus.v2",
        "super-rag-library-corpus.v3",
        "super-rag-library-corpus.v4",
        "super-rag-library-corpus.v5",
        "super-rag-library-corpus.v6",
    ] = "super-rag-library-corpus.v4"
    generation: GenerationRef
    created_at: str = Field(min_length=1, max_length=100)
    documents: tuple[StoredDocument, ...] = ()
    leaves: tuple[IndexedLeaf, ...] = ()
    paragraph_artifacts: tuple[ParagraphArtifactRef, ...] = ()
    storage_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
        exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def _generation_and_documents_are_closed(self) -> CorpusSnapshot:
        if not self.documents or not self.leaves:
            raise ValueError("a corpus snapshot requires documents and source leaves")
        if self.schema_version == "super-rag-library-corpus.v1" and any(
            document.source_authority != SourceAuthority.secondary
            or document.authority_basis != SourceAuthorityBasis.local_unassessed
            for document in self.documents
        ):
            raise ValueError("a v1 corpus snapshot cannot assign source authority")
        if self.schema_version in {
            "super-rag-library-corpus.v1",
            "super-rag-library-corpus.v2",
        } and any(
            document.published_at is not None
            or document.publication_time_basis is not None
            or document.effective_from is not None
            or document.effective_until is not None
            or document.effective_time_basis is not None
            for document in self.documents
        ):
            raise ValueError("a v1 or v2 corpus snapshot cannot assign temporal metadata")
        document_ids = [document.document_id for document in self.documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("a corpus snapshot cannot contain duplicate documents")
        if self.schema_version in {
            "super-rag-library-corpus.v1",
            "super-rag-library-corpus.v2",
            "super-rag-library-corpus.v3",
        } and any(
            document.source_series_id is not None
            or document.replaces_document_id is not None
            or document.lineage_basis is not None
            for document in self.documents
        ):
            raise ValueError("a v1, v2, or v3 corpus snapshot cannot assign document lineage")
        validate_document_lineage(self.documents)
        digests = [document.raw_digest for document in self.documents]
        if len(digests) != len(set(digests)):
            raise ValueError("a corpus snapshot cannot contain duplicate raw documents")
        leaf_ids = [leaf.leaf_id for leaf in self.leaves]
        if len(leaf_ids) != len(set(leaf_ids)):
            raise ValueError("a corpus snapshot cannot contain duplicate leaves")
        if any(leaf.generation_id != self.generation.generation_id for leaf in self.leaves):
            raise ValueError("all source leaves must belong to the snapshot generation")
        if not {leaf.document_id for leaf in self.leaves}.issubset(set(document_ids)):
            raise ValueError("a source leaf references a document outside the snapshot")
        paragraph_document_ids = [item.document_id for item in self.paragraph_artifacts]
        if self.schema_version in {
            "super-rag-library-corpus.v5",
            "super-rag-library-corpus.v6",
        }:
            if sorted(paragraph_document_ids) != sorted(document_ids):
                raise ValueError(
                    "a v5 or v6 corpus snapshot requires one paragraph artifact per document"
                )
        elif self.paragraph_artifacts:
            raise ValueError("predecessor corpus snapshots cannot contain paragraph artifacts")
        if (self.schema_version == "super-rag-library-corpus.v6") != (
            self.storage_digest is not None
        ):
            raise ValueError("only a v6 corpus snapshot carries a storage digest")
        return self


class CorpusAppendSnapshot(_FrozenRecord):
    """Small immutable successor record for one append-only document mutation."""

    schema_version: Literal["super-rag-library-corpus-append.v1"] = (
        "super-rag-library-corpus-append.v1"
    )
    generation: GenerationRef
    created_at: str = Field(min_length=1, max_length=100)
    predecessor_generation_id: str = Field(min_length=1, max_length=200)
    predecessor_snapshot_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    predecessor_corpus_root_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    documents: tuple[StoredDocument, ...]
    added_document: StoredDocument
    added_leaves: tuple[IndexedLeaf, ...]
    paragraph_artifacts: tuple[ParagraphArtifactRef, ...]
    added_paragraph_artifact: ParagraphArtifactRef
    append_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _append_is_closed(self) -> CorpusAppendSnapshot:
        validate_document_lineage(self.documents)
        if self.added_document not in self.documents:
            raise ValueError("corpus append document is absent from its successor documents")
        document_ids = [item.document_id for item in self.documents]
        if document_ids != sorted(document_ids) or len(document_ids) != len(set(document_ids)):
            raise ValueError("corpus append documents must be unique and sorted")
        if not self.added_leaves or any(
            item.document_id != self.added_document.document_id for item in self.added_leaves
        ):
            raise ValueError("corpus append leaves must belong to its added document")
        if any(item.generation_id != self.generation.generation_id for item in self.added_leaves):
            raise ValueError("corpus append leaves must belong to its generation")
        paragraph_ids = [item.document_id for item in self.paragraph_artifacts]
        if paragraph_ids != sorted(paragraph_ids) or paragraph_ids != document_ids:
            raise ValueError("corpus append paragraph artifacts must close over documents")
        if self.added_paragraph_artifact not in self.paragraph_artifacts or (
            self.added_paragraph_artifact.document_id != self.added_document.document_id
        ):
            raise ValueError("corpus append paragraph artifact differs from its document")
        expected = canonical_digest(self.model_dump(mode="json", exclude={"append_digest"}))
        if self.append_digest != expected:
            raise ValueError("corpus append digest is invalid")
        return self

    @property
    def storage_digest(self) -> str:
        return self.append_digest


class IngestStatus(StrEnum):
    ingested = "ingested"
    duplicate = "duplicate"
    quarantined = "quarantined"


class IngestReceipt(_FrozenRecord):
    schema_version: Literal["super-rag-library-ingest-receipt.v1"] = (
        "super-rag-library-ingest-receipt.v1"
    )
    receipt_id: str = Field(min_length=1, max_length=300)
    source_name: str = Field(min_length=1, max_length=500)
    raw_digest: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    status: IngestStatus
    processed_at: str = Field(min_length=1, max_length=100)
    archived_relative_path: str | None = Field(default=None, max_length=1_000)
    document_id: str | None = Field(default=None, max_length=300)
    corpus_generation_id: str | None = Field(default=None, max_length=200)
    reason: str | None = Field(default=None, max_length=4_000)
    declared_language: str | None = Field(default=None, min_length=1, max_length=100)

    @model_validator(mode="after")
    def _status_has_required_evidence(self) -> IngestReceipt:
        if self.status in {IngestStatus.ingested, IngestStatus.duplicate}:
            if not self.raw_digest or not self.archived_relative_path:
                raise ValueError("successful and duplicate receipts require an archived original")
        if self.status == IngestStatus.ingested and not (
            self.document_id and self.corpus_generation_id
        ):
            raise ValueError("ingested receipts require document and corpus identities")
        if self.status == IngestStatus.quarantined and not self.reason:
            raise ValueError("quarantined receipts require a reason")
        return self


class InboxRunReport(_FrozenRecord):
    schema_version: Literal["super-rag-library-inbox-run.v1"] = "super-rag-library-inbox-run.v1"
    run_id: str = Field(min_length=1, max_length=300)
    started_at: str = Field(min_length=1, max_length=100)
    completed_at: str = Field(min_length=1, max_length=100)
    receipts: tuple[IngestReceipt, ...]
    active_generation_id: str | None = Field(default=None, max_length=200)

    @property
    def ingested_count(self) -> int:
        return sum(receipt.status == IngestStatus.ingested for receipt in self.receipts)

    @property
    def duplicate_count(self) -> int:
        return sum(receipt.status == IngestStatus.duplicate for receipt in self.receipts)

    @property
    def quarantined_count(self) -> int:
        return sum(receipt.status == IngestStatus.quarantined for receipt in self.receipts)


class QuestionSpec(_FrozenRecord):
    chat_execution_policy: ChatExecutionPolicy | None = Field(default=None, exclude_if=lambda value: value is None)
    question_id: str = Field(min_length=1, max_length=300)
    question: str = Field(min_length=1, max_length=20_000)
    wiki_title: str = Field(min_length=1, max_length=500)
    expected_answer_terms: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    top_k: int = Field(default=5, ge=1, le=20)
    maximum_figure_images_per_request: int | None = Field(
        default=None,
        ge=0,
        le=3,
        strict=True,
    )
    evidence_lane_profile_id: str | None = Field(default=None, max_length=200)
    answer_detail_preference: AnswerDetailPreference = AnswerDetailPreference.standard
    expansion_predecessor_request_id: str | None = Field(default=None, max_length=300)
    expansion_predecessor_answer_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    partial_continuation_checkpoint: PartialAnswerWorkingCheckpoint | None = None
    partial_continuation_rejection_reasons: tuple[str, ...] = Field(
        default_factory=tuple, max_length=8
    )
    precomputed_question_requirement_plan: QuestionRequirementPlan | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_figure_image_permission(self, handler: Any) -> Any:
        """Preserve the historical question wire shape without an explicit permission."""

        payload = handler(self)
        if self.maximum_figure_images_per_request is None:
            payload.pop("maximum_figure_images_per_request", None)
        return payload

    @model_validator(mode="after")
    def _expansion_lineage_is_complete(self) -> QuestionSpec:
        if (self.expansion_predecessor_request_id is None) != (
            self.expansion_predecessor_answer_digest is None
        ):
            raise ValueError("answer expansion predecessor identity must be complete")
        if (
            self.precomputed_question_requirement_plan is not None
            and self.precomputed_question_requirement_plan.query_digest
            != text_digest(self.question)
        ):
            raise ValueError("precomputed question plan belongs to another question")
        return self


class QuestionSessionSpec(_FrozenRecord):
    session_id: str = Field(min_length=1, max_length=300)
    questions: tuple[QuestionSpec, ...] = Field(min_length=1, max_length=1_000)


class QuestionPlan(_FrozenRecord):
    schema_version: Literal["super-rag-question-plan.v1"] = "super-rag-question-plan.v1"
    plan_id: str = Field(min_length=1, max_length=300)
    sessions: tuple[QuestionSessionSpec, ...] = Field(min_length=1, max_length=1_000)

    @model_validator(mode="after")
    def _identities_are_unique(self) -> QuestionPlan:
        session_ids = [session.session_id for session in self.sessions]
        question_ids = [
            question.question_id for session in self.sessions for question in session.questions
        ]
        if len(session_ids) != len(set(session_ids)):
            raise ValueError("question session IDs must be unique")
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("question IDs must be unique across the plan")
        return self


class QuestionStructuralRecoveryObservation(_FrozenRecord):
    schema_version: Literal["ragi-question-structural-recovery.v1"] = (
        "ragi-question-structural-recovery.v1"
    )
    status: str = Field(min_length=1, max_length=100)
    records: tuple[StructuralContextRecoveryRecord, ...] = ()
    considered_count: int = Field(ge=0)
    selected_count: int = Field(ge=0)
    admitted_count: int = Field(ge=0)
    rejected_count: int = Field(ge=0)
    duplicate_count: int = Field(ge=0)
    omitted_by_limit_count: int = Field(ge=0)
    reassessment_performed: bool
    second_adjacent_requests_ignored: int = Field(ge=0)
    structural_selected_evidence_ids: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=100,
    )
    error_code: str | None = Field(default=None, max_length=200)
    reference_request_count: int = Field(default=0, ge=0, le=20)
    reference_followed_count: int = Field(default=0, ge=0, le=20)
    reference_selected_evidence_ids: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=100,
    )
    reference_target_kinds: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    reference_resolution_methods: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=20,
    )
    reference_directions: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    reference_dispositions: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    reference_relation_labels: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    reference_limitation_reasons: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=20,
    )


class QuestionPerformanceObservation(_FrozenRecord):
    application_runtime_profile_id: str | None = Field(default=None, max_length=500)
    application_runtime_profile_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    integrated_profile_id: str | None = Field(default=None, max_length=300)
    integrated_profile_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    component_profile_ids: dict[str, str] = Field(default_factory=dict)
    reader_variant: str | None = Field(
        default=None,
        pattern=r"^(legacy|requirement-plan|claim-plan|verify-once)$",
    )
    efficiency_profile_id: str = Field(
        default="ragi-library-efficiency-production.v1", min_length=1, max_length=200
    )
    total_latency_ms: float = Field(ge=0, allow_inf_nan=False)
    queue_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    time_to_first_evidence_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    time_to_first_token_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    stage_latency_semantics: Literal["disjoint.v1"] | None = None
    stage_latency_ms: dict[str, float] = Field(default_factory=dict)
    retrieval_calls: int = Field(ge=0)
    retrieval_planner_calls: int = Field(default=0, ge=0)
    model_calls: int | None = Field(default=None, ge=0)
    model_call_breakdown: dict[str, int | None] = Field(default_factory=dict)
    semantic_model_attempts: int | None = Field(default=None, ge=0)
    semantic_failed_attempts: int | None = Field(default=None, ge=0)
    semantic_failure_codes: dict[str, int] = Field(default_factory=dict)
    semantic_call_records: tuple[SemanticCallRecord, ...] = ()
    semantic_decision_records: tuple[SemanticDecisionRecord, ...] = ()
    context_chars: int = Field(ge=0)
    adaptive_scope_path: str | None = Field(default=None, max_length=100)
    scope_reader_count: int = Field(default=0, ge=0, le=8)
    scope_parallel_width: int = Field(default=1, ge=1, le=2)
    scope_join_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    scope_wave_id: str | None = Field(default=None, max_length=200)
    scope_elapsed_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    scope_summed_branch_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    scope_overlap_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    scope_maximum_active_branches: int = Field(default=0, ge=0, le=2)
    scope_contention_limited: bool = False
    scope_branch_status_counts: dict[str, int] = Field(default_factory=dict)
    scope_budget_lease_status: str | None = Field(default=None, max_length=100)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    peak_rss_bytes: int | None = Field(default=None, ge=0)
    index_build_ms: float = Field(ge=0, allow_inf_nan=False)
    index_cache_hit: bool | None = None
    dense_index_built: bool | None = None
    retrieval_methods: tuple[str, ...] = Field(default_factory=tuple, max_length=10)
    learned_index_id: str | None = Field(default=None, max_length=500)
    learned_model_profile_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    learned_dense_lane_count: int = Field(default=0, ge=0, le=100)
    fusion_profile_id: str | None = Field(default=None, max_length=300)
    fusion_profile_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    fused_result_count: int = Field(default=0, ge=0, le=1_000)
    fused_bm25_result_count: int = Field(default=0, ge=0, le=1_000)
    fused_dense_result_count: int = Field(default=0, ge=0, le=1_000)

    @model_validator(mode="after")
    def _stage_times_are_finite_and_bounded(self) -> QuestionPerformanceObservation:
        if any(not math.isfinite(value) or value < 0 for value in self.stage_latency_ms.values()):
            raise ValueError("question stage latency values must be finite and non-negative")
        tolerance = max(1e-6, self.total_latency_ms * 1e-9)
        if (
            self.stage_latency_semantics == "disjoint.v1"
            and sum(self.stage_latency_ms.values()) > self.total_latency_ms + tolerance
        ):
            raise ValueError("question stage latencies exceed total query latency")
        if any(not key or not value for key, value in self.component_profile_ids.items()):
            raise ValueError("component profile identifiers must be non-empty")
        if len(self.retrieval_methods) != len(set(self.retrieval_methods)):
            raise ValueError("retrieval methods must be unique")
        if any(not method for method in self.retrieval_methods):
            raise ValueError("retrieval methods must be named")
        if self.fused_bm25_result_count > self.fused_result_count:
            raise ValueError("BM25 fusion count exceeds the fused result count")
        if self.fused_dense_result_count > self.fused_result_count:
            raise ValueError("dense fusion count exceeds the fused result count")
        if any(
            not key or (value is not None and value < 0)
            for key, value in self.model_call_breakdown.items()
        ):
            raise ValueError("model-call breakdown entries must be named and non-negative")
        if any(not key or value < 0 for key, value in self.semantic_failure_codes.items()):
            raise ValueError("semantic failure entries must be named and non-negative")
        if any(not key or value < 0 for key, value in self.scope_branch_status_counts.items()):
            raise ValueError("scope branch status counts must be named and non-negative")
        if (
            self.semantic_model_attempts is not None
            and self.semantic_failed_attempts is not None
            and self.semantic_failed_attempts > self.semantic_model_attempts
        ):
            raise ValueError("failed semantic attempts exceed total semantic attempts")
        if self.model_call_breakdown and all(
            value is not None for value in self.model_call_breakdown.values()
        ):
            known_total = sum(
                value for value in self.model_call_breakdown.values() if value is not None
            )
            if self.model_calls is not None and self.model_calls != known_total:
                raise ValueError("model-call total differs from its component breakdown")
        retrieval_breakdown = tuple(
            self.model_call_breakdown.get(name)
            for name in ("retrieval_query_planner", "retrieval_evidence_planner")
            if name in self.model_call_breakdown
        )
        if retrieval_breakdown and all(value is not None for value in retrieval_breakdown):
            known_retrieval_total = sum(value for value in retrieval_breakdown if value is not None)
            if self.retrieval_planner_calls != known_retrieval_total:
                raise ValueError("retrieval-planner total differs from its component breakdown")
        return self


class QuestionCitationBinding(_FrozenRecord):
    """Text-free sentence or answer-unit binding exposed for benchmark observation."""

    unit_index: int = Field(ge=0)
    unit_text: str | None = Field(default=None, min_length=1, max_length=8_000)
    unit_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    evidence_ids: tuple[str, ...] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _clean_text_matches_digest(self) -> QuestionCitationBinding:
        if self.unit_text is not None and text_digest(self.unit_text) != self.unit_digest:
            raise ValueError("citation binding unit text digest does not match")
        return self


class QuestionCitationPassage(_FrozenRecord):
    """Reviewed passage offsets bound to the original source leaf's text."""

    content_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    ranges: tuple[tuple[int, int], ...]
    reviewed_context_range: tuple[int, int] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def _ranges_are_ordered(self) -> QuestionCitationPassage:
        if self.reviewed_context_range is not None:
            start, end = self.reviewed_context_range
            if start < 0 or end <= start or end - start > 100_000:
                raise ValueError("invalid reviewed citation context range")
        previous_end = 0
        for start, end in self.ranges:
            if start < previous_end or end <= start:
                raise ValueError("citation passage requires ordered, nonoverlapping ranges")
            previous_end = end
        return self


class QuestionAnswerShortfall(_FrozenRecord):
    """A typed, user-safe reason that a grounded answer is incomplete."""

    shortfall_id: str = Field(pattern=r"^shortfall:sha256:[0-9a-f]{64}$")
    category: str = Field(min_length=1, max_length=100)
    requirement_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    answer_unit_indexes: tuple[int, ...] = Field(default_factory=tuple, max_length=100)
    claim_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    message: str = Field(min_length=1, max_length=4_000)
    recoverable: bool
    origin_task: str = Field(min_length=1, max_length=200)
    validated_action: Literal["omit_unit", "publish_partial", "publish_checkpoint"]
    evidence_pack_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    answer_contract_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    visibility: Literal["evidence", "processing"]


class QuestionResult(_FrozenRecord):
    question_id: str
    request_id: str
    terminal_outcome: str
    answer_text: str
    evidence_ids: tuple[str, ...]
    citation_bindings: tuple[QuestionCitationBinding, ...] = ()
    citation_passages: dict[str, QuestionCitationPassage | None] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
    )
    wiki_lane_used: bool
    full_corpus_search_avoided: bool
    expected_terms_passed: bool | None
    wiki_admission_status: str
    wiki_revision_id: str | None = None
    user_message: str | None = Field(default=None, max_length=20_000)
    diagnostic_cause: str | None = Field(default=None, max_length=1_000)
    limitations: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    evidence_limitations: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    processing_notes: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    answer_shortfalls: tuple[QuestionAnswerShortfall, ...] = Field(
        default_factory=tuple,
        max_length=500,
    )
    release_checkpoint_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    checkpoint_recovery_decision: CheckpointRecoveryDecision | None = None
    sufficiency_status: str | None = Field(default=None, max_length=100)
    answer_disposition: str | None = Field(default=None, max_length=100)
    answerability_issue: str | None = Field(default=None, max_length=100)
    evidence_lane_profile_id: str = "ragi-evidence-lanes-production.v1"
    candidate_lanes_ran: tuple[str, ...] = ()
    exact_answer_candidate_decision: ExactAnswerCandidateDecision | None = None
    exact_memory_shortcut_used: bool = False
    exact_memory_audit: ExactMemoryAudit | None = None
    wiki_contribution: WikiContributionObservation | None = None
    answer_semantics_compatibility: AnswerSemanticsCompatibilityIdentity | None = None
    routing_safety_scope: RoutingSafetyScope | None = None
    pinned_graph_generation_id: str | None = None
    graph_publication_status: str = "not_requested"
    graph_successor_generation_id: str | None = None
    question_requirement_plan_id: str | None = Field(default=None, max_length=300)
    question_requirement_plan: QuestionRequirementPlan | None = None
    requirement_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    answer_contract_version: str | None = Field(default=None, max_length=200)
    answer_contract_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    answer_contract_review_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    material_requirement_count: int = Field(default=0, ge=0, le=8)
    covered_requirement_count: int = Field(default=0, ge=0, le=8)
    corrective_retrieval_count: int = Field(default=0, ge=0, le=3)
    final_review_action: str | None = Field(default=None, max_length=100)
    semantic_pipeline_profile_id: str | None = Field(default=None, max_length=300)
    pinned_scope_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    performance: QuestionPerformanceObservation | None = None
    structural_recovery: QuestionStructuralRecoveryObservation | None = None
    reference_recovery_diagnostic: ReferenceRecoveryDiagnostic | None = None
    hierarchical_document_reading: dict[str, object] | None = None
    requested_answer_detail: AnswerDetailPreference | None = None
    effective_answer_detail: AnswerDetailPreference | None = None
    answer_detail_policy_id: str | None = Field(default=None, max_length=200)
    answer_detail_resolution_reason: str | None = Field(default=None, max_length=2_000)
    adaptive_context_modes: tuple[AdaptiveContextMode, ...] = Field(
        default_factory=tuple,
        max_length=5,
    )
    expansion_predecessor_request_id: str | None = Field(default=None, max_length=300)
    expansion_predecessor_answer_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    partial_continuation_route: Literal["not_checked", "fresh", "continued", "completed_memory"] = (
        "not_checked"
    )
    partial_continuation_predecessor_checkpoint_id: str | None = Field(default=None, max_length=300)
    partial_continuation_predecessor_message_id: str | None = Field(default=None, max_length=300)
    partial_continuation_reused_evidence_count: int = Field(default=0, ge=0, le=600)
    partial_continuation_invalidated_evidence_count: int = Field(default=0, ge=0, le=600)
    partial_continuation_rejection_reasons: tuple[str, ...] = Field(
        default_factory=tuple, max_length=8
    )

    @model_validator(mode="after")
    def _exact_memory_audit_matches_shortcut(self) -> QuestionResult:
        if self.exact_memory_shortcut_used != (self.exact_memory_audit is not None):
            raise ValueError("exact-memory shortcut and audit must appear together")
        if self.exact_memory_audit is None:
            return self
        if (
            self.answer_semantics_compatibility is None
            or self.exact_memory_audit.current_answer_semantics_digest
            != self.answer_semantics_compatibility.identity_digest
        ):
            raise ValueError("exact-memory audit must bind the current answer identity")
        if self.terminal_outcome in {"completed", "partial_answer"} and not (
            self.exact_memory_audit.passed
        ):
            raise ValueError("successful exact-memory outcome requires a passing audit")
        return self

    @model_validator(mode="after")
    def _checkpoint_recovery_matches_outcome(self) -> QuestionResult:
        decision = self.checkpoint_recovery_decision
        if decision is None:
            return self
        if self.release_checkpoint_digest != decision.checkpoint_digest:
            raise ValueError("checkpoint recovery must identify the exposed release checkpoint")
        returns_partial = decision.action == CheckpointRecoveryAction.return_supported_partial
        if returns_partial and self.terminal_outcome != "partial_answer":
            raise ValueError("supported checkpoint recovery requires a partial answer outcome")
        if not returns_partial and self.terminal_outcome in {"completed", "partial_answer"}:
            raise ValueError("terminal checkpoint recovery cannot expose a successful answer")
        return self


class QuestionSessionResult(_FrozenRecord):
    session_id: str
    questions: tuple[QuestionResult, ...]


class QuestionRunReport(_FrozenRecord):
    schema_version: Literal["super-rag-question-run.v1"] = "super-rag-question-run.v1"
    run_id: str = Field(min_length=1, max_length=300)
    plan_id: str = Field(min_length=1, max_length=300)
    corpus_generation_id: str = Field(min_length=1, max_length=200)
    started_at: str = Field(min_length=1, max_length=100)
    completed_at: str = Field(min_length=1, max_length=100)
    sessions: tuple[QuestionSessionResult, ...]
    final_wiki_generation_id: str | None = None
    final_question_graph_generation_id: str | None = None


__all__ = [
    "CorpusSnapshot",
    "InboxRunReport",
    "IngestReceipt",
    "IngestStatus",
    "QuestionAnswerShortfall",
    "QuestionCitationBinding",
    "QuestionCitationPassage",
    "QuestionPerformanceObservation",
    "QuestionPlan",
    "QuestionResult",
    "QuestionRunReport",
    "QuestionSessionResult",
    "QuestionSessionSpec",
    "QuestionSpec",
    "QuestionStructuralRecoveryObservation",
    "StoredDocument",
    "validate_document_lineage",
]
