"""Frozen public contracts for the RAGI local application boundary."""

from __future__ import annotations

from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from super_rag.ingestion.preparation import PdfPreparationPolicy
from super_rag.library.citation_presentation import QuestionAnswerPresentation
from super_rag.library.contracts import (
    QuestionPerformanceObservation,
    QuestionStructuralRecoveryObservation,
)
from super_rag.library.publication import SourcePublication
from super_rag.retrieval.answer_detail import (
    AdaptiveContextMode,
    AnswerDetailPreference,
    LongFormDisposition,
)
from super_rag.retrieval.citation_windows import CITATION_EXCERPT_LIMIT, CITATION_EXCERPT_SEPARATOR
from super_rag.retrieval.contracts import TerminalOutcomeKind, canonical_digest
from super_rag.retrieval.semantic_answer_slice import (
    CheckpointRecoveryAction,
    CheckpointRecoveryDecision,
)
from super_rag.runtime.profiles import ChatEffort, EffortMode
from super_rag.runtime.progress import (
    QuestionProgressStage,
    QuestionProgressStatus,
    QuestionWorkingContext,
    parse_question_progress_event_type,
)
from super_rag.version import RAGI_RELEASE_ID, RagiReleaseId
from super_rag.wiki.contracts import (
    AnswerSemanticsCompatibilityIdentity,
    ExactAnswerCandidateDecision,
    ExactMemoryAudit,
)
from super_rag.wiki.contribution import WikiContributionObservation
from super_rag.wiki.routing_contracts import PRODUCTION_EVIDENCE_LANES, RoutingSafetyScope

SHA256_PATTERN = r"^sha256:[0-9a-f]{64}$"
BODY_ID_PATTERN = r"^knowledge-body:[0-9a-f]{32}$"
BODY_INSTANCE_ID_PATTERN = r"^knowledge-body-instance:[0-9a-f]{32}$"
PASSAGE_UNAVAILABLE = "Passage-level support is unavailable for this source."
ProjectId = Annotated[str, Field(pattern=BODY_ID_PATTERN)]
ProjectSelection = Annotated[tuple[ProjectId, ...], Field(min_length=1)]
# IndexedLeaf permits up to 5,000,000 characters of original source text.
_SourceOffset = Annotated[int, Field(strict=True, ge=0, le=5_000_000)]


class _RagiContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi-api.v1"] = "ragi-api.v1"


class UploadState(StrEnum):
    receiving = "receiving"
    validated = "validated"
    admitted = "admitted"
    abandoned = "abandoned"


class JobKind(StrEnum):
    ingestion = "ingestion"
    chat = "chat"
    paragraph_lexical_index = "paragraph_lexical_index"
    dense_index = "dense_index"
    internal_reference_projection = "internal_reference_projection"
    context_inventory = "context_inventory"
    saved_topic_search_index = "saved_topic_search_index"


class JobState(StrEnum):
    queued = "queued"
    leased = "leased"
    running = "running"
    retryable_failure = "retryable_failure"
    completed = "completed"
    terminal_failure = "terminal_failure"


class PreparationProgressStage(StrEnum):
    starting_marker = "starting_marker"
    extracting_document = "extracting_document"
    checking_document = "checking_document"
    reading_pages = "reading_pages"
    validating_document = "validating_document"
    publishing_corpus = "publishing_corpus"
    saving_original = "saving_original"
    recording_ingestion = "recording_ingestion"
    finalizing_ingestion = "finalizing_ingestion"
    # Retained for progress snapshots persisted by earlier application versions.
    adding_to_corpus = "adding_to_corpus"
    indexing_paragraphs = "indexing_paragraphs"
    finalizing_lexical_index = "finalizing_lexical_index"
    inventorying_passages = "inventorying_passages"
    embedding_passages = "embedding_passages"
    finalizing_dense_index = "finalizing_dense_index"
    mapping_references = "mapping_references"
    finalizing_reference_map = "finalizing_reference_map"


class PreparationProgressStatus(StrEnum):
    running = "running"
    blocked = "blocked"
    failed = "failed"
    completed = "completed"


class PreparationProgressUnit(StrEnum):
    steps = "steps"
    pages = "pages"
    passages = "passages"
    documents = "documents"


class PreparationProgressMessage(StrEnum):
    retrying = "retrying"
    waiting_for_provider = "waiting_for_provider"
    preparation_failed = "preparation_failed"


_PROGRESS_STAGE_RANGES: dict[PreparationProgressStage, tuple[int, int]] = {
    PreparationProgressStage.starting_marker: (0, 10),
    PreparationProgressStage.extracting_document: (10, 80),
    PreparationProgressStage.checking_document: (0, 10),
    PreparationProgressStage.reading_pages: (10, 80),
    PreparationProgressStage.validating_document: (80, 90),
    PreparationProgressStage.publishing_corpus: (90, 95),
    PreparationProgressStage.saving_original: (95, 97),
    PreparationProgressStage.recording_ingestion: (97, 99),
    PreparationProgressStage.finalizing_ingestion: (99, 100),
    PreparationProgressStage.adding_to_corpus: (90, 100),
    PreparationProgressStage.indexing_paragraphs: (0, 95),
    PreparationProgressStage.finalizing_lexical_index: (95, 100),
    PreparationProgressStage.inventorying_passages: (0, 5),
    PreparationProgressStage.embedding_passages: (5, 95),
    PreparationProgressStage.finalizing_dense_index: (95, 100),
    PreparationProgressStage.mapping_references: (0, 95),
    PreparationProgressStage.finalizing_reference_map: (95, 100),
}

_PROGRESS_STAGES_BY_JOB_KIND: dict[JobKind, frozenset[PreparationProgressStage]] = {
    JobKind.ingestion: frozenset(
        {
            PreparationProgressStage.starting_marker,
            PreparationProgressStage.extracting_document,
            PreparationProgressStage.checking_document,
            PreparationProgressStage.reading_pages,
            PreparationProgressStage.validating_document,
            PreparationProgressStage.publishing_corpus,
            PreparationProgressStage.saving_original,
            PreparationProgressStage.recording_ingestion,
            PreparationProgressStage.finalizing_ingestion,
            PreparationProgressStage.adding_to_corpus,
        }
    ),
    JobKind.dense_index: frozenset(
        {
            PreparationProgressStage.inventorying_passages,
            PreparationProgressStage.embedding_passages,
            PreparationProgressStage.finalizing_dense_index,
        }
    ),
    JobKind.paragraph_lexical_index: frozenset(
        {
            PreparationProgressStage.indexing_paragraphs,
            PreparationProgressStage.finalizing_lexical_index,
        }
    ),
    JobKind.internal_reference_projection: frozenset(
        {
            PreparationProgressStage.mapping_references,
            PreparationProgressStage.finalizing_reference_map,
        }
    ),
    JobKind.chat: frozenset(),
    JobKind.context_inventory: frozenset(),
    JobKind.saved_topic_search_index: frozenset(),
}


def preparation_progress_percent(
    stage: PreparationProgressStage,
    *,
    completed_units: int,
    total_units: int,
) -> int:
    """Map completed trusted work into the stage's fixed percentage range."""
    if total_units < 1 or completed_units < 0 or completed_units > total_units:
        raise ValueError("progress units are outside their bounds")
    start, end = _PROGRESS_STAGE_RANGES[stage]
    return start + ((end - start) * completed_units // total_units)


class JobProgressSnapshot(_RagiContract):
    job_id: str = Field(min_length=1, max_length=300)
    job_kind: JobKind
    attempt_number: int = Field(ge=1, le=1_000)
    stage: PreparationProgressStage
    status: PreparationProgressStatus
    completed_units: int = Field(ge=0, le=1_000_000_000)
    total_units: int | None = Field(default=None, ge=1, le=1_000_000_000)
    unit: PreparationProgressUnit
    percent: int | None = Field(default=None, ge=0, le=100)
    safe_message: PreparationProgressMessage | None = None
    revision: int = Field(ge=1, le=1_000_000_000)
    updated_at: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _progress_is_consistent(self) -> JobProgressSnapshot:
        if self.stage not in _PROGRESS_STAGES_BY_JOB_KIND[self.job_kind]:
            raise ValueError("progress stage is incompatible with the job kind")
        if self.total_units is None:
            if self.percent is not None:
                raise ValueError("indeterminate progress cannot have a percent")
        else:
            if self.completed_units > self.total_units:
                raise ValueError("completed progress units cannot exceed the total")
            expected = preparation_progress_percent(
                self.stage,
                completed_units=self.completed_units,
                total_units=self.total_units,
            )
            if self.percent != expected:
                raise ValueError("progress percent must be derived from trusted units")
        if self.status == PreparationProgressStatus.completed and self.percent != 100:
            raise ValueError("completed progress requires 100 percent")
        return self


class PreparationProgressUpdate(_RagiContract):
    stage: PreparationProgressStage
    status: PreparationProgressStatus = PreparationProgressStatus.running
    completed_units: int = Field(ge=0, le=1_000_000_000)
    total_units: int | None = Field(default=None, ge=1, le=1_000_000_000)
    unit: PreparationProgressUnit
    safe_message: PreparationProgressMessage | None = None

    @model_validator(mode="after")
    def _units_are_bounded(self) -> PreparationProgressUpdate:
        if self.total_units is not None and self.completed_units > self.total_units:
            raise ValueError("completed progress units cannot exceed the total")
        return self


class IngestionOutcome(StrEnum):
    ingested = "ingested"
    duplicate = "duplicate"
    quarantined = "quarantined"


class IndexingOutcome(StrEnum):
    published = "published"
    validated = "validated"
    deactivated = "deactivated"
    removed = "removed"


class LearnedArtifactKind(StrEnum):
    lexical = "lexical"
    dense = "dense"
    internal_references = "internal_references"


class LearnedArtifactAction(StrEnum):
    build = "build"
    rebuild = "rebuild"
    validate = "validate"
    deactivate = "deactivate"


UPLOAD_TRANSITIONS: dict[UploadState, frozenset[UploadState]] = {
    UploadState.receiving: frozenset({UploadState.validated, UploadState.abandoned}),
    UploadState.validated: frozenset({UploadState.admitted, UploadState.abandoned}),
    UploadState.admitted: frozenset(),
    UploadState.abandoned: frozenset(),
}

JOB_TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    JobState.queued: frozenset({JobState.leased, JobState.terminal_failure}),
    JobState.leased: frozenset(
        {JobState.running, JobState.retryable_failure, JobState.terminal_failure}
    ),
    JobState.running: frozenset(
        {JobState.completed, JobState.retryable_failure, JobState.terminal_failure}
    ),
    JobState.retryable_failure: frozenset({JobState.queued, JobState.terminal_failure}),
    JobState.completed: frozenset(),
    JobState.terminal_failure: frozenset(),
}


def assert_upload_transition(before: UploadState, after: UploadState) -> None:
    if after not in UPLOAD_TRANSITIONS[before]:
        raise ValueError(f"illegal upload transition: {before.value} -> {after.value}")


def assert_job_transition(before: JobState, after: JobState) -> None:
    if after not in JOB_TRANSITIONS[before]:
        raise ValueError(f"illegal job transition: {before.value} -> {after.value}")


class UploadRecord(_RagiContract):
    preparation: PdfPreparationPolicy | None = None
    upload_id: str = Field(min_length=1, max_length=300)
    original_name: str = Field(min_length=1, max_length=500)
    byte_size: int = Field(ge=0)
    state: UploadState
    received_at: str = Field(min_length=1, max_length=100)
    updated_at: str = Field(min_length=1, max_length=100)
    staging_relative_path: str | None = Field(default=None, max_length=1_000)
    admitted_relative_path: str | None = Field(default=None, max_length=1_000)
    raw_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    reason_code: str | None = Field(default=None, max_length=200)
    idempotency_key: str | None = Field(default=None, max_length=300)
    declared_language: str | None = Field(default=None, min_length=1, max_length=100)
    recovery_of_upload_id: str | None = Field(default=None, min_length=1, max_length=300)
    recovery_action: Literal["retry", "replacement"] | None = None

    @field_validator("staging_relative_path", "admitted_relative_path")
    @classmethod
    def _relative_confined_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("upload paths must be confined relative paths")
        return path.as_posix()

    @model_validator(mode="after")
    def _state_payload_is_closed(self) -> UploadRecord:
        if (self.recovery_of_upload_id is None) != (self.recovery_action is None):
            raise ValueError("recovery uploads require both an original and an action")
        if self.state == UploadState.receiving:
            if self.staging_relative_path is None:
                raise ValueError("receiving uploads require a staging path")
            if self.raw_digest is not None or self.admitted_relative_path is not None:
                raise ValueError("receiving uploads cannot claim validation or admission")
        elif self.state == UploadState.validated:
            if not (self.byte_size > 0 and self.raw_digest and self.staging_relative_path):
                raise ValueError("validated uploads require bytes, a digest, and a staging path")
            if self.admitted_relative_path is not None:
                raise ValueError("validated uploads cannot claim admission")
        elif self.state == UploadState.admitted:
            if not (self.byte_size > 0 and self.raw_digest and self.admitted_relative_path):
                raise ValueError("admitted uploads require bytes, a digest, and an inbox path")
            if not self.admitted_relative_path.startswith("inbox/"):
                raise ValueError("admitted upload paths must be under inbox/")
        elif not self.reason_code:
            raise ValueError("abandoned uploads require a reason code")
        return self


class JobRecord(_RagiContract):
    job_id: str = Field(min_length=1, max_length=300)
    kind: JobKind
    state: JobState
    created_at: str = Field(min_length=1, max_length=100)
    updated_at: str = Field(min_length=1, max_length=100)
    attempt_count: int = Field(ge=0, le=1_000)
    upload_id: str | None = Field(default=None, max_length=300)
    message_id: str | None = Field(default=None, max_length=300)
    generation_id: str | None = Field(default=None, max_length=500)
    component_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    idempotency_key: str | None = Field(default=None, max_length=300)
    lease_owner: str | None = Field(default=None, max_length=300)
    lease_expires_at: str | None = Field(default=None, max_length=100)
    ingestion_outcome: IngestionOutcome | None = None
    chat_outcome: TerminalOutcomeKind | None = None
    indexing_outcome: IndexingOutcome | None = None
    result_id: str | None = Field(default=None, max_length=300)
    error_code: str | None = Field(default=None, max_length=200)
    retryable: bool = False

    @model_validator(mode="after")
    def _kind_state_and_result_are_closed(self) -> JobRecord:
        if self.kind == JobKind.ingestion:
            if (
                not self.upload_id
                or self.message_id is not None
                or self.generation_id is not None
                or self.component_profile_digest is not None
            ):
                raise ValueError("ingestion jobs require only an upload ID")
        elif self.kind == JobKind.chat:
            if (
                not self.message_id
                or self.upload_id is not None
                or self.generation_id is not None
                or self.component_profile_digest is not None
            ):
                raise ValueError("chat jobs require only a message ID")
        elif (
            self.upload_id is not None
            or self.message_id is not None
            or self.generation_id is None
            or self.component_profile_digest is None
        ):
            raise ValueError("index jobs require one generation and component profile")

        leased = self.state in {JobState.leased, JobState.running}
        if leased and not (self.lease_owner and self.lease_expires_at):
            raise ValueError("leased and running jobs require an owner and expiry")
        if not leased and (self.lease_owner or self.lease_expires_at):
            raise ValueError("non-leased jobs cannot retain lease fields")

        if self.state == JobState.completed:
            if not self.result_id:
                raise ValueError("completed jobs require a result identity")
            if self.kind == JobKind.ingestion:
                if (
                    self.ingestion_outcome is None
                    or self.chat_outcome is not None
                    or self.indexing_outcome is not None
                ):
                    raise ValueError("ingestion jobs require an ingestion outcome")
            elif self.kind == JobKind.chat:
                if (
                    self.chat_outcome is None
                    or self.ingestion_outcome is not None
                    or self.indexing_outcome is not None
                ):
                    raise ValueError("chat jobs require a RAG outcome")
            elif (
                self.indexing_outcome is None
                or self.ingestion_outcome is not None
                or self.chat_outcome is not None
            ):
                raise ValueError("index jobs require an indexing outcome")
            if self.error_code is not None or self.retryable:
                raise ValueError("completed jobs cannot contain execution failures")
        else:
            if (
                self.ingestion_outcome is not None
                or self.chat_outcome is not None
                or self.indexing_outcome is not None
            ):
                raise ValueError("only completed jobs may contain domain outcomes")
            if self.result_id is not None:
                raise ValueError("only completed jobs may bind a result identity")

        if self.state == JobState.retryable_failure:
            if not self.error_code or not self.retryable:
                raise ValueError("retryable failures require a retryable error code")
        elif self.state == JobState.terminal_failure:
            if not self.error_code or self.retryable:
                raise ValueError("terminal failures require a non-retryable error code")
        elif self.error_code is not None:
            raise ValueError("non-failed jobs cannot contain an error code")
        return self


class JobEvent(_RagiContract):
    event_id: int = Field(ge=1)
    job_id: str = Field(min_length=1, max_length=300)
    event_type: str = Field(min_length=1, max_length=100)
    state: JobState
    occurred_at: str = Field(min_length=1, max_length=100)
    safe_message: str | None = Field(default=None, max_length=1_000)
    progress_stage: QuestionProgressStage | None = None
    progress_status: QuestionProgressStatus | None = None
    working_context: QuestionWorkingContext | None = None
    preparation_progress: JobProgressSnapshot | None = None

    @model_validator(mode="before")
    @classmethod
    def _derive_progress_fields(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        parsed = parse_question_progress_event_type(str(value.get("event_type", "")))
        if parsed is None:
            return value
        return {
            **value,
            "progress_stage": parsed[0],
            "progress_status": parsed[1],
        }


class JobAttemptRecord(_RagiContract):
    attempt_id: str = Field(min_length=1, max_length=400)
    job_id: str = Field(min_length=1, max_length=300)
    attempt_number: int = Field(ge=1, le=1_000)
    run_id: str = Field(min_length=1, max_length=500)
    state: JobState
    started_at: str = Field(min_length=1, max_length=100)
    updated_at: str = Field(min_length=1, max_length=100)
    completed_at: str | None = Field(default=None, max_length=100)
    result_id: str | None = Field(default=None, max_length=300)
    error_code: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def _attempt_is_closed(self) -> JobAttemptRecord:
        if self.state in {JobState.queued, JobState.retryable_failure}:
            if self.state == JobState.queued:
                raise ValueError("attempt records cannot be queued")
        terminal = self.state in {
            JobState.completed,
            JobState.retryable_failure,
            JobState.terminal_failure,
        }
        if terminal != (self.completed_at is not None):
            raise ValueError("terminal attempt state and completion time must agree")
        if self.state == JobState.completed and not self.result_id:
            raise ValueError("completed attempts require a result identity")
        if self.state in {JobState.retryable_failure, JobState.terminal_failure}:
            if not self.error_code:
                raise ValueError("failed attempts require an error code")
        return self


class RepositorySummary(_RagiContract):
    document_count: int = Field(ge=0)
    source_leaf_count: int = Field(ge=0)
    wiki_entry_count: int = Field(ge=0)
    verified_claim_count: int = Field(ge=0)
    waiting_ingestion_count: int = Field(ge=0)
    processing_ingestion_count: int = Field(ge=0)
    attention_ingestion_count: int = Field(
        ge=0,
        description="Distinct failed or quarantined files absent from the active corpus and not being retried; acknowledgements do not change this count.",
    )
    active_corpus_generation_id: str | None = Field(default=None, max_length=300)
    active_wiki_generation_id: str | None = Field(default=None, max_length=300)
    last_corpus_update: str | None = Field(default=None, max_length=100)
    degraded_reasons: tuple[str, ...] = Field(default_factory=tuple, max_length=50)


class LearnedComponentReadinessView(_RagiContract):
    kind: LearnedArtifactKind
    required: bool
    state: Literal[
        "disabled",
        "corpus_not_ready",
        "not_ready",
        "indexing",
        "ready",
        "deactivated",
        "failed",
    ]
    generation_id: str | None = Field(default=None, max_length=500)
    component_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    manifest_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    active_job: JobRecord | None = None
    retryable_job: JobRecord | None = None
    terminal_job: JobRecord | None = None
    progress: JobProgressSnapshot | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    reason_code: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def _identity_matches_state(self) -> LearnedComponentReadinessView:
        if self.state == "disabled":
            if (
                self.required
                or self.generation_id is not None
                or self.active_job is not None
                or self.retryable_job is not None
                or self.terminal_job is not None
                or self.progress is not None
            ):
                raise ValueError("disabled learned component cannot claim active work")
            return self
        if self.state != "corpus_not_ready" and (
            self.generation_id is None or self.component_profile_digest is None
        ):
            raise ValueError("learned component state requires generation and profile")
        if self.state == "indexing" and self.active_job is None:
            raise ValueError("indexing state requires an active durable job")
        if self.state != "indexing" and self.active_job is not None:
            raise ValueError("only indexing state can expose an active job")
        if self.progress is not None and (
            self.active_job is None
            or self.progress.job_id != self.active_job.job_id
            or self.progress.attempt_number != self.active_job.attempt_count
        ):
            raise ValueError("learned component progress differs from its active job")
        if self.retryable_job is not None and (
            self.state != "failed" or self.retryable_job.state != JobState.retryable_failure
        ):
            raise ValueError("retryable learned work requires a failed component")
        if self.terminal_job is not None and (
            self.state != "failed" or self.terminal_job.state != JobState.terminal_failure
        ):
            raise ValueError("terminal learned work requires a failed component")
        if self.state == "ready" and self.manifest_digest is None:
            raise ValueError("ready learned component requires a manifest")
        if self.state not in {"ready", "deactivated"} and self.manifest_digest is not None:
            raise ValueError("non-published learned component cannot expose a manifest")
        expected_job_kind = {
            LearnedArtifactKind.lexical: JobKind.paragraph_lexical_index,
            LearnedArtifactKind.dense: JobKind.dense_index,
            LearnedArtifactKind.internal_references: JobKind.internal_reference_projection,
        }[self.kind]
        for job in (self.active_job, self.retryable_job, self.terminal_job):
            if job is None:
                continue
            if (
                job.kind != expected_job_kind
                or job.generation_id != self.generation_id
                or job.component_profile_digest != self.component_profile_digest
            ):
                raise ValueError("learned component job identity differs from its artifact")
        return self


class LearnedProviderReadinessView(_RagiContract):
    required: bool
    state: Literal["disabled", "unchecked", "ready", "not_ready"]
    model_profile_id: str | None = Field(default=None, max_length=300)
    model_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    install_name: str | None = Field(default=None, max_length=300)
    output_dimensions: int | None = Field(default=None, ge=1, le=65_536)
    observed_runtime_version: str | None = Field(default=None, max_length=200)
    reason_code: str | None = Field(default=None, max_length=200)
    recovery_message: str | None = Field(default=None, max_length=1000, exclude_if=lambda value: value is None)


class OllamaCompatibilityAcceptanceSubmission(_RagiContract):
    confirmation: str = Field(min_length=1, max_length=500)


class CorpusPreparationProgressView(_RagiContract):
    generation_id: str = Field(min_length=1, max_length=500)
    state: Literal["waiting", "indexing", "blocked", "failed", "ready"]
    percent: int | None = Field(default=None, ge=0, le=100)
    active_stage: PreparationProgressStage | None = None
    components: tuple[LearnedComponentReadinessView, ...] = Field(max_length=10)
    revision: int = Field(ge=0)
    explanation: Literal[
        "Progress measures completed preparation work, not remaining time"
    ] = "Progress measures completed preparation work, not remaining time"

    @model_validator(mode="after")
    def _aggregate_is_generation_bound(self) -> CorpusPreparationProgressView:
        required = tuple(component for component in self.components if component.required)
        if not required:
            raise ValueError("corpus preparation requires at least one component")
        if any(component.generation_id != self.generation_id for component in required):
            raise ValueError("corpus preparation components differ from its generation")
        if self.state == "ready" and self.percent != 100:
            raise ValueError("ready corpus preparation requires 100 percent")
        if self.state == "blocked" and self.percent is not None:
            raise ValueError("blocked corpus preparation must be indeterminate")
        if self.state != "indexing" and self.active_stage is not None:
            raise ValueError("only indexing corpus preparation has an active stage")
        return self


class DocumentRoutingHardeningMeasurementView(_RagiContract):
    measurement_id: str = Field(min_length=1, max_length=500)
    indexing_duration_ms: float = Field(ge=0)
    index_byte_size: int = Field(ge=0)
    dense_matrix_byte_size: int = Field(ge=0)
    indexed_document_count: int = Field(ge=0)
    route_duration_ms: float = Field(ge=0)
    local_query_duration_ms: float = Field(ge=0)
    recovery_duration_ms: float = Field(ge=0)
    peak_traced_memory_bytes: int = Field(ge=0)
    routed_document_count: int = Field(ge=0)
    recovery_document_count: int = Field(ge=0)
    route_lexical_candidate_count: int = Field(ge=0)
    route_learned_candidate_count: int = Field(ge=0)
    route_fused_candidate_count: int = Field(ge=0)
    phase4_local_candidate_work_count: int = Field(ge=0)
    phase4_local_candidate_count: int = Field(ge=0)
    phase5_local_candidate_count: int = Field(ge=0)
    pre_assessment_candidate_count: int = Field(ge=0)
    measured_request_count: int = Field(ge=1)
    fallback_count: int = Field(ge=0)
    local_embedding_input_count: int = Field(ge=0)
    local_embedding_computed_count: int = Field(ge=0)
    local_embedding_reused_count: int = Field(ge=0)
    local_embedding_batch_count: int = Field(ge=0)
    query_vector_dispatch_count: int = Field(ge=0)
    query_vector_reuse_count: int = Field(ge=0)
    added_query_vector_dispatch_count: int = Field(ge=0)
    service_semantic_call_count: int = Field(ge=0)
    added_service_semantic_call_count: int = Field(ge=0)
    semantic_input_count: int = Field(ge=0)
    provider_input_token_count: int = Field(ge=0)
    provider_output_token_count: int = Field(ge=0)
    disclosure_count: int = Field(ge=0)
    evidence_count: int = Field(ge=0)
    evidence_pack_character_count: int = Field(ge=0)
    citation_count: int = Field(ge=0)
    claim_count: int = Field(ge=0)
    composition_count: int = Field(ge=0)
    factual_review_count: int = Field(ge=0)
    usefulness_review_count: int = Field(ge=0)


class DocumentRoutingRollbackView(_RagiContract):
    rollback_record_id: str = Field(min_length=1, max_length=500)
    action: Literal["deactivate_explicit_document_routing"]
    retained_index: bool
    retained_observations: bool
    ordinary_profile_unchanged: bool
    baseline_application_profile_digest: str = Field(pattern=SHA256_PATTERN)
    baseline_retrieval_profile_digest: str = Field(pattern=SHA256_PATTERN)


class DocumentRoutingHardeningReadinessView(_RagiContract):
    activation: Literal["explicit_development_only"] = "explicit_development_only"
    overall_state: Literal["ready", "not_ready", "failed", "deactivated"]
    route_state: Literal[
        "ready",
        "not_ready",
        "indexing",
        "stale",
        "corrupt",
        "failed",
        "deactivated",
        "unauthenticated",
        "access_mismatch",
        "cancelled",
    ]
    local_retrieval_state: Literal[
        "ready",
        "not_ready",
        "indexing",
        "stale",
        "corrupt",
        "deactivated",
        "unauthenticated",
        "access_mismatch",
        "cancelled",
    ]
    recovery_state: Literal[
        "ready",
        "not_ready",
        "unsupported_structure_scope",
        "cancelled",
    ]
    generation_id: str = Field(min_length=1, max_length=500)
    access_scope_digest: str = Field(pattern=SHA256_PATTERN)
    routing_index_profile_digest: str = Field(pattern=SHA256_PATTERN)
    route_profile_digest: str = Field(pattern=SHA256_PATTERN)
    local_profile_digest: str = Field(pattern=SHA256_PATTERN)
    recovery_profile_digest: str = Field(pattern=SHA256_PATTERN)
    routing_manifest_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    measurement_id: str | None = Field(default=None, max_length=500)
    rollback_record_id: str = Field(min_length=1, max_length=500)
    measurement: DocumentRoutingHardeningMeasurementView | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    rollback: DocumentRoutingRollbackView
    limitation_code: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def _state_and_limitation_agree(self) -> DocumentRoutingHardeningReadinessView:
        all_ready = (
            self.route_state == "ready"
            and self.local_retrieval_state == "ready"
            and self.recovery_state == "ready"
        )
        if self.overall_state == "ready":
            if not all_ready or self.routing_manifest_digest is None or self.measurement_id is None:
                raise ValueError("ready routing hardening requires every verified layer")
            if self.limitation_code is not None:
                raise ValueError("ready routing hardening cannot report a limitation")
        elif self.limitation_code is None:
            raise ValueError("non-ready routing hardening requires a typed limitation")
        if bool(self.measurement_id) != bool(self.measurement):
            raise ValueError("hardening measurement summary differs from its identity")
        if self.measurement is not None and (
            self.measurement.measurement_id != self.measurement_id
        ):
            raise ValueError("hardening measurement identity differs from its summary")
        if self.rollback.rollback_record_id != self.rollback_record_id:
            raise ValueError("hardening rollback identity differs from its summary")
        return self


class LearnedRetrievalReadinessView(_RagiContract):
    selected: bool
    retrieval_profile_id: str = Field(min_length=1, max_length=300)
    overall_state: Literal["disabled", "corpus_not_ready", "not_ready", "indexing", "ready"]
    fusion_profile_id: str | None = Field(default=None, max_length=300)
    provider: LearnedProviderReadinessView
    reranker_provider: LearnedProviderReadinessView = LearnedProviderReadinessView(
        required=False,
        state="disabled",
    )
    lexical_index: LearnedComponentReadinessView = Field(
        default=LearnedComponentReadinessView(
            kind=LearnedArtifactKind.lexical,
            required=False,
            state="disabled",
        ),
        exclude_if=lambda value: not value.required and value.state == "disabled",
    )
    dense_index: LearnedComponentReadinessView
    internal_references: LearnedComponentReadinessView
    preparation: CorpusPreparationProgressView | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    document_routing: LearnedComponentReadinessView | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    document_routing_hardening: DocumentRoutingHardeningReadinessView | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    setup_command: str | None = Field(default=None, max_length=1_000)
    rollback_command: str = Field(min_length=1, max_length=1_000)


class LearnedArtifactActionSubmission(_RagiContract):
    kind: LearnedArtifactKind
    action: LearnedArtifactAction
    confirmation: str | None = Field(default=None, max_length=1_500)


class LearnedArtifactActionView(_RagiContract):
    action: LearnedArtifactAction
    kind: LearnedArtifactKind
    readiness: LearnedRetrievalReadinessView
    job: JobRecord | None = None


class DocumentView(_RagiContract):
    document_id: str = Field(min_length=1, max_length=300)
    original_name: str = Field(min_length=1, max_length=500)
    raw_digest: str = Field(pattern=SHA256_PATTERN)
    ingested_at: str = Field(min_length=1, max_length=100)
    source_leaf_count: int = Field(ge=0)
    corpus_generation_id: str = Field(min_length=1, max_length=300)


class DocumentPage(_RagiContract):
    generation_id: str | None = Field(default=None, max_length=300)
    items: tuple[DocumentView, ...] = Field(max_length=200)
    next_cursor: str | None = Field(default=None, max_length=2_000)
    document_routing: LearnedComponentReadinessView | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )


class CorpusMutationView(_RagiContract):
    action: Literal["document_removed", "corpus_reset"]
    removed_document_ids: tuple[str, ...] = Field(max_length=10_000)
    previous_corpus_generation_id: str | None = Field(default=None, max_length=300)
    active_corpus_generation_id: str | None = Field(default=None, max_length=300)
    wiki_cleared: bool
    question_graph_cleared: bool


class IngestionQueueItem(_RagiContract):
    job: JobRecord
    upload: UploadRecord
    acknowledged: bool = False
    superseded_by_active_document: bool = False
    reason: str | None = Field(default=None, max_length=4_000)
    progress: JobProgressSnapshot | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def _progress_matches_job(self) -> IngestionQueueItem:
        if self.progress is not None and (
            self.job.kind != JobKind.ingestion
            or self.progress.job_id != self.job.job_id
            or self.progress.job_kind != self.job.kind
            or self.progress.attempt_number != self.job.attempt_count
        ):
            raise ValueError("ingestion queue progress differs from its job")
        return self


class DocumentPreparationView(_RagiContract):
    generation_id: str | None = Field(default=None, max_length=500)
    documents: tuple[IngestionQueueItem, ...] = Field(max_length=1_000)
    corpus: CorpusPreparationProgressView | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    readiness_state: Literal[
        "disabled", "corpus_not_ready", "not_ready", "indexing", "ready"
    ]
    revision: int = Field(ge=0)

    @model_validator(mode="after")
    def _corpus_matches_generation(self) -> DocumentPreparationView:
        if self.corpus is not None and self.corpus.generation_id != self.generation_id:
            raise ValueError("corpus preparation differs from the active generation")
        return self


class JobEventPage(_RagiContract):
    items: tuple[JobEvent, ...] = Field(max_length=1_000)
    latest_event_id: int = Field(ge=0)


class GraphPosition(_RagiContract):
    x: float = Field(ge=-1, le=1)
    y: float = Field(ge=-1, le=1)


WIKI_GRAPH_LABEL_LIMIT = 500


class GraphNode(_RagiContract):
    node_id: str = Field(min_length=1, max_length=500)
    node_type: Literal["entry", "revision", "claim", "source_leaf"]
    label: str = Field(min_length=1, max_length=WIKI_GRAPH_LABEL_LIMIT)
    entry_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=1_000)
    semantic_position: GraphPosition | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )


class GraphEdge(_RagiContract):
    edge_id: str = Field(min_length=1, max_length=500)
    source_id: str = Field(min_length=1, max_length=500)
    target_id: str = Field(min_length=1, max_length=500)
    edge_type: Literal["active_revision", "contains_claim", "supported_by"]


class WikiGraphView(_RagiContract):
    generation_id: str = Field(min_length=1, max_length=300)
    nodes: tuple[GraphNode, ...] = Field(max_length=10_000)
    edges: tuple[GraphEdge, ...] = Field(max_length=30_000)
    truncated: bool = False

    @model_validator(mode="after")
    def _graph_is_closed(self) -> WikiGraphView:
        node_ids = [node.node_id for node in self.nodes]
        edge_ids = [edge.edge_id for edge in self.edges]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("wiki graph contains duplicate node IDs")
        if len(edge_ids) != len(set(edge_ids)):
            raise ValueError("wiki graph contains duplicate edge IDs")
        known = set(node_ids)
        if any(edge.source_id not in known or edge.target_id not in known for edge in self.edges):
            raise ValueError("wiki graph edge references an unknown graph node")
        return self


class WikiEntryView(_RagiContract):
    entry_id: str = Field(min_length=1, max_length=300)
    revision_id: str = Field(min_length=1, max_length=300)
    title: str = Field(min_length=1, max_length=500)
    answer_text: str = Field(min_length=1, max_length=100_000)
    answer_presentation: QuestionAnswerPresentation | None = None
    verified_at: str = Field(min_length=1, max_length=100)
    expires_at: str = Field(min_length=1, max_length=100)
    claim_ids: tuple[str, ...] = Field(min_length=1, max_length=1_000)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=1_000)
    source_revalidation: Literal["current", "stale", "unavailable"]
    aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    limitations: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    claims: tuple[WikiClaimView, ...] = Field(default_factory=tuple, max_length=500)
    citations: tuple[WikiCitationBindingView, ...] = Field(
        default_factory=tuple,
        max_length=1_000,
    )


class WikiClaimView(_RagiContract):
    claim_id: str = Field(min_length=1, max_length=300)
    claim_text: str = Field(min_length=1, max_length=20_000)
    evidence_ids: tuple[str, ...] = Field(min_length=1, max_length=500)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=500)


class WikiCitationBindingView(_RagiContract):
    evidence_id: str = Field(min_length=1, max_length=300)
    source_leaf_id: str = Field(min_length=1, max_length=300)
    document_id: str = Field(min_length=1, max_length=300)
    citation_label: str = Field(min_length=1, max_length=2_000)
    source_content_digest: str = Field(pattern=SHA256_PATTERN)
    current: bool
    document_name: str | None = Field(default=None, max_length=500)
    page_index: int | None = Field(default=None, ge=0)
    excerpt: str | None = Field(default=None, max_length=20_000)


class WikiEntrySummary(_RagiContract):
    entry_id: str = Field(min_length=1, max_length=300)
    revision_id: str = Field(min_length=1, max_length=300)
    title: str = Field(min_length=1, max_length=500)
    aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    verified_at: str = Field(min_length=1, max_length=100)
    expires_at: str = Field(min_length=1, max_length=100)
    source_revalidation: Literal["current", "stale", "unavailable"]


class WikiEntryPage(_RagiContract):
    generation_id: str = Field(min_length=1, max_length=300)
    items: tuple[WikiEntrySummary, ...] = Field(max_length=200)
    next_cursor: str | None = Field(default=None, max_length=2_000)


class CitationView(_RagiContract):
    publication: SourcePublication | None = Field(default=None, exclude_if=lambda value: value is None)
    evidence_id: str = Field(min_length=1, max_length=300)
    document_id: str = Field(min_length=1, max_length=300)
    document_name: str = Field(min_length=1, max_length=500)
    page_index: int | None = Field(default=None, ge=0)
    source_leaf_id: str = Field(min_length=1, max_length=300)
    content_digest: str = Field(pattern=SHA256_PATTERN)
    excerpt: str = Field(min_length=1, max_length=CITATION_EXCERPT_LIMIT)
    excerpt_ranges: tuple[tuple[_SourceOffset, _SourceOffset], ...] = Field(
        default=(),
        max_length=(CITATION_EXCERPT_LIMIT + len(CITATION_EXCERPT_SEPARATOR))
        // (1 + len(CITATION_EXCERPT_SEPARATOR)),
        exclude_if=lambda value: not value,
        description="Zero-based half-open character ranges within the original source leaf.",
    )
    passage_unavailable: bool = Field(default=False, exclude_if=lambda value: not value)
    reviewed_context: str | None = Field(
        default=None, min_length=1, max_length=100_000, exclude_if=lambda value: value is None,
        description="Authenticated inspected context of a released claim's bound source; not an additional claim.",
    )
    reviewed_context_range: tuple[_SourceOffset, _SourceOffset] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    current: bool = True
    saved_project: SavedProjectVersion | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def _validate_excerpt(self) -> CitationView:
        if (self.reviewed_context is None) != (self.reviewed_context_range is None):
            raise ValueError("reviewed citation context requires both text and range")
        if self.reviewed_context is not None and self.reviewed_context_range is not None:
            start, end = self.reviewed_context_range
            if end <= start or len(self.reviewed_context) != end - start:
                raise ValueError("reviewed citation context length does not match its range")
        if self.passage_unavailable:
            if self.excerpt_ranges or self.excerpt != PASSAGE_UNAVAILABLE:
                raise ValueError("an unavailable passage requires the unavailability message and no ranges")
            return self

        previous_end = 0
        excerpt_position = 0
        for index, (start, end) in enumerate(self.excerpt_ranges):
            if start < previous_end or end <= start:
                raise ValueError("citation excerpt ranges must be ordered, nonoverlapping and nonempty")
            if index:
                if not self.excerpt.startswith(CITATION_EXCERPT_SEPARATOR, excerpt_position):
                    raise ValueError("citation excerpt is missing a separator between ranges")
                excerpt_position += len(CITATION_EXCERPT_SEPARATOR)
            excerpt_position += end - start
            previous_end = end
        if self.excerpt_ranges and excerpt_position != len(self.excerpt):
            raise ValueError("citation excerpt length does not match its ranges")
        return self


class AnswerShortfallView(_RagiContract):
    shortfall_id: str = Field(pattern=r"^shortfall:sha256:[0-9a-f]{64}$")
    category: str = Field(min_length=1, max_length=100)
    requirement_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    answer_unit_indexes: tuple[int, ...] = Field(default_factory=tuple, max_length=100)
    claim_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    message: str = Field(min_length=1, max_length=4_000)
    recoverable: bool
    origin_task: str = Field(min_length=1, max_length=200)
    validated_action: Literal["omit_unit", "publish_partial", "publish_checkpoint"]
    evidence_pack_digest: str = Field(pattern=SHA256_PATTERN)
    answer_contract_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    visibility: Literal["evidence", "processing"]


class HierarchicalDocumentTechnicalDetailsView(_RagiContract):
    details_version: Literal[
        "ragi-hierarchical-document-technical-details.v1",
        "ragi-hierarchical-document-technical-details.v2",
        "ragi-hierarchical-document-technical-details.v3",
    ] = "ragi-hierarchical-document-technical-details.v3"
    execution_trace_digest: str = Field(pattern=SHA256_PATTERN)
    disposition: Literal[
        "answer_complete",
        "answer_partial",
        "focused_fallback",
        "cancelled",
        "scope_reading_failed",
        "consolidation_blocked",
        "synthesis_failed",
    ]
    reason_code: str = Field(min_length=1, max_length=200)
    accounting_disposition: Literal["exact_tokenizer", "conservative_upper_bound", "unavailable"]
    input_scope_complete: bool
    document_count: int = Field(ge=0, le=4)
    scope_count: int = Field(ge=0, le=8)
    source_unit_count: int = Field(ge=0, le=4_096)
    admitted_input_tokens: int = Field(ge=0, le=600_000)
    disclosed_source_characters: int = Field(ge=0, le=720_000)
    checkpoint_count: int = Field(ge=0, le=8)
    finding_count: int = Field(ge=0, le=128)
    expected_scope_count: int = Field(default=0, ge=0, le=8)
    successful_scope_count: int = Field(default=0, ge=0, le=8)
    failed_scope_count: int = Field(default=0, ge=0, le=8)
    failed_scope_ordinals: tuple[int, ...] = Field(default_factory=tuple, max_length=8)
    failed_scope_codes: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    validated_finding_count: int = Field(default=0, ge=0, le=256)
    rejected_finding_count: int = Field(default=0, ge=0, le=256)
    reduced_confidence_finding_count: int = Field(default=0, ge=0, le=256)
    reduction_level: int | None = Field(default=None, ge=0, le=1)
    source_content_recorded: Literal[False] = False

    @model_validator(mode="after")
    def _recovery_projection_is_closed(self) -> HierarchicalDocumentTechnicalDetailsView:
        if self.details_version == "ragi-hierarchical-document-technical-details.v1":
            return self
        if (
            self.details_version == "ragi-hierarchical-document-technical-details.v2"
            and self.disposition == "answer_partial"
        ):
            raise ValueError("version-2 hierarchical details cannot claim partial answer")
        if self.scope_count != self.expected_scope_count:
            raise ValueError("hierarchical details expected scope count differs")
        if self.checkpoint_count != self.successful_scope_count:
            raise ValueError("hierarchical details successful scope count differs")
        if self.failed_scope_count != len(self.failed_scope_ordinals) or (
            self.failed_scope_count != len(self.failed_scope_codes)
        ):
            raise ValueError("hierarchical details failed scope bindings differ")
        if len(self.failed_scope_ordinals) != len(set(self.failed_scope_ordinals)):
            raise ValueError("hierarchical details repeat a failed scope")
        if any(
            ordinal < 1 or ordinal > self.expected_scope_count
            for ordinal in self.failed_scope_ordinals
        ):
            raise ValueError("hierarchical details failed scope exceeds admission")
        if self.successful_scope_count + self.failed_scope_count > self.expected_scope_count:
            raise ValueError("hierarchical details settled scopes exceed admission")
        if self.input_scope_complete != (
            self.expected_scope_count > 0
            and self.successful_scope_count == self.expected_scope_count
            and self.failed_scope_count == 0
        ):
            raise ValueError("hierarchical details input-scope completion differs")
        if self.reduced_confidence_finding_count > self.validated_finding_count:
            raise ValueError("hierarchical details reduced findings exceed validated findings")
        return self


class SavedProjectVersion(_RagiContract):
    project_id: ProjectId
    title: str = Field(min_length=1, max_length=200)
    version_id: str = Field(pattern=r"^knowledge-body-version:[0-9a-f]{32}$")
    manifest_digest: str = Field(pattern=SHA256_PATTERN)
    corpus_generation_id: str | None = Field(default=None, min_length=1, max_length=300)


class ChatProjectScope(_RagiContract):
    projects: tuple[SavedProjectVersion, ...] = Field(min_length=1)
    explicit_selection: bool


class ProjectSearchOutcome(StrEnum):
    not_searched = "not_searched"
    searched = "searched"
    no_evidence = "no_evidence"
    unavailable = "unavailable"
    budget_exhausted = "budget_exhausted"


class PaperReading(_RagiContract):
    """Original PDF pages contributing text. A listed page may supply only a passage."""

    document_id: str = Field(min_length=1, max_length=300)
    name: str = Field(min_length=1, max_length=500)
    pages: tuple[int, ...] = Field(min_length=1)
    included: int = Field(gt=0)
    available: int = Field(gt=0)

    @model_validator(mode="after")
    def _check_pages(self) -> PaperReading:
        if (self.included > self.available or len(self.pages) > self.included
                or self.pages[0] < 1 or self.pages != tuple(sorted(set(self.pages)))):
            raise ValueError("invalid paper reading")
        return self


class FocusedSearch(_RagiContract):
    """Count new original lines only. A search result does not establish scientific support."""

    by: Literal["reader", "writer", "reviewer"]
    document_id: str | None = Field(default=None, min_length=1, max_length=300)
    added_lines: int = Field(ge=0)


class TopicSearchReading(_RagiContract):
    """What was searched locally and which originals were admitted for this question."""

    method: Literal["semantic_and_keyword.v1"] = "semantic_and_keyword.v1"
    eligible_documents: int = Field(gt=0)
    indexed_documents: int = Field(gt=0)
    indexed_paragraphs: int = Field(gt=0)
    questions: int = Field(ge=1, le=9)
    follow_ups: tuple[FocusedSearch, ...] = Field(
        default=(), max_length=5, exclude_if=lambda value: not value,
    )
    source_characters: int = Field(gt=0, le=180_000)
    papers: tuple[PaperReading, ...] = Field(min_length=1, max_length=26)
    reading_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _check_scope(self) -> TopicSearchReading:
        counts = {p.document_id: p.included for p in self.papers}
        before = sum(f.by == "reader" for f in self.follow_ups)
        if (
            not 1 <= self.questions - len(self.follow_ups) <= 4
            or before > 3 or len(self.follow_ups) - before > 2
            or any(f.by != "reader" for f in self.follow_ups[:before])
            or sum(f.added_lines for f in self.follow_ups) >= sum(counts.values())
        ):
            raise ValueError("inconsistent follow-up search counts")
        for search in self.follow_ups:
            if search.document_id is not None:
                if counts.get(search.document_id, 0) <= search.added_lines:
                    raise ValueError("unknown or inconsistent follow-up document")
                counts[search.document_id] -= search.added_lines
        if (not len(self.papers) <= self.indexed_documents <= self.eligible_documents
                or self.indexed_documents > self.indexed_paragraphs
                or len({p.document_id for p in self.papers}) != len(self.papers)):
            raise ValueError("invalid search coverage")
        return self


class ProjectSearchStatus(_RagiContract):
    project_id: ProjectId
    outcome: ProjectSearchOutcome
    search_count: int = Field(ge=0)
    admitted_evidence_count: int = Field(ge=0)
    cited_evidence_count: int = Field(ge=0)
    reading: TopicSearchReading | None = Field(default=None, exclude_if=lambda v: v is None)


class TimeExtensionRequest(_RagiContract):
    phase: Literal["search", "reasoning", "calls"] = "reasoning"
    additional_calls: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    request_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    minimum_minutes: int = Field(ge=1)


class CallExtensionGrant(_RagiContract):
    request_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    continue_answer: Literal[True]


class TimeExtensionGrant(_RagiContract):
    request_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    minutes: int = Field(ge=1, le=60, strict=True)


class FollowUpReference(_RagiContract):
    """The released answer and the source selection shown with a suggestion."""

    message_id: str = Field(min_length=1, max_length=300)
    digest: str = Field(pattern=SHA256_PATTERN)


class FollowUpOffer(_RagiContract):
    reference: FollowUpReference
    purpose: str = Field(min_length=1, max_length=1_200)
    question: str = Field(min_length=1, max_length=20_000)
    scope: ChatProjectScope
    working_topic_id: ProjectId | None = None


class ChatMessageView(_RagiContract):
    full_text_chat: bool = Field(default=False, exclude_if=lambda v: not v)
    follow_up_to: FollowUpReference | None = Field(default=None, exclude_if=lambda v: v is None)
    follow_up_offer: FollowUpOffer | None = Field(default=None, exclude_if=lambda v: v is None)
    guidance_binding_digest: str | None = Field(default=None, exclude_if=lambda v: v is None)
    guidance_fingerprint: str | None = Field(default=None, exclude_if=lambda v: v is None)
    guidance_applied: dict[ProjectId, int] = Field(default_factory=dict, exclude_if=lambda v: not v)
    guidance_working_topic: ProjectId | None = Field(default=None, exclude_if=lambda v: v is None)
    guidance_skipped: bool = Field(default=False, exclude_if=lambda v: not v)
    guidance_notes: tuple[str, ...] = Field(default=(), exclude_if=lambda v: not v)
    interactive_time_budget: bool = Field(default=False, exclude_if=lambda value: not value)
    time_extension: TimeExtensionRequest | None = Field(default=None, exclude_if=lambda value: value is None)
    message_id: str = Field(min_length=1, max_length=300)
    session_id: str = Field(min_length=1, max_length=300)
    originating_body_id: str | None = Field(default=None, pattern=BODY_ID_PATTERN)
    originating_working_instance_id: str | None = Field(
        default=None,
        pattern=BODY_INSTANCE_ID_PATTERN,
    )
    originating_body_label: str | None = Field(default=None, max_length=200)
    active_body_context: bool = True
    question: str = Field(min_length=1, max_length=20_000)
    project_scope: ChatProjectScope | None = Field(default=None, exclude_if=lambda value: value is None)
    project_searches: tuple[ProjectSearchStatus, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    reviewed_claims_available: bool = Field(default=False, exclude_if=lambda value: not value)
    resolved_question: str | None = Field(default=None, min_length=1, max_length=20_000)
    conversation_relationship: Literal[
        "standalone",
        "repeat",
        "transform",
        "elaborate",
        "compare",
        "correct",
        "continue_partial",
        "clarify",
    ] | None = None
    conversation_referenced_message_count: int = Field(default=0, ge=0, le=32)
    conversation_resolution_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    conversation_reuse_route: Literal[
        "standalone_fresh",
        "complete_repeat",
        "complete_transform",
        "complete_augment",
        "partial_repeat",
        "partial_transform",
        "partial_continue",
        "clarification_required",
        "safe_rejection",
    ] | None = None
    conversation_reuse_predecessor_message_id: str | None = Field(
        default=None,
        max_length=300,
    )
    conversation_reuse_decision_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    request_id: str | None = Field(default=None, max_length=300)
    job: JobRecord
    answer_text: str | None = Field(default=None, max_length=100_000)
    answer_presentation: QuestionAnswerPresentation | None = None
    evidence_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=600)
    citations: tuple[CitationView, ...] = Field(default_factory=tuple, max_length=600)
    user_message: str | None = Field(default=None, max_length=20_000)
    limitations: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    evidence_limitations: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    processing_notes: tuple[str, ...] = Field(default_factory=tuple, max_length=500)
    answer_shortfalls: tuple[AnswerShortfallView, ...] = Field(
        default_factory=tuple,
        max_length=500,
    )
    release_checkpoint_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    checkpoint_recovery_decision: CheckpointRecoveryDecision | None = None
    wiki_lane_used: bool = False
    full_corpus_search_avoided: bool = False
    wiki_admission_status: str | None = Field(default=None, max_length=100)
    wiki_revision_id: str | None = Field(default=None, max_length=300)
    corpus_generation_id: str | None = Field(default=None, max_length=300)
    wiki_generation_id: str | None = Field(default=None, max_length=300)
    evidence_lane_profile_id: str = PRODUCTION_EVIDENCE_LANES.profile_id
    candidate_lanes_ran: tuple[str, ...] = ()
    exact_answer_candidate_decision: ExactAnswerCandidateDecision | None = None
    exact_memory_shortcut_used: bool = False
    exact_memory_audit: ExactMemoryAudit | None = None
    wiki_contribution: WikiContributionObservation | None = None
    answer_semantics_compatibility: AnswerSemanticsCompatibilityIdentity | None = None
    routing_safety_scope: RoutingSafetyScope | None = None
    question_graph_generation_id: str | None = Field(default=None, max_length=300)
    graph_publication_status: str | None = Field(default=None, max_length=200)
    answer_contract_version: str | None = Field(default=None, max_length=200)
    answer_contract_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    answer_contract_review_digest: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
    )
    material_requirement_count: int = Field(default=0, ge=0, le=8)
    covered_requirement_count: int = Field(default=0, ge=0, le=8)
    corrective_retrieval_count: int = Field(default=0, ge=0, le=3)
    final_review_action: str | None = Field(default=None, max_length=100)
    semantic_pipeline_profile_id: str | None = Field(default=None, max_length=300)
    performance: QuestionPerformanceObservation | None = None
    structural_recovery: QuestionStructuralRecoveryObservation | None = None
    hierarchical_document_reading: HierarchicalDocumentTechnicalDetailsView | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    requested_answer_detail: AnswerDetailPreference | None = None
    effective_answer_detail: AnswerDetailPreference | None = None
    answer_detail_policy_id: str | None = Field(default=None, max_length=200)
    answer_detail_resolution_reason: str | None = Field(default=None, max_length=2_000)
    long_form_architecture_digest: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
    )
    long_form_disposition: LongFormDisposition | None = None
    long_form_movement_count: int = Field(default=0, ge=0, le=8)
    answer_character_count: int = Field(default=0, ge=0, le=100_000)
    answer_word_count: int = Field(default=0, ge=0, le=100_000)
    answer_paragraph_count: int = Field(default=0, ge=0, le=10_000)
    answer_heading_count: int = Field(default=0, ge=0, le=1_000)
    answer_citation_count: int = Field(default=0, ge=0, le=600)
    adaptive_context_modes: tuple[AdaptiveContextMode, ...] = Field(
        default_factory=tuple,
        max_length=5,
    )
    expansion_predecessor_message_id: str | None = Field(default=None, max_length=300)
    expansion_predecessor_request_id: str | None = Field(default=None, max_length=300)
    expansion_predecessor_answer_digest: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
    )
    partial_continuation_route: Literal["not_checked", "fresh", "continued", "completed_memory"] = (
        "not_checked"
    )
    partial_continuation_predecessor_checkpoint_id: str | None = Field(
        default=None,
        max_length=300,
    )
    partial_continuation_predecessor_message_id: str | None = Field(
        default=None,
        max_length=300,
    )
    partial_continuation_reused_evidence_count: int = Field(default=0, ge=0, le=600)
    partial_continuation_invalidated_evidence_count: int = Field(default=0, ge=0, le=600)
    partial_continuation_rejection_reasons: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=8,
    )
    partial_continuation_checkpoint_id: str | None = Field(
        default=None,
        max_length=300,
    )
    created_at: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _message_matches_job_and_outcome(self) -> ChatMessageView:
        if self.project_scope is None:
            if self.project_searches or any(citation.saved_project is not None for citation in self.citations):
                raise ValueError("saved project evidence requires a pinned question scope")
        else:
            projects = {project.project_id: project for project in self.project_scope.projects}
            if len(projects) != len(self.project_scope.projects):
                raise ValueError("pinned question scope repeats a project")
            if self.project_searches and tuple(item.project_id for item in self.project_searches) != tuple(projects):
                raise ValueError("project search statuses differ from the pinned scope")
            if any(
                citation.saved_project is None
                or projects.get(citation.saved_project.project_id) != citation.saved_project
                for citation in self.citations
            ):
                raise ValueError("saved citation points outside the pinned question scope")
            for status in self.project_searches:
                if status.reading:
                    selected = {item.document_id: item for item in status.reading.papers}
                    if (not self.full_text_chat or len(projects) != 1
                            or sum(item.included for item in selected.values()) != status.admitted_evidence_count
                            or status.search_count != status.reading.questions or any(
                                citation.document_id not in selected
                                or selected[citation.document_id].name != citation.document_name
                                or citation.page_index is None
                                or citation.page_index + 1 not in selected[citation.document_id].pages
                                for citation in self.citations
                            )):
                        raise ValueError("answer differs from the recorded reading")
        if self.resolved_question is None:
            if (
                self.conversation_relationship is not None
                or self.conversation_referenced_message_count
                or self.conversation_resolution_digest is not None
            ):
                raise ValueError("conversation details require a resolved question")
        elif (
            self.conversation_relationship is None
            or self.conversation_resolution_digest is None
        ):
            raise ValueError("resolved conversation details are incomplete")
        if self.conversation_reuse_route is None:
            if (
                self.conversation_reuse_predecessor_message_id is not None
                or self.conversation_reuse_decision_digest is not None
            ):
                raise ValueError("conversation reuse identity requires a route")
        elif self.conversation_reuse_decision_digest is None:
            raise ValueError("conversation reuse route requires a decision identity")
        continuation_identity_complete = (
            self.partial_continuation_predecessor_checkpoint_id is not None
            and self.partial_continuation_predecessor_message_id is not None
        )
        if self.partial_continuation_route == "continued":
            if not continuation_identity_complete:
                raise ValueError("partial continuation requires its predecessor identity")
        elif (
            self.partial_continuation_predecessor_checkpoint_id is not None
            or self.partial_continuation_predecessor_message_id is not None
        ):
            raise ValueError("only a partial continuation can expose a predecessor identity")
        if self.partial_continuation_checkpoint_id is not None and (
            self.job.state != JobState.completed
            or self.job.chat_outcome != TerminalOutcomeKind.partial_answer
        ):
            raise ValueError("only a completed partial answer can expose a working checkpoint")
        if self.job.kind != JobKind.chat or self.job.message_id != self.message_id:
            raise ValueError("chat messages require their own chat job")
        # Older operational chat rows may record the pre-v2 shortcut boolean without
        # the additive v2 audit object. They remain readable, but a v2 audit can never
        # be attached to a message that did not use the shortcut.
        if self.exact_memory_audit is not None and not self.exact_memory_shortcut_used:
            raise ValueError("exact-memory audit requires an exact-memory shortcut")
        if self.exact_memory_audit is not None:
            if (
                self.answer_semantics_compatibility is None
                or self.exact_memory_audit.current_answer_semantics_digest
                != self.answer_semantics_compatibility.identity_digest
            ):
                raise ValueError("exact-memory audit must bind the current answer identity")
            if (
                self.job.chat_outcome
                in {
                    TerminalOutcomeKind.completed,
                    TerminalOutcomeKind.partial_answer,
                }
                and not self.exact_memory_audit.passed
            ):
                raise ValueError("successful exact-memory chat requires a passing audit")
        decision = self.checkpoint_recovery_decision
        if decision is not None:
            if self.job.state != JobState.completed:
                raise ValueError("checkpoint recovery can only appear on a completed chat job")
            if self.release_checkpoint_digest != decision.checkpoint_digest:
                raise ValueError("checkpoint recovery must identify the exposed release checkpoint")
            returns_partial = decision.action == CheckpointRecoveryAction.return_supported_partial
            if returns_partial and self.job.chat_outcome != TerminalOutcomeKind.partial_answer:
                raise ValueError("supported checkpoint recovery requires a partial answer")
            if not returns_partial and self.job.chat_outcome in {
                TerminalOutcomeKind.completed,
                TerminalOutcomeKind.partial_answer,
            }:
                raise ValueError("terminal checkpoint recovery cannot expose a successful answer")
        if self.job.state != JobState.completed:
            if self.answer_text or self.answer_presentation or self.evidence_ids or self.citations:
                raise ValueError("unfinished chat messages cannot expose answer evidence")
            return self
        if self.job.chat_outcome in {
            TerminalOutcomeKind.completed,
            TerminalOutcomeKind.partial_answer,
        }:
            if not self.answer_text or not self.evidence_ids:
                raise ValueError("completed answer requires evidence and answer text")
            if (
                self.job.chat_outcome == TerminalOutcomeKind.partial_answer
                and not self.user_message
            ):
                raise ValueError("partial answers require a limitation message")
        elif self.answer_text is not None:
            raise ValueError("non-answer outcomes cannot expose answer text")
        elif not self.user_message:
            raise ValueError("non-answer outcomes require a user-safe message")
        return self


class ChatSessionSummary(_RagiContract):
    session_id: str = Field(min_length=1, max_length=300)
    title: str = Field(min_length=1, max_length=120)
    created_at: str = Field(min_length=1, max_length=100)
    updated_at: str = Field(min_length=1, max_length=100)
    originating_body_id: str | None = Field(default=None, pattern=BODY_ID_PATTERN)
    originating_working_instance_id: str | None = Field(default=None, pattern=BODY_INSTANCE_ID_PATTERN)
    originating_body_label: str = Field(min_length=1, max_length=200)
    active: bool
    read_only: bool

    @model_validator(mode="after")
    def _history_state_is_consistent(self) -> ChatSessionSummary:
        if self.active == self.read_only:
            raise ValueError("chat summary active and read-only states are inconsistent")
        return self


class ChatSessionPage(_RagiContract):
    items: tuple[ChatSessionSummary, ...] = Field(default_factory=tuple, max_length=200)
    next_cursor: str | None = Field(default=None, min_length=1, max_length=2_000)


class ChatMessagePage(_RagiContract):
    items: tuple[ChatMessageView, ...] = Field(default_factory=tuple, max_length=500)
    next_cursor: str | None = Field(default=None, min_length=1, max_length=2_000)


class ChatSessionView(_RagiContract):
    session_id: str = Field(min_length=1, max_length=300)
    created_at: str = Field(min_length=1, max_length=100)
    updated_at: str = Field(min_length=1, max_length=100)
    originating_body_id: str | None = Field(default=None, pattern=BODY_ID_PATTERN)
    originating_working_instance_id: str | None = Field(
        default=None,
        pattern=BODY_INSTANCE_ID_PATTERN,
    )
    originating_body_label: str | None = Field(default=None, max_length=200)
    active: bool = True
    read_only: bool = False
    selected_project_ids: ProjectSelection | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    messages: tuple[ChatMessageView, ...] = Field(default_factory=tuple, max_length=10_000)
    earlier_messages_cursor: str | None = Field(default=None, min_length=1, max_length=2_000)

    @model_validator(mode="after")
    def _messages_belong_to_session(self) -> ChatSessionView:
        if any(message.session_id != self.session_id for message in self.messages):
            raise ValueError("chat session contains a message from another session")
        if self.active == self.read_only:
            raise ValueError("chat session active and read-only states are inconsistent")
        return self


class UnprocessedDocumentView(_RagiContract):
    upload_id: str = Field(min_length=1, max_length=300)
    original_name: str = Field(min_length=1, max_length=500)
    reason: str = Field(min_length=1, max_length=4_000)
    reason_code: str = Field(min_length=1, max_length=200)
    retry_available: bool
    action_pending: bool = False
    last_attempt_at: str = Field(min_length=1, max_length=100)


class UnprocessedDocumentPage(_RagiContract):
    items: tuple[UnprocessedDocumentView, ...] = Field(default_factory=tuple, max_length=200)
    total_count: int = Field(ge=0)
    next_cursor: str | None = Field(default=None, max_length=2_000)


class UploadAdmissionView(_RagiContract):
    upload: UploadRecord
    job: JobRecord


class ChatTopicChoice(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    project_id: ProjectId
    version_id: str = Field(pattern=r"^knowledge-body-version:[0-9a-f]{32}$")
    working_pointer_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)


class ChatSelection(BaseModel):
    """Visible versions at submission. Only one active topic may supply edits."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal[2]
    topics: tuple[ChatTopicChoice, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_topics(self) -> ChatSelection:
        if len({item.project_id for item in self.topics}) != len(self.topics):
            raise ValueError("duplicate_topic")
        if sum(item.working_pointer_digest is not None for item in self.topics) > 1:
            raise ValueError("multiple_working_topics")
        return self

    @property
    def working(self) -> ChatTopicChoice | None:
        return next((item for item in self.topics if item.working_pointer_digest), None)

    @property
    def identity(self) -> str:
        return canonical_digest({
            "version": self.version,
            "topics": [item.model_dump(mode="json") for item in sorted(
                self.topics, key=lambda item: item.project_id
            )],
        })


class ChatSubmission(_RagiContract):
    follow_up_to: FollowUpReference | None = Field(default=None, exclude_if=lambda v: v is None)
    guidance_revisions: dict[ProjectId, Annotated[int, Field(strict=True, ge=0)]] | None = None
    disable_guidance: bool = Field(default=False, strict=True)
    interactive_time_budget: bool = False
    effort: ChatEffort = EffortMode.standard
    question: str = Field(min_length=1, max_length=20_000)
    project_ids: ProjectSelection | None = None
    working_topic_id: ProjectId | None = None
    selection: ChatSelection | None = None
    evidence_lane_profile_id: str | None = Field(default=None, min_length=1, max_length=200)
    answer_detail: AnswerDetailPreference = AnswerDetailPreference.standard
    expand_from_message_id: str | None = Field(default=None, min_length=1, max_length=300)

    @model_validator(mode="after")
    def _one_selection_format(self) -> ChatSubmission:
        if self.follow_up_to is not None and self.expand_from_message_id is not None:
            raise ValueError("ambiguous_answer_follow_up")
        if self.selection is not None and (
            self.project_ids is not None or self.working_topic_id is not None
        ):
            raise ValueError("ambiguous_topic_selection")
        return self


class HierarchicalDocumentRollbackView(_RagiContract):
    rollback_version: Literal["ragi-hierarchical-document-rollback.v1"] = (
        "ragi-hierarchical-document-rollback.v1"
    )
    rollback_record_id: str = Field(min_length=1, max_length=500)
    rollback_record_digest: str = Field(pattern=SHA256_PATTERN)
    action: Literal["deactivate_hierarchical_document_candidate"]
    retained_inventories: Literal[True] = True
    retained_checkpoints: Literal[True] = True
    retained_observations: Literal[True] = True
    ordinary_profile_unchanged: bool = True
    baseline_application_profile_id: Literal["ragi-application-codex-semantic-v47"] = (
        "ragi-application-codex-semantic-v47"
    )
    baseline_application_profile_digest: str = Field(pattern=SHA256_PATTERN)
    candidate_application_profile_id: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _rollback_identity_is_closed(self) -> HierarchicalDocumentRollbackView:
        expected = canonical_digest(
            self.model_dump(mode="json", exclude={"rollback_record_id", "rollback_record_digest"})
        )
        if self.rollback_record_digest != expected:
            raise ValueError("hierarchical rollback digest differs")
        if (
            self.rollback_record_id
            != "hierarchical-rollback:" + expected.removeprefix("sha256:")[:48]
        ):
            raise ValueError("hierarchical rollback identity differs")
        return self


class HierarchicalDocumentReadingCapabilityView(_RagiContract):
    capability_version: Literal[
        "ragi-hierarchical-document-capability.v1",
        "ragi-hierarchical-document-capability.v2",
        "ragi-hierarchical-document-capability.v3",
    ] = "ragi-hierarchical-document-capability.v3"
    activation: Literal["explicit_development_only", "ordinary_guarded"] = (
        "explicit_development_only"
    )
    selected_for_ordinary_questions: bool = False
    state: Literal["inactive", "ready", "not_ready", "deactivated"]
    candidate_application_profile_id: Literal["ragi-application-v0.1"] = "ragi-application-v0.1"
    candidate_semantic_profile_id: Literal["ragi-semantic-pipeline-v0.1"] = (
        "ragi-semantic-pipeline-v0.1"
    )
    candidate_application_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    candidate_semantic_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    candidate_release_status: Literal["selection_pending", "active_guarded"] | None = None
    base_application_profile_id: Literal["ragi-application-codex-semantic-v47"] | None = None
    base_semantic_profile_id: Literal["ragi-codex-semantic-pipeline.v46"] | None = None
    base_retrieval_profile_id: Literal["ragi-learned-hybrid-qwen3-4b-protected-rrf.v1"] | None = (
        None
    )
    base_retrieval_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    hybrid_retrieval_inherited: Literal[True] | None = None
    context_inventory_schema: Literal["ragi-context-inventory.v1", "ragi-context-inventory.v2"] = (
        "ragi-context-inventory.v2"
    )
    inventory_state: Literal["unavailable", "ready", "deactivated"]
    inventory_manifest_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    accounting_profile_id: str = Field(min_length=1, max_length=300)
    accounting_profile_digest: str = Field(pattern=SHA256_PATTERN)
    accounting_disposition: Literal["exact_tokenizer", "conservative_upper_bound", "unavailable"]
    effective_scope_width: Literal[1] = 1
    maximum_document_count: Literal[4] = 4
    maximum_scope_count: Literal[8] = 8
    maximum_source_alias_count: Literal[512] = 512
    maximum_scope_input_tokens: Literal[180_000] = 180_000
    maximum_cumulative_input_tokens: Literal[600_000] = 600_000
    maximum_disclosed_source_characters: Literal[720_000] = 720_000
    maximum_joined_findings: Literal[128] = 128
    maximum_reduction_levels: Literal[1] = 1
    remote_disclosure_authorized: bool = False
    limitation_code: str | None = Field(default=None, max_length=200)
    rollback: HierarchicalDocumentRollbackView

    @model_validator(mode="after")
    def _capability_state_is_honest(self) -> HierarchicalDocumentReadingCapabilityView:
        current = self.capability_version in {
            "ragi-hierarchical-document-capability.v2",
            "ragi-hierarchical-document-capability.v3",
        }
        authenticated_candidate = (
            self.capability_version == "ragi-hierarchical-document-capability.v3"
        )
        versioned_identity = (
            self.candidate_release_status,
            self.base_application_profile_id,
            self.base_semantic_profile_id,
            self.base_retrieval_profile_id,
            self.base_retrieval_profile_digest,
            self.hybrid_retrieval_inherited,
        )
        if current and any(value is None for value in versioned_identity):
            raise ValueError("hierarchical capability base profile binding is incomplete")
        if not current and any(value is not None for value in versioned_identity):
            raise ValueError("version-1 hierarchical capability has version-2 profile roles")
        candidate_digests = (
            self.candidate_application_profile_digest,
            self.candidate_semantic_profile_digest,
        )
        if authenticated_candidate and any(value is None for value in candidate_digests):
            raise ValueError("version-3 hierarchical capability lacks candidate digests")
        if not authenticated_candidate and any(value is not None for value in candidate_digests):
            raise ValueError("historical hierarchical capability has candidate digests")
        if current and self.context_inventory_schema != "ragi-context-inventory.v2":
            raise ValueError("current hierarchical capability names a historical inventory")
        ready = self.state == "ready"
        if ready and not (
            self.inventory_state == "ready" and self.inventory_manifest_digest is not None
        ):
            raise ValueError("hierarchical capability readiness differs from inventory")
        if ready == (self.limitation_code is not None):
            raise ValueError("hierarchical capability limitation differs from readiness")
        if self.accounting_disposition == "unavailable" and self.state == "ready":
            raise ValueError("unavailable accounting cannot make the capability ready")
        if self.rollback.candidate_application_profile_id != self.candidate_application_profile_id:
            raise ValueError("hierarchical capability rollback names another candidate")
        if current and self.rollback.baseline_application_profile_id != (
            self.base_application_profile_id
        ):
            raise ValueError("hierarchical capability rollback names another base profile")
        return self


class HierarchicalDocumentReadingLimitsV4(_RagiContract):
    """The fixed limits reviewed for v4 source-scope reading."""

    maximum_document_count: Literal[4] = 4
    maximum_scope_count: Literal[8] = 8
    maximum_source_alias_count: Literal[512] = 512
    maximum_scope_input_tokens: Literal[180_000] = 180_000
    maximum_cumulative_input_tokens: Literal[600_000] = 600_000
    maximum_disclosed_source_characters: Literal[720_000] = 720_000
    maximum_joined_findings: Literal[128] = 128
    maximum_reduction_levels: Literal[1] = 1


class HierarchicalDocumentReadingRollbackV4(_RagiContract):
    """Exact, content-free rollback target for a v4 application successor."""

    rollback_version: Literal["ragi-hierarchical-document-rollback.v2"] = (
        "ragi-hierarchical-document-rollback.v2"
    )
    rollback_record_id: str = Field(min_length=1, max_length=500)
    rollback_record_digest: str = Field(pattern=SHA256_PATTERN)
    action: Literal["deactivate_hierarchical_document_candidate"]
    retained_inventories: Literal[True] = True
    retained_checkpoints: Literal[True] = True
    retained_observations: Literal[True] = True
    ordinary_profile_unchanged: bool
    predecessor_application_profile_id: str = Field(min_length=1, max_length=500)
    predecessor_application_profile_digest: str = Field(pattern=SHA256_PATTERN)
    candidate_application_profile_id: str = Field(min_length=1, max_length=500)
    candidate_application_profile_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _rollback_identity_is_closed(self) -> HierarchicalDocumentReadingRollbackV4:
        expected = canonical_digest(
            self.model_dump(
                mode="json",
                exclude={"rollback_record_id", "rollback_record_digest"},
            )
        )
        if self.rollback_record_digest != expected:
            raise ValueError("v4 hierarchical rollback digest differs")
        if self.rollback_record_id != "hierarchical-rollback:" + expected.removeprefix(
            "sha256:"
        )[:48]:
            raise ValueError("v4 hierarchical rollback identity differs")
        return self


class HierarchicalDocumentReadingCapabilityV4(_RagiContract):
    """Separate v4 wire shape; model validation does not authenticate its claims.

    The validator checks required fields and recomputable digest relationships. It
    does not verify a grant or prove that a trusted runtime produced the values.
    Parsed v4 payloads are display-only and must never be accepted as readiness.
    """

    capability_version: Literal["ragi-hierarchical-document-capability.v4"] = (
        "ragi-hierarchical-document-capability.v4"
    )
    activation: Literal["explicit_development_only", "ordinary_guarded"] = (
        "explicit_development_only"
    )
    selected_for_ordinary_questions: bool = False
    state: Literal["inactive", "ready", "not_ready", "deactivated"]
    application_profile_id: str | None = Field(default=None, min_length=1, max_length=500)
    application_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    feature_profile_id: str | None = Field(default=None, min_length=1, max_length=500)
    feature_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    semantic_profile_id: str | None = Field(default=None, min_length=1, max_length=300)
    semantic_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    retrieval_profile_id: str | None = Field(default=None, min_length=1, max_length=300)
    retrieval_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    scope_semantic_profile_id: str | None = Field(default=None, min_length=1, max_length=300)
    scope_semantic_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    prompt_profile_id: str | None = Field(default=None, min_length=1, max_length=300)
    prompt_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    active_body_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    active_generation_id: str | None = Field(default=None, min_length=1, max_length=500)
    active_generation_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    inventory_state: Literal["unavailable", "ready", "deactivated"] = "unavailable"
    inventory_manifest_id: str | None = Field(default=None, min_length=1, max_length=500)
    inventory_manifest_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    corpus_manifest_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    paragraph_artifacts_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    access_partition_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    accounting_profile_id: str | None = Field(default=None, min_length=1, max_length=300)
    accounting_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    accounting_disposition: Literal[
        "exact_tokenizer", "conservative_upper_bound", "unavailable"
    ] = "unavailable"
    executor_state: Literal["unavailable", "disconnected", "connected"] = "unavailable"
    executor_id: str | None = Field(default=None, min_length=1, max_length=500)
    executor_binding_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    executor_feature_binding_state: Literal["unavailable", "verified"] = "unavailable"
    executor_feature_binding_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    disclosure_state: Literal["unavailable", "denied", "verified_authorized"] = "unavailable"
    disclosure_grant_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    disclosure_binding_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    disclosure_decision_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    limits: HierarchicalDocumentReadingLimitsV4 = Field(
        default_factory=HierarchicalDocumentReadingLimitsV4
    )
    limitation_code: str | None = Field(default=None, max_length=200)
    rollback: HierarchicalDocumentReadingRollbackV4 | None = None

    @model_validator(mode="after")
    def _v4_capability_state_is_honest(self) -> HierarchicalDocumentReadingCapabilityV4:
        ready = self.state == "ready"
        if ready:
            required_identities = (
                self.application_profile_id,
                self.application_profile_digest,
                self.feature_profile_id,
                self.feature_profile_digest,
                self.semantic_profile_id,
                self.semantic_profile_digest,
                self.retrieval_profile_id,
                self.retrieval_profile_digest,
                self.scope_semantic_profile_id,
                self.scope_semantic_profile_digest,
                self.prompt_profile_id,
                self.prompt_profile_digest,
                self.active_body_digest,
                self.active_generation_id,
                self.active_generation_digest,
            )
            if any(value is None for value in required_identities):
                raise ValueError("v4 readiness requires authenticated application bindings")
            if not self.selected_for_ordinary_questions or self.activation != "ordinary_guarded":
                raise ValueError("v4 readiness requires explicit ordinary-question selection")
            if self.inventory_state != "ready" or any(
                value is None
                for value in (
                    self.inventory_manifest_id,
                    self.inventory_manifest_digest,
                    self.corpus_manifest_digest,
                    self.paragraph_artifacts_digest,
                    self.access_partition_digest,
                    self.accounting_profile_id,
                    self.accounting_profile_digest,
                )
            ):
                raise ValueError("v4 readiness requires a current complete inventory binding")
            if self.accounting_disposition == "unavailable":
                raise ValueError("v4 readiness requires available inventory accounting")
            if self.executor_state != "connected" or any(
                value is None for value in (self.executor_id, self.executor_binding_digest)
            ):
                raise ValueError("v4 readiness requires a bound ordinary executor")
            expected_executor_binding = canonical_digest(
                {
                    "schema_version": "ragi-hierarchical-document-executor-binding.v1",
                    "application_profile_id": self.application_profile_id,
                    "application_profile_digest": self.application_profile_digest,
                    "feature_profile_id": self.feature_profile_id,
                    "feature_profile_digest": self.feature_profile_digest,
                    "semantic_profile_id": self.semantic_profile_id,
                    "semantic_profile_digest": self.semantic_profile_digest,
                    "retrieval_profile_id": self.retrieval_profile_id,
                    "retrieval_profile_digest": self.retrieval_profile_digest,
                    "active_body_digest": self.active_body_digest,
                    "active_generation_id": self.active_generation_id,
                    "active_generation_digest": self.active_generation_digest,
                    "executor_id": self.executor_id,
                }
            )
            if self.executor_binding_digest != expected_executor_binding:
                raise ValueError("v4 executor binding digest differs from active identities")
            if (
                self.executor_feature_binding_state != "verified"
                or self.executor_feature_binding_digest is None
            ):
                raise ValueError("v4 readiness requires verified executor feature and prompt binding")
            expected_executor_feature_binding = canonical_digest(
                {
                    "schema_version": "ragi-hierarchical-document-executor-feature-binding.v4",
                    "executor_id": self.executor_id,
                    "application_profile_id": self.application_profile_id,
                    "application_profile_digest": self.application_profile_digest,
                    "feature_profile_id": self.feature_profile_id,
                    "feature_profile_digest": self.feature_profile_digest,
                    "semantic_profile_id": self.scope_semantic_profile_id,
                    "semantic_profile_digest": self.scope_semantic_profile_digest,
                    "retrieval_profile_id": self.retrieval_profile_id,
                    "retrieval_profile_digest": self.retrieval_profile_digest,
                    "prompt_profile_id": self.prompt_profile_id,
                    "prompt_profile_digest": self.prompt_profile_digest,
                }
            )
            if self.executor_feature_binding_digest != expected_executor_feature_binding:
                raise ValueError("v4 executor feature binding digest differs from profiles")
            if self.disclosure_state != "verified_authorized" or any(
                value is None
                for value in (
                    self.disclosure_grant_digest,
                    self.disclosure_binding_digest,
                    self.disclosure_decision_digest,
                )
            ):
                raise ValueError("v4 readiness requires verified source disclosure authority")
            if self.limitation_code is not None:
                raise ValueError("ready v4 capability cannot carry a limitation")
            if self.rollback is None:
                raise ValueError("ready v4 capability requires an exact rollback target")
            if (
                self.rollback.predecessor_application_profile_id
                == self.rollback.candidate_application_profile_id
            ):
                raise ValueError("ready v4 rollback must name a distinct predecessor")
        elif self.limitation_code is None:
            raise ValueError("unready v4 capability must state its limitation")
        if self.rollback is not None and (
            self.rollback.candidate_application_profile_id != self.application_profile_id
        ):
            raise ValueError("v4 rollback names another candidate application")
        if self.rollback is not None and (
            self.rollback.candidate_application_profile_digest != self.application_profile_digest
        ):
            raise ValueError("v4 rollback names another candidate application digest")
        if self.rollback is not None and (
            self.rollback.ordinary_profile_unchanged == self.selected_for_ordinary_questions
        ):
            raise ValueError("v4 rollback ordinary-profile state differs from selection")
        return self


class AnswerDetailModePresentation(_RagiContract):
    mode: AnswerDetailPreference
    label: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=1_000)
    policy_id: str | None = Field(default=None, max_length=200)
    long_form_structured_analysis: bool = False


class HealthView(_RagiContract):
    editing_closed: bool = Field(default=False, exclude_if=lambda value: not value)
    release_id: RagiReleaseId = RAGI_RELEASE_ID
    status: Literal["ready", "busy", "degraded", "unavailable"]
    api_ready: bool
    database_ready: bool
    ingestion_worker_ready: bool
    query_worker_ready: bool
    corpus_ready: bool
    wiki_ready: bool
    reasons: tuple[str, ...] = Field(default_factory=tuple, max_length=50)
    semantic_profile_id: str | None = Field(default=None, max_length=300)
    semantic_configured_backend: str | None = Field(default=None, max_length=100)
    reasoning_profile_digest: str | None = Field(default=None, pattern=SHA256_PATTERN, exclude_if=lambda x: x is None)
    reasoning_endpoint: str | None = Field(default=None, max_length=2000, exclude_if=lambda x: x is None)
    semantic_effective_backend: str | None = Field(default=None, max_length=100)
    semantic_requested_model_id: str | None = Field(default=None, max_length=300)
    semantic_locality: str | None = Field(default=None, max_length=100)
    semantic_provider_ready: bool | None = None
    semantic_provider_failure_code: str | None = Field(default=None, max_length=200)
    semantic_scope_width_configured: int = Field(default=1, ge=1, le=2)
    semantic_scope_width_effective: int = Field(default=1, ge=1, le=2)
    semantic_provider_capacity: int = Field(default=1, ge=1, le=2)
    semantic_concurrency_policy_id: str | None = Field(default=None, max_length=300)
    semantic_observed_client_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    application_runtime_profile_id: str | None = Field(default=None, max_length=500)
    application_runtime_profile_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    answer_detail_supported: bool = False
    chat_execution_rollback: bool = Field(default=False, exclude_if=lambda value: not value)
    answer_detail_default: AnswerDetailPreference = AnswerDetailPreference.standard
    answer_detail_modes: tuple[AnswerDetailPreference, ...] = (AnswerDetailPreference.standard,)
    answer_detail_presentations: tuple[AnswerDetailModePresentation, ...] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    learned_retrieval: LearnedRetrievalReadinessView | None = None
    hierarchical_document_reading: HierarchicalDocumentReadingCapabilityView | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    specialisation: SpecialisationStatusView | None = None


class SpecialisationStatusView(_RagiContract):
    mode: Literal[
        "disabled",
        "semantic_shadow",
        "semantic_evaluation",
        "utility_shadow",
        "utility_evaluation",
        "default_active",
        "integrity_fallback",
    ]
    readiness: Literal["ready", "warming", "unavailable"]
    graph_growth_enabled: bool
    message: str = Field(min_length=1, max_length=500)


class BrowserSessionView(_RagiContract):
    csrf_token: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")


class OperationsHealthView(_RagiContract):
    status: Literal["ready", "busy", "degraded", "unavailable"]
    database_integrity: Literal["ok", "failed"]
    ingestion_worker_ready: bool
    query_worker_ready: bool
    queued_job_count: int = Field(ge=0)
    active_lease_count: int = Field(ge=0)
    stale_lease_count: int = Field(ge=0)
    retryable_failure_count: int = Field(ge=0)
    terminal_failure_count: int = Field(ge=0)
    receiving_upload_count: int = Field(ge=0)
    oldest_queued_seconds: float | None = Field(default=None, ge=0)
    oldest_receiving_seconds: float | None = Field(default=None, ge=0)
    latest_event_id: int = Field(ge=0)
    database_bytes: int = Field(ge=0)
    filesystem_free_bytes: int = Field(ge=0)
    reasons: tuple[str, ...] = Field(default_factory=tuple, max_length=50)


class ApiError(_RagiContract):
    code: str = Field(min_length=1, max_length=200)
    message: str = Field(min_length=1, max_length=2_000)
    retryable: bool
    correlation_id: str = Field(min_length=1, max_length=300)


__all__ = [
    "AnswerShortfallView",
    "ApiError",
    "BrowserSessionView",
    "ChatMessagePage",
    "ChatMessageView",
    "ChatSessionPage",
    "ChatSessionSummary",
    "ChatSessionView",
    "ChatSubmission",
    "CitationView",
    "CorpusMutationView",
    "CorpusPreparationProgressView",
    "DocumentPage",
    "DocumentPreparationView",
    "DocumentRoutingHardeningMeasurementView",
    "DocumentRoutingHardeningReadinessView",
    "DocumentRoutingRollbackView",
    "DocumentView",
    "GraphEdge",
    "GraphNode",
    "HealthView",
    "HierarchicalDocumentReadingCapabilityView",
    "HierarchicalDocumentRollbackView",
    "HierarchicalDocumentTechnicalDetailsView",
    "IndexingOutcome",
    "IngestionOutcome",
    "IngestionQueueItem",
    "JobAttemptRecord",
    "JobEvent",
    "JobEventPage",
    "JobKind",
    "JobProgressSnapshot",
    "JobRecord",
    "JobState",
    "LearnedArtifactAction",
    "LearnedArtifactActionSubmission",
    "LearnedArtifactActionView",
    "LearnedArtifactKind",
    "LearnedComponentReadinessView",
    "LearnedProviderReadinessView",
    "LearnedRetrievalReadinessView",
    "OperationsHealthView",
    "PreparationProgressMessage",
    "PreparationProgressStage",
    "PreparationProgressStatus",
    "PreparationProgressUnit",
    "PreparationProgressUpdate",
    "RepositorySummary",
    "UnprocessedDocumentPage",
    "UnprocessedDocumentView",
    "UploadAdmissionView",
    "UploadRecord",
    "UploadState",
    "WikiCitationBindingView",
    "WikiClaimView",
    "WikiEntryPage",
    "WikiEntrySummary",
    "WikiEntryView",
    "WikiGraphView",
    "assert_job_transition",
    "assert_upload_transition",
    "preparation_progress_percent",
]
