"""RAGI API, upload, queue, graph, and chat contract tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from super_rag.ragi.contracts import (
    CITATION_EXCERPT_SEPARATOR,
    PASSAGE_UNAVAILABLE,
    ApiError,
    ChatMessageView,
    CitationView,
    GraphEdge,
    GraphNode,
    GraphPosition,
    IngestionOutcome,
    JobKind,
    JobProgressSnapshot,
    JobRecord,
    JobState,
    LearnedArtifactKind,
    LearnedComponentReadinessView,
    PreparationProgressStage,
    PreparationProgressStatus,
    PreparationProgressUnit,
    RepositorySummary,
    UploadRecord,
    UploadState,
    WikiGraphView,
    assert_job_transition,
    assert_upload_transition,
    preparation_progress_percent,
)
from super_rag.ragi.dependencies import MissingWebDependencyError, require_web_dependencies
from super_rag.ragi.reviewed_claims import ReviewedClaimBinding, saved_citation_digest
from super_rag.retrieval.contracts import TerminalOutcomeKind, canonical_digest
from super_rag.runtime.progress import (
    QuestionProgressStage,
    QuestionProgressStatus,
    QuestionProgressUpdate,
    QuestionResearchComponent,
    QuestionWorkingContext,
    parse_question_progress_event_type,
    question_progress_event_type,
    report_question_progress,
)


@pytest.fixture
def historical_citation() -> dict:
    return {
        "schema_version": "ragi-api.v1",
        "evidence_id": "evidence:one",
        "document_id": "document:one",
        "document_name": "paper.pdf",
        "page_index": 0,
        "source_leaf_id": "leaf:one",
        "content_digest": f"sha256:{'a' * 64}",
        "excerpt": "saved text",
        "current": True,
    }


def test_historical_citation_keeps_its_serialization_and_digest(historical_citation) -> None:
    citation = CitationView.model_validate(historical_citation)
    assert citation.model_dump(mode="json") == historical_citation
    assert saved_citation_digest(citation) == canonical_digest({
        key: value for key, value in historical_citation.items() if key != "current"
    })


def test_ranged_citation_round_trips_and_binds_its_positions(historical_citation) -> None:
    citation = CitationView.model_validate({
        **historical_citation,
        "excerpt": CITATION_EXCERPT_SEPARATOR.join(("😃", "café")),
        "excerpt_ranges": [[20, 21], [30, 34]],
    })
    serialized = citation.model_dump(mode="json")
    assert serialized["excerpt_ranges"] == [[20, 21], [30, 34]]
    assert "passage_unavailable" not in serialized
    assert CitationView.model_validate(serialized) == citation
    moved = CitationView.model_validate({**serialized, "excerpt_ranges": [[21, 22], [30, 34]]})
    assert saved_citation_digest(citation) != saved_citation_digest(moved)


@pytest.mark.parametrize(("ranges", "excerpt"), [
    (((4, 5), (0, 2)), "a" + CITATION_EXCERPT_SEPARATOR + "bc"),
    (((1, 3), (2, 4)), "ab" + CITATION_EXCERPT_SEPARATOR + "cd"),
    (((1, 1),), "a"),
    (((-1, 1),), "ab"),
    (((True, 2),), "a"),
    (((5_000_000, 5_000_001),), "a"),
    (((0, 1), (2, 3)), "a" + "x" * len(CITATION_EXCERPT_SEPARATOR) + "b"),
    (((0, 3),), "ab"),
])
def test_citation_rejects_invalid_ranges(historical_citation, ranges, excerpt) -> None:
    with pytest.raises(ValidationError):
        CitationView.model_validate({**historical_citation, "excerpt": excerpt, "excerpt_ranges": ranges})


def test_unavailable_citation_requires_an_explicit_note_without_a_quotation(historical_citation) -> None:
    unavailable = {**historical_citation, "passage_unavailable": True}
    with pytest.raises(ValidationError, match="unavailability message"):
        CitationView.model_validate(unavailable)
    unavailable["excerpt"] = PASSAGE_UNAVAILABLE
    with pytest.raises(ValidationError, match="no ranges"):
        CitationView.model_validate({**unavailable, "excerpt_ranges": [[0, len(PASSAGE_UNAVAILABLE)]]})
    citation = CitationView.model_validate(unavailable)
    assert citation.model_dump(mode="json") == unavailable


def test_reviewed_claim_distinguishes_legacy_and_explicit_displayed_evidence() -> None:
    raw = {"claim_alias": "C1", "claim_text": "Demand increased.", "evidence_ids": ("evidence:one",)}
    historical = ReviewedClaimBinding.model_validate(raw)
    assert historical.displayed_evidence_ids is None
    assert historical.model_dump() == raw
    for valid in ((), ("evidence:one",)):
        claim = ReviewedClaimBinding.model_validate({**raw, "displayed_evidence_ids": valid})
        assert claim.model_dump()["displayed_evidence_ids"] == valid
    for invalid in (("evidence:other",), ("evidence:one", "evidence:one")):
        with pytest.raises(ValidationError, match="unique subset"):
            ReviewedClaimBinding.model_validate({**raw, "displayed_evidence_ids": invalid})


def test_upload_contract_separates_receiving_validated_and_admitted() -> None:
    receiving = UploadRecord(
        upload_id="upload:one",
        original_name="paper.pdf",
        byte_size=0,
        state=UploadState.receiving,
        received_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:00:00Z",
        staging_relative_path=".scratch/uploads/upload-one.part",
    )
    assert receiving.raw_digest is None

    with pytest.raises(ValidationError, match="validated uploads require"):
        receiving.model_copy(update={"state": UploadState.validated}).model_validate(
            receiving.model_copy(update={"state": UploadState.validated}).model_dump()
        )

    validated = UploadRecord(
        **{
            **receiving.model_dump(),
            "byte_size": 42,
            "state": UploadState.validated,
            "raw_digest": f"sha256:{'a' * 64}",
        }
    )
    admitted = UploadRecord(
        **{
            **validated.model_dump(),
            "state": UploadState.admitted,
            "admitted_relative_path": "inbox/upload-one--paper.pdf",
        }
    )
    assert admitted.admitted_relative_path.startswith("inbox/")


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (UploadState.receiving, UploadState.validated),
        (UploadState.receiving, UploadState.abandoned),
        (UploadState.validated, UploadState.admitted),
    ],
)
def test_upload_legal_transitions(before: UploadState, after: UploadState) -> None:
    assert_upload_transition(before, after)


def test_upload_illegal_transition_fails_closed() -> None:
    with pytest.raises(ValueError, match="illegal upload transition"):
        assert_upload_transition(UploadState.receiving, UploadState.admitted)


def test_job_contract_separates_execution_state_and_domain_outcome() -> None:
    ingestion = JobRecord(
        job_id="job:ingestion:one",
        kind=JobKind.ingestion,
        state=JobState.completed,
        created_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:01:00Z",
        attempt_count=1,
        upload_id="upload:one",
        ingestion_outcome=IngestionOutcome.ingested,
        result_id="receipt:one",
    )
    assert ingestion.ingestion_outcome == IngestionOutcome.ingested

    with pytest.raises(ValidationError, match="chat jobs require a RAG outcome"):
        JobRecord(
            **{
                **ingestion.model_dump(),
                "job_id": "job:chat:wrong",
                "kind": JobKind.chat,
                "upload_id": None,
                "message_id": "message:wrong",
            }
        )


def test_historical_completed_chat_without_answer_presentation_still_loads() -> None:
    job = JobRecord(
        job_id="job:chat:historical",
        kind=JobKind.chat,
        state=JobState.completed,
        created_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:01:00Z",
        attempt_count=1,
        message_id="message:historical",
        chat_outcome=TerminalOutcomeKind.completed,
        result_id="ragi-run:historical",
    )
    historical_payload = {
        "schema_version": "ragi-api.v1",
        "message_id": "message:historical",
        "session_id": "session:historical",
        "question": "What did the source say?",
        "job": job.model_dump(mode="json"),
        "answer_text": "The historical answer retains its original source labels.",
        "evidence_ids": ["source-leaf:historical"],
        "exact_memory_shortcut_used": True,
        "created_at": "2026-07-28T12:01:00Z",
    }

    message = ChatMessageView.model_validate(historical_payload)

    assert message.answer_presentation is None
    assert message.exact_answer_candidate_decision is None
    assert message.exact_memory_shortcut_used is True
    assert message.exact_memory_audit is None
    assert message.answer_text == historical_payload["answer_text"]


def test_running_job_requires_complete_lease() -> None:
    with pytest.raises(ValidationError, match="leased and running jobs require"):
        JobRecord(
            job_id="job:ingestion:running",
            kind=JobKind.ingestion,
            state=JobState.running,
            created_at="2026-07-28T12:00:00Z",
            updated_at="2026-07-28T12:00:01Z",
            attempt_count=1,
            upload_id="upload:one",
        )


def test_chat_message_binds_completed_job_to_terminal_outcome() -> None:
    message = ChatMessageView(
        message_id="message:one",
        session_id="session:one",
        question="What does the paper conclude?",
        job=JobRecord(
            job_id="job:chat:one",
            kind=JobKind.chat,
            state=JobState.completed,
            created_at="2026-07-28T12:00:00Z",
            updated_at="2026-07-28T12:01:00Z",
            attempt_count=1,
            message_id="message:one",
            chat_outcome=TerminalOutcomeKind.completed,
            result_id="question-run:one",
        ),
        answer_text="It concludes that the fixture is traceable.",
        evidence_ids=("source-leaf:one",),
        created_at="2026-07-28T12:00:00Z",
    )
    assert message.job.chat_outcome == TerminalOutcomeKind.completed
    assert message.requested_answer_detail is None
    assert message.effective_answer_detail is None
    restored_legacy = ChatMessageView.model_validate(
        {
            key: value
            for key, value in message.model_dump(mode="json").items()
            if key not in {"requested_answer_detail", "effective_answer_detail"}
        }
    )
    assert restored_legacy.effective_answer_detail is None

    with pytest.raises(ValidationError, match="completed answer requires evidence"):
        ChatMessageView.model_validate(
            {**message.model_dump(mode="json"), "evidence_ids": []}
        )


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (JobState.queued, JobState.leased),
        (JobState.leased, JobState.running),
        (JobState.running, JobState.completed),
        (JobState.running, JobState.retryable_failure),
        (JobState.retryable_failure, JobState.queued),
    ],
)
def test_job_legal_transitions(before: JobState, after: JobState) -> None:
    assert_job_transition(before, after)


def test_job_terminal_state_cannot_restart() -> None:
    with pytest.raises(ValueError, match="illegal job transition"):
        assert_job_transition(JobState.completed, JobState.queued)


def test_dense_progress_snapshot_is_typed_bounded_and_content_free() -> None:
    snapshot = JobProgressSnapshot(
        job_id="job:dense:one",
        job_kind=JobKind.dense_index,
        attempt_number=1,
        stage=PreparationProgressStage.embedding_passages,
        status=PreparationProgressStatus.running,
        completed_units=25,
        total_units=100,
        unit=PreparationProgressUnit.passages,
        percent=27,
        revision=3,
        updated_at="2026-08-28T12:00:00Z",
    )

    assert snapshot.percent == 27
    assert "safe_message" not in snapshot.model_dump(exclude_none=True)


@pytest.mark.parametrize(
    ("stage", "expected_start", "expected_end"),
    [
        (PreparationProgressStage.publishing_corpus, 90, 95),
        (PreparationProgressStage.saving_original, 95, 97),
        (PreparationProgressStage.recording_ingestion, 97, 99),
        (PreparationProgressStage.finalizing_ingestion, 99, 100),
    ],
)
def test_ingestion_finalization_stages_have_truthful_bounded_percentages(
    stage: PreparationProgressStage,
    expected_start: int,
    expected_end: int,
) -> None:
    assert preparation_progress_percent(
        stage, completed_units=0, total_units=1
    ) == expected_start
    assert preparation_progress_percent(
        stage, completed_units=1, total_units=1
    ) == expected_end


def test_progress_snapshot_allows_unknown_total_only_as_indeterminate() -> None:
    snapshot = JobProgressSnapshot(
        job_id="job:dense:unknown",
        job_kind=JobKind.dense_index,
        attempt_number=1,
        stage=PreparationProgressStage.inventorying_passages,
        status=PreparationProgressStatus.running,
        completed_units=0,
        unit=PreparationProgressUnit.passages,
        revision=1,
        updated_at="2026-08-28T12:00:00Z",
    )

    assert snapshot.total_units is None
    assert snapshot.percent is None

    with pytest.raises(ValidationError, match="indeterminate progress cannot have a percent"):
        JobProgressSnapshot.model_validate({**snapshot.model_dump(), "percent": 1})


@pytest.mark.parametrize(
    "changes",
    [
        {"completed_units": 101},
        {"percent": 26},
        {"revision": 0},
        {"attempt_number": 0},
        {"safe_message": "Extracted paragraph text must never appear here"},
    ],
)
def test_progress_snapshot_rejects_invalid_or_content_bearing_values(
    changes: dict[str, object],
) -> None:
    valid = JobProgressSnapshot(
        job_id="job:dense:bounded",
        job_kind=JobKind.dense_index,
        attempt_number=1,
        stage=PreparationProgressStage.embedding_passages,
        status=PreparationProgressStatus.running,
        completed_units=25,
        total_units=100,
        unit=PreparationProgressUnit.passages,
        percent=27,
        revision=2,
        updated_at="2026-08-28T12:00:00Z",
    )

    with pytest.raises(ValidationError):
        JobProgressSnapshot.model_validate({**valid.model_dump(), **changes})


def test_progress_stage_must_match_the_job_kind() -> None:
    with pytest.raises(ValidationError, match="progress stage is incompatible"):
        JobProgressSnapshot(
            job_id="job:ingestion:wrong-stage",
            job_kind=JobKind.ingestion,
            attempt_number=1,
            stage=PreparationProgressStage.embedding_passages,
            status=PreparationProgressStatus.running,
            completed_units=1,
            total_units=2,
            unit=PreparationProgressUnit.passages,
            percent=50,
            revision=1,
            updated_at="2026-08-28T12:00:00Z",
        )


def test_legacy_job_record_remains_valid_without_progress() -> None:
    legacy = JobRecord(
        job_id="job:ingestion:legacy",
        kind=JobKind.ingestion,
        state=JobState.queued,
        created_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:00:00Z",
        attempt_count=0,
        upload_id="upload:legacy",
    )

    assert "progress" not in legacy.model_dump()


def test_disabled_learned_component_cannot_expose_progress() -> None:
    progress = JobProgressSnapshot(
        job_id="job:dense:disabled",
        job_kind=JobKind.dense_index,
        attempt_number=1,
        stage=PreparationProgressStage.embedding_passages,
        status=PreparationProgressStatus.running,
        completed_units=1,
        total_units=2,
        unit=PreparationProgressUnit.passages,
        percent=50,
        revision=1,
        updated_at="2026-08-28T12:00:00Z",
    )

    with pytest.raises(ValidationError, match="cannot claim active work"):
        LearnedComponentReadinessView(
            kind=LearnedArtifactKind.dense,
            required=False,
            state="disabled",
            progress=progress,
        )


def test_question_progress_event_type_round_trips_a_typed_stage_and_status() -> None:
    update = QuestionProgressUpdate(
        stage=QuestionProgressStage.searching_documents,
        status=QuestionProgressStatus.completed,
        safe_message="Found 12 candidate passages in the active corpus.",
    )

    event_type = question_progress_event_type(update)

    assert event_type == "chat_progress:searching_documents:completed"
    assert parse_question_progress_event_type(event_type) == (
        QuestionProgressStage.searching_documents,
        QuestionProgressStatus.completed,
    )
    assert parse_question_progress_event_type("running") is None


@pytest.mark.parametrize(
    "status",
    [QuestionProgressStatus.failed, QuestionProgressStatus.cancelled],
)
def test_question_progress_terminal_stage_statuses_round_trip(
    status: QuestionProgressStatus,
) -> None:
    update = QuestionProgressUpdate(
        stage=QuestionProgressStage.recovering_structural_context,
        status=status,
        safe_message="Structural context recovery stopped without widening scope.",
    )

    event_type = question_progress_event_type(update)

    assert parse_question_progress_event_type(event_type) == (
        QuestionProgressStage.recovering_structural_context,
        status,
    )


def test_question_progress_can_carry_bounded_working_context_for_display() -> None:
    context = QuestionWorkingContext(
        user_goal="Explain what the synthetic source entry establishes.",
        answer_shape="One source-bound sentence.",
        scope_and_depth="Answer directly from the admitted corpus.",
        research_components=(
            QuestionResearchComponent(
                label="The synthetic source entry",
                evidence_needed="A passage that states the entry.",
            ),
        ),
    )

    update = QuestionProgressUpdate(
        stage=QuestionProgressStage.planning_requirements,
        status=QuestionProgressStatus.completed,
        safe_message="Planned 1 answer requirement.",
        working_context=context,
    )

    assert update.working_context == context
    assert update.model_dump(mode="json")["working_context"] == {
        "user_goal": "Explain what the synthetic source entry establishes.",
        "answer_shape": "One source-bound sentence.",
        "scope_and_depth": "Answer directly from the admitted corpus.",
        "research_components": [
            {
                "label": "The synthetic source entry",
                "evidence_needed": "A passage that states the entry.",
            }
        ],
    }


def test_working_context_projection_failure_does_not_suppress_safe_progress() -> None:
    updates: list[QuestionProgressUpdate] = []

    def broken_projection() -> QuestionWorkingContext:
        raise RuntimeError("display projection failed")

    report_question_progress(
        updates.append,
        stage=QuestionProgressStage.planning_requirements,
        status=QuestionProgressStatus.completed,
        safe_message="Planned 1 answer requirement.",
        working_context_factory=broken_projection,
    )

    assert len(updates) == 1
    assert updates[0].safe_message == "Planned 1 answer requirement."
    assert updates[0].working_context is None


def test_repository_summary_counts_only_ingestion_work() -> None:
    summary = RepositorySummary(
        document_count=3,
        source_leaf_count=12,
        wiki_entry_count=2,
        verified_claim_count=4,
        waiting_ingestion_count=1,
        processing_ingestion_count=1,
        attention_ingestion_count=0,
        active_corpus_generation_id="corpus-generation:one",
        active_wiki_generation_id="wiki-generation:one",
        last_corpus_update="2026-07-28T12:00:00Z",
    )
    assert summary.document_count == 3
    assert "chat" not in summary.model_dump()


def test_wiki_graph_requires_closed_edges() -> None:
    node = GraphNode(node_id="wiki-entry:one", node_type="entry", label="Entry")
    with pytest.raises(ValidationError, match="unknown graph node"):
        WikiGraphView(
            generation_id="wiki-generation:one",
            nodes=(node,),
            edges=(
                GraphEdge(
                    edge_id="edge:one",
                    source_id=node.node_id,
                    target_id="missing",
                    edge_type="active_revision",
                ),
            ),
        )


def test_wiki_graph_accepts_bounded_optional_semantic_positions() -> None:
    node = GraphNode(
        node_id="source:one",
        node_type="source_leaf",
        label="Semantically projected source",
        semantic_position=GraphPosition(x=-0.25, y=0.75),
    )
    assert node.semantic_position == GraphPosition(x=-0.25, y=0.75)
    assert GraphNode(
        node_id="claim:one", node_type="claim", label="No projection"
    ).semantic_position is None
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        GraphPosition(x=1.01, y=0.0)


def test_contracts_forbid_unknown_fields_and_redact_api_errors() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ApiError(
            code="upload_invalid",
            message="The upload is not a PDF.",
            retryable=False,
            correlation_id="correlation:one",
            stack_trace="forbidden",
        )


def test_missing_optional_web_dependency_has_actionable_diagnostic() -> None:
    def missing(name: str):
        error = ModuleNotFoundError(f"No module named {name!r}")
        error.name = name
        raise error

    with pytest.raises(MissingWebDependencyError, match="'web' optional dependency group"):
        require_web_dependencies(importer=missing)


def test_admitted_optional_web_dependencies_import() -> None:
    fastapi, uvicorn, multipart = require_web_dependencies()
    assert fastapi.__version__ == "0.139.2"
    assert uvicorn.__version__ == "0.51.0"
    assert multipart.__version__ == "0.0.32"


def test_missing_transitive_web_dependency_is_still_actionable() -> None:
    def missing_transitive(name: str):
        del name
        error = ModuleNotFoundError("No module named 'starlette'")
        error.name = "starlette"
        raise error

    with pytest.raises(MissingWebDependencyError, match="missing module: starlette"):
        require_web_dependencies(importer=missing_transitive)
