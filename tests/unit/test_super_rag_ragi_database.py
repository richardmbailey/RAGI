"""SQLite migration, idempotency, and persistence tests for RAGI."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from super_rag.ragi.contracts import (
    ChatMessageView,
    ChatSessionView,
    CitationView,
    JobKind,
    JobProgressSnapshot,
    JobRecord,
    JobState,
    PreparationProgressStage,
    PreparationProgressStatus,
    PreparationProgressUnit,
    UploadRecord,
    UploadState,
)
from super_rag.ragi.database import (
    IdempotencyConflictError,
    RagiDatabase,
    StateConflictError,
)
from super_rag.ragi.knowledge_body import (
    KnowledgeBodyBinding,
    KnowledgeBodyComponentRoots,
    new_body_id,
    new_body_instance_id,
)
from super_rag.ragi.session_history import SessionHistoryChangedError
from super_rag.retrieval.contracts import TerminalOutcomeKind
from super_rag.runtime.progress import (
    QuestionProgressStage,
    QuestionProgressStatus,
    QuestionProgressUpdate,
    QuestionResearchComponent,
    QuestionWorkingContext,
)
from super_rag.semantic.durability import (
    DurableQuestionExecutionState,
    make_question_execution_id,
)


def _database(tmp_path: Path) -> RagiDatabase:
    database = RagiDatabase(tmp_path / "library")
    database.initialize()
    return database


def _upload(*, state: UploadState = UploadState.receiving) -> UploadRecord:
    base = {
        "upload_id": "upload:one",
        "original_name": "paper.pdf",
        "byte_size": 0,
        "state": state,
        "received_at": "2026-07-28T12:00:00Z",
        "updated_at": "2026-07-28T12:00:00Z",
        "staging_relative_path": ".scratch/uploads/upload-one.part",
    }
    if state == UploadState.validated:
        base.update(byte_size=42, raw_digest=f"sha256:{'a' * 64}")
    if state == UploadState.admitted:
        base.update(
            byte_size=42,
            raw_digest=f"sha256:{'a' * 64}",
            admitted_relative_path="inbox/upload-one--paper.pdf",
        )
    return UploadRecord.model_validate(base)


def _job(*, job_id: str = "job:one", key: str = "request:one") -> JobRecord:
    return JobRecord(
        job_id=job_id,
        kind=JobKind.ingestion,
        state=JobState.queued,
        created_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:00:00Z",
        attempt_count=0,
        upload_id="upload:one",
        idempotency_key=key,
    )


def _chat_job(*, job_id: str = "job:chat:one") -> JobRecord:
    return JobRecord(
        job_id=job_id,
        kind=JobKind.chat,
        state=JobState.queued,
        created_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:00:00Z",
        attempt_count=0,
        message_id=f"message:{job_id}",
    )


def _dense_job(*, job_id: str = "job:dense:one") -> JobRecord:
    return JobRecord(
        job_id=job_id,
        kind=JobKind.dense_index,
        state=JobState.queued,
        created_at="2026-08-28T12:00:00Z",
        updated_at="2026-08-28T12:00:00Z",
        attempt_count=0,
        generation_id="corpus-generation:one",
        component_profile_digest=f"sha256:{'d' * 64}",
        idempotency_key=f"request:{job_id}",
    )


def _running_dense_job(database: RagiDatabase) -> JobRecord:
    database.create_job(_dense_job())
    leased = database.claim_next_job(
        JobKind.dense_index,
        owner="worker:dense",
        now="2026-08-28T12:00:01Z",
        lease_expires_at="2026-08-28T12:05:01Z",
    )
    assert leased is not None
    running = leased.model_copy(
        update={"state": JobState.running, "updated_at": "2026-08-28T12:00:02Z"}
    )
    return database.replace_job(
        running,
        expected_state=JobState.leased,
        event_type="started",
    )


def _dense_progress(
    job: JobRecord,
    *,
    completed: int,
    revision: int,
    updated_at: str = "2026-08-28T12:00:03Z",
) -> JobProgressSnapshot:
    return JobProgressSnapshot(
        job_id=job.job_id,
        job_kind=job.kind,
        attempt_number=job.attempt_count,
        stage=PreparationProgressStage.embedding_passages,
        status=PreparationProgressStatus.running,
        completed_units=completed,
        total_units=100,
        unit=PreparationProgressUnit.passages,
        percent=5 + (90 * completed // 100),
        revision=revision,
        updated_at=updated_at,
    )


def test_initialize_is_idempotent_and_enables_sqlite_safety_settings(tmp_path: Path) -> None:
    database = _database(tmp_path)
    database.initialize()

    with database.connect() as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("SELECT max(version) FROM schema_migrations").fetchone()[0] == 10
        assert tuple(connection.execute("SELECT feature_name, feature_version FROM storage_features WHERE feature_name='ragi-chat-session-history'").fetchone()) == ("ragi-chat-session-history", 1)
        assert not list(database.state_root.glob("backups/ragi-before-chat-session-history-v1-*.sqlite3"))
        assert connection.execute(
            "SELECT count(*) FROM sqlite_master "
            "WHERE type = 'table' AND name = 'partial_answer_checkpoints'"
        ).fetchone()[0] == 1


def test_progress_migration_backs_up_v8_and_adds_latest_snapshot_and_event_field(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    with database.connect() as connection:
        connection.execute("DELETE FROM schema_migrations WHERE version = 9")
        connection.execute("DROP TABLE job_progress")
        connection.execute("ALTER TABLE job_events DROP COLUMN preparation_progress_json")

    database.initialize()

    assert (database.state_root / "backups/ragi-before-v9.sqlite3").is_file()
    with database.connect() as connection:
        assert connection.execute(
            "SELECT max(version) FROM schema_migrations"
        ).fetchone()[0] == 10
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'job_progress'"
        ).fetchone() is not None
        assert "preparation_progress_json" in {
            row[1] for row in connection.execute("PRAGMA table_info(job_events)")
        }


def test_partial_checkpoint_migration_backs_up_and_adds_separate_working_store(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    with database.connect() as connection:
        connection.execute("DELETE FROM schema_migrations WHERE version = 7")
        connection.execute("DROP TABLE partial_answer_checkpoints")

    database.initialize()

    assert (database.state_root / "backups/ragi-before-v7.sqlite3").is_file()
    with database.connect() as connection:
        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(partial_answer_checkpoints)"
            ).fetchall()
        }
        assert columns == {
            "checkpoint_id",
            "discovery_key",
            "predecessor_message_id",
            "created_at",
            "record_json",
        }
        assert connection.execute(
            "SELECT max(version) FROM schema_migrations"
        ).fetchone()[0] == 10


def test_body_binding_migration_backs_up_and_keeps_historical_records_view_only(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    session = ChatSessionView(
        session_id="session:legacy",
        created_at="2026-08-16T12:00:00Z",
        updated_at="2026-08-16T12:00:00Z",
    )
    database.create_session(session)
    with database.connect() as connection:
        connection.execute("DELETE FROM schema_migrations WHERE version = 8")
        connection.execute("DROP TABLE operational_body_bindings")
        connection.execute("DROP TABLE knowledge_body_transactions")
        connection.execute("DROP TABLE knowledge_body_versions")
        connection.execute("DROP TABLE knowledge_bodies")

    database.initialize()

    backup = database.state_root / "backups/ragi-before-v8.sqlite3"
    assert backup.is_file()
    with sqlite3.connect(backup) as connection:
        assert connection.execute("SELECT count(*) FROM chat_sessions").fetchone()[0] == 1
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'operational_body_bindings'"
        ).fetchone() is None
    projection = database.get_operational_body_binding("chat_session", session.session_id)
    assert projection.legacy_view_only is True
    assert projection.binding is None


def test_new_operational_records_inherit_the_epoch_pinned_body_binding(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    binding = KnowledgeBodyBinding(
        body_id=new_body_id(),
        working_instance_id=new_body_instance_id(),
        active_epoch=4,
        mutation_sequence=7,
        component_roots=KnowledgeBodyComponentRoots.empty(),
    )
    database.set_active_body_binding_provider(lambda: binding)
    session = ChatSessionView(
        session_id="session:body-bound",
        created_at="2026-08-17T12:00:00Z",
        updated_at="2026-08-17T12:00:00Z",
    )
    database.create_session(session)
    database.create_upload(_upload())
    database.create_job(_job())

    assert database.get_operational_body_binding(
        "chat_session", session.session_id
    ).binding == binding
    assert database.get_operational_body_binding("upload", "upload:one").binding == binding
    assert database.get_operational_body_binding("job", "job:one").binding == binding
    event = database.events_after(0)[0]
    assert database.get_operational_body_binding(
        "job_event", str(event.event_id)
    ).binding == binding


def test_chat_progress_persists_working_context_for_live_and_recovered_views(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    database.create_job(_chat_job())
    leased = database.claim_next_job(
        JobKind.chat,
        owner="worker:chat",
        now="2026-07-28T12:00:01Z",
        lease_expires_at="2026-07-28T12:05:01Z",
    )
    assert leased is not None
    running = leased.model_copy(
        update={"state": JobState.running, "updated_at": "2026-07-28T12:00:02Z"}
    )
    database.replace_job(running, expected_state=JobState.leased, event_type="running")
    context = QuestionWorkingContext(
        user_goal="Explain the source entry.",
        answer_shape="One source-bound sentence.",
        research_components=(
            QuestionResearchComponent(label="The synthetic source entry"),
        ),
    )

    recorded = database.record_chat_progress(
        running.job_id,
        QuestionProgressUpdate(
            stage=QuestionProgressStage.planning_requirements,
            status=QuestionProgressStatus.completed,
            safe_message="Planned 1 answer requirement.",
            working_context=context,
        ),
        occurred_at="2026-07-28T12:00:03Z",
    )

    assert recorded.working_context == context
    assert database.events_for_job(running.job_id)[-1].working_context == context

    # An existing database gains a plan record for a still-retained legacy event.
    with database.connect() as connection:
        connection.execute("DROP TABLE reviewed_question_progress")
    database.initialize()
    with database.connect() as connection:
        connection.execute(
            "UPDATE job_events SET working_context_json = 'damaged' WHERE event_id = ?",
            (recorded.event_id,),
        )
    assert database.events_for_job(running.job_id, limit=1) == (recorded,)

    cancelled = database.record_cancellation_requested(
        running.job_id, occurred_at="2026-07-28T12:00:04Z"
    )
    with database.connect() as connection:
        connection.executemany(
            "INSERT INTO job_events(job_id, event_type, state, occurred_at) VALUES(?, ?, ?, ?)",
            ((running.job_id, f"later:{n}", "running", "2026-07-28T12:00:05Z") for n in range(10_001)),
        )
    database.create_job(_chat_job(job_id="job:chat:prune-trigger"))

    tail = database.events_for_job(running.job_id, limit=4)
    assert len(tail) == 4
    assert tail[0] == recorded
    assert tail[1] == cancelled
    assert tail[-1].event_type == "later:10000"

    with database.connect() as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM job_events WHERE event_id = ?", (recorded.event_id,)
        ).fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM job_events").fetchone()[0] == 10_001
        connection.execute(
            "DELETE FROM job_events WHERE job_id = ? AND event_id <> ?",
            (running.job_id, cancelled.event_id),
        )
    assert database.events_for_job(running.job_id, limit=4) == (recorded, cancelled)
    assert [event.event_id for event in tail] == sorted(event.event_id for event in tail)


def test_corrupt_working_context_does_not_hide_the_safe_progress_event(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    database.create_job(_chat_job())
    leased = database.claim_next_job(
        JobKind.chat,
        owner="worker:chat",
        now="2026-07-28T12:00:01Z",
        lease_expires_at="2026-07-28T12:05:01Z",
    )
    assert leased is not None
    running = leased.model_copy(
        update={"state": JobState.running, "updated_at": "2026-07-28T12:00:02Z"}
    )
    database.replace_job(running, expected_state=JobState.leased, event_type="running")
    recorded = database.record_chat_progress(
        running.job_id,
        QuestionProgressUpdate(
            stage=QuestionProgressStage.planning_requirements,
            status=QuestionProgressStatus.completed,
            safe_message="Planned 1 answer requirement.",
        ),
        occurred_at="2026-07-28T12:00:03Z",
    )
    with database.connect() as connection:
        connection.execute(
            "UPDATE job_events SET working_context_json = ? WHERE event_id = ?",
            ("not valid JSON", recorded.event_id),
        )

    recovered = database.events_for_job(running.job_id)[-1]

    assert recovered.safe_message == "Planned 1 answer requirement."
    assert recovered.working_context is None


def test_working_context_migration_backs_up_and_upgrades_legacy_events(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    with database.connect() as connection:
        connection.execute("DELETE FROM schema_migrations WHERE version = 4")
        connection.execute("ALTER TABLE job_events DROP COLUMN working_context_json")

    database.initialize()

    assert (database.state_root / "backups/ragi-before-v4.sqlite3").is_file()
    with database.connect() as connection:
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(job_events)").fetchall()
        }
        assert "working_context_json" in columns
        assert connection.execute(
            "SELECT max(version) FROM schema_migrations"
        ).fetchone()[0] == 10


def test_structural_recovery_migration_backs_up_and_upgrades_legacy_messages(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    with database.connect() as connection:
        connection.execute("DELETE FROM schema_migrations WHERE version = 5")
        connection.execute(
            "ALTER TABLE chat_messages DROP COLUMN structural_recovery_json"
        )

    database.initialize()

    assert (database.state_root / "backups/ragi-before-v5.sqlite3").is_file()
    with database.connect() as connection:
        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(chat_messages)"
            ).fetchall()
        }
        assert "structural_recovery_json" in columns
        assert connection.execute(
            "SELECT max(version) FROM schema_migrations"
        ).fetchone()[0] == 10


def test_durable_execution_migration_binds_legacy_chat_without_rewriting_product_rows(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    session = ChatSessionView(
        session_id="session:durable-migration",
        created_at="2026-08-14T12:00:00Z",
        updated_at="2026-08-14T12:00:00Z",
    )
    database.create_session(session)
    queued_job = JobRecord(
        job_id="job:chat:durable-migration",
        kind=JobKind.chat,
        state=JobState.queued,
        created_at="2026-08-14T12:00:01Z",
        updated_at="2026-08-14T12:00:01Z",
        attempt_count=0,
        message_id="message:durable-migration",
    )
    database.create_chat_submission(
        ChatMessageView(
            message_id="message:durable-migration",
            session_id=session.session_id,
            question="What is durable?",
            job=queued_job,
            created_at="2026-08-14T12:00:01Z",
        )
    )
    with database.connect() as connection:
        original_job = str(
            connection.execute(
                "SELECT record_json FROM jobs WHERE job_id = ?",
                (queued_job.job_id,),
            ).fetchone()[0]
        )
        original_message = str(
            connection.execute(
                "SELECT record_json FROM chat_messages WHERE message_id = ?",
                (queued_job.message_id,),
            ).fetchone()[0]
        )
        connection.execute("DELETE FROM schema_migrations WHERE version = 6")
        for table in (
            "application_effect_events",
            "application_effects",
            "semantic_budget_reservations",
            "semantic_invocation_events",
            "semantic_invocations",
            "question_executions",
        ):
            connection.execute(f"DROP TABLE {table}")

    database.initialize()

    assert (database.state_root / "backups/ragi-before-v6.sqlite3").is_file()
    with database.connect() as connection:
        row = connection.execute(
            "SELECT * FROM question_executions WHERE job_id = ?",
            (queued_job.job_id,),
        ).fetchone()
        assert row is not None
        assert row["question_execution_id"] == make_question_execution_id(
            queued_job.job_id,
            queued_job.message_id,
        )
        assert row["state"] == DurableQuestionExecutionState.prepared.value
        assert row["record_json"] is None
        assert connection.execute(
            "SELECT record_json FROM jobs WHERE job_id = ?",
            (queued_job.job_id,),
        ).fetchone()[0] == original_job
        assert connection.execute(
            "SELECT record_json FROM chat_messages WHERE message_id = ?",
            (queued_job.message_id,),
        ).fetchone()[0] == original_message


def test_new_chat_submission_gets_atomic_durable_execution_binding(tmp_path: Path) -> None:
    database = _database(tmp_path)
    session = ChatSessionView(
        session_id="session:durable-submission",
        created_at="2026-08-14T12:00:00Z",
        updated_at="2026-08-14T12:00:00Z",
    )
    database.create_session(session)
    job = JobRecord(
        job_id="job:chat:durable-submission",
        kind=JobKind.chat,
        state=JobState.queued,
        created_at="2026-08-14T12:00:01Z",
        updated_at="2026-08-14T12:00:01Z",
        attempt_count=0,
        message_id="message:durable-submission",
    )

    database.create_chat_submission(
        ChatMessageView(
            message_id="message:durable-submission",
            session_id=session.session_id,
            question="What is atomic?",
            job=job,
            created_at="2026-08-14T12:00:01Z",
        )
    )

    with database.connect() as connection:
        row = connection.execute(
            "SELECT question_execution_id, state, record_json "
            "FROM question_executions WHERE job_id = ?",
            (job.job_id,),
        ).fetchone()
    assert row is not None
    assert row["question_execution_id"] == make_question_execution_id(
        job.job_id,
        job.message_id,
    )
    assert row["state"] == DurableQuestionExecutionState.prepared.value
    assert row["record_json"] is None


def test_upload_round_trip_and_compare_and_swap(tmp_path: Path) -> None:
    database = _database(tmp_path)
    database.create_upload(_upload())
    validated = _upload(state=UploadState.validated)

    database.replace_upload(validated, expected_state=UploadState.receiving)

    assert database.get_upload("upload:one") == validated
    with pytest.raises(StateConflictError, match="upload state changed"):
        database.replace_upload(_upload(state=UploadState.admitted), expected_state=UploadState.receiving)


def test_job_idempotency_replays_same_subject_and_rejects_different_subject(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    database.create_upload(_upload())
    original = database.create_job(_job())

    assert database.create_job(_job(job_id="job:retry-delivery")) == original

    other_upload = _upload().model_copy(update={"upload_id": "upload:other"})
    database.create_upload(other_upload)
    conflicting = _job(job_id="job:conflict").model_copy(update={"upload_id": "upload:other"})
    with pytest.raises(IdempotencyConflictError, match="different subject"):
        database.create_job(conflicting)


def test_job_compare_and_swap_and_event_sequence(tmp_path: Path) -> None:
    database = _database(tmp_path)
    database.create_upload(_upload())
    queued = database.create_job(_job())
    leased = database.claim_next_job(
        JobKind.ingestion,
        owner="worker:one",
        now="2026-07-28T12:00:01Z",
        lease_expires_at="2026-07-28T12:05:00Z",
    )

    assert leased is not None
    assert database.get_job(queued.job_id) == leased
    events = database.events_after(0)
    assert [event.event_id for event in events] == [1, 2]
    assert events[-1].event_type == "leased"


def test_job_progress_round_trips_and_is_emitted_on_the_existing_event_stream(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    running = _running_dense_job(database)
    progress = _dense_progress(running, completed=25, revision=1)

    database.record_job_progress(progress)

    assert database.get_job_progress(running.job_id) == progress
    event = database.events_for_job(running.job_id)[-1]
    assert event.event_type == "preparation_progress"
    assert event.preparation_progress == progress


def test_job_progress_rejects_stale_revision_regression_and_terminal_race(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    running = _running_dense_job(database)
    database.record_job_progress(_dense_progress(running, completed=50, revision=2))

    with pytest.raises(StateConflictError, match="revision must advance"):
        database.record_job_progress(_dense_progress(running, completed=60, revision=2))
    with pytest.raises(StateConflictError, match="cannot regress"):
        database.record_job_progress(_dense_progress(running, completed=40, revision=3))

    failed = running.model_copy(
        update={
            "state": JobState.retryable_failure,
            "updated_at": "2026-08-28T12:00:04Z",
            "lease_owner": None,
            "lease_expires_at": None,
            "error_code": "provider_unavailable",
            "retryable": True,
        }
    )
    database.replace_job(
        failed,
        expected_state=JobState.running,
        event_type="retryable_failure",
    )
    with pytest.raises(StateConflictError, match="running job"):
        database.record_job_progress(_dense_progress(running, completed=70, revision=4))


def test_new_retry_attempt_may_restart_at_a_lower_percent(tmp_path: Path) -> None:
    database = _database(tmp_path)
    running = _running_dense_job(database)
    database.record_job_progress(_dense_progress(running, completed=80, revision=1))
    failed = running.model_copy(
        update={
            "state": JobState.retryable_failure,
            "updated_at": "2026-08-28T12:00:04Z",
            "lease_owner": None,
            "lease_expires_at": None,
            "error_code": "provider_unavailable",
            "retryable": True,
        }
    )
    database.replace_job(
        failed,
        expected_state=JobState.running,
        event_type="retryable_failure",
    )
    database.requeue_retryable_job(running.job_id, now="2026-08-28T12:00:05Z")
    leased = database.claim_next_job(
        JobKind.dense_index,
        owner="worker:dense",
        now="2026-08-28T12:00:06Z",
        lease_expires_at="2026-08-28T12:05:06Z",
    )
    assert leased is not None
    attempt_two = leased.model_copy(
        update={"state": JobState.running, "updated_at": "2026-08-28T12:00:07Z"}
    )
    attempt_two = database.replace_job(
        attempt_two,
        expected_state=JobState.leased,
        event_type="started",
    )
    restarted = _dense_progress(attempt_two, completed=10, revision=1)

    database.record_job_progress(restarted)

    assert database.get_job_progress(running.job_id) == restarted
    assert database.running_job_progress(attempt_two) == restarted
    # A view can still hold the previous job when the new worker reports progress.
    assert database.running_job_progress(running) is None


def test_restart_cannot_reclaim_a_new_attempt_or_an_unexpired_lease(tmp_path: Path) -> None:
    database = _database(tmp_path)
    first = _running_dense_job(database)
    assert not database.recover_expired_index_lease(first, now="2026-08-28T12:05:00Z")
    assert database.get_job(first.job_id) == first
    assert database.recover_expired_index_lease(first, now="2026-08-28T12:05:01Z")
    leased = database.claim_next_job(
        JobKind.dense_index, owner="worker:dense", now="2026-08-28T12:06:00Z",
        lease_expires_at="2026-08-28T12:11:00Z",
    )
    assert leased is not None and leased.attempt_count == first.attempt_count + 1
    second = database.replace_job(
        leased.model_copy(update={"state": JobState.running, "updated_at": "2026-08-28T12:06:01Z"}),
        expected_state=JobState.leased, event_type="started",
    )
    # The second attempt may be running for hours when a collection is large.
    assert not database.recover_expired_index_lease(first, now="2026-08-28T18:00:00Z")
    assert database.get_job(first.job_id) == second


def test_terminal_transition_publishes_final_progress_atomically(tmp_path: Path) -> None:
    database = _database(tmp_path)
    running = _running_dense_job(database)
    database.record_job_progress(_dense_progress(running, completed=90, revision=1))
    completed = running.model_copy(
        update={
            "state": JobState.completed,
            "updated_at": "2026-08-28T12:00:04Z",
            "lease_owner": None,
            "lease_expires_at": None,
            "indexing_outcome": "published",
            "result_id": "dense-index:one",
        }
    )
    terminal_progress = JobProgressSnapshot(
        job_id=running.job_id,
        job_kind=running.kind,
        attempt_number=running.attempt_count,
        stage=PreparationProgressStage.finalizing_dense_index,
        status=PreparationProgressStatus.completed,
        completed_units=1,
        total_units=1,
        unit=PreparationProgressUnit.steps,
        percent=100,
        revision=2,
        updated_at=completed.updated_at,
    )

    database.replace_job(
        completed,
        expected_state=JobState.running,
        event_type="completed",
        terminal_progress=terminal_progress,
    )

    assert database.get_job_progress(running.job_id) == terminal_progress
    assert database.running_job_progress(running) is None
    assert database.running_job_progress(completed) is None
    terminal_event = database.events_for_job(running.job_id)[-1]
    assert terminal_event.event_type == "completed"
    assert terminal_event.preparation_progress == terminal_progress


def test_invalid_terminal_progress_rolls_back_the_job_and_event_transition(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    running = _running_dense_job(database)
    database.record_job_progress(_dense_progress(running, completed=90, revision=1))
    events_before = database.events_for_job(running.job_id)
    completed = running.model_copy(
        update={
            "state": JobState.completed,
            "updated_at": "2026-08-28T12:00:04Z",
            "lease_owner": None,
            "lease_expires_at": None,
            "indexing_outcome": "published",
            "result_id": "dense-index:one",
        }
    )
    stale_terminal_progress = JobProgressSnapshot(
        job_id=running.job_id,
        job_kind=running.kind,
        attempt_number=running.attempt_count,
        stage=PreparationProgressStage.finalizing_dense_index,
        status=PreparationProgressStatus.completed,
        completed_units=1,
        total_units=1,
        unit=PreparationProgressUnit.steps,
        percent=100,
        revision=1,
        updated_at=completed.updated_at,
    )

    with pytest.raises(StateConflictError, match="revision must advance"):
        database.replace_job(
            completed,
            expected_state=JobState.running,
            event_type="completed",
            terminal_progress=stale_terminal_progress,
        )

    assert database.get_job(running.job_id) == running
    assert database.events_for_job(running.job_id) == events_before
    assert database.get_job_progress(running.job_id) == _dense_progress(
        running, completed=90, revision=1
    )


def test_cancellation_request_event_is_idempotent_and_job_event_reads_return_recent_tail(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    job = database.create_job(_chat_job())

    first = database.record_cancellation_requested(
        job.job_id,
        occurred_at="2026-07-28T12:00:01Z",
    )
    second = database.record_cancellation_requested(
        job.job_id,
        occurred_at="2026-07-28T12:00:02Z",
    )
    with database.connect() as connection:
        connection.executemany(
            "INSERT INTO job_events(job_id, event_type, state, occurred_at) VALUES(?, ?, ?, ?)",
            [
                (job.job_id, f"progress:{index}", JobState.queued.value, "2026-07-28T12:00:03Z")
                for index in range(1_100)
            ],
        )

    tail = database.events_for_job(job.job_id, limit=1_000)

    assert first.event_id == second.event_id
    assert len(tail) == 1_000
    assert [event.event_id for event in tail] == sorted(event.event_id for event in tail)
    assert tail[-1].event_type == "progress:1099"


def test_event_retention_preserves_active_cancellation_request(tmp_path: Path) -> None:
    database = _database(tmp_path)
    active = database.create_job(_chat_job(job_id="job:chat:active"))
    requested = database.record_cancellation_requested(
        active.job_id,
        occurred_at="2026-07-28T12:00:01Z",
    )
    with database.connect() as connection:
        connection.executemany(
            "INSERT INTO job_events(job_id, event_type, state, occurred_at) VALUES(?, ?, ?, ?)",
            [
                (active.job_id, "noise", JobState.queued.value, "2026-07-28T12:00:02Z")
                for _index in range(10_001)
            ],
        )
    database.create_job(_chat_job(job_id="job:chat:trigger"))

    events = database.events_for_job(active.job_id)

    assert any(event.event_id == requested.event_id for event in events)
    assert database.has_job_event(active.job_id, "cancellation_requested")


def test_terminal_job_event_tail_is_not_displaced_by_old_cancellation_marker(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    job = database.create_job(_chat_job())
    database.record_cancellation_requested(
        job.job_id,
        occurred_at="2026-07-28T12:00:01Z",
    )
    terminal = job.model_copy(
        update={
            "state": JobState.terminal_failure,
            "updated_at": "2026-07-28T12:00:02Z",
            "error_code": "cancelled",
        }
    )
    database.replace_job(
        terminal,
        expected_state=JobState.queued,
        event_type="cancelled",
        safe_message="Question cancelled.",
    )

    tail = database.events_for_job(job.job_id, limit=1)

    assert len(tail) == 1
    assert tail[0].event_type == "cancelled"
    assert tail[0].state == JobState.terminal_failure


def test_chat_session_round_trip(tmp_path: Path) -> None:
    database = _database(tmp_path)
    session = ChatSessionView(
        session_id="session:one",
        created_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:00:00Z",
    )

    database.create_session(session)

    assert database.get_session(session.session_id) == session


def test_chat_message_round_trip_is_loaded_into_its_session(tmp_path: Path) -> None:
    database = _database(tmp_path)
    session = ChatSessionView(
        session_id="session:one",
        created_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:00:00Z",
    )
    database.create_session(session)
    job = JobRecord(
        job_id="job:chat:one",
        kind=JobKind.chat,
        state=JobState.queued,
        created_at="2026-07-28T12:00:01Z",
        updated_at="2026-07-28T12:00:01Z",
        attempt_count=0,
        message_id="message:one",
    )
    database.create_job(job)
    message = ChatMessageView(
        message_id="message:one",
        session_id=session.session_id,
        question="What is documented?",
        job=job,
        created_at="2026-07-28T12:00:01Z",
    )

    database.create_message(message)

    assert database.get_message(message.message_id) == message
    assert database.get_session(session.session_id).messages == (message,)


def test_chat_history_keeps_submission_order_when_earlier_jobs_update_later(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    session = ChatSessionView(
        session_id="session:ordered",
        created_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:00:00Z",
    )
    database.create_session(session)
    messages: list[ChatMessageView] = []
    for message_id, created_at in (
        ("message:z-first", "2026-07-28T12:00:01Z"),
        ("message:a-second", "2026-07-28T12:00:02Z"),
    ):
        job = JobRecord(
            job_id=f"job:{message_id}",
            kind=JobKind.chat,
            state=JobState.queued,
            created_at=created_at,
            updated_at=created_at,
            attempt_count=0,
            message_id=message_id,
        )
        database.create_job(job)
        message = ChatMessageView(
            message_id=message_id,
            session_id=session.session_id,
            question=f"Question for {message_id}",
            job=job,
            created_at=created_at,
        )
        database.create_message(message)
        messages.append(message)

    first_updated = ChatMessageView.model_validate(
        messages[0].model_copy(
            update={
                "job": messages[0].job.model_copy(
                    update={"updated_at": "2026-07-28T12:05:00Z"}
                )
            }
        ).model_dump()
    )
    database.replace_message(first_updated)

    assert [
        message.message_id
        for message in database.get_session(session.session_id).messages
    ] == ["message:z-first", "message:a-second"]


def test_saved_jobs_accept_only_empty_historical_audit_placeholders(tmp_path: Path) -> None:
    database = _database(tmp_path)
    database.create_upload(_upload())
    original = _job()
    database.create_job(original)
    payload = original.model_dump(mode="json")
    payload.update(
        source_evidence_audit_request_digest=None,
        source_evidence_audit_outcome=None,
        source_review_request_digest=None,
        source_review_outcome=None,
    )
    stored = json.dumps(payload)
    with database.connect() as connection:
        connection.execute(
            "UPDATE jobs SET record_json = ? WHERE job_id = ?", (stored, original.job_id)
        )

    assert database.list_jobs() == (original,)
    assert database.get_job(original.job_id) == original
    assert database.create_job(original) == original
    with database.connect() as connection:
        assert connection.execute(
            "SELECT record_json FROM jobs WHERE job_id = ?", (original.job_id,)
        ).fetchone()[0] == stored
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        JobRecord.model_validate_json(stored)


@pytest.mark.parametrize(
    ("field", "value", "duplicate"),
    [
        ("source_evidence_audit_request_digest", "sha256:" + "a" * 64, False),
        ("source_evidence_audit_outcome", "stopped", False),
        ("source_review_request_digest", "sha256:" + "a" * 64, False),
        ("source_review_outcome", "inputs_prepared", False),
        ("source_review_outcome", False, False),
        ("source_review_outcome", 0, False),
        ("unrecognized_audit_field", None, False),
        ("source_evidence_audit_request_digest", "sha256:" + "a" * 64, True),
        ("source_evidence_audit_outcome", "stopped", True),
        ("source_review_request_digest", "sha256:" + "a" * 64, True),
        ("source_review_outcome", "inputs_prepared", True),
    ],
)
def test_saved_jobs_reject_nonempty_or_unknown_audit_fields(
    tmp_path: Path, field: str, value: object, duplicate: bool
) -> None:
    database = _database(tmp_path)
    database.create_upload(_upload())
    original = _job()
    database.create_job(original)
    payload = original.model_dump(mode="json")
    payload[field] = value
    stored = json.dumps(payload)
    if duplicate:
        stored = stored[:-1] + ", " + json.dumps(field) + ": null}"
    with database.connect() as connection:
        connection.execute(
            "UPDATE jobs SET record_json = ? WHERE job_id = ?",
            (stored, original.job_id),
        )
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        database.list_jobs()


def test_job_and_chat_history_reads_are_bounded_without_changing_order(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    database.create_upload(_upload())
    for index in range(3):
        database.create_job(
            _job(job_id=f"job:ingestion:{index}", key=f"request:{index}")
        )

    assert len(database.list_jobs(limit=2)) == 2
    with pytest.raises(ValueError, match="limit"):
        database.list_jobs(limit=0)

    session = ChatSessionView(
        session_id="session:bounded",
        created_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:00:00Z",
    )
    database.create_session(session)
    for index in range(3):
        created_at = f"2026-07-28T12:00:0{index + 1}Z"
        message_id = f"message:bounded:{index}"
        job = JobRecord(
            job_id=f"job:chat:bounded:{index}",
            kind=JobKind.chat,
            state=JobState.queued,
            created_at=created_at,
            updated_at=created_at,
            attempt_count=0,
            message_id=message_id,
        )
        database.create_job(job)
        database.create_message(
            ChatMessageView(
                message_id=message_id,
                session_id=session.session_id,
                question=f"Question {index}",
                job=job,
                created_at=created_at,
            )
        )

    bounded = database.get_session(session.session_id, message_limit=2)
    assert [message.message_id for message in bounded.messages] == [
        "message:bounded:1",
        "message:bounded:2",
    ]
    with pytest.raises(ValueError, match="limit"):
        database.get_session(session.session_id, message_limit=0)


def test_active_chat_check_uses_session_and_optional_message_exclusion(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    session = ChatSessionView(
        session_id="session:active-check",
        created_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:00:00Z",
    )
    database.create_session(session)
    message_id = "message:active-check"
    job = JobRecord(
        job_id="job:chat:active-check",
        kind=JobKind.chat,
        state=JobState.queued,
        created_at="2026-07-28T12:00:01Z",
        updated_at="2026-07-28T12:00:01Z",
        attempt_count=0,
        message_id=message_id,
    )
    database.create_job(job)
    database.create_message(
        ChatMessageView(
            message_id=message_id,
            session_id=session.session_id,
            question="Is another question active?",
            job=job,
            created_at="2026-07-28T12:00:01Z",
        )
    )

    assert database.has_active_chat_message(session.session_id) is True
    assert (
        database.has_active_chat_message(
            session.session_id,
            exclude_message_id=message_id,
        )
        is False
    )
    assert database.has_active_chat_message("session:missing") is False


def test_repository_and_operational_counts_are_computed_in_sql(tmp_path: Path) -> None:
    database = _database(tmp_path)
    database.create_upload(_upload())
    database.create_job(_job())

    repository = database.ingestion_summary_counts(now="2026-07-28T12:00:01Z")
    operations = database.operational_counts(now="2026-07-28T12:00:01Z")

    assert repository.waiting == 1
    assert repository.processing == 0
    assert repository.attention == 0
    assert operations.queued == 1
    assert operations.oldest_queued_at == "2026-07-28T12:00:00Z"
    assert operations.receiving_uploads == 1
    assert operations.oldest_receiving_at == "2026-07-28T12:00:00Z"


def test_claim_next_job_is_atomic_and_records_a_lease_event(tmp_path: Path) -> None:
    database = _database(tmp_path)
    database.create_upload(_upload())
    database.create_job(_job(job_id="job:first", key="request:first"))
    database.create_job(_job(job_id="job:second", key="request:second"))

    first = database.claim_next_job(
        JobKind.ingestion,
        owner="worker:one",
        now="2026-07-28T12:00:02Z",
        lease_expires_at="2026-07-28T12:05:02Z",
    )
    second = database.claim_next_job(
        JobKind.ingestion,
        owner="worker:two",
        now="2026-07-28T12:00:03Z",
        lease_expires_at="2026-07-28T12:05:03Z",
    )

    assert first is not None and first.job_id == "job:first"
    assert second is not None and second.job_id == "job:second"
    assert first.state == JobState.leased and first.attempt_count == 1
    attempt = database.get_attempt("job:first", 1)
    assert attempt.run_id == "ragi-run:job:first:1"
    assert attempt.state == JobState.leased
    assert database.claim_next_job(
        JobKind.ingestion,
        owner="worker:three",
        now="2026-07-28T12:00:04Z",
        lease_expires_at="2026-07-28T12:05:04Z",
    ) is None
    assert [event.event_type for event in database.events_after(0)] == [
        "queued",
        "queued",
        "leased",
        "leased",
    ]


def test_migration_uses_online_backup_before_upgrading_existing_database(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    database.create_upload(_upload())
    with database.connect() as connection:
        connection.execute("DELETE FROM schema_migrations WHERE version = 2")
        connection.execute("DROP TABLE job_attempts")
        connection.execute("DROP TABLE acknowledgements")

    database.initialize()

    backup = database.state_root / "backups/ragi-before-v2.sqlite3"
    assert backup.is_file()
    with sqlite3.connect(backup) as connection:
        assert connection.execute("SELECT count(*) FROM uploads").fetchone()[0] == 1
    with database.connect() as connection:
        assert connection.execute("SELECT max(version) FROM schema_migrations").fetchone()[0] == 10


def test_chat_order_migration_uses_online_backup_and_backfills_created_time(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    session = ChatSessionView(
        session_id="session:legacy",
        created_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:00:00Z",
    )
    database.create_session(session)
    job = JobRecord(
        job_id="job:chat:legacy",
        kind=JobKind.chat,
        state=JobState.queued,
        created_at="2026-07-28T12:00:01Z",
        updated_at="2026-07-28T12:00:01Z",
        attempt_count=0,
        message_id="message:legacy",
    )
    database.create_job(job)
    database.create_message(
        ChatMessageView(
            message_id="message:legacy",
            session_id=session.session_id,
            question="Legacy question",
            job=job,
            created_at="2026-07-28T12:00:01Z",
        )
    )
    with database.connect() as connection:
        connection.execute("DELETE FROM schema_migrations WHERE version = 3")
        connection.execute(
            "UPDATE chat_messages SET created_at = NULL WHERE message_id = ?",
            ("message:legacy",),
        )

    database.initialize()

    backup = database.state_root / "backups/ragi-before-v3.sqlite3"
    assert backup.is_file()
    with database.connect() as connection:
        row = connection.execute(
            "SELECT created_at FROM chat_messages WHERE message_id = ?",
            ("message:legacy",),
        ).fetchone()
        assert row["created_at"] == "2026-07-28T12:00:01Z"


def test_heartbeat_requires_current_owner_and_extends_durable_attempt(tmp_path: Path) -> None:
    database = _database(tmp_path)
    database.create_upload(_upload())
    database.create_job(_job())
    leased = database.claim_next_job(
        JobKind.ingestion,
        owner="worker:one",
        now="2026-07-28T12:00:00Z",
        lease_expires_at="2026-07-28T12:05:00Z",
    )
    assert leased is not None

    extended = database.heartbeat(
        leased.job_id,
        owner="worker:one",
        now="2026-07-28T12:01:00Z",
        lease_expires_at="2026-07-28T12:06:00Z",
    )

    assert extended.lease_expires_at == "2026-07-28T12:06:00Z"
    assert database.get_attempt(leased.job_id, 1).updated_at == "2026-07-28T12:01:00Z"
    with pytest.raises(StateConflictError, match="lease owner"):
        database.heartbeat(
            leased.job_id,
            owner="worker:other",
            now="2026-07-28T12:02:00Z",
            lease_expires_at="2026-07-28T12:07:00Z",
        )


def test_attention_acknowledgement_is_idempotent(tmp_path: Path) -> None:
    database = _database(tmp_path)
    database.create_upload(_upload())
    database.create_job(_job())

    database.acknowledge_job(
        "job:one",
        actor="local-operator",
        acknowledged_at="2026-07-28T12:05:00Z",
    )
    database.acknowledge_job(
        "job:one",
        actor="local-operator",
        acknowledged_at="2026-07-28T12:05:00Z",
    )

    assert database.acknowledged_job_ids() == frozenset({"job:one"})


def test_database_rejects_symlink_root(tmp_path: Path) -> None:
    actual = tmp_path / "actual"
    actual.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(actual, target_is_directory=True)

    with pytest.raises(ValueError, match="symbolic link"):
        RagiDatabase(alias)


def test_database_schema_has_no_unbounded_automatic_cascade(tmp_path: Path) -> None:
    database = _database(tmp_path)
    with database.connect() as connection:
        foreign_keys = connection.execute("PRAGMA foreign_key_list(jobs)").fetchall()
    assert all(row[6].upper() != "CASCADE" for row in foreign_keys)
    assert sqlite3.sqlite_version_info >= (3, 35, 0)


def _saved_history_message(database, token, *, session=None, question=None):
    """Persist a synthetic cited answer; never execute an application question."""
    session = session or database.create_session(ChatSessionView(
        session_id=f"session:history:{token}",
        created_at="2026-10-15T10:00:00Z", updated_at="2026-10-15T10:00:00Z",
    ))
    job = JobRecord(
        job_id=f"job:history:{token}", kind=JobKind.chat, state=JobState.completed, attempt_count=1,
        message_id=f"message:history:{token}", result_id=f"result:history:{token}",
        chat_outcome=TerminalOutcomeKind.partial_answer,
        created_at="2026-10-15T10:00:00Z", updated_at="2026-10-15T10:00:00Z",
    )
    database.create_job(job)
    return database.create_message(ChatMessageView(
        message_id=job.message_id, session_id=session.session_id,
        question=question or f"Stored question {token}", job=job,
        created_at=job.created_at, answer_text="Stored supported answer.",
        user_message="The fixture has a limited evidence scope.", evidence_ids=("evidence:history",),
        citations=(CitationView(evidence_id="evidence:history", document_id="doc:history",
            document_name="fixture.pdf", source_leaf_id="leaf:history",
            content_digest=f"sha256:{'a' * 64}", excerpt="Stored supporting passage."),),
    ))


def test_session_history_lists_titles_pages_and_preserves_saved_records(tmp_path, monkeypatch):
    database = _database(tmp_path)
    database.create_session(ChatSessionView(session_id="session:empty",
        created_at="2026-10-15T10:00:00Z", updated_at="2026-10-15T10:00:00Z"))
    messages = [_saved_history_message(database, token,
        question="  Original   question\nwith citations  " if token == "c" else None)
        for token in ("a", "b", "c")]
    before = [database.get_message(m.message_id).model_dump_json() for m in messages]
    monkeypatch.setattr(ChatMessageView, "model_validate_json", lambda *a, **k: pytest.fail("summary decoded a transcript"))
    first = database.list_sessions(limit=2)
    assert [item.session_id for item in first.items] == [messages[2].session_id, messages[1].session_id]
    assert first.items[0].title == "Original question with citations"
    assert first.items[0].read_only is True
    second = database.list_sessions(limit=2, cursor=first.next_cursor)
    assert [item.session_id for item in second.items] == [messages[0].session_id]
    assert second.next_cursor is None
    monkeypatch.undo()
    reopened = RagiDatabase(database.library_root)
    assert [reopened.get_message(m.message_id).model_dump_json() for m in messages] == before
    assert reopened.list_sessions(limit=2) == first


def test_session_history_rejects_changed_or_invalid_pages(tmp_path):
    database = _database(tmp_path)
    for token in ("a", "b"):
        _saved_history_message(database, token)
    page = database.list_sessions(limit=1)
    with pytest.raises(ValueError, match="cursor"):
        database.list_sessions(cursor="not-a-cursor")
    with pytest.raises(ValueError, match="limit"):
        database.list_sessions(limit=201)
    _saved_history_message(database, "new")
    with pytest.raises(SessionHistoryChangedError, match="changed"):
        database.list_sessions(cursor=page.next_cursor)


def test_session_history_deletion_retains_audit_and_blocks_new_work(tmp_path):
    database = _database(tmp_path)
    saved = _saved_history_message(database, "delete")
    before = database.get_message(saved.message_id).model_dump_json()
    with database.connect() as connection:
        original_rows = {
            table: tuple(tuple(row) for row in connection.execute(f"SELECT * FROM {table}"))
            for table in ("chat_sessions", "chat_messages", "jobs", "job_events", "operational_body_bindings", "question_executions")
        }
    page = database.list_sessions()
    database.delete_session(saved.session_id, deleted_at="2026-10-15T10:01:00Z")
    database.delete_session(saved.session_id, deleted_at="2026-10-15T10:02:00Z")
    assert database.list_sessions().items == ()
    with pytest.raises(KeyError):
        database.require_visible_session(saved.session_id)
    assert database.get_message(saved.message_id).model_dump_json() == before
    assert database.get_session(saved.session_id).messages == (saved,)
    with database.connect() as connection:
        assert connection.execute("SELECT deleted_at FROM chat_session_deletions").fetchone()[0] == "2026-10-15T10:01:00Z"
        for table, rows in original_rows.items():
            assert tuple(tuple(row) for row in connection.execute(f"SELECT * FROM {table}")) == rows
    job = _chat_job(job_id="job:deleted-submission")
    with pytest.raises(KeyError):
        database.create_chat_submission(ChatMessageView(message_id=job.message_id,
            session_id=saved.session_id, question="Synthetic pending fixture", job=job,
            created_at=job.created_at))
    assert len(page.items) == 1
    assert RagiDatabase(database.library_root).session_is_deleted(saved.session_id)


def test_session_history_refuses_active_deletion_and_deleted_job_retry(tmp_path):
    database = _database(tmp_path)
    session = database.create_session(ChatSessionView(session_id="session:active-history",
        created_at="2026-10-15T10:00:00Z", updated_at="2026-10-15T10:00:00Z"))
    job = _chat_job()
    database.create_chat_submission(ChatMessageView(message_id=job.message_id,
        session_id=session.session_id, question="Synthetic pending fixture", job=job,
        created_at=job.created_at))
    with pytest.raises(StateConflictError, match="active"):
        database.delete_session(session.session_id, deleted_at="2026-10-15T10:01:00Z")
    leased = database.claim_next_job(JobKind.chat, owner="worker:history",
        now="2026-10-15T10:01:00Z", lease_expires_at="2026-10-15T10:05:00Z")
    assert leased is not None
    with pytest.raises(StateConflictError, match="active"):
        database.delete_session(session.session_id, deleted_at="2026-10-15T10:01:01Z")
    running = leased.model_copy(update={"state": JobState.running})
    database.replace_job(running, expected_state=JobState.leased, event_type="started")
    with pytest.raises(StateConflictError, match="active"):
        database.delete_session(session.session_id, deleted_at="2026-10-15T10:01:02Z")
    failed = running.model_copy(update={"state": JobState.retryable_failure,
        "retryable": True, "error_code": "fixture_failure", "lease_owner": None,
        "lease_expires_at": None})
    database.replace_job(failed, expected_state=JobState.running, event_type="failed")
    database.delete_session(session.session_id, deleted_at="2026-10-15T10:02:00Z")
    with pytest.raises(StateConflictError, match="deleted"):
        database.requeue_retryable_job(job.job_id, now="2026-10-15T10:03:00Z")
    assert database.get_job(job.job_id).state == JobState.retryable_failure


@pytest.mark.parametrize("legacy_state", ["branch10", "legacy24", "s1-history11"])
def test_session_history_migration_backs_up_without_rewriting_saved_chats(tmp_path, legacy_state):
    database = _database(tmp_path)
    saved = _saved_history_message(database, "migration")
    deleted = _saved_history_message(database, "migration-deleted")
    database.delete_session(deleted.session_id, deleted_at="2026-10-15T12:00:00Z")
    retained_tables = ("chat_sessions", "chat_messages", "jobs", "job_events", "operational_body_bindings")
    with database.connect() as connection:
        original = {table: [tuple(row) for row in connection.execute(f"SELECT * FROM {table} ORDER BY rowid")] for table in retained_tables}
        connection.execute("CREATE TABLE IF NOT EXISTS storage_features (feature_name TEXT PRIMARY KEY, feature_version INTEGER NOT NULL, activated_at TEXT NOT NULL)")
        connection.execute("DELETE FROM storage_features WHERE feature_name='ragi-chat-session-history'")
        connection.execute("INSERT INTO storage_features VALUES('legacy-unrelated-feature', 3, '2026-09-01T00:00:00Z')")
        connection.execute("DELETE FROM schema_migrations WHERE version >= 11")
        if legacy_state == "legacy24":
            connection.executemany("INSERT INTO schema_migrations VALUES(?, ?)", [(version, "2026-09-05T00:00:00Z") for version in range(11, 25)])
        elif legacy_state == "s1-history11":
            connection.execute("INSERT INTO schema_migrations VALUES(11, '2026-10-15T00:00:00Z')")
        if legacy_state != "s1-history11":
            for name in ("chat_history_session_insert", "chat_history_session_update", "chat_history_session_delete", "chat_history_deleted"):
                connection.execute(f"DROP TRIGGER IF EXISTS {name}")
            connection.execute("DROP TABLE chat_session_deletions")
            connection.execute("DROP TABLE chat_history_state")
            connection.execute("DROP INDEX chat_history_recency_idx")
            connection.execute("DROP INDEX chat_history_message_order_idx")
        migrations = [tuple(row) for row in connection.execute("SELECT * FROM schema_migrations ORDER BY version")]
        history = ({table: [tuple(row) for row in connection.execute(f"SELECT * FROM {table}")] for table in ("chat_session_deletions", "chat_history_state")} if legacy_state == "s1-history11" else {})
    database.initialize()
    # Feature installation must not depend on ownership of numeric migration 11.
    assert saved.session_id in {item.session_id for item in database.list_sessions().items}
    backups = list((database.state_root / "backups").glob("ragi-before-chat-session-history-v1-*.sqlite3"))
    assert len(backups) == 1
    backup = backups[0]
    with sqlite3.connect(backup) as connection:
        assert connection.execute("SELECT * FROM schema_migrations ORDER BY version").fetchall() == migrations
        assert connection.execute("SELECT * FROM storage_features").fetchall() == [("legacy-unrelated-feature", 3, "2026-09-01T00:00:00Z")]
        for table, rows in original.items():
            assert connection.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall() == rows
        for table, rows in history.items():
            assert connection.execute(f"SELECT * FROM {table}").fetchall() == rows
        if not history:
            assert connection.execute("SELECT name FROM sqlite_master WHERE name IN ('chat_history_state', 'chat_session_deletions')").fetchall() == []
    with database.connect() as connection:
        assert [tuple(row) for row in connection.execute("SELECT * FROM schema_migrations ORDER BY version")] == migrations
        for table, rows in original.items():
            assert [tuple(row) for row in connection.execute(f"SELECT * FROM {table} ORDER BY rowid")] == rows
        for table, rows in history.items():
            assert [tuple(row) for row in connection.execute(f"SELECT * FROM {table}")] == rows
        features = [tuple(row) for row in connection.execute("SELECT * FROM storage_features ORDER BY feature_name")]
        assert features[0] == ("legacy-unrelated-feature", 3, "2026-09-01T00:00:00Z")
        assert features[1][0:2] == ("ragi-chat-session-history", 1)
        assert features[1][2]
    backup_before = (backup.read_bytes(), backup.stat().st_mtime_ns)
    reopened = RagiDatabase(database.library_root)
    reopened.initialize()
    assert (backup.read_bytes(), backup.stat().st_mtime_ns) == backup_before
    assert list((database.state_root / "backups").glob("ragi-before-chat-session-history-v1-*.sqlite3")) == backups
    with reopened.connect() as connection:
        assert [tuple(row) for row in connection.execute("SELECT * FROM storage_features ORDER BY feature_name")] == features
        for table, rows in history.items():
            assert [tuple(row) for row in connection.execute(f"SELECT * FROM {table}")] == rows
    if history:
        assert reopened.session_is_deleted(deleted.session_id)
        with pytest.raises(KeyError):
            reopened.get_session_message_page(deleted.session_id)


def test_session_history_delete_and_submission_are_serialized(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    database = _database(tmp_path)
    saved = _saved_history_message(database, "race")
    job = _chat_job(job_id="job:history:race-pending")
    pending = ChatMessageView(message_id=job.message_id, session_id=saved.session_id,
        question="Synthetic concurrent admission fixture", job=job, created_at=job.created_at)
    ready = Barrier(2)

    def delete():
        ready.wait(timeout=10)
        try:
            database.delete_session(saved.session_id, deleted_at="2026-10-15T10:05:00Z")
            return "deleted"
        except StateConflictError:
            return "active"

    def admit():
        ready.wait(timeout=10)
        try:
            database.create_chat_submission(pending)
            return "admitted"
        except KeyError:
            return "blocked"

    with ThreadPoolExecutor(max_workers=2) as pool:
        deletion = pool.submit(delete)
        admission = pool.submit(admit)
        outcomes = deletion.result(timeout=15), admission.result(timeout=15)
    assert outcomes in {("deleted", "blocked"), ("active", "admitted")}
    assert not (database.session_is_deleted(saved.session_id)
                and database.has_active_chat_message(saved.session_id))
    assert database.get_message(saved.message_id) == saved


def test_session_message_pages_preserve_submission_order_and_records(tmp_path):
    database = _database(tmp_path)
    first = _saved_history_message(database, "page-a")
    session = database.get_session(first.session_id)
    for token in ("page-b", "page-c", "page-d", "page-e"):
        _saved_history_message(database, token, session=session)
    original = database.get_session(session.session_id).model_dump_json()
    recent = database.get_session_message_page(session.session_id, limit=2)
    assert [m.message_id for m in recent.messages] == ["message:history:page-d", "message:history:page-e"]
    assert recent.earlier_messages_cursor
    with database.connect() as connection:
        connection.execute("UPDATE chat_messages SET updated_at='2099-01-01T00:00:00Z' WHERE message_id=?", (first.message_id,))
    reopened = RagiDatabase(database.library_root)
    middle = reopened.get_session_message_page(session.session_id, limit=2, cursor=recent.earlier_messages_cursor)
    oldest = reopened.get_session_message_page(session.session_id, limit=2, cursor=middle.earlier_messages_cursor)
    assert [m.message_id for m in middle.messages] == ["message:history:page-b", "message:history:page-c"]
    assert oldest.messages == (first,)
    assert oldest.earlier_messages_cursor is None
    assert reopened.get_session(session.session_id).model_dump_json() == original
    other = _saved_history_message(database, "page-other")
    with pytest.raises(ValueError, match="cursor"):
        database.get_session_message_page(other.session_id, cursor=recent.earlier_messages_cursor)
    import base64
    import json
    forged = base64.urlsafe_b64encode(json.dumps(["chat-messages.v1", session.session_id, "2026-10-15T10:00:00Z", "message:absent"]).encode()).decode()
    for cursor in ("invalid", "", forged, "W10=", "bnVsbA=="):
        with pytest.raises(ValueError, match="cursor"):
            database.get_session_message_page(session.session_id, cursor=cursor)
    for limit in (0, 501):
        with pytest.raises(ValueError, match="limit"):
            database.get_session_message_page(session.session_id, limit=limit)
    database.delete_session(session.session_id, deleted_at="2026-10-15T12:00:00Z")
    with pytest.raises(KeyError):
        database.get_session_message_page(session.session_id, cursor=recent.earlier_messages_cursor)
    assert database.get_session(session.session_id).model_dump_json() == original


@pytest.mark.parametrize("damage", ["version", "missing_trigger", "missing_state"])
def test_session_history_feature_marker_refuses_incompatible_or_partial_schema(tmp_path, damage):
    database = _database(tmp_path)
    with database.connect() as connection:
        if damage == "version":
            connection.execute("UPDATE storage_features SET feature_version=2 WHERE feature_name='ragi-chat-session-history'")
        elif damage == "missing_trigger":
            connection.execute("DROP TRIGGER chat_history_deleted")
        else:
            connection.execute("DELETE FROM chat_history_state")
    with pytest.raises(ValueError, match="chat session history"):
        database.initialize()
    assert not list(database.state_root.glob("backups/ragi-before-chat-session-history-v1-*.sqlite3"))
