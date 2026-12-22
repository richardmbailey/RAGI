"""SQLite operational state for RAGI jobs, events, and chat sessions."""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from super_rag.library.contracts import IngestReceipt, IngestStatus
from super_rag.library.partial_continuation import PartialAnswerWorkingCheckpoint
from super_rag.ragi import partial_follow_up, topic_guidance
from super_rag.ragi.chat_sources import ChatSourceBinding, SelectionChangedError, request_identity
from super_rag.ragi.contracts import (
    ChatMessageView,
    ChatProjectScope,
    ChatSelection,
    ChatSessionPage,
    ChatSessionView,
    FollowUpOffer,
    IngestionOutcome,
    JobAttemptRecord,
    JobEvent,
    JobKind,
    JobProgressSnapshot,
    JobRecord,
    JobState,
    PreparationProgressStatus,
    SavedProjectVersion,
    TerminalOutcomeKind,
    UploadRecord,
    UploadState,
    assert_job_transition,
    assert_upload_transition,
)
from super_rag.ragi.conversation import (
    AnswerMemoryValidity,
    ConversationalReuseDecision,
    ConversationContextBinding,
    ConversationResolutionBinding,
    SessionAnswerMemoryProjection,
)
from super_rag.ragi.knowledge_body import (
    KnowledgeBodyBinding,
    KnowledgeBodyFilesystemJournal,
    KnowledgeBodyManifest,
    KnowledgeBodyPackageProjection,
    KnowledgeBodyStore,
    KnowledgeBodyVersionProjectionRecord,
    OperationalBodyRecordBinding,
    VerifiedKnowledgeBodyManifestMetadata,
)
from super_rag.ragi.reviewed_claims import ReviewedAnswerClaims
from super_rag.ragi.session_history import read_session_page
from super_rag.retrieval.contracts import text_digest
from super_rag.runtime.profiles import ChatEffort, ChatExecutionPolicy, EffortMode
from super_rag.runtime.progress import (
    QuestionProgressStage,
    QuestionProgressStatus,
    QuestionProgressUpdate,
    QuestionWorkingContext,
    question_progress_event_type,
)
from super_rag.semantic.durability import (
    ApplicationEffectEvent,
    ApplicationEffectKind,
    ApplicationEffectRecord,
    ApplicationEffectState,
    DurableQuestionExecutionState,
    make_question_execution_id,
)

LOGGER = logging.getLogger(__name__)

INDEX_JOB_KINDS = (
    JobKind.paragraph_lexical_index, JobKind.dense_index, JobKind.internal_reference_projection,
    JobKind.context_inventory, JobKind.saved_topic_search_index,
)

_HISTORICAL_EMPTY_JOB_FIELDS = frozenset(
    {
        "source_evidence_audit_request_digest",
        "source_evidence_audit_outcome",
        "source_review_request_digest",
        "source_review_outcome",
    }
)


def _unique_job_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    payload = dict(pairs)
    if len(payload) != len(pairs):
        raise ValueError("duplicate JSON members cannot use historical compatibility")
    return payload


def _decode_persisted_job_record(record_json: str) -> JobRecord:
    """Read saved jobs with known empty fields without changing the stored record.

    Only the listed optional fields may be ignored, and only when null.
    Reject extra values and leave duplicate keys to the strict record validator.
    """
    try:
        payload = json.loads(record_json, object_pairs_hook=_unique_job_json_object)
    except ValueError:
        return JobRecord.model_validate_json(record_json)
    if isinstance(payload, dict):
        empty_fields = {
            name
            for name in _HISTORICAL_EMPTY_JOB_FIELDS
            if name in payload and payload[name] is None
        }
        if empty_fields:
            return JobRecord.model_validate_json(
                json.dumps({name: value for name, value in payload.items() if name not in empty_fields})
            )
    return JobRecord.model_validate_json(record_json)


class StateConflictError(RuntimeError):
    """The persisted record no longer has the caller's expected state."""


def is_transient_database_contention(exc: sqlite3.OperationalError) -> bool:
    """Return whether SQLite reported a bounded BUSY or LOCKED condition."""

    error_code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(error_code, int) and error_code & 0xFF in {
        sqlite3.SQLITE_BUSY,
        sqlite3.SQLITE_LOCKED,
    }:
        return True
    message = str(exc).casefold()
    return "database is locked" in message or "database is busy" in message


class IdempotencyConflictError(RuntimeError):
    """An idempotency key was reused for a different operation subject."""


@dataclass(frozen=True)
class IngestionSummaryCounts:
    waiting: int
    processing: int
    attention: int


@dataclass(frozen=True)
class OperationalCounts:
    queued: int
    active_leases: int
    stale_leases: int
    retryable_failures: int
    terminal_failures: int
    oldest_queued_at: str | None
    receiving_uploads: int
    oldest_receiving_at: str | None


_MIGRATION_1 = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS uploads (
    upload_id TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    record_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    state TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    upload_id TEXT,
    message_id TEXT,
    idempotency_key TEXT,
    record_json TEXT NOT NULL,
    FOREIGN KEY (upload_id) REFERENCES uploads(upload_id) ON DELETE RESTRICT,
    UNIQUE (kind, idempotency_key)
);
CREATE TABLE IF NOT EXISTS job_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    state TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    safe_message TEXT,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE RESTRICT
);
CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id TEXT PRIMARY KEY,
    updated_at TEXT NOT NULL,
    record_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_messages (
    message_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    job_id TEXT UNIQUE,
    updated_at TEXT NOT NULL,
    record_json TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE RESTRICT,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE RESTRICT
);
"""

_MIGRATION_2 = """
CREATE TABLE IF NOT EXISTS job_attempts (
    attempt_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    run_id TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    record_json TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE RESTRICT,
    UNIQUE (job_id, attempt_number)
);
CREATE TABLE IF NOT EXISTS acknowledgements (
    job_id TEXT PRIMARY KEY,
    acknowledged_at TEXT NOT NULL,
    actor TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE RESTRICT
);
"""

_MIGRATION_3_APPLIED_AT = "2026-07-28T00:00:02Z"
_MIGRATION_4_APPLIED_AT = "2026-08-11T00:00:00Z"
_MIGRATION_5_APPLIED_AT = "2026-08-11T00:00:01Z"
_MIGRATION_6_APPLIED_AT = "2026-08-14T00:00:00Z"
_MIGRATION_7_APPLIED_AT = "2026-08-16T00:00:00Z"
_MIGRATION_8_APPLIED_AT = "2026-08-17T00:00:00Z"
_MIGRATION_9_APPLIED_AT = "2026-08-28T00:00:00Z"
_MIGRATION_10_APPLIED_AT = "2026-08-28T00:00:01Z"

_MIGRATION_6 = """
CREATE TABLE IF NOT EXISTS question_executions (
    question_execution_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL UNIQUE,
    message_id TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL,
    revision INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    binding_json TEXT NOT NULL,
    record_json TEXT,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE RESTRICT,
    FOREIGN KEY (message_id) REFERENCES chat_messages(message_id) ON DELETE RESTRICT
);
CREATE TABLE IF NOT EXISTS semantic_invocations (
    semantic_invocation_id TEXT PRIMARY KEY,
    semantic_slot_id TEXT NOT NULL UNIQUE,
    question_execution_id TEXT NOT NULL,
    state TEXT NOT NULL,
    revision INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    record_json TEXT NOT NULL,
    FOREIGN KEY (question_execution_id)
        REFERENCES question_executions(question_execution_id) ON DELETE RESTRICT
);
CREATE TABLE IF NOT EXISTS semantic_invocation_events (
    semantic_invocation_id TEXT NOT NULL,
    sequence INTEGER NOT NULL,
    event_digest TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    record_json TEXT NOT NULL,
    PRIMARY KEY (semantic_invocation_id, sequence),
    FOREIGN KEY (semantic_invocation_id)
        REFERENCES semantic_invocations(semantic_invocation_id) ON DELETE RESTRICT
);
CREATE TABLE IF NOT EXISTS semantic_budget_reservations (
    reservation_id TEXT PRIMARY KEY,
    semantic_invocation_id TEXT NOT NULL UNIQUE,
    question_execution_id TEXT NOT NULL,
    state TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    record_json TEXT NOT NULL,
    FOREIGN KEY (semantic_invocation_id)
        REFERENCES semantic_invocations(semantic_invocation_id) ON DELETE RESTRICT,
    FOREIGN KEY (question_execution_id)
        REFERENCES question_executions(question_execution_id) ON DELETE RESTRICT
);
CREATE TABLE IF NOT EXISTS application_effects (
    application_effect_id TEXT PRIMARY KEY,
    question_execution_id TEXT NOT NULL,
    effect_kind TEXT NOT NULL,
    effect_ordinal INTEGER NOT NULL,
    state TEXT NOT NULL,
    revision INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    record_json TEXT NOT NULL,
    FOREIGN KEY (question_execution_id)
        REFERENCES question_executions(question_execution_id) ON DELETE RESTRICT,
    UNIQUE (question_execution_id, effect_kind, effect_ordinal)
);
CREATE TABLE IF NOT EXISTS application_effect_events (
    application_effect_id TEXT NOT NULL,
    sequence INTEGER NOT NULL,
    previous_state TEXT,
    next_state TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    previous_event_digest TEXT,
    event_digest TEXT NOT NULL UNIQUE,
    PRIMARY KEY (application_effect_id, sequence),
    FOREIGN KEY (application_effect_id)
        REFERENCES application_effects(application_effect_id) ON DELETE RESTRICT
);
CREATE INDEX IF NOT EXISTS semantic_invocations_execution_state_idx
    ON semantic_invocations(question_execution_id, state);
CREATE INDEX IF NOT EXISTS application_effects_execution_state_idx
    ON application_effects(question_execution_id, state);
"""

_MIGRATION_7 = """
CREATE TABLE IF NOT EXISTS partial_answer_checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    discovery_key TEXT NOT NULL,
    predecessor_message_id TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    record_json TEXT NOT NULL,
    FOREIGN KEY (predecessor_message_id)
        REFERENCES chat_messages(message_id) ON DELETE RESTRICT
);
CREATE INDEX IF NOT EXISTS partial_answer_checkpoints_discovery_idx
    ON partial_answer_checkpoints(discovery_key, created_at DESC, checkpoint_id DESC);
"""

_MIGRATION_8 = """
CREATE TABLE IF NOT EXISTS knowledge_bodies (
    body_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    normalized_display_name TEXT NOT NULL UNIQUE,
    current_version_id TEXT,
    updated_at TEXT NOT NULL,
    record_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS knowledge_body_versions (
    version_id TEXT PRIMARY KEY,
    body_id TEXT NOT NULL,
    parent_version_id TEXT,
    package_relative_path TEXT NOT NULL UNIQUE,
    manifest_digest TEXT NOT NULL,
    published_at TEXT NOT NULL,
    record_json TEXT NOT NULL,
    FOREIGN KEY (body_id) REFERENCES knowledge_bodies(body_id) ON DELETE RESTRICT
);
CREATE TABLE IF NOT EXISTS knowledge_body_transactions (
    transaction_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    state TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    record_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS operational_body_bindings (
    record_kind TEXT NOT NULL,
    record_id TEXT NOT NULL,
    legacy_view_only INTEGER NOT NULL CHECK (legacy_view_only IN (0, 1)),
    body_id TEXT,
    working_instance_id TEXT,
    active_epoch INTEGER,
    bound_at TEXT NOT NULL,
    record_json TEXT NOT NULL,
    PRIMARY KEY (record_kind, record_id),
    CHECK (
        (legacy_view_only = 1 AND body_id IS NULL AND working_instance_id IS NULL
         AND active_epoch IS NULL)
        OR
        (legacy_view_only = 0 AND body_id IS NOT NULL AND working_instance_id IS NOT NULL
         AND active_epoch IS NOT NULL)
    )
);
CREATE INDEX IF NOT EXISTS operational_body_bindings_body_idx
    ON operational_body_bindings(body_id, working_instance_id, active_epoch);
"""

_MIGRATION_9 = """
CREATE TABLE IF NOT EXISTS job_progress (
    job_id TEXT PRIMARY KEY,
    attempt_number INTEGER NOT NULL,
    revision INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    record_json TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE RESTRICT
);
"""

_MIGRATION_10 = """
CREATE TABLE IF NOT EXISTS conversation_context_bindings (
    message_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    context_digest TEXT NOT NULL,
    record_json TEXT NOT NULL,
    FOREIGN KEY (message_id) REFERENCES chat_messages(message_id) ON DELETE RESTRICT,
    FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE RESTRICT
);
CREATE TABLE IF NOT EXISTS conversation_resolution_bindings (
    message_id TEXT PRIMARY KEY,
    context_digest TEXT NOT NULL,
    resolution_digest TEXT NOT NULL,
    record_json TEXT NOT NULL,
    FOREIGN KEY (message_id) REFERENCES chat_messages(message_id) ON DELETE RESTRICT,
    FOREIGN KEY (message_id) REFERENCES conversation_context_bindings(message_id)
        ON DELETE RESTRICT
);
CREATE INDEX IF NOT EXISTS conversation_context_session_idx
    ON conversation_context_bindings(session_id, message_id);
CREATE TABLE IF NOT EXISTS session_answer_memory (
    message_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    report_run_id TEXT NOT NULL,
    terminal_outcome TEXT NOT NULL,
    validity TEXT NOT NULL,
    projection_digest TEXT NOT NULL,
    record_json TEXT NOT NULL,
    FOREIGN KEY (message_id) REFERENCES chat_messages(message_id) ON DELETE RESTRICT,
    FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE RESTRICT
);
CREATE INDEX IF NOT EXISTS session_answer_memory_lookup_idx
    ON session_answer_memory(session_id, terminal_outcome, validity, message_id);
CREATE TABLE IF NOT EXISTS conversational_reuse_decisions (
    message_id TEXT PRIMARY KEY,
    predecessor_message_id TEXT,
    route TEXT NOT NULL,
    decision_digest TEXT NOT NULL,
    record_json TEXT NOT NULL,
    FOREIGN KEY (message_id) REFERENCES chat_messages(message_id) ON DELETE RESTRICT,
    FOREIGN KEY (predecessor_message_id) REFERENCES chat_messages(message_id)
        ON DELETE RESTRICT
);
"""


_CHAT_EXECUTION_POLICY_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_execution_policies (
    message_id TEXT PRIMARY KEY REFERENCES chat_messages(message_id) ON DELETE RESTRICT,
    record_json TEXT NOT NULL
)
"""

_CHAT_SOURCE_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_source_bindings (
    message_id TEXT PRIMARY KEY REFERENCES chat_messages(message_id) ON DELETE RESTRICT,
    record_digest TEXT NOT NULL,
    record_json TEXT NOT NULL
)
"""


_CHAT_SESSION_HISTORY_FEATURE = "ragi-chat-session-history"
_CHAT_SESSION_HISTORY_VERSION = 1
_CHAT_SESSION_HISTORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS storage_features (
    feature_name TEXT PRIMARY KEY,
    feature_version INTEGER NOT NULL,
    activated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_session_deletions (
    session_id TEXT PRIMARY KEY,
    deleted_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE RESTRICT
);
CREATE TABLE IF NOT EXISTS chat_history_state (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    revision INTEGER NOT NULL
);
INSERT OR IGNORE INTO chat_history_state VALUES(1, 0);
CREATE INDEX IF NOT EXISTS chat_history_recency_idx ON chat_sessions(updated_at DESC, session_id DESC);
CREATE INDEX IF NOT EXISTS chat_history_message_order_idx
    ON chat_messages(session_id, COALESCE(created_at, updated_at), message_id);
CREATE TRIGGER IF NOT EXISTS chat_history_session_insert AFTER INSERT ON chat_sessions
BEGIN UPDATE chat_history_state SET revision=revision+1 WHERE singleton=1; END;
CREATE TRIGGER IF NOT EXISTS chat_history_session_update AFTER UPDATE ON chat_sessions
BEGIN UPDATE chat_history_state SET revision=revision+1 WHERE singleton=1; END;
CREATE TRIGGER IF NOT EXISTS chat_history_session_delete AFTER DELETE ON chat_sessions
BEGIN UPDATE chat_history_state SET revision=revision+1 WHERE singleton=1; END;
CREATE TRIGGER IF NOT EXISTS chat_history_deleted AFTER INSERT ON chat_session_deletions
BEGIN UPDATE chat_history_state SET revision=revision+1 WHERE singleton=1; END;
"""


# One reviewed plan per chat job survives normal activity-log pruning.
_REVIEWED_QUESTION_PROGRESS_SCHEMA = """
CREATE TABLE IF NOT EXISTS reviewed_question_progress (
    job_id TEXT PRIMARY KEY REFERENCES jobs(job_id) ON DELETE CASCADE,
    event_id INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    state TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    safe_message TEXT,
    working_context_json TEXT NOT NULL
);
"""


_REVIEWED_ANSWER_CLAIMS_SCHEMA = """
CREATE TABLE IF NOT EXISTS reviewed_answer_claims (
    message_id TEXT PRIMARY KEY,
    record_json TEXT NOT NULL,
    FOREIGN KEY (message_id) REFERENCES chat_messages(message_id) ON DELETE CASCADE
);
"""


class RagiDatabase:
    def __init__(self, library_root: Path) -> None:
        original = library_root.expanduser().absolute()
        if original.exists() and original.is_symlink():
            raise ValueError("RAGI library root cannot be a symbolic link")
        if original == Path(original.anchor):
            raise ValueError("RAGI library root cannot be a filesystem root")
        self.library_root = original.resolve()
        self.state_root = self.library_root / "state"
        self.path = self.state_root / "ragi.sqlite3"
        self._active_body_binding_provider: Callable[[], KnowledgeBodyBinding | None] | None = None

    def initialize(self) -> None:
        self.state_root.mkdir(parents=True, exist_ok=True)
        if self.state_root.is_symlink():
            raise ValueError("RAGI state directory cannot be a symbolic link")
        with self.connect() as connection:
            applied = (
                {
                    int(row[0])
                    for row in connection.execute(
                        "SELECT version FROM schema_migrations"
                    ).fetchall()
                }
                if _table_exists(connection, "schema_migrations")
                else set()
            )
            history_feature = (
                connection.execute(
                    "SELECT feature_version FROM storage_features WHERE feature_name=?",
                    (_CHAT_SESSION_HISTORY_FEATURE,),
                ).fetchone()
                if _table_exists(connection, "storage_features") else None
            )
            if history_feature is not None:
                if history_feature[0] != _CHAT_SESSION_HISTORY_VERSION:
                    raise ValueError("unsupported chat session history storage feature version")
                self._validate_chat_history_schema(connection)
            elif applied:
                self._backup_before_change(
                    connection,
                    filename=f"ragi-before-chat-session-history-v1-{uuid4().hex}.sqlite3",
                    reuse_existing=False,
                )
            if applied and 2 not in applied:
                self._backup_before_migration(connection, target_version=2)
            if applied and 3 not in applied:
                self._backup_before_migration(connection, target_version=3)
            if applied and 4 not in applied:
                self._backup_before_migration(connection, target_version=4)
            if applied and 5 not in applied:
                self._backup_before_migration(connection, target_version=5)
            if applied and 6 not in applied:
                self._backup_before_migration(connection, target_version=6)
            if applied and 7 not in applied:
                self._backup_before_migration(connection, target_version=7)
            if applied and 8 not in applied:
                self._backup_before_migration(connection, target_version=8)
            if applied and 9 not in applied:
                self._backup_before_migration(connection, target_version=9)
            if applied and 10 not in applied:
                self._backup_before_migration(connection, target_version=10)
            if 1 not in applied:
                connection.executescript(_MIGRATION_1)
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(1, ?)",
                    ("2026-07-28T00:00:00Z",),
                )
            if 2 not in applied:
                connection.executescript(_MIGRATION_2)
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(2, ?)",
                    ("2026-07-28T00:00:01Z",),
                )
            if 3 not in applied:
                columns = {
                    str(row[1])
                    for row in connection.execute("PRAGMA table_info(chat_messages)").fetchall()
                }
                if "created_at" not in columns:
                    connection.execute("ALTER TABLE chat_messages ADD COLUMN created_at TEXT")
                for row in connection.execute(
                    "SELECT message_id, record_json FROM chat_messages WHERE created_at IS NULL"
                ).fetchall():
                    message = ChatMessageView.model_validate_json(row["record_json"])
                    connection.execute(
                        "UPDATE chat_messages SET created_at = ? WHERE message_id = ?",
                        (message.created_at, row["message_id"]),
                    )
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(3, ?)",
                    (_MIGRATION_3_APPLIED_AT,),
                )
            if 4 not in applied:
                columns = {
                    str(row[1])
                    for row in connection.execute("PRAGMA table_info(job_events)").fetchall()
                }
                if "working_context_json" not in columns:
                    connection.execute(
                        "ALTER TABLE job_events ADD COLUMN working_context_json TEXT"
                    )
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(4, ?)",
                    (_MIGRATION_4_APPLIED_AT,),
                )
            if 5 not in applied:
                columns = {
                    str(row[1])
                    for row in connection.execute("PRAGMA table_info(chat_messages)").fetchall()
                }
                if "structural_recovery_json" not in columns:
                    connection.execute(
                        "ALTER TABLE chat_messages ADD COLUMN structural_recovery_json TEXT"
                    )
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(5, ?)",
                    (_MIGRATION_5_APPLIED_AT,),
                )
            if 6 not in applied:
                connection.executescript(_MIGRATION_6)
                _seed_legacy_question_execution_bindings(connection)
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(6, ?)",
                    (_MIGRATION_6_APPLIED_AT,),
                )
            if 7 not in applied:
                connection.executescript(_MIGRATION_7)
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(7, ?)",
                    (_MIGRATION_7_APPLIED_AT,),
                )
            if 8 not in applied:
                connection.executescript(_MIGRATION_8)
                _seed_legacy_body_bindings(connection, bound_at=_MIGRATION_8_APPLIED_AT)
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(8, ?)",
                    (_MIGRATION_8_APPLIED_AT,),
                )
            if 9 not in applied:
                connection.executescript(_MIGRATION_9)
                columns = {
                    str(row[1])
                    for row in connection.execute("PRAGMA table_info(job_events)").fetchall()
                }
                if "preparation_progress_json" not in columns:
                    connection.execute(
                        "ALTER TABLE job_events ADD COLUMN preparation_progress_json TEXT"
                    )
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(9, ?)",
                    (_MIGRATION_9_APPLIED_AT,),
                )
            if 10 not in applied:
                connection.executescript(_MIGRATION_10)
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(10, ?)",
                    (_MIGRATION_10_APPLIED_AT,),
                )
            if history_feature is None:
                connection.executescript("BEGIN IMMEDIATE;\n" + _CHAT_SESSION_HISTORY_SCHEMA)
                self._validate_chat_history_schema(connection)
                connection.execute(
                    """INSERT INTO storage_features(feature_name, feature_version, activated_at)
                    VALUES(?, ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))""",
                    (_CHAT_SESSION_HISTORY_FEATURE, _CHAT_SESSION_HISTORY_VERSION),
                )
            if not _table_exists(connection, "reviewed_question_progress"):
                if not connection.in_transaction:
                    connection.execute("BEGIN IMMEDIATE")
                connection.execute(_REVIEWED_QUESTION_PROGRESS_SCHEMA)
                connection.execute(
                    """
                    INSERT OR IGNORE INTO reviewed_question_progress
                    SELECT job_id, event_id, event_type, state, occurred_at, safe_message,
                           working_context_json
                    FROM job_events
                    WHERE event_id IN (
                      SELECT MAX(event_id) FROM job_events WHERE working_context_json IS NOT NULL
                      GROUP BY job_id
                    )
                    """
                )
            connection.execute(_REVIEWED_ANSWER_CLAIMS_SCHEMA)
            connection.execute(_CHAT_EXECUTION_POLICY_SCHEMA)
            connection.execute(_CHAT_SOURCE_SCHEMA)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS chat_observations (
                    message_id TEXT PRIMARY KEY REFERENCES chat_messages(message_id) ON DELETE RESTRICT,
                    record_json TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS chat_memory_publications (
                    message_id TEXT PRIMARY KEY REFERENCES chat_messages(message_id) ON DELETE RESTRICT,
                    payload TEXT, digest TEXT NOT NULL, wiki_generation TEXT, graph_generation TEXT
                )
            """)
            _compact_legacy_knowledge_body_version_records(connection)

    @staticmethod
    def _validate_chat_history_schema(connection: sqlite3.Connection) -> None:
        required = {
            ("table", "chat_session_deletions"),
            ("table", "chat_history_state"),
            ("index", "chat_history_recency_idx"),
            ("index", "chat_history_message_order_idx"),
            ("trigger", "chat_history_session_insert"),
            ("trigger", "chat_history_session_update"),
            ("trigger", "chat_history_session_delete"),
            ("trigger", "chat_history_deleted"),
        }
        present = {(row[0], row[1]) for row in connection.execute(
            "SELECT type, name FROM sqlite_master WHERE name LIKE 'chat_%'"
        )}
        if not required.issubset(present):
            raise ValueError("incomplete chat session history storage feature schema")
        columns = {row[1] for row in connection.execute("PRAGMA table_info(chat_session_deletions)")}
        if not {"session_id", "deleted_at"}.issubset(columns):
            raise ValueError("incompatible chat session history deletion schema")
        columns = {row[1] for row in connection.execute("PRAGMA table_info(chat_history_state)")}
        if not {"singleton", "revision"}.issubset(columns):
            raise ValueError("incompatible chat session history state schema")
        state = connection.execute("SELECT singleton, revision FROM chat_history_state").fetchall()
        if len(state) != 1 or state[0][0] != 1 or not isinstance(state[0][1], int) or state[0][1] < 0:
            raise ValueError("invalid chat session history storage feature state")

    def _backup_before_migration(
        self,
        connection: sqlite3.Connection,
        *,
        target_version: int,
    ) -> Path:
        return self._backup_before_change(
            connection, filename=f"ragi-before-v{target_version}.sqlite3", reuse_existing=True,
        )

    def _backup_before_change(
        self, connection: sqlite3.Connection, *, filename: str, reuse_existing: bool,
    ) -> Path:
        backup_root = self.state_root / "backups"
        backup_root.mkdir(parents=True, exist_ok=True)
        backup_path = backup_root / filename
        if reuse_existing and backup_path.exists():
            return backup_path
        if not reuse_existing:
            backup_path.touch(exist_ok=False)
        with sqlite3.connect(backup_path) as destination:
            connection.backup(destination)
        return backup_path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.state_root.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = FULL")
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def set_active_body_binding_provider(
        self,
        provider: Callable[[], KnowledgeBodyBinding | None] | None,
    ) -> None:
        """Set the epoch-pinned binding supplied by the application request or worker lease."""

        self._active_body_binding_provider = provider

    def get_operational_body_binding(
        self,
        record_kind: str,
        record_id: str,
    ) -> OperationalBodyRecordBinding:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT record_json FROM operational_body_bindings
                WHERE record_kind = ? AND record_id = ?
                """,
                (record_kind, record_id),
            ).fetchone()
        if row is None:
            raise KeyError((record_kind, record_id))
        return OperationalBodyRecordBinding.model_validate_json(row["record_json"])

    def knowledge_body_display_name(self, body_id: str) -> str | None:
        """Return rebuildable display metadata without making it body authority."""

        self.initialize()
        with self.connect() as connection:
            row = connection.execute(
                "SELECT display_name FROM knowledge_bodies WHERE body_id = ?",
                (body_id,),
            ).fetchone()
        return str(row["display_name"]) if row is not None else None

    def list_knowledge_body_version_projections(
        self,
    ) -> tuple[KnowledgeBodyVersionProjectionRecord, ...]:
        """Return compact saved-topic metadata from the durable registry."""

        self.initialize()
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT record_json FROM knowledge_body_versions "
                "ORDER BY published_at, version_id"
            ).fetchall()
        return tuple(
            KnowledgeBodyVersionProjectionRecord.model_validate_json(row["record_json"])
            for row in rows
        )

    def latest_saved_projects(self, project_ids: tuple[str, ...]) -> tuple[SavedProjectVersion, ...]:
        """Pin the same latest saved versions used for selected-topic questions."""
        with self.connect() as connection:
            connection.execute("BEGIN")
            return _latest_saved_projects(connection, project_ids)

    def project_knowledge_body_package(
        self,
        *,
        package_path: Path,
        manifest: KnowledgeBodyManifest | VerifiedKnowledgeBodyManifestMetadata,
        projected_at: str,
    ) -> KnowledgeBodyPackageProjection:
        """Idempotently project one already verified immutable filesystem package."""

        relative = (
            package_path.absolute().relative_to(package_path.parents[2].absolute()).as_posix()
        )
        projection = KnowledgeBodyPackageProjection(
            body_id=manifest.body_id,
            version_id=manifest.version_id,
            package_relative_path=relative,
            manifest_digest=manifest.digest,
            projected_at=projected_at,
        )
        body_record = json.dumps(
            {
                "body_id": manifest.body_id,
                "display_name": manifest.display_name,
                "current_version_id": manifest.version_id,
                "updated_at": manifest.created_at,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        version_record = _knowledge_body_version_record_json(
            manifest,
            package_relative_path=relative,
        )
        with self.connect() as connection:
            existing_version = connection.execute(
                "SELECT manifest_digest, package_relative_path FROM knowledge_body_versions "
                "WHERE version_id = ?",
                (manifest.version_id,),
            ).fetchone()
            if existing_version is not None and (
                str(existing_version["manifest_digest"]) != manifest.digest
                or str(existing_version["package_relative_path"]) != relative
            ):
                raise RuntimeError("knowledge-body version projection conflicts with its package")
            existing_body = connection.execute(
                "SELECT display_name FROM knowledge_bodies WHERE body_id = ?",
                (manifest.body_id,),
            ).fetchone()
            if (
                existing_body is not None
                and str(existing_body["display_name"]) != manifest.display_name
            ):
                raise RuntimeError("knowledge-body projection cannot rename an existing body")
            connection.execute(
                """
                INSERT INTO knowledge_bodies(
                    body_id, display_name, normalized_display_name,
                    current_version_id, updated_at, record_json
                ) VALUES(?, ?, ?, ?, ?, ?)
                ON CONFLICT(body_id) DO UPDATE SET
                    current_version_id = CASE
                        WHEN excluded.updated_at > knowledge_bodies.updated_at
                          OR (excluded.updated_at = knowledge_bodies.updated_at
                              AND excluded.current_version_id
                                  > knowledge_bodies.current_version_id)
                        THEN excluded.current_version_id
                        ELSE knowledge_bodies.current_version_id
                    END,
                    updated_at = max(knowledge_bodies.updated_at, excluded.updated_at),
                    record_json = CASE
                        WHEN excluded.updated_at > knowledge_bodies.updated_at
                          OR (excluded.updated_at = knowledge_bodies.updated_at
                              AND excluded.current_version_id
                                  > knowledge_bodies.current_version_id)
                        THEN excluded.record_json
                        ELSE knowledge_bodies.record_json
                    END
                """,
                (
                    manifest.body_id,
                    manifest.display_name,
                    _normalized_body_name(manifest.display_name),
                    manifest.version_id,
                    manifest.created_at,
                    body_record,
                ),
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO knowledge_body_versions(
                    version_id, body_id, parent_version_id, package_relative_path,
                    manifest_digest, published_at, record_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest.version_id,
                    manifest.body_id,
                    manifest.lineage.parent_version_id,
                    relative,
                    manifest.digest,
                    manifest.created_at,
                    version_record,
                ),
            )
        return projection

    def rebuild_knowledge_body_package_projections(
        self,
        store: KnowledgeBodyStore,
        *,
        projected_at: str,
    ) -> tuple[KnowledgeBodyPackageProjection, ...]:
        """Atomically replace the registry from authenticated package manifests."""

        packages = store.discover_package_manifests()
        _validate_knowledge_body_package_lineage(packages)
        projected: list[KnowledgeBodyPackageProjection] = []
        manifests_by_body: dict[str, list[KnowledgeBodyManifest]] = {}
        normalized_names: dict[str, str] = {}
        for path, manifest in packages:
            normalized_name = _normalized_body_name(manifest.display_name)
            named_body = normalized_names.setdefault(normalized_name, manifest.body_id)
            if named_body != manifest.body_id:
                raise RuntimeError("saved knowledge-body names must be unique after normalization")
            body_manifests = manifests_by_body.setdefault(manifest.body_id, [])
            if body_manifests and body_manifests[0].display_name != manifest.display_name:
                raise RuntimeError("saved versions cannot rename their logical body")
            body_manifests.append(manifest)
            projected.append(
                KnowledgeBodyPackageProjection(
                    body_id=manifest.body_id,
                    version_id=manifest.version_id,
                    package_relative_path=(
                        path.absolute().relative_to(path.parents[2].absolute()).as_posix()
                    ),
                    manifest_digest=manifest.digest,
                    projected_at=projected_at,
                )
            )

        with self.connect() as connection:
            connection.execute("DELETE FROM knowledge_body_versions")
            connection.execute("DELETE FROM knowledge_bodies")
            for body_id in sorted(manifests_by_body):
                body_manifests = manifests_by_body[body_id]
                current = max(
                    body_manifests,
                    key=lambda item: (item.created_at, item.version_id),
                )
                body_record = json.dumps(
                    {
                        "body_id": body_id,
                        "display_name": current.display_name,
                        "current_version_id": current.version_id,
                        "updated_at": current.created_at,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                connection.execute(
                    """
                    INSERT INTO knowledge_bodies(
                        body_id, display_name, normalized_display_name,
                        current_version_id, updated_at, record_json
                    ) VALUES(?, ?, ?, ?, ?, ?)
                    """,
                    (
                        body_id,
                        current.display_name,
                        _normalized_body_name(current.display_name),
                        current.version_id,
                        current.created_at,
                        body_record,
                    ),
                )
            for (_, manifest), projection in zip(packages, projected, strict=True):
                version_record = _knowledge_body_version_record_json(
                    manifest,
                    package_relative_path=projection.package_relative_path,
                )
                connection.execute(
                    """
                    INSERT INTO knowledge_body_versions(
                        version_id, body_id, parent_version_id, package_relative_path,
                        manifest_digest, published_at, record_json
                    ) VALUES(?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        manifest.version_id,
                        manifest.body_id,
                        manifest.lineage.parent_version_id,
                        projection.package_relative_path,
                        manifest.digest,
                        manifest.created_at,
                        version_record,
                    ),
                )
        return tuple(projected)

    def project_knowledge_body_transaction(
        self,
        journal: KnowledgeBodyFilesystemJournal,
    ) -> None:
        with self.connect() as connection:
            existing = connection.execute(
                "SELECT record_json FROM knowledge_body_transactions WHERE transaction_id = ?",
                (journal.transaction_id,),
            ).fetchone()
            if existing is not None:
                previous = KnowledgeBodyFilesystemJournal.model_validate_json(
                    existing["record_json"]
                )
                if previous.intended_pointer != journal.intended_pointer:
                    raise RuntimeError("knowledge-body transaction projection conflicts")
            connection.execute(
                """
                INSERT INTO knowledge_body_transactions(
                    transaction_id, kind, state, updated_at, record_json
                ) VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(transaction_id) DO UPDATE SET
                    state = excluded.state,
                    updated_at = excluded.updated_at,
                    record_json = excluded.record_json
                """,
                (
                    journal.transaction_id,
                    journal.kind.value,
                    journal.state.value,
                    journal.updated_at,
                    journal.model_dump_json(),
                ),
            )

    def _active_body_binding(self) -> KnowledgeBodyBinding | None:
        provider = self._active_body_binding_provider
        return provider() if provider is not None else None

    def _bind_new_record(
        self,
        connection: sqlite3.Connection,
        *,
        record_kind: str,
        record_id: str,
        bound_at: str,
    ) -> OperationalBodyRecordBinding:
        return _insert_operational_body_binding(
            connection,
            record_kind=record_kind,
            record_id=record_id,
            binding=self._active_body_binding(),
            bound_at=bound_at,
        )

    def inherit_operational_body_binding(
        self,
        connection: sqlite3.Connection,
        *,
        source_kind: str,
        source_id: str,
        target_kind: str,
        target_id: str,
        bound_at: str,
    ) -> OperationalBodyRecordBinding:
        return _inherit_operational_body_binding(
            connection,
            source_kind=source_kind,
            source_id=source_id,
            target_kind=target_kind,
            target_id=target_id,
            bound_at=bound_at,
        )

    def bind_related_operational_record(
        self,
        *,
        source_kind: str,
        source_id: str,
        target_kind: str,
        target_id: str,
        bound_at: str,
    ) -> OperationalBodyRecordBinding:
        with self.connect() as connection:
            return self.inherit_operational_body_binding(
                connection,
                source_kind=source_kind,
                source_id=source_id,
                target_kind=target_kind,
                target_id=target_id,
                bound_at=bound_at,
            )

    def create_upload(self, record: UploadRecord) -> UploadRecord:
        self.initialize()
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO uploads(upload_id, state, updated_at, record_json) VALUES(?, ?, ?, ?)",
                (
                    record.upload_id,
                    record.state.value,
                    record.updated_at,
                    record.model_dump_json(),
                ),
            )
            self._bind_new_record(
                connection,
                record_kind="upload",
                record_id=record.upload_id,
                bound_at=record.updated_at,
            )
        return record

    def get_upload(self, upload_id: str) -> UploadRecord:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM uploads WHERE upload_id = ?",
                (upload_id,),
            ).fetchone()
        if row is None:
            raise KeyError(upload_id)
        return UploadRecord.model_validate_json(row["record_json"])

    def list_uploads(self) -> tuple[UploadRecord, ...]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT record_json FROM uploads ORDER BY updated_at, upload_id"
            ).fetchall()
        return tuple(UploadRecord.model_validate_json(row["record_json"]) for row in rows)

    def replace_upload(
        self,
        record: UploadRecord,
        *,
        expected_state: UploadState,
    ) -> UploadRecord:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT state FROM uploads WHERE upload_id = ?",
                (record.upload_id,),
            ).fetchone()
            if row is None:
                raise KeyError(record.upload_id)
            current_state = UploadState(str(row["state"]))
            if current_state != expected_state:
                raise StateConflictError("upload state changed before compare-and-swap")
            assert_upload_transition(current_state, record.state)
            cursor = connection.execute(
                """
                UPDATE uploads SET state = ?, updated_at = ?, record_json = ?
                WHERE upload_id = ? AND state = ?
                """,
                (
                    record.state.value,
                    record.updated_at,
                    record.model_dump_json(),
                    record.upload_id,
                    expected_state.value,
                ),
            )
            if cursor.rowcount != 1:
                raise StateConflictError("upload state changed before compare-and-swap")
        return record

    def create_job(self, record: JobRecord) -> JobRecord:
        self.initialize()
        with self.connect() as connection:
            if record.idempotency_key is not None:
                row = connection.execute(
                    "SELECT record_json FROM jobs WHERE kind = ? AND idempotency_key = ?",
                    (record.kind.value, record.idempotency_key),
                ).fetchone()
                if row is not None:
                    existing = _decode_persisted_job_record(row["record_json"])
                    if (
                        existing.upload_id,
                        existing.message_id,
                        existing.generation_id,
                        existing.component_profile_digest,
                    ) != (
                        record.upload_id,
                        record.message_id,
                        record.generation_id,
                        record.component_profile_digest,
                    ):
                        raise IdempotencyConflictError(
                            "idempotency key already names a different subject"
                        )
                    return existing
            connection.execute(
                """
                INSERT INTO jobs(
                    job_id, kind, state, updated_at, upload_id, message_id,
                    idempotency_key, record_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.job_id,
                    record.kind.value,
                    record.state.value,
                    record.updated_at,
                    record.upload_id,
                    record.message_id,
                    record.idempotency_key,
                    record.model_dump_json(),
                ),
            )
            self._bind_new_record(
                connection,
                record_kind="job",
                record_id=record.job_id,
                bound_at=record.updated_at,
            )
            _insert_event(connection, record, event_type="queued")
        return record

    def create_or_replay_active_index_job(self, record: JobRecord) -> JobRecord:
        """Atomically converge one exact learned-index subject on one active job.

        Completed and failed jobs remain immutable history and do not suppress an
        explicit later rebuild. An exact idempotency replay still returns its original
        record in any state. Legacy duplicate active subjects fail closed instead of
        selecting an arbitrary winner.
        """

        if (
            record.kind not in INDEX_JOB_KINDS
            or record.state != JobState.queued
            or record.generation_id is None
            or record.component_profile_digest is None
            or record.idempotency_key is None
        ):
            raise ValueError(
                "active index-job convergence requires one queued, idempotent index subject"
            )
        self.initialize()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            replay_row = connection.execute(
                "SELECT record_json FROM jobs WHERE kind = ? AND idempotency_key = ?",
                (record.kind.value, record.idempotency_key),
            ).fetchone()
            if replay_row is not None:
                replay = _decode_persisted_job_record(replay_row["record_json"])
                if (
                    replay.generation_id != record.generation_id
                    or replay.component_profile_digest != record.component_profile_digest
                ):
                    raise IdempotencyConflictError(
                        "index idempotency key was reused for another generation or profile"
                    )
                return replay

            active_rows = connection.execute(
                """
                SELECT record_json FROM jobs
                WHERE kind = ?
                  AND state IN (?, ?, ?)
                  AND json_extract(record_json, '$.generation_id') = ?
                  AND json_extract(record_json, '$.component_profile_digest') = ?
                ORDER BY updated_at, job_id
                LIMIT 2
                """,
                (
                    record.kind.value,
                    JobState.queued.value,
                    JobState.leased.value,
                    JobState.running.value,
                    record.generation_id,
                    record.component_profile_digest,
                ),
            ).fetchall()
            if len(active_rows) > 1:
                raise StateConflictError(
                    "duplicate active index jobs already exist for this subject"
                )
            if active_rows:
                return _decode_persisted_job_record(active_rows[0]["record_json"])

            connection.execute(
                """
                INSERT INTO jobs(
                    job_id, kind, state, updated_at, upload_id, message_id,
                    idempotency_key, record_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.job_id,
                    record.kind.value,
                    record.state.value,
                    record.updated_at,
                    record.upload_id,
                    record.message_id,
                    record.idempotency_key,
                    record.model_dump_json(),
                ),
            )
            self._bind_new_record(
                connection,
                record_kind="job",
                record_id=record.job_id,
                bound_at=record.updated_at,
            )
            _insert_event(connection, record, event_type="queued")
        return record

    def get_job(self, job_id: str) -> JobRecord:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            raise KeyError(job_id)
        return _decode_persisted_job_record(row["record_json"])

    def get_job_by_idempotency(
        self,
        kind: JobKind,
        idempotency_key: str,
    ) -> JobRecord | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM jobs WHERE kind = ? AND idempotency_key = ?",
                (kind.value, idempotency_key),
            ).fetchone()
        if row is None:
            return None
        return _decode_persisted_job_record(row["record_json"])

    def claim_next_job(
        self,
        kind: JobKind,
        *,
        owner: str,
        now: str,
        lease_expires_at: str,
        saved_topic_only: bool = False,
    ) -> JobRecord | None:
        """Atomically lease the oldest queued job in one worker lane."""

        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT record_json FROM jobs
                WHERE kind = ? AND state = ?
                  AND (NOT ? OR EXISTS (
                      SELECT 1 FROM chat_messages
                      WHERE chat_messages.job_id = jobs.job_id
                        AND json_type(chat_messages.record_json, '$.project_scope') = 'object'
                  ))
                ORDER BY updated_at, job_id LIMIT 1
                """,
                (kind.value, JobState.queued.value, saved_topic_only),
            ).fetchone()
            if row is None:
                return None
            queued = _decode_persisted_job_record(row["record_json"])
            leased = JobRecord.model_validate(
                queued.model_copy(
                    update={
                        "state": JobState.leased,
                        "updated_at": now,
                        "attempt_count": queued.attempt_count + 1,
                        "lease_owner": owner,
                        "lease_expires_at": lease_expires_at,
                    }
                ).model_dump()
            )
            cursor = connection.execute(
                """
                UPDATE jobs SET state = ?, updated_at = ?, record_json = ?
                WHERE job_id = ? AND state = ?
                """,
                (
                    leased.state.value,
                    leased.updated_at,
                    leased.model_dump_json(),
                    leased.job_id,
                    JobState.queued.value,
                ),
            )
            if cursor.rowcount != 1:
                raise StateConflictError("job state changed while claiming its lease")
            attempt = JobAttemptRecord(
                attempt_id=f"attempt:{leased.job_id}:{leased.attempt_count}",
                job_id=leased.job_id,
                attempt_number=leased.attempt_count,
                run_id=f"ragi-run:{leased.job_id}:{leased.attempt_count}",
                state=JobState.leased,
                started_at=leased.updated_at,
                updated_at=leased.updated_at,
            )
            connection.execute(
                """
                INSERT INTO job_attempts(
                    attempt_id, job_id, attempt_number, run_id, state, updated_at,
                    record_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt.attempt_id,
                    attempt.job_id,
                    attempt.attempt_number,
                    attempt.run_id,
                    attempt.state.value,
                    attempt.updated_at,
                    attempt.model_dump_json(),
                ),
            )
            _inherit_operational_body_binding(
                connection,
                source_kind="job",
                source_id=leased.job_id,
                target_kind="job_attempt",
                target_id=attempt.attempt_id,
                bound_at=attempt.updated_at,
            )
            _insert_event(connection, leased, event_type="leased")
        return leased

    def get_attempt(self, job_id: str, attempt_number: int) -> JobAttemptRecord:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT record_json FROM job_attempts
                WHERE job_id = ? AND attempt_number = ?
                """,
                (job_id, attempt_number),
            ).fetchone()
        if row is None:
            raise KeyError((job_id, attempt_number))
        return JobAttemptRecord.model_validate_json(row["record_json"])

    def list_jobs(
        self,
        *,
        kind: JobKind | None = None,
        limit: int | None = None,
    ) -> tuple[JobRecord, ...]:
        if limit is not None and (limit < 1 or limit > 10_000):
            raise ValueError("job list limit must be between 1 and 10000")
        with self.connect() as connection:
            if kind is None:
                sql = "SELECT record_json FROM jobs ORDER BY updated_at DESC, job_id"
                rows = connection.execute(
                    sql + (" LIMIT ?" if limit is not None else ""),
                    (() if limit is None else (limit,)),
                ).fetchall()
            else:
                parameters: tuple[object, ...] = (kind.value,)
                if limit is not None:
                    parameters += (limit,)
                rows = connection.execute(
                    """
                    SELECT record_json FROM jobs WHERE kind = ?
                    ORDER BY updated_at DESC, job_id
                    """
                    + (" LIMIT ?" if limit is not None else ""),
                    parameters,
                ).fetchall()
        return tuple(_decode_persisted_job_record(row["record_json"]) for row in rows)

    def ingestion_summary_counts(self, *, now: str) -> IngestionSummaryCounts:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT
                    COALESCE(SUM(CASE
                        WHEN j.state IN (?, ?) THEN 1 ELSE 0 END), 0) AS waiting,
                    COALESCE(SUM(CASE
                        WHEN j.state IN (?, ?)
                         AND julianday(json_extract(j.record_json, '$.lease_expires_at'))
                             > julianday(?)
                        THEN 1 ELSE 0 END), 0) AS processing,
                    COALESCE(SUM(CASE
                        WHEN (
                            j.state = ? OR (
                                j.state = ?
                                AND json_extract(j.record_json, '$.ingestion_outcome') = ?
                            )
                        ) AND a.job_id IS NULL
                        THEN 1 ELSE 0 END), 0) AS attention
                FROM jobs AS j
                LEFT JOIN acknowledgements AS a ON a.job_id = j.job_id
                WHERE j.kind = ?
                """,
                (
                    JobState.queued.value,
                    JobState.retryable_failure.value,
                    JobState.leased.value,
                    JobState.running.value,
                    now,
                    JobState.terminal_failure.value,
                    JobState.completed.value,
                    "quarantined",
                    JobKind.ingestion.value,
                ),
            ).fetchone()
        assert row is not None
        return IngestionSummaryCounts(
            waiting=int(row["waiting"]),
            processing=int(row["processing"]),
            attention=int(row["attention"]),
        )

    def operational_counts(
        self, *, now: str, exclude_queued_saved_search: bool = False,
    ) -> OperationalCounts:
        with self.connect() as connection:
            jobs = connection.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN state = ? AND (? = 0 OR kind != ?)
                        THEN 1 ELSE 0 END), 0) AS queued,
                    COALESCE(SUM(CASE WHEN state IN (?, ?) THEN 1 ELSE 0 END), 0)
                        AS active_leases,
                    COALESCE(SUM(CASE
                        WHEN state IN (?, ?)
                         AND julianday(json_extract(record_json, '$.lease_expires_at'))
                             <= julianday(?)
                        THEN 1 ELSE 0 END), 0) AS stale_leases,
                    COALESCE(SUM(CASE WHEN state = ? THEN 1 ELSE 0 END), 0)
                        AS retryable_failures,
                    COALESCE(SUM(CASE WHEN state = ? THEN 1 ELSE 0 END), 0)
                        AS terminal_failures,
                    MIN(CASE WHEN state = ? AND (? = 0 OR kind != ?)
                        THEN json_extract(record_json, '$.created_at') END)
                        AS oldest_queued_at
                FROM jobs
                """,
                (
                    JobState.queued.value,
                    exclude_queued_saved_search,
                    JobKind.saved_topic_search_index.value,
                    JobState.leased.value,
                    JobState.running.value,
                    JobState.leased.value,
                    JobState.running.value,
                    now,
                    JobState.retryable_failure.value,
                    JobState.terminal_failure.value,
                    JobState.queued.value,
                    exclude_queued_saved_search,
                    JobKind.saved_topic_search_index.value,
                ),
            ).fetchone()
            uploads = connection.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN state = ? THEN 1 ELSE 0 END), 0)
                        AS receiving_uploads,
                    MIN(CASE WHEN state = ?
                        THEN json_extract(record_json, '$.received_at') END)
                        AS oldest_receiving_at
                FROM uploads
                """,
                (UploadState.receiving.value, UploadState.receiving.value),
            ).fetchone()
        assert jobs is not None and uploads is not None
        return OperationalCounts(
            queued=int(jobs["queued"]),
            active_leases=int(jobs["active_leases"]),
            stale_leases=int(jobs["stale_leases"]),
            retryable_failures=int(jobs["retryable_failures"]),
            terminal_failures=int(jobs["terminal_failures"]),
            oldest_queued_at=(
                str(jobs["oldest_queued_at"]) if jobs["oldest_queued_at"] is not None else None
            ),
            receiving_uploads=int(uploads["receiving_uploads"]),
            oldest_receiving_at=(
                str(uploads["oldest_receiving_at"])
                if uploads["oldest_receiving_at"] is not None
                else None
            ),
        )

    def recover_expired_index_lease(self, previous: JobRecord, *, now: str) -> bool:
        """Close only the unchanged index attempt observed at startup, in one transaction."""
        if (
            previous.kind not in INDEX_JOB_KINDS
            or previous.state not in {JobState.running, JobState.leased}
            or previous.lease_expires_at is None
            or datetime.fromisoformat(previous.lease_expires_at) > datetime.fromisoformat(now)
        ):
            return False
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT record_json FROM jobs WHERE job_id = ?", (previous.job_id,),
            ).fetchone()
            # Never disturb a renewed lease, completed job or subsequent attempt.
            if row is None or _decode_persisted_job_record(row["record_json"]) != previous:
                return False
            cancelled = connection.execute(
                "SELECT 1 FROM job_events WHERE job_id = ? AND event_type = 'cancellation_requested'",
                (previous.job_id,),
            ).fetchone() is not None
            closed = JobRecord.model_validate({
                **previous.model_dump(),
                "state": JobState.terminal_failure if cancelled else JobState.retryable_failure,
                "error_code": "cancelled" if cancelled else "lease_expired",
                "retryable": not cancelled, "updated_at": now,
                "lease_owner": None, "lease_expires_at": None,
            })
            assert_job_transition(previous.state, closed.state)
            _replace_attempt_from_job(connection, closed)
            _insert_event(
                connection, closed, event_type="cancelled" if cancelled else "lease_expired",
                safe_message=(
                    "Index preparation was cancelled."
                    if cancelled else "The previous index worker stopped before finishing."
                ),
            )
            job = closed
            if not cancelled:
                job = JobRecord.model_validate({
                    **closed.model_dump(), "state": JobState.queued,
                    "error_code": None, "retryable": False,
                })
                assert_job_transition(closed.state, job.state)
                _insert_event(connection, job, event_type="requeued")
            connection.execute(
                "UPDATE jobs SET state = ?, updated_at = ?, record_json = ? WHERE job_id = ?",
                (job.state.value, job.updated_at, job.model_dump_json(), job.job_id),
            )
        return not cancelled

    def requeue_retryable_job(self, job_id: str, *, now: str) -> JobRecord:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT record_json FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise KeyError(job_id)
            failed = _decode_persisted_job_record(row["record_json"])
            if failed.kind == JobKind.chat and connection.execute(
                """SELECT 1 FROM chat_messages m JOIN chat_session_deletions d
                ON d.session_id=m.session_id WHERE m.message_id=?""", (failed.message_id,),
            ).fetchone() is not None:
                raise StateConflictError("deleted chat session cannot be retried")
            if failed.state != JobState.retryable_failure:
                raise StateConflictError("only retryable failures can be requeued")
            queued = JobRecord.model_validate(
                failed.model_copy(
                    update={
                        "state": JobState.queued,
                        "updated_at": now,
                        "error_code": None,
                        "retryable": False,
                    }
                ).model_dump()
            )
            assert_job_transition(failed.state, queued.state)
            cursor = connection.execute(
                """
                UPDATE jobs SET state = ?, updated_at = ?, record_json = ?
                WHERE job_id = ? AND state = ?
                """,
                (
                    queued.state.value,
                    queued.updated_at,
                    queued.model_dump_json(),
                    queued.job_id,
                    JobState.retryable_failure.value,
                ),
            )
            if cursor.rowcount != 1:
                raise StateConflictError("job state changed before requeue")
            _insert_event(connection, queued, event_type="requeued")
            if queued.kind == JobKind.chat:
                assert queued.message_id is not None
                message_row = connection.execute(
                    "SELECT record_json FROM chat_messages WHERE message_id = ?",
                    (queued.message_id,),
                ).fetchone()
                if message_row is None:
                    raise RuntimeError("chat retry has no durable message")
                message = ChatMessageView.model_validate_json(message_row["record_json"])
                updated_message = ChatMessageView.model_validate(
                    message.model_copy(update={"job": queued}).model_dump()
                )
                connection.execute(
                    """
                    UPDATE chat_messages SET updated_at = ?, record_json = ?
                    WHERE message_id = ? AND job_id = ?
                    """,
                    (
                        queued.updated_at,
                        updated_message.model_dump_json(),
                        updated_message.message_id,
                        queued.job_id,
                    ),
                )
                connection.execute(
                    "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                    (queued.updated_at, updated_message.session_id),
                )
        return queued

    def heartbeat(
        self,
        job_id: str,
        *,
        owner: str,
        now: str,
        lease_expires_at: str,
    ) -> JobRecord:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT record_json FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise KeyError(job_id)
            current = _decode_persisted_job_record(row["record_json"])
            if current.state not in {JobState.leased, JobState.running}:
                raise StateConflictError("only a live leased job can heartbeat")
            if current.lease_owner != owner:
                raise StateConflictError("job lease owner changed before heartbeat")
            extended = JobRecord.model_validate(
                current.model_copy(
                    update={
                        "updated_at": now,
                        "lease_expires_at": lease_expires_at,
                    }
                ).model_dump()
            )
            connection.execute(
                "UPDATE jobs SET updated_at = ?, record_json = ? WHERE job_id = ?",
                (extended.updated_at, extended.model_dump_json(), extended.job_id),
            )
            _insert_event(connection, extended, event_type="heartbeat")
            _replace_attempt_from_job(connection, extended)
        return extended

    def acknowledge_job(
        self,
        job_id: str,
        *,
        actor: str,
        acknowledged_at: str,
    ) -> None:
        self.get_job(job_id)
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO acknowledgements(job_id, acknowledged_at, actor)
                VALUES(?, ?, ?)
                ON CONFLICT(job_id) DO NOTHING
                """,
                (job_id, acknowledged_at, actor),
            )

    def acknowledged_job_ids(
        self,
        job_ids: tuple[str, ...] | None = None,
    ) -> frozenset[str]:
        with self.connect() as connection:
            if job_ids is None:
                rows = connection.execute("SELECT job_id FROM acknowledgements").fetchall()
            elif not job_ids:
                rows = []
            else:
                placeholders = ",".join("?" for _item in job_ids)
                rows = connection.execute(
                    f"SELECT job_id FROM acknowledgements WHERE job_id IN ({placeholders})",
                    job_ids,
                ).fetchall()
        return frozenset(str(row["job_id"]) for row in rows)

    def replace_job(
        self,
        record: JobRecord,
        *,
        expected_state: JobState,
        event_type: str,
        safe_message: str | None = None,
        reject_if_cancellation_requested: bool = False,
        terminal_progress: JobProgressSnapshot | None = None,
        recovered_ingestion_receipt: IngestReceipt | None = None,
        failed_chat: ChatMessageView | None = None,
    ) -> JobRecord:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT state, record_json FROM jobs WHERE job_id = ?",
                (record.job_id,),
            ).fetchone()
            if row is None:
                raise KeyError(record.job_id)
            current_state = JobState(str(row["state"]))
            if current_state != expected_state:
                raise StateConflictError("job state changed before compare-and-swap")
            if (
                reject_if_cancellation_requested
                and connection.execute(
                    """
                SELECT 1 FROM job_events
                WHERE job_id = ? AND event_type = 'cancellation_requested'
                LIMIT 1
                """,
                    (record.job_id,),
                ).fetchone()
                is not None
            ):
                raise StateConflictError("job cancellation was requested before completion")
            if recovered_ingestion_receipt is None:
                assert_job_transition(current_state, record.state)
            else:
                previous = _decode_persisted_job_record(row["record_json"])
                receipt = recovered_ingestion_receipt
                if (
                    current_state not in {JobState.running, JobState.retryable_failure}
                    or previous.kind != JobKind.ingestion
                    or record.kind != JobKind.ingestion
                    or record.upload_id != previous.upload_id
                    or record.attempt_count != previous.attempt_count
                    or record.state != JobState.completed
                    or receipt.status not in {IngestStatus.ingested, IngestStatus.duplicate}
                    or record.result_id != receipt.receipt_id
                    or record.ingestion_outcome != IngestionOutcome(receipt.status.value)
                ):
                    raise ValueError("recovery must complete the existing ingestion attempt from its receipt")
                upload_row = connection.execute(
                    "SELECT record_json FROM uploads WHERE upload_id = ?", (previous.upload_id,),
                ).fetchone()
                if upload_row is None or (
                    UploadRecord.model_validate_json(upload_row["record_json"]).raw_digest != receipt.raw_digest
                ):
                    raise ValueError("recovered ingestion receipt differs from the original upload")
            cursor = connection.execute(
                """
                UPDATE jobs SET state = ?, updated_at = ?, record_json = ?
                WHERE job_id = ? AND state = ?
                """,
                (
                    record.state.value,
                    record.updated_at,
                    record.model_dump_json(),
                    record.job_id,
                    expected_state.value,
                ),
            )
            if cursor.rowcount != 1:
                raise StateConflictError("job state changed before compare-and-swap")
            if failed_chat is not None:
                if (record.kind != JobKind.chat or record.state != JobState.terminal_failure
                        or failed_chat.job != record or failed_chat.message_id != record.message_id
                        or failed_chat.answer_text or failed_chat.citations):
                    raise ValueError("expected an unanswered terminal chat failure")
                changed = connection.execute(
                    "UPDATE chat_messages SET updated_at = ?, record_json = ? WHERE message_id = ? AND job_id = ?",
                    (record.updated_at, failed_chat.model_dump_json(), failed_chat.message_id, record.job_id),
                )
                if changed.rowcount != 1:
                    raise StateConflictError("message missing during failure publication")
            if recovered_ingestion_receipt is not None:
                self.inherit_operational_body_binding(
                    connection,
                    source_kind="job",
                    source_id=record.job_id,
                    target_kind="ingestion_receipt",
                    target_id=recovered_ingestion_receipt.receipt_id,
                    bound_at=recovered_ingestion_receipt.processed_at,
                )
            if terminal_progress is not None:
                if record.state not in {
                    JobState.completed,
                    JobState.retryable_failure,
                    JobState.terminal_failure,
                }:
                    raise ValueError("terminal progress requires a terminal job transition")
                expected_progress_status = (
                    PreparationProgressStatus.completed
                    if record.state == JobState.completed
                    else PreparationProgressStatus.failed
                )
                if terminal_progress.status != expected_progress_status:
                    raise ValueError("terminal progress status does not match the job state")
                _replace_job_progress(connection, record, terminal_progress, terminal=True)
            _insert_event(
                connection,
                record,
                event_type=event_type,
                safe_message=safe_message,
                preparation_progress=terminal_progress,
            )
            if record.attempt_count and record.state != JobState.queued:
                _replace_attempt_from_job(connection, record)
        return record

    def get_job_progress(self, job_id: str) -> JobProgressSnapshot | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM job_progress WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        return JobProgressSnapshot.model_validate_json(row["record_json"])

    def running_job_progress(self, job: JobRecord | None) -> JobProgressSnapshot | None:
        """Return progress only for the active attempt shown to the reader."""
        if job is None or job.state != JobState.running:
            return None
        progress = self.get_job_progress(job.job_id)
        # Retries keep the previous snapshot until the first new update. The
        # worker can also advance between reading the job and its progress.
        if progress is None or progress.attempt_number != job.attempt_count:
            return None
        if progress.status in {PreparationProgressStatus.completed, PreparationProgressStatus.failed}:
            return None
        return progress

    def record_job_progress(self, progress: JobProgressSnapshot) -> JobProgressSnapshot:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT record_json FROM jobs WHERE job_id = ?",
                (progress.job_id,),
            ).fetchone()
            if row is None:
                raise KeyError(progress.job_id)
            job = _decode_persisted_job_record(row["record_json"])
            _replace_job_progress(connection, job, progress, terminal=False)
            _insert_event(
                connection,
                job,
                event_type="preparation_progress",
                preparation_progress=progress,
            )
        return progress

    def events_after(self, event_id: int, *, limit: int = 1_000) -> tuple[JobEvent, ...]:
        if event_id < 0 or limit < 1 or limit > 1_000:
            raise ValueError("event cursor and limit are outside their bounds")
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT event_id, job_id, event_type, state, occurred_at, safe_message,
                       working_context_json, preparation_progress_json
                FROM job_events WHERE event_id > ? ORDER BY event_id LIMIT ?
                """,
                (event_id, limit),
            ).fetchall()
        return tuple(_job_event_from_row(row) for row in rows)

    def events_for_job(self, job_id: str, *, limit: int = 1_000) -> tuple[JobEvent, ...]:
        if limit < 1 or limit > 1_000:
            raise ValueError("event limit is outside its bounds")
        job = self.get_job(job_id)
        with self.connect() as connection:
            rows = list(
                connection.execute(
                    """
                SELECT event_id, job_id, event_type, state, occurred_at, safe_message,
                       working_context_json, preparation_progress_json
                FROM job_events WHERE job_id = ? ORDER BY event_id DESC LIMIT ?
                """,
                    (job_id, limit),
                ).fetchall()
            )
            cancellation_row = connection.execute(
                """
                SELECT event_id, job_id, event_type, state, occurred_at, safe_message,
                       working_context_json
                FROM job_events
                WHERE job_id = ? AND event_type = 'cancellation_requested'
                ORDER BY event_id DESC LIMIT 1
                """,
                (job_id,),
            ).fetchone()
            cancellation_id = None
            if (
                job.state not in {JobState.completed, JobState.terminal_failure}
                and cancellation_row is not None
            ):
                cancellation_id = cancellation_row["event_id"]
                if all(row["event_id"] != cancellation_id for row in rows):
                    if len(rows) == limit:
                        rows.pop()
                    rows.append(cancellation_row)
            if job.kind == JobKind.chat and not any(
                _working_context_from_json(row["working_context_json"]) is not None for row in rows
            ):
                saved_plan = connection.execute(
                    "SELECT * FROM reviewed_question_progress WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if (
                    saved_plan is not None
                    and _working_context_from_json(saved_plan["working_context_json"]) is not None
                ):
                    existing = next(
                        (i for i, row in enumerate(rows) if row["event_id"] == saved_plan["event_id"]),
                        None,
                    )
                    if existing is not None:
                        rows[existing] = saved_plan
                    elif len(rows) < limit:
                        rows.append(saved_plan)
                    else:
                        # Preserve the newest activity and any active cancellation request.
                        for i in range(len(rows) - 1, 0, -1):
                            if rows[i]["event_id"] != cancellation_id:
                                rows[i] = saved_plan
                                break
        rows.sort(key=lambda row: int(row["event_id"]))
        return tuple(_job_event_from_row(row) for row in rows)

    def has_job_event(self, job_id: str, event_type: str) -> bool:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM job_events WHERE job_id = ? AND event_type = ? LIMIT 1",
                (job_id, event_type),
            ).fetchone()
        return row is not None

    def record_cancellation_requested(
        self,
        job_id: str,
        *,
        occurred_at: str,
    ) -> JobEvent:
        with self.connect() as connection:
            job_row = connection.execute(
                "SELECT record_json FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if job_row is None:
                raise KeyError(job_id)
            job = _decode_persisted_job_record(job_row["record_json"])
            if job.kind not in {
                JobKind.ingestion,
                JobKind.chat,
                JobKind.dense_index,
                JobKind.internal_reference_projection,
                JobKind.context_inventory,
                JobKind.saved_topic_search_index,
            }:
                raise StateConflictError("this job kind cannot be cancelled")
            cursor = connection.execute(
                """
                INSERT INTO job_events(job_id, event_type, state, occurred_at, safe_message)
                SELECT ?, 'cancellation_requested', ?, ?, ?
                WHERE NOT EXISTS (
                  SELECT 1 FROM job_events
                  WHERE job_id = ? AND event_type = 'cancellation_requested'
                )
                """,
                (
                    job_id,
                    job.state.value,
                    occurred_at,
                    "Cancellation requested. RAGI is stopping this question.",
                    job_id,
                ),
            )
            if cursor.rowcount == 1:
                if cursor.lastrowid is None:
                    raise RuntimeError("SQLite did not return a job event identity")
                _inherit_operational_body_binding(
                    connection,
                    source_kind="job",
                    source_id=job_id,
                    target_kind="job_event",
                    target_id=str(cursor.lastrowid),
                    bound_at=occurred_at,
                )
                _prune_job_events(connection, int(cursor.lastrowid))
            row = connection.execute(
                """
                SELECT event_id, job_id, event_type, state, occurred_at, safe_message,
                       working_context_json
                FROM job_events
                WHERE job_id = ? AND event_type = 'cancellation_requested'
                ORDER BY event_id DESC LIMIT 1
                """,
                (job_id,),
            ).fetchone()
        assert row is not None
        return _job_event_from_row(row)

    def record_chat_progress(
        self,
        job_id: str,
        update: QuestionProgressUpdate,
        *,
        occurred_at: str,
    ) -> JobEvent:
        job = self.get_job(job_id)
        completes_response_delivery = (
            job.kind == JobKind.chat
            and job.state == JobState.completed
            and update.stage == QuestionProgressStage.providing_response
            and update.status == QuestionProgressStatus.completed
        )
        if job.kind != JobKind.chat or (
            job.state != JobState.running and not completes_response_delivery
        ):
            raise StateConflictError(
                "progress requires a running chat job or final response delivery"
            )
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO job_events(
                    job_id, event_type, state, occurred_at, safe_message,
                    working_context_json
                ) VALUES(?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    question_progress_event_type(update),
                    job.state.value,
                    occurred_at,
                    update.safe_message,
                    (
                        update.working_context.model_dump_json()
                        if update.working_context is not None
                        else None
                    ),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a job event identity")
            if update.working_context is not None:
                _retain_reviewed_question_progress(connection, cursor.lastrowid)
            _inherit_operational_body_binding(
                connection,
                source_kind="job",
                source_id=job_id,
                target_kind="job_event",
                target_id=str(cursor.lastrowid),
                bound_at=occurred_at,
            )
            _prune_job_events(connection, int(cursor.lastrowid))
            row = connection.execute(
                """
                SELECT event_id, job_id, event_type, state, occurred_at, safe_message,
                       working_context_json
                FROM job_events WHERE event_id = ?
                """,
                (cursor.lastrowid,),
            ).fetchone()
        assert row is not None
        return _job_event_from_row(row)

    def latest_event_id(self) -> int:
        with self.connect() as connection:
            row = connection.execute("SELECT max(event_id) AS latest FROM job_events").fetchone()
        return int(row["latest"] or 0)

    def integrity_ok(self) -> bool:
        try:
            with self.connect() as connection:
                row = connection.execute("PRAGMA integrity_check").fetchone()
            return row is not None and str(row[0]).casefold() == "ok"
        except sqlite3.DatabaseError:
            return False

    def online_backup(self, target: Path) -> Path:
        destination = target.expanduser().absolute()
        if destination == self.path or destination.exists():
            raise FileExistsError("SQLite backup target must be a new file")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection, sqlite3.connect(destination) as backup:
            connection.backup(backup)
        with destination.open("rb") as payload:
            os.fsync(payload.fileno())
        return destination

    def restore_online_backup(self, source: Path) -> Path:
        backup = source.expanduser().resolve(strict=True)
        if not backup.is_file() or backup.is_symlink() or backup == self.path:
            raise ValueError("SQLite restore source must be a separate regular backup file")
        with sqlite3.connect(f"file:{backup}?mode=ro", uri=True) as connection:
            row = connection.execute("PRAGMA integrity_check").fetchone()
            versions = {
                int(item[0])
                for item in connection.execute("SELECT version FROM schema_migrations").fetchall()
            }
        if row is None or str(row[0]).casefold() != "ok" or not {1, 2, 3}.issubset(versions):
            raise ValueError("SQLite restore source failed integrity or schema checks")
        safety = self.state_root / "backups" / f"ragi-before-restore-{uuid4().hex}.sqlite3"
        self.online_backup(safety)
        temporary = self.state_root / f".restore-{uuid4().hex}.sqlite3"
        try:
            with sqlite3.connect(f"file:{backup}?mode=ro", uri=True) as origin:
                with sqlite3.connect(temporary) as destination:
                    origin.backup(destination)
            with temporary.open("rb") as payload:
                os.fsync(payload.fileno())
            for suffix in ("-wal", "-shm"):
                self.path.with_name(self.path.name + suffix).unlink(missing_ok=True)
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self.initialize()
        return safety

    def create_session(self, session: ChatSessionView) -> ChatSessionView:
        self.initialize()
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO chat_sessions(session_id, updated_at, record_json)
                VALUES(?, ?, ?)
                """,
                (session.session_id, session.updated_at, session.model_dump_json()),
            )
            self._bind_new_record(
                connection,
                record_kind="chat_session",
                record_id=session.session_id,
                bound_at=session.updated_at,
            )
        return session

    def list_sessions(
        self, *, limit: int = 50, cursor: str | None = None,
        active_binding: KnowledgeBodyBinding | None = None,
    ) -> ChatSessionPage:
        with self.connect() as connection:
            connection.execute("BEGIN")
            return read_session_page(connection, active_binding=active_binding, limit=limit, cursor=cursor)

    def session_is_deleted(self, session_id: str) -> bool:
        with self.connect() as connection:
            return connection.execute(
                "SELECT 1 FROM chat_session_deletions WHERE session_id=?", (session_id,),
            ).fetchone() is not None

    def require_visible_session(self, session_id: str) -> None:
        with self.connect() as connection:
            _require_visible_session(connection, session_id)

    def delete_session(self, session_id: str, *, deleted_at: str) -> None:
        """Remove normal chat access, retaining exact transcripts and audit records."""
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute("SELECT 1 FROM chat_sessions WHERE session_id=?", (session_id,)).fetchone() is None:
                raise KeyError(session_id)
            if connection.execute("SELECT 1 FROM chat_session_deletions WHERE session_id=?", (session_id,)).fetchone() is not None:
                return
            if connection.execute(
                """SELECT 1 FROM chat_messages m JOIN jobs j ON j.job_id=m.job_id
                WHERE m.session_id=? AND j.state IN (?, ?, ?) LIMIT 1""",
                (session_id, JobState.queued.value, JobState.leased.value, JobState.running.value),
            ).fetchone() is not None:
                raise StateConflictError("session has an active question")
            connection.execute(
                "INSERT INTO chat_session_deletions(session_id, deleted_at) VALUES(?, ?)",
                (session_id, deleted_at),
            )

    def get_session(
        self,
        session_id: str,
        *,
        message_limit: int | None = None,
    ) -> ChatSessionView:
        if message_limit is not None and (message_limit < 1 or message_limit > 10_000):
            raise ValueError("chat message limit must be between 1 and 10000")
        with self.connect() as connection:
            row = connection.execute(
                "SELECT updated_at, record_json FROM chat_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if message_limit is None:
                message_rows = connection.execute(
                    """
                    SELECT record_json FROM chat_messages
                    WHERE session_id = ?
                    ORDER BY COALESCE(created_at, updated_at), message_id
                    """,
                    (session_id,),
                ).fetchall()
            else:
                message_rows = connection.execute(
                    """
                    SELECT record_json FROM (
                        SELECT record_json, COALESCE(created_at, updated_at) AS ordered_at,
                               message_id
                        FROM chat_messages WHERE session_id = ?
                        ORDER BY ordered_at DESC, message_id DESC LIMIT ?
                    ) ORDER BY ordered_at, message_id
                    """,
                    (session_id, message_limit),
                ).fetchall()
        if row is None:
            raise KeyError(session_id)
        session = ChatSessionView.model_validate_json(row["record_json"])
        return ChatSessionView.model_validate(
            session.model_copy(
                update={
                    "messages": tuple(
                        ChatMessageView.model_validate_json(item["record_json"])
                        for item in message_rows
                    ),
                    "updated_at": str(row["updated_at"]),
                }
            ).model_dump()
        )

    def get_session_message_page(
        self, session_id: str, *, limit: int = 100, cursor: str | None = None,
    ) -> ChatSessionView:
        """Read one visible transcript page in stable submission order."""
        if not 1 <= limit <= 500:
            raise ValueError("chat message limit must be between 1 and 500")
        boundary = None
        if cursor is not None:
            try:
                if not cursor or len(cursor) > 2_000:
                    raise ValueError("invalid message cursor")
                decoded = json.loads(base64.b64decode(cursor, altchars=b"-_", validate=True))
                if (
                    not isinstance(decoded, list) or len(decoded) != 4
                    or decoded[0] != "chat-messages.v1" or decoded[1] != session_id
                    or not all(isinstance(value, str) and value for value in decoded)
                    or len(decoded[2]) > 100 or len(decoded[3]) > 300
                ):
                    raise ValueError("invalid message cursor")
                boundary = (decoded[2], decoded[3])
            except (ValueError, TypeError, UnicodeError, binascii.Error) as exc:
                raise ValueError("invalid message cursor") from exc
        with self.connect() as connection:
            connection.execute("BEGIN")
            _require_visible_session(connection, session_id)
            row = connection.execute(
                "SELECT updated_at, record_json FROM chat_sessions WHERE session_id=?",
                (session_id,),
            ).fetchone()
            parameters: list[str | int] = [session_id]
            before = ""
            if boundary is not None:
                if connection.execute(
                    """SELECT 1 FROM chat_messages WHERE session_id=?
                    AND COALESCE(created_at, updated_at)=? AND message_id=?""",
                    (session_id, *boundary),
                ).fetchone() is None:
                    raise ValueError("invalid message cursor boundary")
                before = "AND (COALESCE(created_at, updated_at), message_id) < (?, ?)"
                parameters.extend(boundary)
            parameters.append(limit + 1)
            rows = connection.execute(
                f"""SELECT record_json, COALESCE(created_at, updated_at) AS ordered_at,
                    message_id FROM chat_messages WHERE session_id=? {before}
                    ORDER BY COALESCE(created_at, updated_at) DESC, message_id DESC LIMIT ?""",
                parameters,
            ).fetchall()
        has_earlier = len(rows) > limit
        rows = list(reversed(rows[:limit]))
        next_cursor = None
        if has_earlier:
            next_cursor = base64.urlsafe_b64encode(json.dumps([
                "chat-messages.v1", session_id, rows[0]["ordered_at"], rows[0]["message_id"],
            ], separators=(",", ":")).encode()).decode()
        session = ChatSessionView.model_validate_json(row["record_json"])
        return ChatSessionView.model_validate(session.model_copy(update={
            "messages": tuple(ChatMessageView.model_validate_json(item["record_json"]) for item in rows),
            "updated_at": str(row["updated_at"]),
            "earlier_messages_cursor": next_cursor,
        }).model_dump())

    def has_active_chat_message(
        self,
        session_id: str,
        *,
        exclude_message_id: str | None = None,
    ) -> bool:
        """Return whether a session has a queued or executing chat job."""

        with self.connect() as connection:
            return _has_active_chat_message(connection, session_id, exclude_message_id)

    def create_message(self, message: ChatMessageView) -> ChatMessageView:
        self.initialize()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            _require_visible_session(connection, message.session_id)
            connection.execute(
                """
                INSERT INTO chat_messages(
                    message_id, session_id, job_id, created_at, updated_at, record_json,
                    structural_recovery_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message.message_id,
                    message.session_id,
                    message.job.job_id,
                    message.created_at,
                    message.created_at,
                    message.model_dump_json(),
                    (
                        message.structural_recovery.model_dump_json()
                        if message.structural_recovery is not None
                        else None
                    ),
                ),
            )
            _inherit_operational_body_binding(
                connection,
                source_kind="job",
                source_id=message.job.job_id,
                target_kind="chat_message",
                target_id=message.message_id,
                bound_at=message.created_at,
            )
            connection.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                (message.created_at, message.session_id),
            )
            _insert_question_execution_binding(connection, message.job, message)
        return message

    def partial_follow_up_offers(
        self, messages: tuple[ChatMessageView, ...],
    ) -> dict[str, FollowUpOffer]:
        """Only decorate an already revalidated public presentation, never the stored answer."""
        candidates = [
            m for m in messages
            if m.active_body_context and m.job.chat_outcome == TerminalOutcomeKind.partial_answer
            and m.answer_shortfalls and not m.follow_up_to
        ]
        if not candidates:
            return {}
        offers: dict[str, FollowUpOffer] = {}
        with self.connect() as connection:
            for item in candidates:
                try:
                    binding = _ordinary_sources(connection, item.message_id)
                    offer = partial_follow_up.offer_for(item, binding)
                except (ValueError, SelectionChangedError):
                    # An unavailable optional action cannot hide the answer.
                    continue
                if offer is not None:
                    offers[item.message_id] = offer
        return offers

    def chat_source_binding(self, message_id: str) -> ChatSourceBinding | None:
        with self.connect() as connection:
            return _get_chat_source_binding(connection, message_id)

    def guidance_for(self, message: ChatMessageView) -> tuple[topic_guidance.Revision, ...]:
        with self.connect() as connection:
            connection.execute("BEGIN")
            if not topic_guidance.installed(connection):
                if (message.guidance_binding_digest or message.guidance_fingerprint
                        or message.guidance_applied or message.guidance_skipped):
                    raise ValueError("guidance_binding_missing")
                return ()
            bound = topic_guidance.load(connection, message.message_id, message.guidance_binding_digest)
            if (
                (bound.fingerprint if bound else None) != message.guidance_fingerprint
                or (bound.skip if bound else False) != message.guidance_skipped
                or ({k: bound.revisions[k] for k in bound.digests} if bound else {})
                != message.guidance_applied
                or (bound and bound.digests and (bound.skip or not bound.acknowledged))
            ):
                raise ValueError("guidance_binding_changed")
            if bound and bound.digests:
                if not message.project_scope or set(bound.revisions) != {
                    item.project_id for item in message.project_scope.projects
                }:
                    raise ValueError("guidance_scope_changed")
                return topic_guidance.resolve(connection, bound)
            return ()

    def create_chat_submission(
        self,
        message: ChatMessageView,
        *,
        conversation_context: ConversationContextBinding | Callable[[ChatMessageView, bool], ConversationContextBinding] | None = None,
        project_ids: tuple[str, ...] | None = None,
        project_selection_enabled: bool = False,
        execution_policy: Callable[[ChatMessageView], ChatExecutionPolicy] | None = None,
        requested_effort: ChatEffort = EffortMode.standard,
        unified_chat_enabled: bool = True,
        selection: ChatSelection | None = None,
        working_topic_id: str | None = None,
        guidance_revisions: dict[str, int] | None = None,
        disable_guidance: bool = False,
        guidance_available: bool = False,
        bind_scope: Callable[[ChatProjectScope], ChatSourceBinding] | None = None,
        single_chat_enabled: bool = False,
    ) -> ChatMessageView:
        """Atomically admit a question and resolve its saved project versions."""

        job = message.job
        if job.kind != JobKind.chat or job.state != JobState.queued:
            raise ValueError("chat submission requires a queued chat job")
        if message.expansion_predecessor_message_id and (disable_guidance or guidance_revisions is not None):
            raise ValueError("expansion_inherits_guidance")
        if project_ids is not None and working_topic_id is not None:
            raise ValueError("working_topic_requires_regular_chat")
        if selection is not None:
            if project_ids is not None or working_topic_id is not None:
                raise ValueError("ambiguous_topic_selection")
            project_ids = tuple(topic.project_id for topic in selection.topics)
        if (selection or working_topic_id) and bind_scope is None:
            raise ValueError("missing_topic_resolver")
        self.initialize()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            _require_visible_session(connection, message.session_id)
            if job.idempotency_key is not None:
                replay = _chat_submission_replay(
                    connection, message, project_ids, requested_effort, selection, working_topic_id,
                )
                if replay is not None:
                    if not message.expansion_predecessor_message_id and topic_guidance.installed(connection):
                        original = topic_guidance.load(connection, replay.message_id, replay.guidance_binding_digest)
                        acknowledged = original.revisions if original and original.acknowledged else None
                        if disable_guidance != replay.guidance_skipped or guidance_revisions != acknowledged:
                            raise IdempotencyConflictError("guidance choice changed")
                    return replay
            if not unified_chat_enabled and requested_effort != EffortMode.standard:
                raise ValueError("thorough_unavailable_during_rollback")
            if selection is not None and not single_chat_enabled:
                raise ValueError("versioned_topic_selection_unavailable")
            if _has_active_chat_message(connection, message.session_id):
                raise StateConflictError("session already has an active chat message")
            scope = _resolve_chat_project_scope(
                connection, message.session_id, project_ids, enabled=project_selection_enabled
            )
            binding = None
            if working_topic_id is not None:
                if scope is not None or bind_scope is None:
                    raise ValueError("working_topic_requires_regular_chat")
                binding = bind_scope(ChatProjectScope(
                    projects=_latest_saved_projects(connection, (working_topic_id,)),
                    explicit_selection=False,
                ))
                # Use the same pinned worker for all candidate admissions, including
                # the v1 working form. A retry never reinterprets the old request.
                if single_chat_enabled:
                    scope = binding.scope
            elif scope is not None and bind_scope is not None:
                binding = bind_scope(scope)
                scope = binding.scope
            elif scope is None and topic_guidance.installed(connection):
                # Older clients can implicitly select the open Topic. They
                # cannot acknowledge its guidance revision through that form.
                active = self._active_body_binding()
                if active and connection.execute(
                    "SELECT 1 FROM topic_guidance WHERE body_id=? UNION ALL "
                    "SELECT 1 FROM guidance_heads WHERE body_id=? LIMIT 1",
                    (active.body_id, active.body_id),
                ).fetchone():
                    try:
                        current = topic_guidance.read(connection, active.body_id)
                    except (KeyError, topic_guidance.DamagedGuidanceError) as exc:
                        raise SelectionChangedError("guidance_record_damaged") from exc
                    if current.enabled:
                        raise SelectionChangedError("guidance_changed")
            guidance = topic_guidance.bind(
                connection, message.message_id,
                {p.project_id for p in binding.scope.projects} if binding else set(),
                expected=guidance_revisions, skip=disable_guidance, available=guidance_available,
                expand=message.expansion_predecessor_message_id,
            )
            if guidance:
                message = message.model_copy(update={
                    "guidance_binding_digest": guidance.digest,
                    "guidance_working_topic": working_topic_id if guidance.digests else None,
                    "guidance_fingerprint": guidance.fingerprint,
                    "guidance_applied": {k: guidance.revisions[k] for k in guidance.digests},
                    "guidance_skipped": guidance.skip,
                })
                if guidance.digests:
                    if not binding:
                        raise SelectionChangedError("guidance_scope_changed")
                    if message.expansion_predecessor_message_id:
                        original_message = self.get_message(message.expansion_predecessor_message_id)
                        if original_message.guidance_working_topic != working_topic_id:
                            raise SelectionChangedError("working_generation_changed")
                    scope = binding.scope
                    single_chat_enabled = True
            if binding is not None:
                binding = binding.model_copy(update={"single_chat": single_chat_enabled})
                if single_chat_enabled and message.expansion_predecessor_message_id:
                    predecessor = self.get_message(message.expansion_predecessor_message_id)
                    if (not predecessor.project_scope
                            or set(predecessor.project_scope.projects) != set(binding.scope.projects)):
                        raise SelectionChangedError("saved_topic_changed")
            if scope is not None:
                message = message.model_copy(update={"project_scope": scope})
            if message.follow_up_to is not None:
                _check_follow_up(connection, message, binding, guidance)
            # Capture the preceding transcript after replay and active-job checks.
            # This write reservation prevents another connection publishing a prior answer.
            if callable(conversation_context):
                # Use the admitted worker, including a guided promotion to pinned sources.
                conversation_context = conversation_context(message, single_chat_enabled)
            if scope is not None and scope.explicit_selection:
                connection.execute(
                    "UPDATE chat_sessions SET record_json = "
                    "json_set(record_json, '$.selected_project_ids', json(?)) WHERE session_id = ?",
                    (json.dumps([project.project_id for project in scope.projects]), message.session_id),
                )
            connection.execute(
                """
                INSERT INTO jobs(
                    job_id, kind, state, updated_at, upload_id, message_id,
                    idempotency_key, record_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.job_id,
                    job.kind.value,
                    job.state.value,
                    job.updated_at,
                    job.upload_id,
                    job.message_id,
                    job.idempotency_key,
                    job.model_dump_json(),
                ),
            )
            self._bind_new_record(
                connection,
                record_kind="job",
                record_id=job.job_id,
                bound_at=job.updated_at,
            )
            _insert_event(connection, job, event_type="queued")
            connection.execute(
                """
                INSERT INTO chat_messages(
                    message_id, session_id, job_id, created_at, updated_at, record_json,
                    structural_recovery_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message.message_id,
                    message.session_id,
                    job.job_id,
                    message.created_at,
                    message.created_at,
                    message.model_dump_json(),
                    (
                        message.structural_recovery.model_dump_json()
                        if message.structural_recovery is not None
                        else None
                    ),
                ),
            )
            _inherit_operational_body_binding(
                connection,
                source_kind="job",
                source_id=job.job_id,
                target_kind="chat_message",
                target_id=message.message_id,
                bound_at=message.created_at,
            )
            connection.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                (message.created_at, message.session_id),
            )
            _insert_question_execution_binding(connection, job, message)
            if guidance:
                connection.execute("INSERT INTO guidance_bindings VALUES (?,?,?)",
                                   (message.message_id, guidance.model_dump_json(), guidance.digest))
            if execution_policy is not None:
                policy = execution_policy(message)
                if (
                    policy.evidence_lane_profile_id != message.evidence_lane_profile_id
                    or policy.requested_effort != requested_effort
                ):
                    raise ValueError("Chat effort policy differs from the admitted evidence profile")
                connection.execute(
                    "INSERT INTO chat_execution_policies(message_id, record_json) VALUES(?, ?)",
                    (message.message_id, policy.model_dump_json()),
                )
                if policy.direct_answer != "off":
                    if not binding or not binding.single_chat:
                        raise SelectionChangedError("missing_direct_chat_scope")
                    binding = binding.model_copy(update={
                        "direct_policy_digest": text_digest(policy.model_dump_json()),
                    })
            if binding is not None:
                record = binding.model_dump_json()
                connection.execute(
                    "INSERT INTO chat_source_bindings(message_id, record_digest, record_json) "
                    "VALUES(?, ?, ?)", (message.message_id, text_digest(record), record),
                )
            if conversation_context is not None:
                if (
                    conversation_context.current_message_id != message.message_id
                    or conversation_context.session_id != message.session_id
                    or conversation_context.current_question_digest != text_digest(message.question)
                ):
                    raise ValueError("conversation context differs from the chat submission")
                connection.execute(
                    """
                    INSERT INTO conversation_context_bindings(
                        message_id, session_id, context_digest, record_json
                    ) VALUES(?, ?, ?, ?)
                    """,
                    (
                        message.message_id,
                        message.session_id,
                        conversation_context.context_digest,
                        conversation_context.model_dump_json(),
                    ),
                )
        return message

    def associative_evidence_messages(self, ids: tuple[str, ...]) -> frozenset[str]:
        """Keep study transcripts readable but never feed them into a later question."""
        if not ids:
            return frozenset()
        with self.connect() as connection:
            fields = ", ".join("?" for _ in ids)
            return frozenset(row["message_id"] for row in connection.execute(
                f"SELECT message_id FROM chat_execution_policies WHERE message_id IN ({fields}) "
                "AND (coalesce(json_extract(record_json, '$.associative_mode'),'off') <> 'off' "
                "OR json_extract(record_json, '$.answer_verification') = 1) "
                f"UNION SELECT message_id FROM chat_source_bindings WHERE message_id IN ({fields}) "
                "AND json_extract(record_json, '$.direct_policy_digest') IS NOT NULL", (*ids, *ids),
            ))

    def chat_execution_policy(self, message_id: str) -> ChatExecutionPolicy | None:
        with self.connect() as connection:
            return _get_chat_execution_policy(connection, message_id)

    def get_conversation_context_binding(
        self,
        message_id: str,
    ) -> ConversationContextBinding | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM conversation_context_bindings WHERE message_id = ?",
                (message_id,),
            ).fetchone()
        return (
            ConversationContextBinding.model_validate_json(row["record_json"])
            if row is not None
            else None
        )

    def bind_conversation_resolution(
        self,
        *,
        message_id: str,
        binding: ConversationResolutionBinding,
    ) -> ConversationResolutionBinding:
        with self.connect() as connection:
            context = connection.execute(
                """
                SELECT context_digest FROM conversation_context_bindings
                WHERE message_id = ?
                """,
                (message_id,),
            ).fetchone()
            if context is None or str(context["context_digest"]) != binding.context_digest:
                raise StateConflictError("conversation resolution has no matching context")
            existing = connection.execute(
                """
                SELECT record_json FROM conversation_resolution_bindings
                WHERE message_id = ?
                """,
                (message_id,),
            ).fetchone()
            if existing is not None:
                replay = ConversationResolutionBinding.model_validate_json(existing["record_json"])
                if replay != binding:
                    raise StateConflictError("conversation resolution identity differs")
                return replay
            connection.execute(
                """
                INSERT INTO conversation_resolution_bindings(
                    message_id, context_digest, resolution_digest, record_json
                ) VALUES(?, ?, ?, ?)
                """,
                (
                    message_id,
                    binding.context_digest,
                    binding.resolution_digest,
                    binding.model_dump_json(),
                ),
            )
        return binding

    def get_conversation_resolution_binding(
        self,
        message_id: str,
    ) -> ConversationResolutionBinding | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM conversation_resolution_bindings WHERE message_id = ?",
                (message_id,),
            ).fetchone()
        return (
            ConversationResolutionBinding.model_validate_json(row["record_json"])
            if row is not None
            else None
        )

    def get_session_answer_memory(
        self,
        message_id: str,
    ) -> SessionAnswerMemoryProjection | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM session_answer_memory WHERE message_id = ?",
                (message_id,),
            ).fetchone()
        return (
            SessionAnswerMemoryProjection.model_validate_json(row["record_json"])
            if row is not None
            else None
        )

    def reconcile_session_answer_memory(
        self,
        projection: SessionAnswerMemoryProjection,
    ) -> SessionAnswerMemoryProjection:
        """Insert a projection rebuilt from immutable authority, or verify its replay."""

        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM chat_messages WHERE message_id = ?",
                (projection.message_id,),
            ).fetchone()
            if row is None:
                raise KeyError(projection.message_id)
            message = ChatMessageView.model_validate_json(row["record_json"])
            if (
                message.session_id != projection.session_id
                or message.job.result_id != projection.report_run_id
                or message.job.chat_outcome != projection.terminal_outcome
            ):
                raise ValueError("reconciled answer memory differs from the finalized chat")
            existing = connection.execute(
                "SELECT record_json FROM session_answer_memory WHERE message_id = ?",
                (projection.message_id,),
            ).fetchone()
            if existing is not None:
                replay = SessionAnswerMemoryProjection.model_validate_json(existing["record_json"])
                if replay != projection:
                    raise StateConflictError("reconciled answer-memory identity differs")
                return replay
            connection.execute(
                """
                INSERT INTO session_answer_memory(
                    message_id, session_id, report_run_id, terminal_outcome,
                    validity, projection_digest, record_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    projection.message_id,
                    projection.session_id,
                    projection.report_run_id,
                    projection.terminal_outcome.value,
                    projection.validity.value,
                    projection.projection_digest,
                    projection.model_dump_json(),
                ),
            )
        return projection

    def invalidate_session_answer_memory(
        self,
        message_id: str,
        *,
        reason: str,
    ) -> SessionAnswerMemoryProjection | None:
        """Persist a content-safe invalidation after authority revalidation fails."""

        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM session_answer_memory WHERE message_id = ?",
                (message_id,),
            ).fetchone()
            if row is None:
                return None
            projection = SessionAnswerMemoryProjection.model_validate_json(row["record_json"])
            if projection.validity == AnswerMemoryValidity.invalidated:
                return projection
            invalidated = projection.invalidate(reason)
            connection.execute(
                """
                UPDATE session_answer_memory
                SET validity = ?, projection_digest = ?, record_json = ?
                WHERE message_id = ?
                """,
                (
                    invalidated.validity.value,
                    invalidated.projection_digest,
                    invalidated.model_dump_json(),
                    message_id,
                ),
            )
        return invalidated

    def get_conversational_reuse_decision(
        self,
        message_id: str,
    ) -> ConversationalReuseDecision | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM conversational_reuse_decisions WHERE message_id = ?",
                (message_id,),
            ).fetchone()
        return (
            ConversationalReuseDecision.model_validate_json(row["record_json"])
            if row is not None
            else None
        )

    def chat_memory_epoch(self, generation_id: str) -> str:
        """Retire derived history when a contributing transcript becomes inaccessible."""
        with self.connect() as db:
            ids = db.execute(
                "SELECT p.message_id FROM chat_memory_publications p JOIN chat_messages m "
                "ON m.message_id=p.message_id JOIN chat_session_deletions d ON m.session_id=d.session_id "
                "WHERE json_extract(m.record_json,'$.corpus_generation_id')=? ORDER BY p.message_id",
                (generation_id,),
            ).fetchall()
        return text_digest(json.dumps([row[0] for row in ids])) if ids else ""

    def chat_memory_origins(self, generation_id: str) -> dict[str, ChatMessageView]:
        """Only released, visible messages with their own Wiki receipt can seed reuse."""
        with self.connect() as db:
            return _visible_chat_memory_origins(db, generation_id)

    def get_message(self, message_id: str) -> ChatMessageView:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json FROM chat_messages WHERE message_id = ?",
                (message_id,),
            ).fetchone()
        if row is None:
            raise KeyError(message_id)
        return ChatMessageView.model_validate_json(row["record_json"])

    def get_reviewed_answer_claims(self, message_id: str) -> ReviewedAnswerClaims | None:
        """Read claims through the same visibility boundary as their saved message."""
        saved = self.get_reviewed_answer(message_id)
        return saved[1] if saved is not None else None

    def get_reviewed_answer(self, message_id: str) -> tuple[ChatMessageView, ReviewedAnswerClaims] | None:
        """Read the visible message and its claim record from one database snapshot."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT m.record_json AS message_json, claims.record_json AS claims_json
                FROM chat_messages m
                JOIN chat_sessions s ON s.session_id = m.session_id
                LEFT JOIN reviewed_answer_claims claims ON claims.message_id = m.message_id
                WHERE m.message_id = ? AND NOT EXISTS (
                    SELECT 1 FROM chat_session_deletions d WHERE d.session_id = s.session_id
                )
                """,
                (message_id,),
            ).fetchone()
        if row is None:
            raise KeyError(message_id)
        if row["claims_json"] is None:
            return None
        return _decode_reviewed_answer(row)

    def messages_with_reviewed_claims(self, messages: tuple[ChatMessageView, ...]) -> set[str]:
        """Identify visible, verified answers for Chat presentation in one lookup."""
        candidates = {
            message.message_id: message for message in messages
            if message.project_scope is not None
            and message.job.chat_outcome in {TerminalOutcomeKind.completed, TerminalOutcomeKind.partial_answer}
        }
        if not candidates:
            return set()
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT claims.message_id, claims.record_json
                FROM reviewed_answer_claims claims
                JOIN chat_messages m ON m.message_id = claims.message_id
                JOIN chat_sessions s ON s.session_id = m.session_id
                WHERE claims.message_id IN (SELECT value FROM json_each(?))
                AND (json_array_length(m.record_json,'$.project_scope.projects') > 1 OR
                     json_extract(m.record_json,'$.corpus_generation_id') LIKE 'project-scope:%')
                AND NOT EXISTS (
                    SELECT 1 FROM chat_session_deletions d WHERE d.session_id = s.session_id
                )
                """,
                (json.dumps(list(candidates)),),
            ).fetchall()
        available = set()
        for row in rows:
            message_id = str(row["message_id"])
            try:
                record = ReviewedAnswerClaims.model_validate_json(row["record_json"])
                record.validate_message_binding(candidates[message_id])
            except ValueError:
                LOGGER.warning("A saved chat answer has an invalid reviewed claim record.")
            else:
                available.add(message_id)
        return available

    def reviewed_answers_for_projects(
        self, project_ids: tuple[str, ...], *, limit: int,
    ) -> tuple[tuple[ChatMessageView, ReviewedAnswerClaims], ...]:
        """Read a bounded set of visible answers whose cited topics are all selected."""
        if not project_ids or not 1 <= limit <= 100:
            raise ValueError("reviewed answer lookup is outside its bounds")
        with self.connect() as connection:
            rows = connection.execute(
                """
                WITH visible AS (
                    SELECT m.message_id, m.updated_at, claims.record_json AS claims_json,
                        CASE WHEN json_valid(m.record_json) THEN m.record_json ELSE '{}' END AS message_json
                    FROM reviewed_answer_claims claims
                    JOIN chat_messages m ON m.message_id = claims.message_id
                    JOIN chat_sessions s ON s.session_id = m.session_id
                    WHERE NOT EXISTS (
                        SELECT 1 FROM chat_session_deletions d WHERE d.session_id = s.session_id
                    )
                )
                SELECT message_json, claims_json FROM visible
                WHERE CASE WHEN json_extract(message_json,'$.corpus_generation_id') LIKE 'project-scope:%'
                    THEN json_extract(message_json,'$.exact_memory_shortcut_used') = 0
                      AND NOT EXISTS (
                        SELECT 1 FROM json_each(message_json, '$.project_scope.projects') p
                        WHERE json_extract(p.value,'$.project_id') NOT IN (SELECT value FROM json_each(?))
                      )
                    ELSE json_array_length(message_json, '$.project_scope.projects') >= 2 END
                AND json_array_length(message_json, '$.citations') > 0
                AND NOT EXISTS (
                    SELECT 1 FROM json_each(message_json, '$.citations') c
                    WHERE COALESCE(CASE WHEN c.type = 'object' THEN
                        json_extract(c.value, '$.saved_project.project_id') END, '') NOT IN (
                        SELECT value FROM json_each(?)
                    )
                )
                ORDER BY updated_at DESC, message_id DESC
                LIMIT ?
                """,
                (json.dumps(project_ids), json.dumps(project_ids), limit),
            ).fetchall()
        answers = []
        for row in rows:
            try:
                answers.append(_decode_reviewed_answer(row))
            except ValueError:
                LOGGER.warning("A saved answer has an invalid reviewed claim record.")
        return tuple(answers)

    def partial_answer_checkpoints(
        self,
        discovery_key: str,
        *,
        limit: int = 8,
    ) -> tuple[PartialAnswerWorkingCheckpoint, ...]:
        if not discovery_key.startswith("sha256:") or limit < 1 or limit > 8:
            raise ValueError("partial checkpoint query is outside its bounded contract")
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT record_json FROM partial_answer_checkpoints
                WHERE discovery_key = ?
                ORDER BY created_at DESC, checkpoint_id DESC
                LIMIT ?
                """,
                (discovery_key, limit),
            ).fetchall()
        return tuple(
            PartialAnswerWorkingCheckpoint.model_validate_json(row["record_json"]) for row in rows
        )

    def replace_message(self, message: ChatMessageView) -> ChatMessageView:
        with self.connect() as connection:
            cursor = connection.execute(
                """
                UPDATE chat_messages
                SET updated_at = ?, record_json = ?, structural_recovery_json = ?
                WHERE message_id = ? AND job_id = ?
                """,
                (
                    message.job.updated_at,
                    message.model_dump_json(),
                    (
                        message.structural_recovery.model_dump_json()
                        if message.structural_recovery is not None
                        else None
                    ),
                    message.message_id,
                    message.job.job_id,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(message.message_id)
            connection.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                (message.job.updated_at, message.session_id),
            )
        return message

    def finalize_chat(
        self,
        job: JobRecord,
        message: ChatMessageView,
        *,
        expected_state: JobState,
        event_type: str,
        terminal_progress: QuestionProgressUpdate | None,
        reject_if_cancellation_requested: bool,
        safe_message: str | None = None,
        terminal_application_effect: ApplicationEffectRecord | None = None,
        partial_checkpoint: PartialAnswerWorkingCheckpoint | None = None,
        answer_memory: SessionAnswerMemoryProjection | None = None,
        reuse_decision: ConversationalReuseDecision | None = None,
        reviewed_claims: ReviewedAnswerClaims | None = None,
        memory_payload: str | None = None,
        origin_revisions: tuple[str, ...] = (),
        observation: str | None = None,
    ) -> JobRecord:
        """Atomically publish the terminal job, message, event, and progress state."""

        if (
            job.kind != JobKind.chat
            or job.state != JobState.completed
            or message.job != job
            or message.message_id != job.message_id
            or (
                terminal_progress is None and job.chat_outcome != TerminalOutcomeKind.cancelled
            )
            or (
                terminal_progress is not None and (
                    terminal_progress.stage != QuestionProgressStage.providing_response
                    or terminal_progress.status != QuestionProgressStatus.completed
                )
            )
        ):
            raise ValueError("chat finalization requires one completed terminal projection")
        if reviewed_claims is not None:
            try:
                reviewed_claims.validate_message_binding(message)
            except ValueError:
                LOGGER.warning("Reviewed claims do not match the finalized message %s.", message.message_id)
                reviewed_claims = None
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT state FROM jobs WHERE job_id = ?",
                (job.job_id,),
            ).fetchone()
            if row is None:
                raise KeyError(job.job_id)
            current_state = JobState(str(row["state"]))
            if current_state != expected_state:
                raise StateConflictError("job state changed before chat finalization")
            if (
                reject_if_cancellation_requested
                and connection.execute(
                    "SELECT 1 FROM job_events WHERE job_id = ? "
                    "AND event_type = 'cancellation_requested' LIMIT 1",
                    (job.job_id,),
                ).fetchone()
                is not None
            ):
                raise StateConflictError("job cancellation was requested before completion")
            # Check inside the same transaction as the writes. An experimental
            # message may appear in the transcript but has no reusable evidence.
            if (
                memory_payload is not None or origin_revisions or reviewed_claims is not None
                or answer_memory is not None or reuse_decision is not None or partial_checkpoint is not None
                or message.exact_memory_shortcut_used or message.wiki_lane_used or message.wiki_revision_id
                or message.graph_publication_status or message.wiki_admission_status
                or message.question_graph_generation_id or message.wiki_generation_id
            ):
                policy = _get_chat_execution_policy(connection, message.message_id)
                if policy and policy.isolated_study:
                    raise SelectionChangedError("associative_evidence_history_forbidden")
            # Withdrawal must serialize with publication, including when a
            # durable result is replayed after a process restart.
            if origin_revisions and (
                not message.corpus_generation_id
                or not set(origin_revisions).issubset(
                    _visible_chat_memory_origins(connection, message.corpus_generation_id)
                )
            ):
                raise SelectionChangedError("withdrawn_history")
            predecessor = message.partial_continuation_predecessor_message_id
            if predecessor and not connection.execute(
                "SELECT 1 FROM chat_messages m LEFT JOIN chat_session_deletions d "
                "ON m.session_id=d.session_id WHERE m.message_id=? AND d.session_id IS NULL",
                (predecessor,),
            ).fetchone():
                raise SelectionChangedError("withdrawn_partial_history")
            assert_job_transition(current_state, job.state)
            cursor = connection.execute(
                "UPDATE jobs SET state = ?, updated_at = ?, record_json = ? "
                "WHERE job_id = ? AND state = ?",
                (
                    job.state.value,
                    job.updated_at,
                    job.model_dump_json(),
                    job.job_id,
                    expected_state.value,
                ),
            )
            if cursor.rowcount != 1:
                raise StateConflictError("job state changed before chat finalization")
            _insert_event(connection, job, event_type=event_type, safe_message=safe_message)
            _replace_attempt_from_job(connection, job)
            message_cursor = connection.execute(
                """
                UPDATE chat_messages
                SET updated_at = ?, record_json = ?, structural_recovery_json = ?
                WHERE message_id = ? AND job_id = ?
                """,
                (
                    job.updated_at,
                    message.model_dump_json(),
                    (
                        message.structural_recovery.model_dump_json()
                        if message.structural_recovery is not None
                        else None
                    ),
                    message.message_id,
                    job.job_id,
                ),
            )
            if message_cursor.rowcount != 1:
                raise KeyError(message.message_id)
            if observation:
                connection.execute(
                    "INSERT INTO chat_observations VALUES(?,?)", (message.message_id, observation)
                )
            if memory_payload:
                connection.execute(
                    "INSERT INTO chat_memory_publications(message_id,payload,digest) VALUES(?,?,?)",
                    (message.message_id, memory_payload, text_digest(memory_payload)),
                )
            if reviewed_claims is not None:
                connection.execute(
                    "INSERT INTO reviewed_answer_claims(message_id, record_json) VALUES(?, ?)",
                    (message.message_id, reviewed_claims.model_dump_json()),
                )
            if partial_checkpoint is not None:
                if (
                    message.job.chat_outcome != TerminalOutcomeKind.partial_answer
                    or partial_checkpoint.predecessor_message_id != message.message_id
                    or partial_checkpoint.predecessor_request_id != message.request_id
                    or partial_checkpoint.predecessor_run_id != message.job.result_id
                ):
                    raise ValueError(
                        "partial checkpoint does not belong to the finalized partial answer"
                    )
                connection.execute(
                    """
                    INSERT INTO partial_answer_checkpoints(
                        checkpoint_id, discovery_key, predecessor_message_id,
                        created_at, record_json
                    ) VALUES(?, ?, ?, ?, ?)
                    """,
                    (
                        partial_checkpoint.checkpoint_id,
                        partial_checkpoint.discovery_key,
                        partial_checkpoint.predecessor_message_id,
                        partial_checkpoint.created_at,
                        partial_checkpoint.model_dump_json(),
                    ),
                )
                _inherit_operational_body_binding(
                    connection,
                    source_kind="chat_message",
                    source_id=message.message_id,
                    target_kind="partial_answer_checkpoint",
                    target_id=partial_checkpoint.checkpoint_id,
                    bound_at=partial_checkpoint.created_at,
                )
            if answer_memory is not None:
                if (
                    answer_memory.message_id != message.message_id
                    or answer_memory.session_id != message.session_id
                    or answer_memory.report_run_id != job.result_id
                    or answer_memory.terminal_outcome != message.job.chat_outcome
                ):
                    raise ValueError("answer memory does not belong to the finalized chat")
                connection.execute(
                    """
                    INSERT INTO session_answer_memory(
                        message_id, session_id, report_run_id, terminal_outcome,
                        validity, projection_digest, record_json
                    ) VALUES(?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        answer_memory.message_id,
                        answer_memory.session_id,
                        answer_memory.report_run_id,
                        answer_memory.terminal_outcome.value,
                        answer_memory.validity.value,
                        answer_memory.projection_digest,
                        answer_memory.model_dump_json(),
                    ),
                )
            if reuse_decision is not None:
                connection.execute(
                    """
                    INSERT INTO conversational_reuse_decisions(
                        message_id, predecessor_message_id, route,
                        decision_digest, record_json
                    ) VALUES(?, ?, ?, ?, ?)
                    """,
                    (
                        message.message_id,
                        reuse_decision.predecessor_message_id,
                        reuse_decision.route.value,
                        reuse_decision.decision_digest,
                        reuse_decision.model_dump_json(),
                    ),
                )
            connection.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                (job.updated_at, message.session_id),
            )
            if terminal_progress is not None:
                progress_cursor = connection.execute(
                    """
                    INSERT INTO job_events(
                        job_id, event_type, state, occurred_at, safe_message,
                        working_context_json
                    ) VALUES(?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job.job_id,
                        question_progress_event_type(terminal_progress),
                        job.state.value,
                        job.updated_at,
                        terminal_progress.safe_message,
                        (
                            terminal_progress.working_context.model_dump_json()
                            if terminal_progress.working_context is not None
                            else None
                        ),
                    ),
                )
                if progress_cursor.lastrowid is None:
                    raise RuntimeError("SQLite did not return a terminal progress event")
                if terminal_progress.working_context is not None:
                    _retain_reviewed_question_progress(connection, progress_cursor.lastrowid)
                _inherit_operational_body_binding(
                    connection,
                    source_kind="job",
                    source_id=job.job_id,
                    target_kind="job_event",
                    target_id=str(progress_cursor.lastrowid),
                    bound_at=job.updated_at,
                )
                _prune_job_events(connection, int(progress_cursor.lastrowid))
            if terminal_application_effect is not None:
                effect_row = connection.execute(
                    "SELECT record_json FROM application_effects WHERE application_effect_id = ?",
                    (terminal_application_effect.application_effect_id,),
                ).fetchone()
                if effect_row is None:
                    raise KeyError(terminal_application_effect.application_effect_id)
                current_effect = ApplicationEffectRecord.model_validate_json(
                    effect_row["record_json"]
                )
                if (
                    current_effect.state != ApplicationEffectState.applying
                    or terminal_application_effect.state != ApplicationEffectState.applied
                    or terminal_application_effect.revision != current_effect.revision + 1
                ):
                    raise StateConflictError("chat application effect changed before finalization")
                immutable_effect_fields = (
                    "application_effect_id",
                    "question_execution_id",
                    "effect_kind",
                    "effect_ordinal",
                    "critical",
                    "payload",
                    "prerequisite_effect_digests",
                    "created_at",
                )
                if any(
                    getattr(current_effect, field) != getattr(terminal_application_effect, field)
                    for field in immutable_effect_fields
                ):
                    raise StateConflictError(
                        "chat application effect identity changed before finalization"
                    )
                execution_row = connection.execute(
                    "SELECT job_id FROM question_executions WHERE question_execution_id = ?",
                    (terminal_application_effect.question_execution_id,),
                ).fetchone()
                if (
                    terminal_application_effect.effect_kind
                    != ApplicationEffectKind.chat_finalization
                    or execution_row is None
                    or str(execution_row["job_id"]) != job.job_id
                ):
                    raise StateConflictError(
                        "chat application effect does not belong to the finalized job"
                    )
                event_rows = connection.execute(
                    "SELECT * FROM application_effect_events "
                    "WHERE application_effect_id = ? ORDER BY sequence",
                    (terminal_application_effect.application_effect_id,),
                ).fetchall()
                events = tuple(
                    ApplicationEffectEvent.model_validate(
                        {
                            "application_effect_id": item["application_effect_id"],
                            "sequence": item["sequence"],
                            "previous_state": item["previous_state"],
                            "next_state": item["next_state"],
                            "occurred_at": item["occurred_at"],
                            "reason_code": item["reason_code"],
                            "previous_event_digest": item["previous_event_digest"],
                            "event_digest": item["event_digest"],
                        }
                    )
                    for item in event_rows
                )
                effect_event = ApplicationEffectEvent.create(
                    application_effect_id=(terminal_application_effect.application_effect_id),
                    sequence=len(events) + 1,
                    previous_state=current_effect.state,
                    next_state=terminal_application_effect.state,
                    occurred_at=terminal_application_effect.updated_at,
                    reason_code="atomic_chat_finalization_committed",
                    previous_event_digest=events[-1].event_digest,
                )
                effect_cursor = connection.execute(
                    "UPDATE application_effects SET state = ?, revision = ?, "
                    "updated_at = ?, record_json = ? "
                    "WHERE application_effect_id = ? AND state = ? AND revision = ?",
                    (
                        terminal_application_effect.state.value,
                        terminal_application_effect.revision,
                        terminal_application_effect.updated_at,
                        terminal_application_effect.model_dump_json(),
                        terminal_application_effect.application_effect_id,
                        current_effect.state.value,
                        current_effect.revision,
                    ),
                )
                if effect_cursor.rowcount != 1:
                    raise StateConflictError("chat application effect changed before finalization")
                connection.execute(
                    "INSERT INTO application_effect_events("
                    "application_effect_id, sequence, previous_state, next_state, "
                    "occurred_at, reason_code, previous_event_digest, event_digest"
                    ") VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        effect_event.application_effect_id,
                        effect_event.sequence,
                        (
                            effect_event.previous_state.value
                            if effect_event.previous_state is not None
                            else None
                        ),
                        effect_event.next_state.value,
                        effect_event.occurred_at,
                        effect_event.reason_code,
                        effect_event.previous_event_digest,
                        effect_event.event_digest,
                    ),
                )
        return job


def _question_execution_state_for_legacy_job(
    job: JobRecord,
) -> DurableQuestionExecutionState:
    if job.state == JobState.completed:
        return DurableQuestionExecutionState.legacy_completed_unreplayable
    if job.state == JobState.terminal_failure:
        return DurableQuestionExecutionState.terminal_failure
    if job.state == JobState.queued and job.attempt_count == 0:
        return DurableQuestionExecutionState.prepared
    return DurableQuestionExecutionState.external_execution_indeterminate


def _question_execution_binding_json(job: JobRecord, message: ChatMessageView) -> str:
    return json.dumps(
        {
            "schema_version": "ragi-question-execution-binding.v1",
            "question_execution_id": make_question_execution_id(
                job.job_id,
                message.message_id,
            ),
            "job_id": job.job_id,
            "message_id": message.message_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _insert_question_execution_binding(
    connection: sqlite3.Connection,
    job: JobRecord,
    message: ChatMessageView,
) -> None:
    if (
        job.kind != JobKind.chat
        or job.message_id != message.message_id
        or message.job.job_id != job.job_id
    ):
        raise ValueError("question-execution binding requires one matching chat submission")
    execution_id = make_question_execution_id(job.job_id, message.message_id)
    state = _question_execution_state_for_legacy_job(job)
    binding_json = _question_execution_binding_json(job, message)
    existing = connection.execute(
        "SELECT * FROM question_executions WHERE job_id = ? OR message_id = ?",
        (job.job_id, message.message_id),
    ).fetchone()
    if existing is not None:
        if (
            str(existing["question_execution_id"]) != execution_id
            or str(existing["job_id"]) != job.job_id
            or str(existing["message_id"]) != message.message_id
            or str(existing["binding_json"]) != binding_json
        ):
            raise RuntimeError("chat submission conflicts with its durable execution binding")
        return
    connection.execute(
        """
        INSERT INTO question_executions(
            question_execution_id, job_id, message_id, state, revision,
            updated_at, binding_json, record_json
        ) VALUES(?, ?, ?, ?, 0, ?, ?, NULL)
        """,
        (
            execution_id,
            job.job_id,
            message.message_id,
            state.value,
            job.updated_at,
            binding_json,
        ),
    )
    if _table_exists(connection, "operational_body_bindings"):
        _inherit_operational_body_binding(
            connection,
            source_kind="chat_message",
            source_id=message.message_id,
            target_kind="question_execution",
            target_id=execution_id,
            bound_at=job.updated_at,
        )


def _seed_legacy_question_execution_bindings(
    connection: sqlite3.Connection,
) -> None:
    chat_job_count = int(
        connection.execute(
            "SELECT count(*) FROM jobs WHERE kind = ?",
            (JobKind.chat.value,),
        ).fetchone()[0]
    )
    rows = connection.execute(
        """
        SELECT jobs.record_json AS job_json,
               chat_messages.record_json AS message_json
        FROM jobs
        JOIN chat_messages
          ON chat_messages.job_id = jobs.job_id
         AND chat_messages.message_id = jobs.message_id
        WHERE jobs.kind = ?
        ORDER BY jobs.job_id
        """,
        (JobKind.chat.value,),
    ).fetchall()
    if len(rows) != chat_job_count:
        raise RuntimeError("legacy chat jobs are not fully bound to chat messages")
    for row in rows:
        job = _decode_persisted_job_record(row["job_json"])
        message = ChatMessageView.model_validate_json(row["message_json"])
        _insert_question_execution_binding(connection, job, message)


def _insert_operational_body_binding(
    connection: sqlite3.Connection,
    *,
    record_kind: str,
    record_id: str,
    binding: KnowledgeBodyBinding | None,
    bound_at: str,
) -> OperationalBodyRecordBinding:
    projection = OperationalBodyRecordBinding(
        record_kind=record_kind,
        record_id=record_id,
        legacy_view_only=binding is None,
        binding=binding,
        bound_at=bound_at,
    )
    existing = connection.execute(
        """
        SELECT record_json FROM operational_body_bindings
        WHERE record_kind = ? AND record_id = ?
        """,
        (record_kind, record_id),
    ).fetchone()
    if existing is not None:
        prior = OperationalBodyRecordBinding.model_validate_json(existing["record_json"])
        if (
            prior.record_kind != projection.record_kind
            or prior.record_id != projection.record_id
            or prior.legacy_view_only != projection.legacy_view_only
            or prior.binding != projection.binding
        ):
            raise RuntimeError("operational record body binding is immutable")
        return prior
    connection.execute(
        """
        INSERT INTO operational_body_bindings(
            record_kind, record_id, legacy_view_only, body_id,
            working_instance_id, active_epoch, bound_at, record_json
        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record_kind,
            record_id,
            int(projection.legacy_view_only),
            binding.body_id if binding is not None else None,
            binding.working_instance_id if binding is not None else None,
            binding.active_epoch if binding is not None else None,
            bound_at,
            projection.model_dump_json(),
        ),
    )
    return projection


def _inherit_operational_body_binding(
    connection: sqlite3.Connection,
    *,
    source_kind: str,
    source_id: str,
    target_kind: str,
    target_id: str,
    bound_at: str,
) -> OperationalBodyRecordBinding:
    row = connection.execute(
        """
        SELECT record_json FROM operational_body_bindings
        WHERE record_kind = ? AND record_id = ?
        """,
        (source_kind, source_id),
    ).fetchone()
    if row is None:
        raise RuntimeError("source operational record has no body binding")
    source = OperationalBodyRecordBinding.model_validate_json(row["record_json"])
    return _insert_operational_body_binding(
        connection,
        record_kind=target_kind,
        record_id=target_id,
        binding=source.binding,
        bound_at=bound_at,
    )


def _seed_legacy_body_bindings(
    connection: sqlite3.Connection,
    *,
    bound_at: str,
) -> None:
    tables = (
        ("uploads", "upload_id", "upload"),
        ("jobs", "job_id", "job"),
        ("job_attempts", "attempt_id", "job_attempt"),
        ("job_events", "event_id", "job_event"),
        ("chat_sessions", "session_id", "chat_session"),
        ("chat_messages", "message_id", "chat_message"),
        ("question_executions", "question_execution_id", "question_execution"),
        ("semantic_invocations", "semantic_invocation_id", "semantic_invocation"),
        ("semantic_budget_reservations", "reservation_id", "semantic_budget_reservation"),
        ("application_effects", "application_effect_id", "application_effect"),
        ("partial_answer_checkpoints", "checkpoint_id", "partial_answer_checkpoint"),
    )
    for table_name, identity_column, record_kind in tables:
        if not _table_exists(connection, table_name):
            continue
        rows = connection.execute(
            f"SELECT {identity_column} FROM {table_name} ORDER BY {identity_column}"
        ).fetchall()
        for row in rows:
            _insert_operational_body_binding(
                connection,
                record_kind=record_kind,
                record_id=str(row[0]),
                binding=None,
                bound_at=bound_at,
            )


def _normalized_body_name(value: str) -> str:
    normalized = " ".join(value.split()).casefold()
    if not normalized:
        raise ValueError("knowledge-body display name must contain visible text")
    return normalized


def _knowledge_body_version_record_json(
    manifest: KnowledgeBodyManifest | VerifiedKnowledgeBodyManifestMetadata,
    *,
    package_relative_path: str,
) -> str:
    """Store presentation metadata, not the manifest's potentially huge file inventory."""

    return KnowledgeBodyVersionProjectionRecord(
        body_id=manifest.body_id,
        version_id=manifest.version_id,
        parent_version_id=manifest.lineage.parent_version_id,
        branch_point_version_id=manifest.lineage.branch_point_version_id,
        display_name=manifest.display_name,
        published_at=manifest.created_at,
        package_relative_path=package_relative_path,
        manifest_digest=manifest.digest,
        document_count=manifest.document_count,
        wiki_entry_count=manifest.wiki_entry_count,
        corpus_generation_id=manifest.corpus_generation_id,
        wiki_generation_id=manifest.wiki_generation_id,
        question_graph_generation_id=manifest.question_graph_generation_id,
        total_bytes=manifest.total_bytes,
    ).model_dump_json()


def _compact_legacy_knowledge_body_version_records(
    connection: sqlite3.Connection,
) -> None:
    """Replace legacy full-manifest projections with compact derived metadata."""

    if not _table_exists(connection, "knowledge_body_versions"):
        return
    rows = connection.execute(
        """
        SELECT
            version_id, body_id, parent_version_id, package_relative_path,
            manifest_digest, published_at,
            json_extract(record_json, '$.lineage.branch_point_version_id') AS branch_id,
            json_extract(record_json, '$.display_name') AS display_name,
            json_extract(record_json, '$.document_count') AS document_count,
            json_extract(record_json, '$.wiki_entry_count') AS wiki_entry_count,
            json_extract(record_json, '$.corpus_generation_id') AS corpus_generation_id,
            json_extract(record_json, '$.wiki_generation_id') AS wiki_generation_id,
            json_extract(record_json, '$.question_graph_generation_id')
                AS question_graph_generation_id,
            json_extract(record_json, '$.total_bytes') AS total_bytes
        FROM knowledge_body_versions
        WHERE json_extract(record_json, '$.schema_version')
            != 'ragi-knowledge-body-version-projection.v1'
        """
    ).fetchall()
    for row in rows:
        record = KnowledgeBodyVersionProjectionRecord(
            body_id=str(row["body_id"]),
            version_id=str(row["version_id"]),
            parent_version_id=(
                str(row["parent_version_id"])
                if row["parent_version_id"] is not None
                else None
            ),
            branch_point_version_id=(
                str(row["branch_id"]) if row["branch_id"] is not None else None
            ),
            display_name=str(row["display_name"]),
            published_at=str(row["published_at"]),
            package_relative_path=str(row["package_relative_path"]),
            manifest_digest=str(row["manifest_digest"]),
            document_count=int(row["document_count"] or 0),
            wiki_entry_count=int(row["wiki_entry_count"] or 0),
            corpus_generation_id=(
                str(row["corpus_generation_id"])
                if row["corpus_generation_id"] is not None
                else None
            ),
            wiki_generation_id=(
                str(row["wiki_generation_id"])
                if row["wiki_generation_id"] is not None
                else None
            ),
            question_graph_generation_id=(
                str(row["question_graph_generation_id"])
                if row["question_graph_generation_id"] is not None
                else None
            ),
            total_bytes=int(row["total_bytes"] or 0),
        )
        connection.execute(
            "UPDATE knowledge_body_versions SET record_json = ? WHERE version_id = ?",
            (record.model_dump_json(), record.version_id),
        )


def _validate_knowledge_body_package_lineage(
    packages: tuple[tuple[Path, KnowledgeBodyManifest], ...],
) -> None:
    """Validate the complete saved-version graph before projecting any row."""

    by_version: dict[str, KnowledgeBodyManifest] = {}
    for _, manifest in packages:
        previous = by_version.setdefault(manifest.version_id, manifest)
        if previous is not manifest:
            raise RuntimeError("saved knowledge-body versions must have unique identities")

    for manifest in by_version.values():
        parent_id = manifest.lineage.parent_version_id
        if parent_id is None:
            continue
        parent = by_version.get(parent_id)
        if parent is None:
            raise RuntimeError("saved knowledge-body version has a missing parent")
        if parent.body_id != manifest.body_id:
            raise RuntimeError("saved knowledge-body parent belongs to another body")

    roots_by_body: dict[str, list[str]] = {}
    for manifest in by_version.values():
        if manifest.lineage.parent_version_id is None:
            roots_by_body.setdefault(manifest.body_id, []).append(manifest.version_id)
    bodies = {manifest.body_id for manifest in by_version.values()}
    if any(len(roots_by_body.get(body_id, ())) != 1 for body_id in bodies):
        raise RuntimeError("each saved knowledge body must have exactly one lineage root")

    for manifest in by_version.values():
        ancestry: set[str] = set()
        cursor = manifest
        while cursor.lineage.parent_version_id is not None:
            if cursor.version_id in ancestry:
                raise RuntimeError("saved knowledge-body lineage contains a cycle")
            ancestry.add(cursor.version_id)
            cursor = by_version[cursor.lineage.parent_version_id]

        branch_id = manifest.lineage.branch_point_version_id
        if branch_id is None:
            continue
        parent_id = manifest.lineage.parent_version_id
        assert parent_id is not None
        parent_ancestry: set[str] = set()
        cursor = by_version[parent_id]
        while True:
            parent_ancestry.add(cursor.version_id)
            ancestor_id = cursor.lineage.parent_version_id
            if ancestor_id is None:
                break
            cursor = by_version[ancestor_id]
        if branch_id not in parent_ancestry:
            raise RuntimeError("saved knowledge-body branch point is not an ancestor of its parent")


def _table_exists(connection: sqlite3.Connection, table_name: str) -> bool:
    return (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
        is not None
    )


def _insert_event(
    connection: sqlite3.Connection,
    record: JobRecord,
    *,
    event_type: str,
    safe_message: str | None = None,
    preparation_progress: JobProgressSnapshot | None = None,
) -> None:
    cursor = connection.execute(
        """
        INSERT INTO job_events(
            job_id, event_type, state, occurred_at, safe_message,
            preparation_progress_json
        ) VALUES(?, ?, ?, ?, ?, ?)
        """,
        (
            record.job_id,
            event_type,
            record.state.value,
            record.updated_at,
            safe_message,
            preparation_progress.model_dump_json() if preparation_progress else None,
        ),
    )
    if cursor.lastrowid is None:
        raise RuntimeError("SQLite did not return a job event identity")
    _inherit_operational_body_binding(
        connection,
        source_kind="job",
        source_id=record.job_id,
        target_kind="job_event",
        target_id=str(cursor.lastrowid),
        bound_at=record.updated_at,
    )
    _prune_job_events(connection, int(cursor.lastrowid))


def _retain_reviewed_question_progress(connection: sqlite3.Connection, event_id: int) -> None:
    connection.execute(
        """
        INSERT OR REPLACE INTO reviewed_question_progress
        SELECT job_id, event_id, event_type, state, occurred_at, safe_message, working_context_json
        FROM job_events WHERE event_id = ?
        """,
        (event_id,),
    )


def _prune_job_events(connection: sqlite3.Connection, latest_event_id: int) -> None:
    if latest_event_id <= 10_000:
        return
    connection.execute(
        """
        DELETE FROM job_events
        WHERE event_id <= ?
          AND NOT (
            event_type = 'cancellation_requested'
            AND EXISTS (
              SELECT 1 FROM jobs
              WHERE jobs.job_id = job_events.job_id
                AND jobs.state NOT IN ('completed', 'terminal_failure')
            )
          )
        """,
        (latest_event_id - 10_000,),
    )


def _job_event_from_row(row: sqlite3.Row) -> JobEvent:
    context_json = (
        str(row["working_context_json"])
        if "working_context_json" in row.keys() and row["working_context_json"]
        else None
    )
    return JobEvent(
        event_id=int(row["event_id"]),
        job_id=str(row["job_id"]),
        event_type=str(row["event_type"]),
        state=JobState(str(row["state"])),
        occurred_at=str(row["occurred_at"]),
        safe_message=(str(row["safe_message"]) if row["safe_message"] else None),
        working_context=_working_context_from_json(context_json),
        preparation_progress=(
            JobProgressSnapshot.model_validate_json(row["preparation_progress_json"])
            if "preparation_progress_json" in row.keys() and row["preparation_progress_json"]
            else None
        ),
    )


def _replace_job_progress(
    connection: sqlite3.Connection,
    job: JobRecord,
    progress: JobProgressSnapshot,
    *,
    terminal: bool,
) -> None:
    if not terminal and job.state != JobState.running:
        raise StateConflictError("progress updates require a running job")
    if progress.job_id != job.job_id or progress.job_kind != job.kind:
        raise StateConflictError("progress identity does not match its job")
    if progress.attempt_number != job.attempt_count:
        raise StateConflictError("progress attempt does not match the active job attempt")
    prior_row = connection.execute(
        "SELECT record_json FROM job_progress WHERE job_id = ?",
        (job.job_id,),
    ).fetchone()
    if prior_row is not None:
        prior = JobProgressSnapshot.model_validate_json(prior_row["record_json"])
        if prior.attempt_number > progress.attempt_number:
            raise StateConflictError("progress attempt cannot regress")
        if prior.attempt_number == progress.attempt_number:
            if progress.revision <= prior.revision:
                raise StateConflictError("progress revision must advance")
            if (
                prior.percent is not None
                and progress.percent is not None
                and progress.percent < prior.percent
            ):
                raise StateConflictError("progress percent cannot regress within an attempt")
    connection.execute(
        """
        INSERT INTO job_progress(job_id, attempt_number, revision, updated_at, record_json)
        VALUES(?, ?, ?, ?, ?)
        ON CONFLICT(job_id) DO UPDATE SET
            attempt_number = excluded.attempt_number,
            revision = excluded.revision,
            updated_at = excluded.updated_at,
            record_json = excluded.record_json
        """,
        (
            progress.job_id,
            progress.attempt_number,
            progress.revision,
            progress.updated_at,
            progress.model_dump_json(),
        ),
    )


def _working_context_from_json(value: str | None) -> QuestionWorkingContext | None:
    if value is None:
        return None
    try:
        return QuestionWorkingContext.model_validate_json(value)
    except ValueError:
        # Optional presentation data must not hide the durable safe activity event.
        return None


def _replace_attempt_from_job(
    connection: sqlite3.Connection,
    record: JobRecord,
) -> None:
    row = connection.execute(
        """
        SELECT record_json FROM job_attempts
        WHERE job_id = ? AND attempt_number = ?
        """,
        (record.job_id, record.attempt_count),
    ).fetchone()
    if row is None:
        raise RuntimeError("job transition has no durable attempt record")
    prior = JobAttemptRecord.model_validate_json(row["record_json"])
    terminal = record.state in {
        JobState.completed,
        JobState.retryable_failure,
        JobState.terminal_failure,
    }
    attempt = JobAttemptRecord.model_validate(
        prior.model_copy(
            update={
                "state": record.state,
                "updated_at": record.updated_at,
                "completed_at": record.updated_at if terminal else None,
                "result_id": record.result_id,
                "error_code": record.error_code,
            }
        ).model_dump()
    )
    connection.execute(
        """
        UPDATE job_attempts SET state = ?, updated_at = ?, record_json = ?
        WHERE attempt_id = ?
        """,
        (
            attempt.state.value,
            attempt.updated_at,
            attempt.model_dump_json(),
            attempt.attempt_id,
        ),
    )


__all__ = [
    "IdempotencyConflictError",
    "IngestionSummaryCounts",
    "OperationalCounts",
    "RagiDatabase",
    "StateConflictError",
]


def _has_active_chat_message(
    connection: sqlite3.Connection, session_id: str, exclude_message_id: str | None = None,
) -> bool:
    return connection.execute(
        """
        SELECT 1 FROM chat_messages JOIN jobs USING (job_id)
        WHERE chat_messages.session_id = ? AND jobs.state IN (?, ?, ?)
          AND (? IS NULL OR chat_messages.message_id != ?)
        LIMIT 1
        """,
        (session_id, JobState.queued.value, JobState.leased.value, JobState.running.value,
         exclude_message_id, exclude_message_id),
    ).fetchone() is not None


def _get_chat_execution_policy(connection: sqlite3.Connection, message_id: str) -> ChatExecutionPolicy | None:
    row = connection.execute(
        "SELECT record_json FROM chat_execution_policies WHERE message_id = ?", (message_id,),
    ).fetchone()
    # The independent source binding survives a lost or substituted policy, even
    # after restarting in ordinary Chat. Check before dispatch and on publication.
    bound = connection.execute(
        "SELECT json_extract(record_json, '$.direct_policy_digest') FROM chat_source_bindings "
        "WHERE message_id = ?", (message_id,),
    ).fetchone()
    expected = bound[0] if bound else None
    if expected is not None and (not row or text_digest(row["record_json"]) != expected):
        raise SelectionChangedError("direct_chat_policy_changed")
    policy = ChatExecutionPolicy.model_validate_json(row["record_json"]) if row else None
    if bool(expected) != bool(policy and policy.direct_answer != "off"):
        raise SelectionChangedError("direct_chat_policy_missing")
    return policy


def _get_chat_source_binding(
    connection: sqlite3.Connection, message_id: str,
) -> ChatSourceBinding | None:
    row = connection.execute(
        "SELECT record_json, record_digest FROM chat_source_bindings WHERE message_id = ?",
        (message_id,),
    ).fetchone()
    if row is None:
        return None
    if text_digest(row["record_json"]) != row["record_digest"]:
        raise ValueError("chat_source_binding_changed")
    binding = ChatSourceBinding.model_validate_json(row["record_json"])
    if binding.message_id != message_id:
        raise ValueError("chat_source_binding_changed")
    return binding


def _ordinary_sources(connection: sqlite3.Connection, message_id: str) -> ChatSourceBinding | None:
    policy = _get_chat_execution_policy(connection, message_id)
    if policy is None or policy.isolated_study:
        return None
    return _get_chat_source_binding(connection, message_id)


def _check_follow_up(
    connection: sqlite3.Connection, message: ChatMessageView, binding: ChatSourceBinding | None,
    guidance: topic_guidance.Binding | None,
) -> None:
    """Recheck under the submission write lock, after idempotent replay and before insertion."""
    reference = message.follow_up_to
    if not reference or not binding or message.expansion_predecessor_message_id is not None:
        raise SelectionChangedError("follow_up_unavailable")
    row = connection.execute(
        "SELECT record_json FROM chat_messages WHERE message_id=? AND session_id=?",
        (reference.message_id, message.session_id),
    ).fetchone()
    if row is None:
        raise SelectionChangedError("follow_up_unavailable")
    parent = ChatMessageView.model_validate_json(row[0])
    original = _ordinary_sources(connection, reference.message_id)
    offer = partial_follow_up.offer_for(parent, original)
    if not original or not offer or offer.reference != reference or parent.session_id != message.session_id:
        raise SelectionChangedError("follow_up_unavailable")
    if (
        original.identity != binding.identity or original.working != binding.working
        or original.single_chat != binding.single_chat
        or original.scope.explicit_selection != binding.scope.explicit_selection
    ):
        raise SelectionChangedError("follow_up_sources_changed")
    if topic_guidance.installed(connection):
        previous = topic_guidance.load(connection, parent.message_id, parent.guidance_binding_digest)
        if previous and (not guidance or previous.revisions != guidance.revisions):
            raise SelectionChangedError("guidance_changed")
    if (
        parent.guidance_fingerprint != message.guidance_fingerprint
        or parent.guidance_skipped != message.guidance_skipped
        or parent.guidance_applied != message.guidance_applied
    ):
        raise SelectionChangedError("guidance_changed")


def _chat_submission_replay(
    connection: sqlite3.Connection, message: ChatMessageView, project_ids: tuple[str, ...] | None,
    requested_effort: ChatEffort,
    selection: ChatSelection | None = None, working_topic_id: str | None = None,
) -> ChatMessageView | None:
    row = connection.execute(
        "SELECT chat_messages.record_json FROM jobs JOIN chat_messages USING (job_id) "
        "WHERE jobs.kind = ? AND jobs.idempotency_key = ?",
        (JobKind.chat.value, message.job.idempotency_key),
    ).fetchone()
    if row is None:
        return None
    existing = ChatMessageView.model_validate_json(row["record_json"])
    binding = _get_chat_source_binding(connection, existing.message_id)
    if binding is None and working_topic_id is not None:
        original = connection.execute(
            "SELECT record_json FROM operational_body_bindings "
            "WHERE record_kind='chat_message' AND record_id=?", (existing.message_id,),
        ).fetchone()
        active = OperationalBodyRecordBinding.model_validate_json(original[0]).binding if original else None
        if existing.project_scope is not None or active is None or active.body_id != working_topic_id:
            raise IdempotencyConflictError("legacy working topic changed")
    if (binding and binding.request_identity != request_identity(selection, working_topic_id)) or (
        selection is not None and binding is None
    ):
        raise IdempotencyConflictError("chat source selection changed")
    original_policy = _get_chat_execution_policy(connection, existing.message_id)
    original_effort = original_policy.requested_effort if original_policy is not None else EffortMode.standard
    scope = existing.project_scope
    saved_selection = {project.project_id for project in scope.projects} if scope and scope.explicit_selection else None
    if (
        existing.session_id != message.session_id
        or existing.interactive_time_budget != message.interactive_time_budget
        or original_effort != requested_effort
        or existing.question != message.question
        or existing.evidence_lane_profile_id != message.evidence_lane_profile_id
        or existing.requested_answer_detail != message.requested_answer_detail
        or existing.follow_up_to != message.follow_up_to
        or existing.expansion_predecessor_message_id != message.expansion_predecessor_message_id
        or saved_selection != (set(project_ids) if project_ids is not None else None)
    ):
        raise IdempotencyConflictError("chat idempotency key was reused for a different question or project selection")
    return existing


def _visible_chat_memory_origins(
    db: sqlite3.Connection, generation_id: str,
) -> dict[str, ChatMessageView]:
    rows = db.execute(
        "SELECT m.record_json FROM chat_memory_publications p "
        "JOIN chat_messages m ON p.message_id=m.message_id "
        "LEFT JOIN chat_session_deletions d ON m.session_id=d.session_id "
        "WHERE d.session_id IS NULL AND p.wiki_generation IS NOT NULL "
        "AND NOT EXISTS (SELECT 1 FROM chat_execution_policies AS policy "
        "WHERE policy.message_id=m.message_id "
        "AND (coalesce(json_extract(policy.record_json,'$.associative_mode'),'off') <> 'off' "
        "OR json_extract(policy.record_json,'$.answer_verification') = 1)) "
        "AND NOT EXISTS (SELECT 1 FROM chat_source_bindings AS b WHERE b.message_id=m.message_id "
        "AND json_extract(b.record_json,'$.direct_policy_digest') IS NOT NULL) "
        "AND json_extract(m.record_json,'$.corpus_generation_id')=?",
        (generation_id,),
    )
    messages = (ChatMessageView.model_validate_json(row["record_json"]) for row in rows)
    return {msg.wiki_revision_id: msg for msg in messages if msg.wiki_revision_id}


def _resolve_chat_project_scope(
    connection: sqlite3.Connection,
    session_id: str,
    project_ids: tuple[str, ...] | None,
    *,
    enabled: bool,
) -> ChatProjectScope | None:
    explicit = project_ids is not None
    if project_ids is None:
        row = connection.execute(
            "SELECT json_extract(record_json, '$.selected_project_ids') FROM chat_sessions WHERE session_id=?",
            (session_id,),
        ).fetchone()
        if row[0] is None:
            return None
        project_ids = tuple(json.loads(row[0]))
    if not project_ids:
        raise ValueError("saved_project_selection_empty")
    if not enabled:
        raise ValueError("saved_project_questions_unavailable")
    return ChatProjectScope(
        projects=_latest_saved_projects(connection, project_ids), explicit_selection=explicit,
    )


def _latest_saved_projects(
    connection: sqlite3.Connection, project_ids: tuple[str, ...],
) -> tuple[SavedProjectVersion, ...]:
    projects = []
    for project_id in dict.fromkeys(project_ids):
        row = connection.execute(
            "SELECT record_json FROM knowledge_body_versions WHERE body_id = ? "
            "ORDER BY published_at DESC, version_id DESC LIMIT 1",
            (project_id,),
        ).fetchone()
        if row is None:
            raise ValueError("saved_project_version_unavailable")
        version = KnowledgeBodyVersionProjectionRecord.model_validate_json(row["record_json"])
        projects.append(SavedProjectVersion(
            project_id=version.body_id,
            title=version.display_name,
            version_id=version.version_id,
            manifest_digest=version.manifest_digest,
            corpus_generation_id=version.corpus_generation_id,
        ))
    return tuple(projects)


def _decode_reviewed_answer(row: sqlite3.Row) -> tuple[ChatMessageView, ReviewedAnswerClaims]:
    message = ChatMessageView.model_validate_json(row["message_json"])
    claims = ReviewedAnswerClaims.model_validate_json(row["claims_json"])
    claims.validate_message_binding(message)
    return message, claims


def _require_visible_session(connection: sqlite3.Connection, session_id: str) -> None:
    if connection.execute(
        """SELECT 1 FROM chat_sessions s WHERE s.session_id=?
        AND NOT EXISTS (SELECT 1 FROM chat_session_deletions d WHERE d.session_id=s.session_id)""",
        (session_id,),
    ).fetchone() is None:
        raise KeyError(session_id)
