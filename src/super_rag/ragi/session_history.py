"""Compact local history reads, separate from answer and source hydration."""

from __future__ import annotations

import base64
import json
import sqlite3
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from super_rag.ragi.contracts import ChatSessionPage, ChatSessionSummary
from super_rag.ragi.knowledge_body import KnowledgeBodyBinding, OperationalBodyRecordBinding
from super_rag.retrieval.contracts import text_digest


class SessionHistoryCursorError(ValueError):
    """A history cursor is malformed or no longer names a page boundary."""


class SessionHistoryChangedError(RuntimeError):
    """Activity or the active topic changed; start the list again."""


class _HistoryCursor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal["chat-history.v1"] = "chat-history.v1"
    revision: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    updated_at: str = Field(min_length=1, max_length=100)
    session_id: str = Field(min_length=1, max_length=300)


_VISIBLE = """
    NOT EXISTS (SELECT 1 FROM chat_session_deletions d WHERE d.session_id=s.session_id)
    AND EXISTS (SELECT 1 FROM chat_messages m WHERE m.session_id=s.session_id)
"""


def read_session_page(
    connection: sqlite3.Connection,
    *,
    active_binding: KnowledgeBodyBinding | None,
    limit: int,
    cursor: str | None,
) -> ChatSessionPage:
    """Read one SQLite snapshot, using an indexed page and constant-size revision."""
    if limit < 1 or limit > 200:
        raise ValueError("chat session limit must be between 1 and 200")
    current_body = active_binding.body_id if active_binding is not None else None
    current_instance = active_binding.working_instance_id if active_binding is not None else None
    revision = text_digest(
        json.dumps(
            [
                connection.execute(
                    "SELECT revision FROM chat_history_state WHERE singleton=1"
                ).fetchone()[0],
                current_body,
                current_instance,
            ]
        )
    )
    boundary = None
    if cursor is not None:
        try:
            if not cursor or len(cursor) > 2_000:
                raise ValueError("cursor length")
            boundary = _HistoryCursor.model_validate_json(
                base64.b64decode(cursor, altchars=b"-_", validate=True)
            )
        except ValueError as exc:
            raise SessionHistoryCursorError("invalid chat history cursor") from exc
        if boundary.revision != revision:
            raise SessionHistoryChangedError("chat history changed; restart pagination")
        if (
            connection.execute(
                f"SELECT 1 FROM chat_sessions s WHERE {_VISIBLE} AND s.session_id=? AND s.updated_at=?",
                (boundary.session_id, boundary.updated_at),
            ).fetchone()
            is None
        ):
            raise SessionHistoryCursorError("invalid chat history cursor boundary")
    parameters: list[str | int] = []
    after = ""
    if boundary is not None:
        after = "AND (s.updated_at < ? OR (s.updated_at = ? AND s.session_id < ?))"
        parameters.extend([boundary.updated_at, boundary.updated_at, boundary.session_id])
    parameters.append(limit + 1)
    rows = connection.execute(
        f"""SELECT s.session_id, s.updated_at,
            json_extract(s.record_json, '$.created_at') AS created_at,
            (SELECT json_extract(m.record_json, '$.question') FROM chat_messages m
             WHERE m.session_id=s.session_id
             ORDER BY COALESCE(m.created_at, m.updated_at), m.message_id LIMIT 1) AS question,
            b.record_json AS binding_json, k.display_name AS body_label
        FROM chat_sessions s
        LEFT JOIN operational_body_bindings b
            ON b.record_kind='chat_session' AND b.record_id=s.session_id
        LEFT JOIN knowledge_bodies k ON k.body_id=b.body_id
        WHERE {_VISIBLE} {after}
        ORDER BY s.updated_at DESC, s.session_id DESC LIMIT ?""",
        parameters,
    ).fetchall()
    items = []
    for row in rows[:limit]:
        binding = (
            OperationalBodyRecordBinding.model_validate_json(row["binding_json"]).binding
            if row["binding_json"] is not None
            else None
        )
        active = (
            binding is not None
            and current_body is not None
            and binding.body_id == current_body
            and binding.working_instance_id == current_instance
        )
        title = " ".join(row["question"].split()) or "Untitled chat"
        if len(title) > 120:
            title = title[:117] + "..."
        items.append(
            ChatSessionSummary(
                session_id=row["session_id"],
                title=title,
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                originating_body_id=binding.body_id if binding is not None else None,
                originating_working_instance_id=binding.working_instance_id
                if binding is not None
                else None,
                originating_body_label=(row["body_label"] or binding.body_id)
                if binding is not None
                else "Historical body (identity unavailable)",
                active=active,
                read_only=not active,
            )
        )
    next_cursor = None
    if len(rows) > limit:
        last = rows[limit - 1]
        next_cursor = base64.urlsafe_b64encode(
            _HistoryCursor(
                revision=revision,
                session_id=last["session_id"],
                updated_at=last["updated_at"],
            )
            .model_dump_json()
            .encode()
        ).decode()
    return ChatSessionPage(items=tuple(items), next_cursor=next_cursor)
