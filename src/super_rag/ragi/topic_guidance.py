"""Per-library guidance. Revisions never enter document manifests or evidence."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import canonical_digest

if TYPE_CHECKING:
    from fastapi import FastAPI

    from super_rag.ragi.database import RagiDatabase

Section = Literal["scope", "distinctions", "evidence", "considerations", "other"]


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    expected_revision: int = Field(ge=0)
    enabled: bool
    sections: dict[Section, str]

    @model_validator(mode="after")
    def normalize(self) -> Edit:
        self.sections = {
            k: v.replace("\r\n", "\n").replace("\r", "\n").strip()
            for k, v in self.sections.items()
            if v.strip()
        }
        if sum(map(len, self.sections.values())) > 4000 or any(
            "\x00" in v for v in self.sections.values()
        ):
            raise ValueError("Invalid guidance or more than 4000 characters")
        self.enabled = self.enabled and bool(self.sections)
        return self


class Revision(Edit):
    version: Literal[1] = 1
    body_id: str
    revision: int
    created: str

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


_SCHEMA = {
    "topic_guidance": """CREATE TABLE topic_guidance(
        body_id TEXT NOT NULL,
        revision INTEGER NOT NULL, record TEXT NOT NULL, digest TEXT NOT NULL,
        PRIMARY KEY(body_id, revision))""",
    "guidance_heads": """CREATE TABLE guidance_heads(
        body_id TEXT PRIMARY KEY, revision INTEGER NOT NULL,
        FOREIGN KEY(body_id, revision) REFERENCES topic_guidance(body_id, revision))""",
    "guidance_bindings": """CREATE TABLE guidance_bindings(
        message_id TEXT PRIMARY KEY REFERENCES chat_messages(message_id),
        record TEXT NOT NULL, digest TEXT NOT NULL)""",
}


def installed(conn: sqlite3.Connection) -> bool:
    return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE name='guidance_heads'").fetchone())


def initialize(db: RagiDatabase, enabled: bool) -> bool:
    with db.connect() as conn:

        def validate() -> bool:
            rows = dict(
                conn.execute(
                    "SELECT name,sql FROM sqlite_master WHERE name IN (?,?,?)", tuple(_SCHEMA)
                )
            )
            marker = conn.execute(
                "SELECT feature_version FROM storage_features WHERE feature_name='topic_guidance'"
            ).fetchone()
            if not rows and not marker:
                return False
            if rows != _SCHEMA or not marker or marker[0] != 1:
                raise ValueError("Incomplete or incompatible guidance schema")
            return True

        if validate():
            return True
        if not enabled:
            return False
        db._backup_before_change(
            conn, filename=f"before-guidance-{uuid4().hex}.sqlite3", reuse_existing=False
        )
        conn.execute("BEGIN IMMEDIATE")
        if not validate():
            for sql in _SCHEMA.values():
                conn.execute(sql)
            conn.execute(
                "INSERT INTO storage_features VALUES ('topic_guidance',1,?)",
                (datetime.now(UTC).isoformat(),),
            )
        return validate()


class DamagedGuidanceError(ValueError):
    """An existing Topic's guidance cannot be authenticated."""

    def __init__(self) -> None:
        super().__init__("guidance_record_damaged")


def read(conn: sqlite3.Connection, key: str, revision: int | None = None) -> Revision:
    if not conn.execute("SELECT 1 FROM knowledge_body_versions WHERE body_id=?", (key,)).fetchone():
        raise KeyError(key)
    if revision is None:
        head = conn.execute(
            "SELECT revision FROM guidance_heads WHERE body_id=?", (key,)
        ).fetchone()
        latest = conn.execute(
            "SELECT max(revision) FROM topic_guidance WHERE body_id=?", (key,)
        ).fetchone()[0]
        if (head[0] if head else None) != latest:
            raise DamagedGuidanceError()
        if head is None:
            return Revision(
                body_id=key, revision=0, expected_revision=0, enabled=False, sections={}, created=""
            )
        revision = head[0]
    row = conn.execute(
        "SELECT record,digest FROM topic_guidance WHERE body_id=? AND revision=?", (key, revision)
    ).fetchone()
    if not row:
        raise KeyError(key)
    try:
        item = Revision.model_validate_json(row[0])
    except ValueError as exc:
        # Do not put private record contents from a validation error in an API response.
        raise DamagedGuidanceError() from exc
    if (item.body_id, item.revision, item.digest) != (key, revision, row[1]):
        raise DamagedGuidanceError()
    return item


def install(app: FastAPI, db: RagiDatabase) -> None:
    from fastapi import HTTPException

    path = "/api/v1/topics/{body_id}/guidance"

    def lookup(conn: sqlite3.Connection, key: str, revision: int | None = None) -> Revision:
        try:
            return read(conn, key, revision)
        except KeyError as exc:
            raise HTTPException(404, "guidance_missing") from exc
        except ValueError as exc:
            raise HTTPException(503, "guidance_record_damaged") from exc

    @app.get(path + "/history")
    def guidance_history(body_id: str) -> list[dict[str, object]]:
        with db.connect() as conn:
            conn.execute("BEGIN")
            lookup(conn, body_id)
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT revision,json_extract(record,'$.created') AS created FROM topic_guidance WHERE body_id=? ORDER BY revision DESC",
                    (body_id,),
                )
            ]

    @app.get(path)
    @app.get(path + "/{revision}", operation_id="get_guidance_revision")
    def get_guidance(body_id: str, revision: int | None = None) -> Revision:
        with db.connect() as conn:
            conn.execute("BEGIN")
            return lookup(conn, body_id, revision)

    @app.put(path)
    def update_guidance(body_id: str, edit: Edit) -> Revision:
        with db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            old = lookup(conn, body_id)
            if edit.expected_revision != old.revision:
                raise HTTPException(409, "guidance_changed")
            if (edit.sections, edit.enabled) == (old.sections, old.enabled):
                return old
            item = Revision(
                **edit.model_dump(),
                body_id=body_id,
                revision=old.revision + 1,
                created=datetime.now(UTC).isoformat(),
            )
            conn.execute(
                "INSERT INTO topic_guidance VALUES (?,?,?,?)",
                (body_id, item.revision, item.model_dump_json(), item.digest),
            )
            conn.execute(
                "INSERT OR REPLACE INTO guidance_heads VALUES (?,?)", (body_id, item.revision)
            )
            return item


class Binding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    policy: Literal["guidance.v1"] = "guidance.v1"
    message_id: str
    revisions: dict[str, int]
    digests: dict[str, str]
    skip: bool
    acknowledged: bool

    @property
    def fingerprint(self) -> str | None:
        return (
            canonical_digest([self.policy, sorted(self.digests.items())]) if self.digests else None
        )

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


def load(conn: sqlite3.Connection, message_id: str, digest: str | None) -> Binding | None:
    row = conn.execute(
        "SELECT record,digest FROM guidance_bindings WHERE message_id=?", (message_id,)
    ).fetchone()
    if not row:
        if digest:
            raise ValueError("guidance_binding_missing")
        return None
    bound = Binding.model_validate_json(row[0])
    if bound.message_id != message_id or row[1] != digest or digest != bound.digest:
        raise ValueError("guidance_binding_changed")
    return bound


def resolve(conn: sqlite3.Connection, bound: Binding) -> tuple[Revision, ...]:
    try:
        items = tuple(read(conn, k, bound.revisions[k]) for k in sorted(bound.digests))
    except KeyError as exc:
        raise ValueError("guidance_revision_missing") from exc
    if any(not item.enabled or item.digest != bound.digests[item.body_id] for item in items):
        raise ValueError("guidance_record_damaged")
    return items


def bind(
    conn: sqlite3.Connection,
    message_id: str,
    ids: set[str],
    *,
    expected: dict[str, int] | None,
    skip: bool,
    available: bool,
    expand: str | None,
) -> Binding | None:
    from super_rag.ragi.chat_sources import SelectionChangedError

    if not installed(conn):
        if expected:
            raise SelectionChangedError("guidance_unavailable")
        return None
    if expand:
        row = conn.execute(
            "SELECT json_extract(record_json,'$.guidance_binding_digest') FROM chat_messages WHERE message_id=?",
            (expand,),
        ).fetchone()
        prior = load(conn, expand, row[0])
        if prior is None:
            return None
        if set(prior.revisions) != ids or skip:
            raise SelectionChangedError("guidance_changed")
        if prior.digests and not available:
            raise SelectionChangedError("guidance_paused")
        resolve(conn, prior)
        return prior.model_copy(update={"message_id": message_id})
    items = [read(conn, key) for key in sorted(ids)]
    current = {item.body_id: item.revision for item in items}
    active = [item for item in items if item.enabled and not skip]
    if (expected is not None and current != expected) or (active and expected is None):
        raise SelectionChangedError("guidance_changed")
    if active and not available:
        raise SelectionChangedError("guidance_paused")
    if sum(len(v) for item in active for v in item.sections.values()) > 8000:
        raise SelectionChangedError("guidance_too_long")
    if not ids:
        return None
    return Binding(
        message_id=message_id,
        revisions=current,
        skip=skip,
        acknowledged=expected is not None,
        digests={item.body_id: item.digest for item in active},
    )
