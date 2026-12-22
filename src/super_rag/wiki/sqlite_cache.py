"""Disposable SQLite search cache derived from an authenticated wiki generation."""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from super_rag.retrieval.contracts import canonical_digest
from super_rag.wiki.store import WikiStore

SQLITE_WIKI_SCHEMA_VERSION = 1


class SQLiteCacheReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    wiki_generation_id: str = Field(min_length=1, max_length=300)
    wiki_manifest_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    schema_version: int = SQLITE_WIKI_SCHEMA_VERSION
    entry_count: int = Field(ge=0)
    posting_count: int = Field(ge=0)
    graph_edge_count: int = Field(ge=0)
    cache_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class SQLiteWikiCache:
    def __init__(self, path: Path) -> None:
        self.path = path.absolute()
        if self.path.exists() and self.path.is_symlink():
            raise ValueError("wiki SQLite cache cannot be a symbolic link")

    def rebuild(self, *, store: WikiStore, wiki_generation_id: str) -> SQLiteCacheReceipt:
        manifest = store.load_manifest(wiki_generation_id)
        store.validate_generation(wiki_generation_id)
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        if temporary.exists():
            temporary.unlink()
        temporary.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(temporary)
        try:
            connection.executescript(
                """
                PRAGMA journal_mode=DELETE;
                PRAGMA synchronous=FULL;
                CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE entries (
                    entry_id TEXT PRIMARY KEY,
                    revision_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    answer_text TEXT NOT NULL,
                    tenant_scope TEXT NOT NULL
                );
                CREATE TABLE postings (
                    term TEXT NOT NULL,
                    entry_id TEXT NOT NULL,
                    PRIMARY KEY (term, entry_id),
                    FOREIGN KEY (entry_id) REFERENCES entries(entry_id)
                );
                CREATE TABLE graph_edges (
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    edge_type TEXT NOT NULL,
                    PRIMARY KEY (source_id, target_id, edge_type)
                );
                """
            )
            connection.execute(
                "INSERT INTO metadata VALUES (?, ?)",
                ("schema_version", str(SQLITE_WIKI_SCHEMA_VERSION)),
            )
            connection.execute(
                "INSERT INTO metadata VALUES (?, ?)",
                ("wiki_generation_id", wiki_generation_id),
            )
            connection.execute(
                "INSERT INTO metadata VALUES (?, ?)",
                ("wiki_manifest_digest", canonical_digest(manifest)),
            )
            posting_count = 0
            graph_edge_count = 0
            for entry_id, revision_id in sorted(manifest.entry_revision_ids.items()):
                revision = store.load_revision(revision_id)
                connection.execute(
                    "INSERT INTO entries VALUES (?, ?, ?, ?, ?)",
                    (
                        entry_id,
                        revision_id,
                        revision.title,
                        revision.answer_text,
                        revision.tenant_scope,
                    ),
                )
                terms = sorted(
                    set(_terms(" ".join((revision.title, revision.normalized_query, revision.answer_text))))
                )
                connection.executemany(
                    "INSERT INTO postings VALUES (?, ?)",
                    ((term, entry_id) for term in terms),
                )
                posting_count += len(terms)
                for claim in revision.claim_bindings:
                    connection.execute(
                        "INSERT OR IGNORE INTO graph_edges VALUES (?, ?, ?)",
                        (revision_id, claim.claim_id, "contains_claim"),
                    )
                    graph_edge_count += 1
                    for leaf_id in claim.source_leaf_ids:
                        connection.execute(
                            "INSERT OR IGNORE INTO graph_edges VALUES (?, ?, ?)",
                            (claim.claim_id, leaf_id, "supported_by"),
                        )
                        graph_edge_count += 1
            posting_count = int(connection.execute("SELECT COUNT(*) FROM postings").fetchone()[0])
            graph_edge_count = int(
                connection.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0]
            )
            cache_payload = {
                "wiki_generation_id": wiki_generation_id,
                "manifest_digest": canonical_digest(manifest),
                "entries": len(manifest.entry_revision_ids),
                "postings": posting_count,
                "graph_edges": graph_edge_count,
                "rows_digest": _rows_digest(connection),
            }
            receipt = SQLiteCacheReceipt(
                wiki_generation_id=wiki_generation_id,
                wiki_manifest_digest=canonical_digest(manifest),
                entry_count=len(manifest.entry_revision_ids),
                posting_count=posting_count,
                graph_edge_count=graph_edge_count,
                cache_digest=canonical_digest(cache_payload),
            )
            connection.execute(
                "INSERT INTO metadata VALUES (?, ?)",
                ("cache_digest", receipt.cache_digest),
            )
            connection.commit()
        finally:
            connection.close()
        os.replace(temporary, self.path)
        self.validate(store=store)
        return receipt

    def validate(self, *, store: WikiStore) -> SQLiteCacheReceipt:
        if not self.path.is_file() or self.path.is_symlink():
            raise ValueError("wiki SQLite cache is missing or unsafe")
        connection = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        try:
            metadata = dict(connection.execute("SELECT key, value FROM metadata"))
            if int(metadata.get("schema_version", -1)) != SQLITE_WIKI_SCHEMA_VERSION:
                raise ValueError("wiki SQLite cache schema version is unsupported")
            generation_id = metadata["wiki_generation_id"]
            manifest = store.load_manifest(generation_id)
            manifest_digest = canonical_digest(manifest)
            if metadata.get("wiki_manifest_digest") != manifest_digest:
                raise ValueError("wiki SQLite cache targets another manifest")
            entry_count = int(connection.execute("SELECT COUNT(*) FROM entries").fetchone()[0])
            posting_count = int(connection.execute("SELECT COUNT(*) FROM postings").fetchone()[0])
            graph_edge_count = int(
                connection.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0]
            )
            cache_digest = canonical_digest(
                {
                    "wiki_generation_id": generation_id,
                    "manifest_digest": manifest_digest,
                    "entries": entry_count,
                    "postings": posting_count,
                    "graph_edges": graph_edge_count,
                    "rows_digest": _rows_digest(connection),
                }
            )
            if metadata.get("cache_digest") != cache_digest:
                raise ValueError("wiki SQLite cache counts or graph have drifted")
            return SQLiteCacheReceipt(
                wiki_generation_id=generation_id,
                wiki_manifest_digest=manifest_digest,
                entry_count=entry_count,
                posting_count=posting_count,
                graph_edge_count=graph_edge_count,
                cache_digest=cache_digest,
            )
        finally:
            connection.close()

    def search(
        self,
        query: str,
        *,
        tenant_scope: str,
        limit: int = 10,
    ) -> tuple[tuple[str, int], ...]:
        terms = sorted(set(_terms(query)))
        if not terms:
            return ()
        placeholders = ",".join("?" for _ in terms)
        connection = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        try:
            rows = connection.execute(
                f"""
                SELECT p.entry_id, COUNT(*) AS score
                FROM postings p
                JOIN entries e ON e.entry_id = p.entry_id
                WHERE p.term IN ({placeholders}) AND e.tenant_scope = ?
                GROUP BY p.entry_id
                ORDER BY score DESC, p.entry_id ASC
                LIMIT ?
                """,
                (*terms, tenant_scope, limit),
            ).fetchall()
            return tuple((str(entry_id), int(score)) for entry_id, score in rows)
        finally:
            connection.close()


def _terms(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[\w'-]+", text.casefold()))


def _rows_digest(connection: sqlite3.Connection) -> str:
    return canonical_digest(
        {
            "entries": list(
                connection.execute(
                    "SELECT entry_id, revision_id, title, answer_text, tenant_scope "
                    "FROM entries ORDER BY entry_id"
                )
            ),
            "postings": list(
                connection.execute("SELECT term, entry_id FROM postings ORDER BY term, entry_id")
            ),
            "graph_edges": list(
                connection.execute(
                    "SELECT source_id, target_id, edge_type FROM graph_edges "
                    "ORDER BY source_id, target_id, edge_type"
                )
            ),
        }
    )


__all__ = [
    "SQLITE_WIKI_SCHEMA_VERSION",
    "SQLiteCacheReceipt",
    "SQLiteWikiCache",
]
