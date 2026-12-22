"""Persistent exact BM25 postings for authenticated paragraph documents."""

from __future__ import annotations

import fcntl
import hashlib
import math
import os
import sqlite3
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock

from super_rag.retrieval.contracts import canonical_digest
from super_rag.retrieval.local_index import (
    LexicalIndexConfiguration,
    LocalIndexDocument,
    LocalIndexDocumentReceipt,
    LocalIndexDocumentSearchHit,
    LocalIndexKind,
    _tokens,
    _top_hits,
)

PERSISTENT_PARAGRAPH_BM25_IMPLEMENTATION_ID = "super-rag-persistent-paragraph-bm25.v2"
_SCHEMA_VERSION = "2"
_FIELD_TEXT = 0
_FIELD_HEADING = 1
_FIELD_ROUTING = 2
_STORE_LOCKS_GUARD = Lock()
_STORE_LOCKS: dict[Path, Lock] = {}


class _RequiresRebuildError(RuntimeError):
    pass


class PersistentLexicalBuildCancelledError(TimeoutError):
    """Raised after a caller cancels rebuildable lexical preparation."""


@dataclass(frozen=True, slots=True)
class PersistentLexicalStatus:
    generation_id: str
    document_count: int
    index_digest: str


class PersistentLocalIndexDocumentLexicalIndex:
    """Exact BM25 search over an authenticated append-aware SQLite cache."""

    implementation_id = PERSISTENT_PARAGRAPH_BM25_IMPLEMENTATION_ID
    licence_id = "Apache-2.0"

    def __init__(
        self,
        *,
        index_path: Path,
        documents: Mapping[str, LocalIndexDocument],
        configuration: LexicalIndexConfiguration,
        cache_key: str,
        generation_id: str,
        persistence_key: str,
        immutable: bool = False,
    ) -> None:
        if not documents:
            raise ValueError("a persistent local index requires at least one index document")
        if not generation_id.strip():
            raise ValueError("persistent paragraph BM25 generation_id must be non-empty")
        self.index_path = index_path.resolve(strict=True)
        self.documents = documents
        self.configuration = configuration
        self.cache_key = cache_key
        self.generation_id = generation_id
        self.persistence_key = persistence_key
        self._connection_lock = Lock()
        self._connection = sqlite3.connect(
            self.index_path.as_uri() + ("?mode=ro&immutable=1" if immutable else "?mode=ro"),
            uri=True,
            check_same_thread=False,
        )
        self._connection.execute("PRAGMA query_only = ON")
        try:
            self._metadata = self._verify()
        except BaseException:
            self._connection.close()
            raise
        self._document_count = int(self._metadata["document_count"])
        ordered_ids = tuple(
            str(row[0])
            for row in self._connection.execute(
                "SELECT index_document_id FROM documents "
                "WHERE doc_ordinal < ? ORDER BY index_document_id",
                (self._document_count,),
            )
        )
        self.receipt = LocalIndexDocumentReceipt(
            receipt_id=(
                "local-index-document-receipt:"
                + self._metadata["index_digest"].removeprefix("sha256:")[:32]
            ),
            generation_id=generation_id,
            implementation_id=self.implementation_id,
            licence_id=self.licence_id,
            document_count=self._document_count,
            ordered_index_document_ids=ordered_ids,
            index_digest=self._metadata["index_digest"],
        )

    @classmethod
    def status(
        cls,
        *,
        root: Path,
        persistence_key: str,
        cache_key: str,
        generation_id: str,
    ) -> PersistentLexicalStatus | None:
        suffix = hashlib.sha256(persistence_key.encode("utf-8")).hexdigest()
        index_path = root / f"paragraph-bm25-v2-{suffix}.sqlite3"
        if not index_path.exists():
            return None
        try:
            connection = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
            try:
                metadata = dict(connection.execute("SELECT key, value FROM metadata"))
                if (
                    metadata.get("schema_version") != _SCHEMA_VERSION
                    or metadata.get("implementation_id") != cls.implementation_id
                    or metadata.get("persistence_key") != persistence_key
                ):
                    return None
                row = connection.execute(
                    """SELECT generation_id, document_count, index_digest
                       FROM generations WHERE cache_key = ?""",
                    (cache_key,),
                ).fetchone()
            finally:
                connection.close()
        except (OSError, sqlite3.DatabaseError):
            return None
        if row is None or str(row[0]) != generation_id:
            return None
        return PersistentLexicalStatus(
            generation_id=str(row[0]),
            document_count=int(row[1]),
            index_digest=str(row[2]),
        )

    @classmethod
    def open_or_build(
        cls,
        *,
        root: Path,
        documents: Mapping[str, LocalIndexDocument],
        configuration: LexicalIndexConfiguration,
        cache_key: str,
        generation_id: str,
        persistence_key: str | None = None,
        cancellation: Event | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> PersistentLocalIndexDocumentLexicalIndex:
        root.mkdir(parents=True, exist_ok=True)
        effective_persistence_key = persistence_key or canonical_digest(
            {
                "implementation_id": cls.implementation_id,
                "configuration": configuration.model_dump(mode="json"),
            }
        )
        suffix = hashlib.sha256(effective_persistence_key.encode("utf-8")).hexdigest()
        index_path = root / f"paragraph-bm25-v2-{suffix}.sqlite3"
        with _exclusive_store_lock(index_path):
            if index_path.exists():
                try:
                    _update_database(
                        index_path=index_path,
                        documents=documents,
                        configuration=configuration,
                        cache_key=cache_key,
                        generation_id=generation_id,
                        persistence_key=effective_persistence_key,
                        cancellation=cancellation,
                        progress=progress,
                    )
                except (sqlite3.DatabaseError, _RequiresRebuildError):
                    _build_database(
                        index_path=index_path,
                        documents=documents,
                        configuration=configuration,
                        cache_key=cache_key,
                        generation_id=generation_id,
                        persistence_key=effective_persistence_key,
                        cancellation=cancellation,
                        progress=progress,
                    )
            else:
                _build_database(
                    index_path=index_path,
                    documents=documents,
                    configuration=configuration,
                    cache_key=cache_key,
                    generation_id=generation_id,
                    persistence_key=effective_persistence_key,
                    cancellation=cancellation,
                    progress=progress,
                )
        return cls(
            index_path=index_path,
            documents=documents,
            configuration=configuration,
            cache_key=cache_key,
            generation_id=generation_id,
            persistence_key=effective_persistence_key,
        )

    def close(self) -> None:
        with self._connection_lock:
            self._connection.close()

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        allowed_document_ids: frozenset[str] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> tuple[LocalIndexDocumentSearchHit, ...]:
        with self._connection_lock:
            if should_stop is not None:
                self._connection.set_progress_handler(should_stop, 1_000)
            try:
                return self._search(
                    query, top_k=top_k, allowed_document_ids=allowed_document_ids,
                )
            except sqlite3.OperationalError as exc:
                if should_stop is not None and should_stop():
                    raise TimeoutError("persistent index search stopped") from exc
                raise
            finally:
                if should_stop is not None:
                    self._connection.set_progress_handler(None, 0)

    def _search(
        self,
        query: str,
        *,
        top_k: int,
        allowed_document_ids: frozenset[str] | None,
    ) -> tuple[LocalIndexDocumentSearchHit, ...]:
        if top_k < 1:
            raise ValueError("local index top_k must be positive")
        if allowed_document_ids == frozenset():
            return ()
        if allowed_document_ids is not None:
            known = {
                str(row[0])
                for row in self._connection.execute(
                    "SELECT DISTINCT document_id FROM documents WHERE doc_ordinal < ?",
                    (self._document_count,),
                )
            }
            unknown = sorted(allowed_document_ids - known)
            if unknown:
                raise ValueError(
                    "local index-document scope names unknown documents: " f"{unknown}"
                )
        terms = tuple(sorted(set(_tokens(query, mode=self.configuration.tokenization))))
        if not terms:
            return ()
        # Prepare the source restriction once per query. Keep collection-wide
        # statistics even when the caller is searching a subset.
        scope = sorted(allowed_document_ids) if allowed_document_ids is not None else []
        restriction = ""
        if scope:
            restriction = " AND d.document_id IN (" + ",".join("?" for _ in scope) + ")"
        statement = (
            """SELECT p.frequency, d.index_document_id,
                      CASE ? WHEN 0 THEN d.text_length
                             WHEN 1 THEN d.heading_length
                             ELSE d.routing_length END
               FROM postings AS p
               JOIN documents AS d ON d.doc_ordinal = p.doc_ordinal
               WHERE p.field = ? AND p.term = ? AND p.doc_ordinal < ?"""
            + restriction
        )
        scores: dict[str, float] = {}
        count = self._document_count
        k1, b = self.configuration.k1, self.configuration.b
        for field, weight, average_key in (
            (_FIELD_TEXT, self.configuration.text_weight, "average_text_length"),
            (_FIELD_HEADING, self.configuration.heading_weight, "average_heading_length"),
            (_FIELD_ROUTING, self.configuration.routing_weight, "average_routing_length"),
        ):
            if weight == 0:
                continue
            denominator = max(float(self._metadata[average_key]), 1)
            for term in terms:
                rows = self._connection.execute(
                    statement, (field, field, term, count, *scope)
                ).fetchall()
                if not rows:
                    continue
                # The unique posting key gives one row per matching paragraph.
                df = len(rows)
                if scope:
                    df = int(
                        self._connection.execute(
                            "SELECT COUNT(*) FROM postings "
                            "WHERE field = ? AND term = ? AND doc_ordinal < ?",
                            (field, term, count),
                        ).fetchone()[0]
                    )
                factor = weight * math.log(1 + (count - df + 0.5) / (df + 0.5))
                for frequency, identity, length in rows:
                    length_ratio = length / denominator
                    scores[identity] = scores.get(identity, 0.0) + factor * (
                        frequency * (k1 + 1) / (frequency + k1 * (1 - b + b * length_ratio))
                    )
        ranked = _top_hits(
            ((score, identity) for identity, score in scores.items() if score > 0),
            top_k,
        )
        return tuple(
            LocalIndexDocumentSearchHit(
                index_document_id=identity,
                score=round(score, 12),
                rank=rank,
                index_kind=LocalIndexKind.lexical_bm25,
            )
            for rank, (score, identity) in enumerate(ranked, start=1)
        )

    def _verify(self) -> dict[str, str]:
        metadata = dict(self._connection.execute("SELECT key, value FROM metadata"))
        expected = {
            "schema_version": _SCHEMA_VERSION,
            "implementation_id": self.implementation_id,
            "persistence_key": self.persistence_key,
            "configuration_digest": canonical_digest(self.configuration),
        }
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError("persistent paragraph BM25 metadata differs")
        generation_row = self._connection.execute(
            """SELECT generation_id, document_count, average_text_length,
                      average_heading_length, average_routing_length, index_digest
               FROM generations WHERE cache_key = ?""",
            (self.cache_key,),
        ).fetchone()
        if generation_row is None or str(generation_row[0]) != self.generation_id:
            raise ValueError("persistent paragraph BM25 generation differs")
        generation_metadata = {
            "generation_id": str(generation_row[0]),
            "document_count": str(generation_row[1]),
            "average_text_length": str(generation_row[2]),
            "average_heading_length": str(generation_row[3]),
            "average_routing_length": str(generation_row[4]),
            "index_digest": str(generation_row[5]),
        }
        if int(generation_metadata["document_count"]) != len(self.documents):
            raise ValueError("persistent paragraph BM25 document count differs")
        return generation_metadata


def _build_database(
    *,
    index_path: Path,
    documents: Mapping[str, LocalIndexDocument],
    configuration: LexicalIndexConfiguration,
    cache_key: str,
    generation_id: str,
    persistence_key: str,
    cancellation: Event | None,
    progress: Callable[[int, int], None] | None,
) -> None:
    for stale in index_path.parent.glob(f".{index_path.name}.*.partial"):
        if stale.is_file() and not stale.is_symlink():
            stale.unlink()
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{index_path.name}.", suffix=".partial", dir=index_path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(temporary_path)
        connection.execute("PRAGMA page_size = 32768")
        connection.execute("PRAGMA journal_mode = OFF")
        connection.execute("PRAGMA synchronous = OFF")
        _create_schema(connection)
        metadata = {
            "schema_version": _SCHEMA_VERSION,
            "implementation_id": PERSISTENT_PARAGRAPH_BM25_IMPLEMENTATION_ID,
            "persistence_key": persistence_key,
            "configuration_digest": canonical_digest(configuration),
        }
        connection.executemany("INSERT INTO metadata(key, value) VALUES (?, ?)", metadata.items())
        totals, nonempty = _append_documents(
            connection,
            documents=documents.values(),
            configuration=configuration,
            start_ordinal=0,
            totals=[0, 0, 0],
            nonempty=[0, 0, 0],
            cancellation=cancellation,
            progress=progress,
            progress_total=len(documents),
        )
        connection.execute(
            """CREATE UNIQUE INDEX postings_by_term
               ON postings(field, term, doc_ordinal)"""
        )
        _record_generation(
            connection,
            cache_key=cache_key,
            generation_id=generation_id,
            configuration=configuration,
            document_count=len(documents),
            totals=totals,
            nonempty=nonempty,
            descriptor_chain_digest=_descriptor_identity_digest(
                connection,
                document_count=len(documents),
            ),
        )
        connection.commit()
        connection.close()
        connection = None
        with temporary_path.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary_path, index_path)
    finally:
        if connection is not None:
            connection.close()
        temporary_path.unlink(missing_ok=True)


def _update_database(
    *,
    index_path: Path,
    documents: Mapping[str, LocalIndexDocument],
    configuration: LexicalIndexConfiguration,
    cache_key: str,
    generation_id: str,
    persistence_key: str,
    cancellation: Event | None,
    progress: Callable[[int, int], None] | None,
) -> None:
    connection = sqlite3.connect(index_path)
    try:
        metadata = dict(connection.execute("SELECT key, value FROM metadata"))
        expected = {
            "schema_version": _SCHEMA_VERSION,
            "implementation_id": PERSISTENT_PARAGRAPH_BM25_IMPLEMENTATION_ID,
            "persistence_key": persistence_key,
            "configuration_digest": canonical_digest(configuration),
        }
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise _RequiresRebuildError("persistent paragraph BM25 store identity differs")
        incoming_count = len(documents)
        cached = connection.execute(
            "SELECT generation_id, document_count FROM generations WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if cached is not None:
            if (str(cached[0]), int(cached[1])) != (generation_id, incoming_count):
                raise _RequiresRebuildError("persistent paragraph BM25 cache key was rebound")
            return

        existing_ids = {
            str(row[0])
            for row in connection.execute(
                "SELECT index_document_id FROM documents"
            )
        }
        incoming_ids = set(documents)
        if not existing_ids.issubset(incoming_ids):
            raise _RequiresRebuildError("persistent paragraph BM25 successor removed documents")
        if cancellation is not None and cancellation.is_set():
            raise PersistentLexicalBuildCancelledError(
                "persistent paragraph BM25 update was cancelled"
            )
        totals, nonempty = _field_aggregates(connection)
        added = tuple(documents[identity] for identity in documents if identity not in existing_ids)
        connection.execute("BEGIN IMMEDIATE")
        totals, nonempty = _append_documents(
            connection,
            documents=added,
            configuration=configuration,
            start_ordinal=len(existing_ids),
            totals=totals,
            nonempty=nonempty,
            cancellation=cancellation,
            progress=progress,
            progress_total=incoming_count,
        )
        _record_generation(
            connection,
            cache_key=cache_key,
            generation_id=generation_id,
            configuration=configuration,
            document_count=incoming_count,
            totals=totals,
            nonempty=nonempty,
            descriptor_chain_digest=_descriptor_identity_digest(
                connection,
                document_count=incoming_count,
            ),
        )
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
        CREATE TABLE documents (
            doc_ordinal INTEGER PRIMARY KEY,
            index_document_id TEXT NOT NULL UNIQUE,
            document_id TEXT NOT NULL,
            source_generation_id TEXT NOT NULL,
            descriptor_digest TEXT NOT NULL,
            text_length INTEGER NOT NULL,
            heading_length INTEGER NOT NULL,
            routing_length INTEGER NOT NULL
        );
        CREATE INDEX documents_by_source ON documents(document_id);
        CREATE TABLE postings (
            field INTEGER NOT NULL,
            term TEXT NOT NULL,
            doc_ordinal INTEGER NOT NULL,
            frequency INTEGER NOT NULL
        );
        CREATE TABLE generations (
            cache_key TEXT PRIMARY KEY,
            generation_id TEXT NOT NULL,
            document_count INTEGER NOT NULL,
            average_text_length TEXT NOT NULL,
            average_heading_length TEXT NOT NULL,
            average_routing_length TEXT NOT NULL,
            descriptor_chain_digest TEXT NOT NULL,
            index_digest TEXT NOT NULL
        ) WITHOUT ROWID;
        """
    )


def _append_documents(
    connection: sqlite3.Connection,
    *,
    documents: Iterable[LocalIndexDocument],
    configuration: LexicalIndexConfiguration,
    start_ordinal: int,
    totals: list[int],
    nonempty: list[int],
    cancellation: Event | None,
    progress: Callable[[int, int], None] | None,
    progress_total: int,
) -> tuple[list[int], list[int]]:
    document_batch: list[tuple[object, ...]] = []
    posting_batch: list[tuple[int, str, int, int]] = []
    for offset, document in enumerate(documents):
        if cancellation is not None and cancellation.is_set():
            raise PersistentLexicalBuildCancelledError(
                "persistent paragraph BM25 build was cancelled"
            )
        ordinal = start_ordinal + offset
        token_fields = (
            _tokens(document.text, mode=configuration.tokenization),
            _tokens(" ".join(document.heading_path), mode=configuration.tokenization),
            _tokens(" ".join(document.routing_context), mode=configuration.tokenization),
        )
        lengths = tuple(len(tokens) for tokens in token_fields)
        descriptor_digest = _document_descriptor_digest(document)
        document_batch.append(
            (
                ordinal,
                document.index_document_id,
                document.document_id,
                document.generation_id,
                descriptor_digest,
                *lengths,
            )
        )
        for field, tokens in enumerate(token_fields):
            totals[field] += len(tokens)
            nonempty[field] += int(bool(tokens))
            posting_batch.extend(
                (field, term, ordinal, frequency)
                for term, frequency in Counter(tokens).items()
            )
        if len(posting_batch) >= 100_000 or len(document_batch) >= 5_000:
            _flush_document_batches(connection, document_batch, posting_batch)
        _report_progress(progress, ordinal + 1, progress_total)
    _flush_document_batches(connection, document_batch, posting_batch)
    return totals, nonempty


def _flush_document_batches(
    connection: sqlite3.Connection,
    documents: list[tuple[object, ...]],
    postings: list[tuple[int, str, int, int]],
) -> None:
    if documents:
        connection.executemany(
            """INSERT INTO documents(
                   doc_ordinal, index_document_id, document_id, source_generation_id,
                   descriptor_digest, text_length, heading_length, routing_length
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            documents,
        )
        documents.clear()
    if postings:
        connection.executemany(
            "INSERT INTO postings(field, term, doc_ordinal, frequency) VALUES (?, ?, ?, ?)",
            postings,
        )
        postings.clear()


def _report_progress(
    progress: Callable[[int, int], None] | None,
    completed: int,
    total: int,
) -> None:
    if progress is not None and (completed == total or completed % 5_000 == 0):
        progress(completed, total)


def _record_generation(
    connection: sqlite3.Connection,
    *,
    cache_key: str,
    generation_id: str,
    configuration: LexicalIndexConfiguration,
    document_count: int,
    totals: list[int],
    nonempty: list[int],
    descriptor_chain_digest: str,
) -> None:
    averages = (
        totals[0] / document_count,
        totals[1] / nonempty[1] if nonempty[1] else 1.0,
        totals[2] / nonempty[2] if nonempty[2] else 1.0,
    )
    index_digest = canonical_digest(
        {
            "implementation_id": PERSISTENT_PARAGRAPH_BM25_IMPLEMENTATION_ID,
            "cache_key": cache_key,
            "configuration": configuration.model_dump(mode="json"),
            "generation_id": generation_id,
            "document_count": document_count,
            "descriptor_chain_digest": descriptor_chain_digest,
        }
    )
    connection.execute(
        """INSERT INTO generations(
               cache_key, generation_id, document_count, average_text_length,
               average_heading_length, average_routing_length,
               descriptor_chain_digest, index_digest
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            cache_key,
            generation_id,
            document_count,
            *(str(value) for value in averages),
            descriptor_chain_digest,
            index_digest,
        ),
    )


def _field_aggregates(connection: sqlite3.Connection) -> tuple[list[int], list[int]]:
    row = connection.execute(
        """SELECT COALESCE(SUM(text_length), 0), COALESCE(SUM(heading_length), 0),
                  COALESCE(SUM(routing_length), 0),
                  COALESCE(SUM(text_length > 0), 0),
                  COALESCE(SUM(heading_length > 0), 0),
                  COALESCE(SUM(routing_length > 0), 0)
           FROM documents"""
    ).fetchone()
    assert row is not None
    return [int(value) for value in row[:3]], [int(value) for value in row[3:]]


def _descriptor_identity_digest(
    connection: sqlite3.Connection,
    *,
    document_count: int,
) -> str:
    """Bind one generation to its authenticated document descriptors independent of row order."""

    rows = connection.execute(
        """SELECT index_document_id, descriptor_digest
           FROM documents WHERE doc_ordinal < ? ORDER BY index_document_id""",
        (document_count,),
    )
    digest = hashlib.sha256()
    for identity_raw, descriptor_raw in rows:
        digest.update(str(identity_raw).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(descriptor_raw).encode("ascii"))
        digest.update(b"\n")
    return f"sha256:{digest.hexdigest()}"


def _document_descriptor_digest(document: LocalIndexDocument) -> str:
    return canonical_digest(
        {
            "index_document_id": document.index_document_id,
            "source_generation_id": document.generation_id,
            "document_id": document.document_id,
            "content_digest": document.content_digest,
            "heading_path": document.heading_path,
            "routing_context": document.routing_context,
        }
    )


@contextmanager
def _exclusive_store_lock(index_path: Path) -> Iterator[None]:
    with _STORE_LOCKS_GUARD:
        thread_lock = _STORE_LOCKS.setdefault(index_path, Lock())
    lock_path = index_path.with_suffix(index_path.suffix + ".lock")
    with thread_lock, lock_path.open("a+b") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
__all__ = [
    "PERSISTENT_PARAGRAPH_BM25_IMPLEMENTATION_ID",
    "PersistentLexicalBuildCancelledError",
    "PersistentLexicalStatus",
    "PersistentLocalIndexDocumentLexicalIndex",
]
