"""Generation-aware repository statistics for the RAGI interface."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from super_rag.library.store import ActiveCorpusMetadata, DocumentLibraryStore
from super_rag.ragi.contracts import (
    DocumentPage,
    DocumentView,
    IngestionQueueItem,
    JobKind,
    RepositorySummary,
    UnprocessedDocumentPage,
)
from super_rag.ragi.database import RagiDatabase
from super_rag.ragi.knowledge_body import KnowledgeBodyBinding
from super_rag.ragi.recovery import DocumentRecovery, recovery_groups
from super_rag.retrieval.contracts import canonical_json_bytes
from super_rag.wiki.store import WikiStore


class CursorError(ValueError):
    """A pagination cursor is malformed or belongs to another generation."""


class RepositoryReader:
    def __init__(
        self,
        library_root: Path,
        database: RagiDatabase,
        *,
        now: Callable[[], datetime] | None = None,
        document_store: DocumentLibraryStore | None = None,
    ) -> None:
        expected_root = library_root.expanduser().absolute().resolve()
        if document_store is not None and document_store.root != expected_root:
            raise ValueError("repository document store belongs to another library")
        self.store = document_store or DocumentLibraryStore(library_root)
        self.store.initialize()
        self.database = database
        self.database.initialize()
        self.now = now or (lambda: datetime.now(UTC))
        self.wiki = WikiStore(self.store.wiki_root)
        self.wiki.initialize()

    def summary(self, *, active_binding: KnowledgeBodyBinding | None = None) -> RepositorySummary:
        degraded: list[str] = []
        metadata = None
        try:
            metadata = self.store.active_generation_metadata()
        except (OSError, ValueError):
            degraded.append("invalid_active_corpus")

        wiki_generation_id: str | None = None
        entry_count = 0
        claim_count = 0
        try:
            wiki_generation_id = self.wiki.active_generation_id()
            if wiki_generation_id is not None:
                manifest = self.wiki.load_manifest(wiki_generation_id)
                entry_count = len(manifest.entry_revision_ids)
                claim_count = sum(
                    len(self.wiki.load_revision(revision_id).claim_bindings)
                    for revision_id in manifest.entry_revision_ids.values()
                )
        except (OSError, ValueError):
            degraded.append("invalid_active_wiki")

        selected_now = self.now().astimezone(UTC)
        ingestion = self.database.ingestion_summary_counts(
            now=selected_now.isoformat().replace("+00:00", "Z")
        )
        _superseded, unprocessed_count = self._ingestion_document_status(
            metadata, now=selected_now, active_binding=active_binding
        )
        return RepositorySummary(
            document_count=len(metadata.documents) if metadata else 0,
            source_leaf_count=metadata.source_leaf_count if metadata else 0,
            wiki_entry_count=entry_count,
            verified_claim_count=claim_count,
            waiting_ingestion_count=ingestion.waiting,
            processing_ingestion_count=ingestion.processing,
            attention_ingestion_count=unprocessed_count,
            active_corpus_generation_id=(metadata.generation.generation_id if metadata else None),
            active_wiki_generation_id=wiki_generation_id,
            last_corpus_update=metadata.created_at if metadata else None,
            degraded_reasons=tuple(degraded),
        )

    def documents(self, *, limit: int = 50, cursor: str | None = None) -> DocumentPage:
        if limit < 1 or limit > 200:
            raise ValueError("document page limit must be between 1 and 200")
        try:
            metadata = self.store.active_generation_metadata()
        except (OSError, ValueError) as exc:
            raise RuntimeError("active corpus is unavailable") from exc
        if metadata is None:
            if cursor is not None:
                raise CursorError("an empty corpus does not accept a document cursor")
            return DocumentPage(generation_id=None, items=(), next_cursor=None)
        offset = _decode_cursor(cursor, generation_id=metadata.generation.generation_id)
        documents = tuple(sorted(metadata.documents, key=lambda item: item.document_id))
        if offset > len(documents):
            raise CursorError("document cursor offset exceeds the active generation")
        selected = documents[offset : offset + limit]
        items = tuple(
            DocumentView(
                document_id=document.document_id,
                original_name=document.original_name,
                raw_digest=document.raw_digest,
                ingested_at=document.ingested_at,
                source_leaf_count=metadata.source_leaf_count_for(document.document_id),
                corpus_generation_id=metadata.generation.generation_id,
            )
            for document in selected
        )
        next_offset = offset + len(items)
        next_cursor = (
            _encode_cursor(metadata.generation.generation_id, next_offset)
            if next_offset < len(documents)
            else None
        )
        return DocumentPage(
            generation_id=metadata.generation.generation_id,
            items=items,
            next_cursor=next_cursor,
        )

    def ingestion_queue(self, *, limit: int = 200) -> tuple[IngestionQueueItem, ...]:
        if limit < 1 or limit > 1_000:
            raise ValueError("ingestion queue limit must be between 1 and 1000")
        jobs = self.database.list_jobs(kind=JobKind.ingestion, limit=limit)
        acknowledged = self.database.acknowledged_job_ids(tuple(job.job_id for job in jobs))
        try:
            metadata = self.store.active_generation_metadata()
        except (OSError, ValueError):
            metadata = None
        superseded, _unprocessed_count = self._ingestion_document_status(metadata)
        items: list[IngestionQueueItem] = []
        for job in jobs:
            if job.upload_id is None:
                continue
            try:
                upload = self.database.get_upload(job.upload_id)
            except KeyError:
                continue
            reason = None
            if job.result_id is not None:
                try:
                    reason = self.store.read_receipt(job.result_id).reason
                except (OSError, ValueError):
                    pass
            items.append(
                IngestionQueueItem(
                    job=job,
                    upload=upload,
                    acknowledged=job.job_id in acknowledged,
                    superseded_by_active_document=job.job_id in superseded,
                    reason=reason,
                    progress=self.database.running_job_progress(job),
                )
            )
        return tuple(items)

    def unprocessed_documents(
        self, *, limit: int = 50, cursor: str | None = None,
        active_binding: KnowledgeBodyBinding | None = None,
    ) -> UnprocessedDocumentPage:
        if not 1 <= limit <= 200:
            raise ValueError("unprocessed document limit must be between 1 and 200")
        try:
            metadata = self.store.active_generation_metadata()
        except (OSError, ValueError) as exc:
            raise RuntimeError("active corpus is unavailable") from exc
        groups = recovery_groups(self.database, metadata, now=self.now().astimezone(UTC), active_binding=active_binding)
        visible = [group for group in groups if group.visible]
        revision = hashlib.sha256(canonical_json_bytes({
            "generation": metadata.generation.generation_id if metadata else None,
            "body": active_binding.model_dump(mode="json") if active_binding else None,
            "groups": [(group.original.upload_id, group.pending,
                        [(job.job_id, job.state.value, job.updated_at) for job in group.jobs]) for group in visible],
        })).hexdigest()
        offset = _decode_cursor(cursor, generation_id=revision)
        if offset > len(visible):
            raise CursorError("unprocessed document cursor exceeds the list")
        recovery = DocumentRecovery(self.store, self.database)
        items = tuple(recovery.view(group) for group in visible[offset:offset + limit])
        next_offset = offset + len(items)
        return UnprocessedDocumentPage(items=items, total_count=len(visible), next_cursor=(
            _encode_cursor(revision, next_offset) if next_offset < len(visible) else None
        ))

    def _ingestion_document_status(
        self, metadata: ActiveCorpusMetadata | None, *, now: datetime | None = None,
        active_binding: KnowledgeBodyBinding | None = None,
    ) -> tuple[set[str], int]:
        """Project missing originals and their linked attempts without rewriting history."""
        groups = recovery_groups(self.database, metadata, now=(now or self.now()).astimezone(UTC), active_binding=active_binding)
        return ({job.job_id for group in groups if group.resolved for job in group.jobs},
                sum(group.visible for group in groups))


def _encode_cursor(generation_id: str, offset: int) -> str:
    payload = canonical_json_bytes({"generation_id": generation_id, "offset": offset, "version": 1})
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def _decode_cursor(cursor: str | None, *, generation_id: str) -> int:
    if cursor is None:
        return 0
    try:
        padding = "=" * (-len(cursor) % 4)
        payload = json.loads(base64.urlsafe_b64decode(cursor + padding))
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise CursorError("document cursor is malformed") from exc
    if not isinstance(payload, dict) or set(payload) != {"generation_id", "offset", "version"}:
        raise CursorError("document cursor has an unsupported shape")
    if payload["version"] != 1 or not isinstance(payload["offset"], int):
        raise CursorError("document cursor has an unsupported version or offset")
    if payload["offset"] < 0:
        raise CursorError("document cursor offset cannot be negative")
    if payload["generation_id"] != generation_id:
        raise CursorError("document cursor belongs to another corpus generation")
    return payload["offset"]


__all__ = ["CursorError", "RepositoryReader"]
