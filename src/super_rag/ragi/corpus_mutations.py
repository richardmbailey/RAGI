"""Safe active-corpus withdrawal operations for the local RAGI interface."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

from super_rag.library.store import DocumentLibraryStore
from super_rag.ragi.contracts import CorpusMutationView, JobState
from super_rag.ragi.database import RagiDatabase
from super_rag.wiki.routing_store import QuestionGraphStore
from super_rag.wiki.store import WikiStore


class CorpusMutationBusyError(RuntimeError):
    """Raised when queued or executing work makes corpus withdrawal unsafe."""


class CorpusMutationManager:
    """Coordinates corpus withdrawal with invalidation of dependent live knowledge."""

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
            raise ValueError("corpus mutation store belongs to another library")
        self.store = document_store or DocumentLibraryStore(library_root)
        self.wiki = WikiStore(self.store.wiki_root)
        self.question_graph = QuestionGraphStore(self.store.question_graph_root)
        self.database = database
        self.now = now or (lambda: datetime.now(UTC))
        self.store.initialize()
        self.wiki.initialize()
        self.question_graph.initialize()

    def remove_document(self, document_id: str) -> CorpusMutationView:
        return self._mutate(document_id=document_id, reset=False)

    def reset(self) -> CorpusMutationView:
        return self._mutate(document_id=None, reset=True)

    def _mutate(
        self,
        *,
        document_id: str | None,
        reset: bool,
    ) -> CorpusMutationView:
        actor = "ragi-corpus-reset" if reset else "ragi-document-removal"
        with ExitStack() as locks:
            locks.enter_context(self.store.mutation_lock(actor=actor))
            locks.enter_context(self.wiki.mutation_lock(actor=actor))
            locks.enter_context(self.question_graph.mutation_lock(actor=actor))
            self._require_idle_jobs()

            prior = self.store.active_snapshot()
            if prior is None and not reset:
                assert document_id is not None
                raise KeyError(document_id)
            previous_generation_id = (
                prior.generation.generation_id if prior is not None else None
            )
            if reset:
                removed_ids = tuple(
                    document.document_id for document in prior.documents
                ) if prior is not None else ()
            else:
                assert prior is not None and document_id is not None
                if document_id not in {
                    document.document_id for document in prior.documents
                }:
                    raise KeyError(document_id)
                removed_ids = (document_id,)

            wiki_generation_id = self.wiki.active_generation_id()
            graph_generation_id = self.question_graph.active_generation_id()
            self.question_graph.deactivate(
                expected_active_generation_id=graph_generation_id,
            )
            self.wiki.deactivate(
                expected_active_generation_id=wiki_generation_id,
            )

            if reset:
                self.store.deactivate_snapshot(
                    expected_active_generation_id=previous_generation_id,
                )
                successor = None
            else:
                assert document_id is not None
                successor = self.store.remove_document(
                    document_id,
                    updated_at=self._timestamp(),
                )

        return CorpusMutationView(
            action="corpus_reset" if reset else "document_removed",
            removed_document_ids=removed_ids,
            previous_corpus_generation_id=previous_generation_id,
            active_corpus_generation_id=(
                successor.generation.generation_id if successor is not None else None
            ),
            wiki_cleared=wiki_generation_id is not None,
            question_graph_cleared=graph_generation_id is not None,
        )

    def _require_idle_jobs(self) -> None:
        unsafe_states = {
            JobState.queued,
            JobState.leased,
            JobState.running,
            JobState.retryable_failure,
        }
        if any(job.state in unsafe_states for job in self.database.list_jobs()):
            raise CorpusMutationBusyError(
                "wait for active or retryable ingestion and question jobs to finish"
            )

    def _timestamp(self) -> str:
        return self.now().astimezone(UTC).isoformat().replace("+00:00", "Z")


__all__ = ["CorpusMutationBusyError", "CorpusMutationManager"]
