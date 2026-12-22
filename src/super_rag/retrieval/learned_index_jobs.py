"""Durable job subjects and handlers for learned-index maintenance."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Event
from typing import Protocol
from uuid import uuid4

from super_rag.ragi.contracts import (
    IndexingOutcome,
    JobKind,
    JobRecord,
    JobState,
    PreparationProgressUpdate,
)
from super_rag.ragi.database import RagiDatabase


@dataclass(frozen=True, slots=True)
class LearnedIndexJobResult:
    result_id: str
    outcome: IndexingOutcome

    def __post_init__(self) -> None:
        if not self.result_id:
            raise ValueError("learned-index job result requires an identity")


PreparationProgressCallback = Callable[[PreparationProgressUpdate], None]

LearnedIndexJobHandler = Callable[
    [JobRecord, Event, PreparationProgressCallback], LearnedIndexJobResult
]


class DerivedArtifactJobResult(Protocol):
    @property
    def result_id(self) -> str: ...

    @property
    def outcome(self) -> IndexingOutcome: ...


DerivedArtifactJobHandler = Callable[..., DerivedArtifactJobResult]


class LearnedIndexJobQueue:
    """Submit index work into the application's existing durable jobs table."""

    def __init__(
        self,
        database: RagiDatabase,
        *,
        now: Callable[[], datetime] | None = None,
        identity: Callable[[], str] | None = None,
    ) -> None:
        self.database = database
        self.now = now or (lambda: datetime.now(UTC))
        self.identity = identity or (lambda: uuid4().hex)

    def submit(
        self,
        *,
        kind: JobKind,
        generation_id: str,
        component_profile_digest: str,
        idempotency_key: str,
    ) -> JobRecord:
        if kind not in {
            JobKind.paragraph_lexical_index,
            JobKind.dense_index,
            JobKind.internal_reference_projection,
        }:
            raise ValueError("learned-index queue accepts only index job kinds")
        stamp = self.now().astimezone(UTC).isoformat().replace("+00:00", "Z")
        return self.database.create_or_replay_active_index_job(
            JobRecord(
                job_id=f"job:{kind.value}:{self.identity()}",
                kind=kind,
                state=JobState.queued,
                created_at=stamp,
                updated_at=stamp,
                attempt_count=0,
                generation_id=generation_id,
                component_profile_digest=component_profile_digest,
                idempotency_key=idempotency_key,
            )
        )


__all__ = [
    "DerivedArtifactJobHandler",
    "DerivedArtifactJobResult",
    "LearnedIndexJobHandler",
    "LearnedIndexJobQueue",
    "LearnedIndexJobResult",
    "PreparationProgressCallback",
]
