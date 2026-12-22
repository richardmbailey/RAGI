"""Framework-neutral single-operation services for CLI and RAGI callers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from super_rag.ingestion.preparation import PdfPreparationPolicy
from super_rag.ingestion.progress import DocumentPreparationUpdate
from super_rag.library.contracts import InboxRunReport, QuestionRunReport, QuestionSpec
from super_rag.library.workflow import (
    DocumentLibraryApplication,
    DurableApplicationEffectRunner,
)
from super_rag.ragi.conversation import (
    ConversationContextSelection,
    SemanticConversationResolver,
    ValidatedConversationResolution,
)
from super_rag.retrieval.admission import (
    DocumentLineageBasis,
    SourceAuthority,
    SourceAuthorityBasis,
    TemporalMetadataBasis,
)
from super_rag.retrieval.contracts import canonical_digest
from super_rag.runtime.executor import CancellationToken
from super_rag.runtime.progress import QuestionProgressCallback
from super_rag.semantic.contracts import SemanticTaskKind
from super_rag.semantic.profiles import build_semantic_pipeline_session
from super_rag.semantic.runtime import DurableSemanticAttemptRunner


@dataclass(frozen=True)
class DurableSemanticApplicationIdentity:
    application_profile_id: str
    application_profile_digest: str
    semantic_profile_id: str
    semantic_profile_digest: str
    disclosure_authority_digest: str


class DocumentLibraryServices:
    def __init__(self, application: DocumentLibraryApplication) -> None:
        self.application = application

    def ingest_document(
        self,
        source: Path,
        *,
        run_id: str,
        original_name: str | None = None,
        source_authority: SourceAuthority = SourceAuthority.secondary,
        authority_basis: SourceAuthorityBasis = SourceAuthorityBasis.local_unassessed,
        published_at: datetime | None = None,
        publication_time_basis: TemporalMetadataBasis | None = None,
        effective_from: datetime | None = None,
        effective_until: datetime | None = None,
        effective_time_basis: TemporalMetadataBasis | None = None,
        source_series_id: str | None = None,
        replaces_document_id: str | None = None,
        lineage_basis: DocumentLineageBasis | None = None,
        declared_language: str | None = None,
        preparation: PdfPreparationPolicy | None = None,
        cancel_requested: Callable[[], bool] | None = None,
        progress: Callable[[DocumentPreparationUpdate], None] | None = None,
    ) -> InboxRunReport:
        return self.application.process_document(
            source,
            run_id=run_id,
            original_name=original_name,
            source_authority=source_authority,
            authority_basis=authority_basis,
            published_at=published_at,
            publication_time_basis=publication_time_basis,
            effective_from=effective_from,
            effective_until=effective_until,
            effective_time_basis=effective_time_basis,
            source_series_id=source_series_id,
            replaces_document_id=replaces_document_id,
            lineage_basis=lineage_basis,
            declared_language=declared_language,
            preparation=preparation,
            cancel_requested=cancel_requested,
            progress=progress,
        )

    def answer_question(
        self,
        question: QuestionSpec,
        *,
        session_id: str,
        run_id: str,
        progress: QuestionProgressCallback | None = None,
        cancellation: CancellationToken | None = None,
    ) -> QuestionRunReport:
        return self.application.run_question(
            question,
            session_id=session_id,
            run_id=run_id,
            progress=progress,
            cancellation=cancellation,
        )

    def conversation_resolution_enabled(self) -> bool:
        profile = self.application.semantic_pipeline_profile
        return profile is not None and (
            SemanticTaskKind.conversation_resolution in profile.enabled_tasks
        )

    def resolve_conversation(
        self,
        *,
        request_id: str,
        raw_question: str,
        context: ConversationContextSelection,
        cancellation: CancellationToken,
        durable_attempt_runner: DurableSemanticAttemptRunner | None = None,
    ) -> ValidatedConversationResolution:
        profile = self.application.semantic_pipeline_profile
        if profile is None or not self.conversation_resolution_enabled():
            raise RuntimeError("conversation resolution is unavailable in this profile")
        semantic_session = build_semantic_pipeline_session(
            profile,
            codex_client_admission_policy=self.application.codex_client_admission_policy,
            provider_governor=self.application.semantic_provider_governor,
            disclosure_authority=self.application.semantic_disclosure_authority,
            durable_attempt_runner=durable_attempt_runner,
        )
        return SemanticConversationResolver(
            semantic_session.runtime,
            cancellation=cancellation.event,
        ).resolve(
            request_id=request_id,
            raw_question=raw_question,
            context=context,
        )

    def durable_semantic_identity(self) -> DurableSemanticApplicationIdentity | None:
        profile = self.application.semantic_pipeline_profile
        authority = self.application.semantic_disclosure_authority
        if profile is None or authority is None or self.application.integrated_profile is None:
            return None
        integrated = self.application.integrated_profile
        return DurableSemanticApplicationIdentity(
            application_profile_id=(
                self.application.application_runtime_profile_id
                or integrated.profile_id
            ),
            application_profile_digest=(
                self.application.application_runtime_profile_digest
                or integrated.profile_digest
            ),
            semantic_profile_id=profile.profile_id,
            semantic_profile_digest=profile.profile_digest,
            disclosure_authority_digest=canonical_digest(
                authority.model_dump(mode="json")
            ),
        )

    def answer_question_durable(
        self,
        question: QuestionSpec,
        *,
        session_id: str,
        run_id: str,
        durable_attempt_runner: DurableSemanticAttemptRunner,
        durable_publication_runner: DurableApplicationEffectRunner,
        progress: QuestionProgressCallback | None = None,
        cancellation: CancellationToken | None = None,
    ) -> QuestionRunReport:
        return self.application.run_question(
            question,
            session_id=session_id,
            run_id=run_id,
            progress=progress,
            cancellation=cancellation,
            durable_attempt_runner=durable_attempt_runner,
            durable_publication_runner=durable_publication_runner,
        )


__all__ = ["DocumentLibraryServices", "DurableSemanticApplicationIdentity"]
