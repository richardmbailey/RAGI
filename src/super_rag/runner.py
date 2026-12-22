"""Public entry points for the authoritative deterministic RAG runner."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

from pydantic import BaseModel, ConfigDict

from super_rag.contracts import (
    CANONICAL_SCHEMA_VERSION,
    CanonicalRun,
    GenerationRef,
    SourceLeafRef,
    canonical_digest,
)
from super_rag.retrieval.admission import SourcePolicyRecord
from super_rag.retrieval.answer_pipeline import (
    BoundedAnswerRepairer,
    ReaderVariant,
    SemanticAnswerReviewer,
    SemanticRequirementGrounder,
)
from super_rag.retrieval.contracts import ExtractionAssurance, text_digest
from super_rag.retrieval.post_draft_engine import PostDraftVerificationEngine
from super_rag.retrieval.representations import RepresentationArtifact
from super_rag.retrieval.sufficiency import SemanticSufficiencyAssessor
from super_rag.runtime.executor import (
    AuthenticatedTemporalConflictAudit,
    AuthenticatedTemporalConflictPolicy,
    CancellationToken,
    DeterministicRequestRunner,
    DeterministicRunResult,
    RequirementMaterialityRegistration,
    RunnerRequest,
    RunnerRoute,
    RunnerStages,
    RuntimeRetrievalProvider,
)
from super_rag.runtime.protocols import (
    AdmissionGate,
    AnswerAuditor,
    AnswerPlanner,
    AnswerWriter,
    ClaimBuilder,
    ClaimVerifier,
    ContextCompiler,
    CorpusRetriever,
    CoverageAssessor,
    DisclosureGate,
    Planner,
    RequestValidator,
    RuntimeStageContext,
    RuntimeStageResult,
    SufficiencyAssessor,
    WikiRetriever,
)
from super_rag.runtime.state import RunnerCheckpoint, RunnerEvent


@dataclass(frozen=True)
class RetrievalObservation:
    provider_name: str
    source_leaves: tuple[SourceLeafRef, ...]
    answer_text: str
    diagnostics: dict[str, Any] = field(default_factory=dict)
    returned_text_by_evidence_id: dict[str, str] = field(default_factory=dict)
    source_policy_records: tuple[SourcePolicyRecord, ...] = ()
    retrieval_context: tuple[RepresentationArtifact, ...] = ()
    candidate_source_leaf_ids: tuple[str, ...] = ()
    candidate_representation_id_by_source_leaf_id: dict[str, str] = field(
        default_factory=dict
    )


class RetrievalProvider(Protocol):
    name: str

    def retrieve(
        self,
        query: str,
        *,
        generation: GenerationRef,
    ) -> RetrievalObservation: ...


class RagRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canonical_run: CanonicalRun
    admitted_evidence_ids: list[str]
    provider_name: str
    provider_diagnostics: dict[str, Any]
    trace_attributes: dict[str, Any]
    events: tuple[RunnerEvent, ...] = ()
    checkpoints: tuple[RunnerCheckpoint, ...] = ()

    @property
    def temporal_conflict_audit(self) -> AuthenticatedTemporalConflictAudit | None:
        payload = self.provider_diagnostics.get("authenticated_temporal_conflict_audit")
        if payload is None:
            return None
        return AuthenticatedTemporalConflictAudit.model_validate(payload)


class CallbackRetrievalProvider:
    """Expose a typed callback through the retrieval-provider protocol."""

    def __init__(
        self,
        *,
        provider_name: str,
        retrieve: Callable[[str, GenerationRef], RetrievalObservation],
    ) -> None:
        self.name = provider_name
        self._retrieve = retrieve

    def retrieve(
        self,
        query: str,
        *,
        generation: GenerationRef,
    ) -> RetrievalObservation:
        observation = self._retrieve(query, generation)
        if observation.provider_name != self.name:
            raise ValueError("provider observation identity differs from the invoked provider")
        return observation


class SyntheticRagProvider:
    """No-fee deterministic provider for the reference walking skeleton."""

    name = "synthetic-local"

    def retrieve(
        self,
        query: str,
        *,
        generation: GenerationRef,
    ) -> RetrievalObservation:
        del query
        citation = "[Synthetic Super-RAG source, section 1]"
        source_text = "The synthetic definition exists only to verify the Super-RAG pipeline."
        leaf = SourceLeafRef(
            evidence_id="source-leaf:synthetic-1",
            generation_id=generation.generation_id,
            document_id="document:synthetic-1",
            leaf_id="leaf:synthetic-1",
            citation_label=citation,
            content_digest=text_digest(source_text),
            extraction_assurance=ExtractionAssurance.verified,
            element_ids=["element:synthetic-1"],
            region_ids=["region:synthetic-1"],
        )
        return RetrievalObservation(
            provider_name=self.name,
            source_leaves=(leaf,),
            answer_text=f"{source_text} {citation}",
            diagnostics={"kind": "synthetic_local_reference"},
            returned_text_by_evidence_id={leaf.evidence_id: source_text},
            source_policy_records=(
                SourcePolicyRecord(
                    evidence_id=leaf.evidence_id,
                    generation_id=leaf.generation_id,
                    document_id=leaf.document_id,
                    content_digest=leaf.content_digest,
                ),
            ),
        )


def run_rag(
    *,
    request_id: str,
    user_query: str,
    generation: GenerationRef,
    provider: RetrievalProvider,
    cancelled: bool = False,
    temporal_conflict_policy: AuthenticatedTemporalConflictPolicy | None = None,
    semantic_sufficiency_assessor: SemanticSufficiencyAssessor | None = None,
    semantic_answer_reviewer: SemanticAnswerReviewer | None = None,
    answer_repairer: BoundedAnswerRepairer | None = None,
    reader_variant: ReaderVariant = ReaderVariant.legacy,
    semantic_requirement_grounder: SemanticRequirementGrounder | None = None,
    post_draft_verification_engine: PostDraftVerificationEngine | None = None,
) -> RagRunResult:
    """Execute one request through the shared runner."""

    runtime_provider = cast(RuntimeRetrievalProvider, provider)
    executed = DeterministicRequestRunner(
        providers=(runtime_provider,),
        semantic_sufficiency_assessor=semantic_sufficiency_assessor,
        semantic_answer_reviewer=semantic_answer_reviewer,
        answer_repairer=answer_repairer,
        reader_variant=reader_variant,
        semantic_requirement_grounder=semantic_requirement_grounder,
        post_draft_verification_engine=post_draft_verification_engine,
    ).run(
        RunnerRequest(
            request_id=request_id,
            user_query=user_query,
            generation=generation,
            cancellation=CancellationToken(cancelled),
            temporal_conflict_policy=(
                temporal_conflict_policy or AuthenticatedTemporalConflictPolicy()
            ),
        )
    )
    if executed.canonical_run is None:
        raise RuntimeError("the RAG route did not produce a canonical run")
    provider_name = provider.name
    successful = executed.provider_diagnostics.get("successful_providers")
    if isinstance(successful, list) and successful:
        provider_name = str(successful[0])
    provider_diagnostics = executed.provider_diagnostics
    provider_map = provider_diagnostics.get("providers")
    if (
        "authenticated_temporal_conflict_audit" not in provider_diagnostics
        and isinstance(provider_map, dict)
        and len(provider_map) == 1
    ):
        selected = provider_map.get(provider_name)
        if isinstance(selected, dict):
            provider_diagnostics = selected
    return _legacy_result(
        executed=executed,
        provider_name=provider_name,
        provider_diagnostics=provider_diagnostics,
    )


def _legacy_result(
    *,
    executed: DeterministicRunResult,
    provider_name: str,
    provider_diagnostics: dict[str, Any],
) -> RagRunResult:
    run = executed.canonical_run
    assert run is not None
    event_root = canonical_digest([event.model_dump(mode="json") for event in executed.events])
    return RagRunResult(
        canonical_run=run,
        admitted_evidence_ids=run.evidence.source_evidence_ids,
        provider_name=provider_name,
        provider_diagnostics=provider_diagnostics,
        events=executed.events,
        checkpoints=executed.checkpoints,
        trace_attributes={
            "canonical_schema_version": CANONICAL_SCHEMA_VERSION,
            "canonical_request_digest": canonical_digest(run.request),
            "canonical_plan_digest": canonical_digest(run.plan),
            "canonical_evidence_digest": canonical_digest(run.evidence),
            "canonical_outcome_digest": canonical_digest(run.outcome),
            "canonical_run_digest": canonical_digest(run),
            "runner_event_stream_digest": event_root,
            "generation_id": run.request.generation.generation_id,
            "provider": provider_name,
            "route": run.request.route.value,
            "terminal_outcome": run.outcome.kind.value,
            "admitted_evidence_ids": run.evidence.source_evidence_ids,
        },
    )


__all__ = [
    "AdmissionGate",
    "AnswerAuditor",
    "AnswerPlanner",
    "AnswerWriter",
    "AuthenticatedTemporalConflictAudit",
    "AuthenticatedTemporalConflictPolicy",
    "CallbackRetrievalProvider",
    "CancellationToken",
    "ClaimBuilder",
    "ClaimVerifier",
    "ContextCompiler",
    "CorpusRetriever",
    "CoverageAssessor",
    "DeterministicRequestRunner",
    "DeterministicRunResult",
    "DisclosureGate",
    "Planner",
    "RagRunResult",
    "RequestValidator",
    "RequirementMaterialityRegistration",
    "RetrievalObservation",
    "RetrievalProvider",
    "RunnerRequest",
    "RunnerRoute",
    "RunnerStages",
    "RuntimeStageContext",
    "RuntimeStageResult",
    "SufficiencyAssessor",
    "SyntheticRagProvider",
    "WikiRetriever",
    "run_rag",
]
