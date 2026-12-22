"""Validated semantic planning over a fixed, source-bound retrieval pool."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.evidence_recovery import (
    CandidateRequirementAssessment,
    EvidenceRecoveryProposal,
    EvidenceRecoverySelection,
    JointEvidenceSetProposal,
    QueryDecompositionProposal,
    QuerySubqueryProposal,
    RetrievalPoolCandidate,
    RetrievalProfileKind,
    RetrievalQueryPlan,
    candidate_pool_digest,
    canonical_candidate_pool,
    compile_query_decomposition,
    select_joint_evidence_set,
)


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EvidenceCandidateView(_FrozenModel):
    candidate_id: str = Field(min_length=1, max_length=300)
    source_text: str = Field(min_length=1, max_length=100_000)
    content_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    lexical_rank: int = Field(ge=1)

    @model_validator(mode="after")
    def _text_matches_digest(self) -> EvidenceCandidateView:
        if text_digest(self.source_text) != self.content_digest:
            raise ValueError("evidence candidate view text differs from its source digest")
        return self


class SemanticEvidencePlannerOutput(_FrozenModel):
    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    requirement_ids: tuple[str, ...] = Field(min_length=1, max_length=500)
    subqueries: tuple[QuerySubqueryProposal, ...] = Field(default_factory=tuple, max_length=8)
    assessments: tuple[CandidateRequirementAssessment, ...] = Field(
        default_factory=tuple, max_length=10_000
    )
    evidence_sets: tuple[JointEvidenceSetProposal, ...] = Field(
        default_factory=tuple, max_length=1_000
    )
    proposer_version: str = Field(min_length=1, max_length=200)


class SemanticEvidenceSetProposer(Protocol):
    def propose(
        self,
        *,
        query: str,
        candidates: tuple[EvidenceCandidateView, ...],
    ) -> SemanticEvidencePlannerOutput: ...


class QueryPlanBoundEvidenceSetProposer(Protocol):
    def propose_with_query_plan(
        self,
        *,
        query: str,
        query_plan: RetrievalQueryPlan,
        candidates: tuple[EvidenceCandidateView, ...],
    ) -> SemanticEvidencePlannerOutput: ...


class ValidatedSemanticEvidencePlanner:
    """Run a semantic proposer once, then enforce query and source closure."""

    def __init__(self, proposer: SemanticEvidenceSetProposer) -> None:
        self.proposer = proposer

    @property
    def semantic_call_count(self) -> int:
        value = getattr(self.proposer, "call_count", 0)
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    def diagnostics_since(self, call_count: int) -> tuple[dict[str, object], ...]:
        if call_count < 0:
            raise ValueError("semantic planner call count cannot be negative")
        value = getattr(self.proposer, "call_diagnostics", ())
        if not isinstance(value, (tuple, list)):
            return ()
        return tuple(dict(item) for item in value[call_count:] if isinstance(item, dict))

    def select(
        self,
        *,
        query: str,
        candidates: tuple[RetrievalPoolCandidate, ...],
        source_text_by_candidate_id: dict[str, str],
        final_evidence_depth: int,
        protected_lexical_count: int,
    ) -> EvidenceRecoverySelection:
        pool, output = self._propose(
            query=query,
            candidates=candidates,
            source_text_by_candidate_id=source_text_by_candidate_id,
        )
        query_plan = _query_plan(query, output)
        return self._select_output(
            query_plan=query_plan,
            pool=pool,
            output=output,
            final_evidence_depth=final_evidence_depth,
            protected_lexical_count=protected_lexical_count,
            profile=RetrievalProfileKind.joint_evidence,
        )

    def plan(
        self,
        *,
        query: str,
        candidates: tuple[RetrievalPoolCandidate, ...],
        source_text_by_candidate_id: dict[str, str],
    ) -> RetrievalQueryPlan:
        """Produce a source-grounded query plan before executing its subquery lanes."""

        _pool, output = self._propose(
            query=query,
            candidates=candidates,
            source_text_by_candidate_id=source_text_by_candidate_id,
        )
        return _query_plan(query, output)

    def select_with_query_plan(
        self,
        *,
        query: str,
        query_plan: RetrievalQueryPlan,
        candidates: tuple[RetrievalPoolCandidate, ...],
        source_text_by_candidate_id: dict[str, str],
        final_evidence_depth: int,
        protected_lexical_count: int,
    ) -> EvidenceRecoverySelection:
        """Assess an expanded pool without allowing the second call to rewrite the query plan."""

        pool, views = self._views(
            query=query,
            candidates=candidates,
            source_text_by_candidate_id=source_text_by_candidate_id,
        )
        if hasattr(self.proposer, "propose_with_query_plan"):
            bound = self.proposer
            output = bound.propose_with_query_plan(
                query=query,
                query_plan=query_plan,
                candidates=views,
            )
            if output.query_digest != text_digest(query):
                raise ValueError("semantic evidence output is bound to another query")
        else:
            output = self.proposer.propose(query=query, candidates=views)
        if _query_plan(query, output) != query_plan:
            raise ValueError("expanded-pool evidence proposal changed the frozen query plan")
        return self._select_output(
            query_plan=query_plan,
            pool=pool,
            output=output,
            final_evidence_depth=final_evidence_depth,
            protected_lexical_count=protected_lexical_count,
            profile=RetrievalProfileKind.decomposed_joint_evidence,
        )

    def _propose(
        self,
        *,
        query: str,
        candidates: tuple[RetrievalPoolCandidate, ...],
        source_text_by_candidate_id: dict[str, str],
    ) -> tuple[tuple[RetrievalPoolCandidate, ...], SemanticEvidencePlannerOutput]:
        pool, views = self._views(
            query=query,
            candidates=candidates,
            source_text_by_candidate_id=source_text_by_candidate_id,
        )
        output = self.proposer.propose(query=query, candidates=views)
        if output.query_digest != text_digest(query):
            raise ValueError("semantic evidence output is bound to another query")
        return pool, output

    def _views(
        self,
        *,
        query: str,
        candidates: tuple[RetrievalPoolCandidate, ...],
        source_text_by_candidate_id: dict[str, str],
    ) -> tuple[tuple[RetrievalPoolCandidate, ...], tuple[EvidenceCandidateView, ...]]:
        del query
        pool = canonical_candidate_pool(candidates)
        if set(source_text_by_candidate_id) != {item.candidate_id for item in pool}:
            raise ValueError("semantic planner source text must cover the canonical pool")
        views = tuple(
            EvidenceCandidateView(
                candidate_id=item.candidate_id,
                source_text=source_text_by_candidate_id[item.candidate_id],
                content_digest=item.content_digest,
                lexical_rank=item.lexical_rank,
            )
            for item in pool
        )
        return pool, views

    def _select_output(
        self,
        *,
        query_plan: RetrievalQueryPlan,
        pool: tuple[RetrievalPoolCandidate, ...],
        output: SemanticEvidencePlannerOutput,
        final_evidence_depth: int,
        protected_lexical_count: int,
        profile: RetrievalProfileKind,
    ) -> EvidenceRecoverySelection:
        proposal = EvidenceRecoveryProposal(
            query_digest=output.query_digest,
            query_plan_id=query_plan.plan_id,
            candidate_pool_digest=candidate_pool_digest(pool),
            assessments=output.assessments,
            evidence_sets=output.evidence_sets,
            proposer_version=output.proposer_version,
        )
        return select_joint_evidence_set(
            query_plan=query_plan,
            candidates=pool,
            proposal=proposal,
            final_evidence_depth=final_evidence_depth,
            protected_lexical_count=protected_lexical_count,
            profile=profile,
        )


def _query_plan(
    query: str, output: SemanticEvidencePlannerOutput
) -> RetrievalQueryPlan:
    decomposition = QueryDecompositionProposal(
        query_digest=output.query_digest,
        requirement_ids=output.requirement_ids,
        subqueries=output.subqueries,
        proposer_version=output.proposer_version,
    )
    return compile_query_decomposition(query=query, proposal=decomposition)


__all__ = [
    "EvidenceCandidateView",
    "QueryPlanBoundEvidenceSetProposer",
    "SemanticEvidencePlannerOutput",
    "SemanticEvidenceSetProposer",
    "ValidatedSemanticEvidencePlanner",
]
