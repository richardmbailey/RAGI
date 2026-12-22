"""Verified-answer shortcut and live question-to-source routing coordination."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from threading import Lock
from typing import Any, Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field

from super_rag.retrieval.answer_pipeline import (
    BoundedAnswerRepairer,
    DisclosureDecisionRecord,
    DisclosureStatus,
    DisclosureTracker,
    ReaderVariant,
    SemanticAnswerReviewer,
    SemanticRequirementGrounder,
)
from super_rag.retrieval.contracts import (
    CanonicalTerminalStatus,
    GenerationRef,
    TerminalOutcome,
    TerminalOutcomeKind,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.evidence_recovery import RetrievalQueryPlan
from super_rag.retrieval.internal_reference_contracts import ReferenceTraversalPolicy
from super_rag.retrieval.learned_retrieval_contracts import FusedRetrievalHit
from super_rag.retrieval.passage_search import PASSAGE_LIMIT
from super_rag.retrieval.query_planning import pinned_request_scope_digest
from super_rag.retrieval.referenced_figure_trace import (
    ReferencedFigureLifecycleTraceSink,
)
from super_rag.retrieval.semantic_answer_slice import (
    SemanticAnswerSlice,
    SemanticVerticalAnswer,
)
from super_rag.retrieval.structural_context import StructuralContextRecoveryPolicy
from super_rag.retrieval.sufficiency import FollowUpProposer, SemanticSufficiencyAssessor
from super_rag.runner import RetrievalObservation
from super_rag.runtime.executor import (
    DeterministicRequestRunner,
    DeterministicRunResult,
    ReferencedFigureDispatcher,
    RunnerRequest,
    RunnerStages,
    RuntimeRetrievalProvider,
    SemanticReferenceResolverProtocol,
)
from super_rag.runtime.progress import (
    QuestionProgressCallback,
    QuestionProgressStage,
    QuestionProgressStatus,
    report_question_progress,
)
from super_rag.runtime.providers import ProviderExecutionError, RetrievalObservationLike
from super_rag.semantic.contracts import SemanticWikiQueryRelationship
from super_rag.wiki import connection_ranking
from super_rag.wiki.admission import (
    LEGACY_DEVELOPMENT_LOGICAL_BODY_ID,
    linked_release_verified,
    normalize_query,
)
from super_rag.wiki.contracts import (
    AnswerSemanticsCompatibilityIdentity,
    AnswerSemanticsCompatibilityReason,
    ExactMemoryAudit,
    WikiReuseDecision,
    WikiReuseOutcome,
    WikiRevision,
    WikiRevisionStatus,
    current_answer_semantics_compatibility,
    wiki_revision_id_for_payload,
)
from super_rag.wiki.contribution import (
    AnswerMemoryBindingRejection,
    AnswerMemoryEvidenceOrigin,
    EvidenceContributionLineage,
    EvidenceImmediateOrigin,
    EvidenceRootOrigin,
    WikiCandidateContribution,
    WikiContributionObservation,
)
from super_rag.wiki.retrieval import (
    CurrentSourceState,
    WikiSearchResult,
    WikiSemanticCandidateSelector,
    audit_exact_memory_revision,
    decide_reuse,
    find_source_identity_matches,
    search_wiki,
)
from super_rag.wiki.routing import (
    ranked_question_traversal_result,
    resolved_traversal_states,
    select_question_seed_candidates,
    select_question_seeds,
    traverse_question_graph,
)
from super_rag.wiki.routing_contracts import (
    COMPATIBILITY_EVIDENCE_LANES,
    PRODUCTION_ANSWER_MEMORY_LANE_POLICY,
    QUESTION_ROUTING_POLICY_VERSION,
    AnswerMemoryLanePolicy,
    EvidenceLaneProfile,
    MemoryMutationMode,
    QuestionRoutingSnapshot,
    QuestionTraversalResult,
    RoutingSafetyScope,
    SemanticSeedMode,
    UtilitySeedMode,
    current_routing_safety_scope,
)
from super_rag.wiki.routing_store import QuestionGraphStore
from super_rag.wiki.saved_context import keep_required_companions, retain_saved_context
from super_rag.wiki.semantic import (
    WikiQueryRelationshipAssessment,
    WikiQueryRelationshipClassifier,
)
from super_rag.wiki.specialisation import (
    AuthenticatedGraphSeedUtilityProvider,
    RelevanceFirstSeedRankingPolicy,
    SeedRankingResult,
    resolve_ranked_seed_nodes,
)
from super_rag.wiki.store import WikiStore


class CurrentSourceResolver(Protocol):
    def resolve(
        self,
        *,
        generation: GenerationRef,
        tenant_scope: str,
        allowed_access_scope: frozenset[str],
    ) -> dict[str, CurrentSourceState]: ...


class CallableSourceResolver:
    def __init__(
        self,
        callback: Callable[
            [GenerationRef, str, frozenset[str]],
            dict[str, CurrentSourceState],
        ],
    ) -> None:
        self._callback = callback

    def resolve(
        self,
        *,
        generation: GenerationRef,
        tenant_scope: str,
        allowed_access_scope: frozenset[str],
    ) -> dict[str, CurrentSourceState]:
        return self._callback(generation, tenant_scope, allowed_access_scope)


class WikiMemoryRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run: DeterministicRunResult
    released_outcome: TerminalOutcome
    effective_disclosure: DisclosureDecisionRecord | None = None
    wiki_reuse_decisions: tuple[WikiReuseDecision, ...]
    wiki_lane_used: bool
    full_corpus_search_avoided: bool
    selected_revision: WikiRevision | None = None
    evidence_lane_profile: EvidenceLaneProfile
    request_constraints_digest: str
    pinned_graph_generation_id: str | None = None
    graph_traversal: QuestionTraversalResult | None = None
    candidate_lanes_ran: tuple[str, ...] = ()
    exact_memory_shortcut_used: bool = False
    exact_memory_audit: ExactMemoryAudit | None = None
    answer_memory_searched: bool = False
    graph_mutation_allowed: bool = False
    answer_memory_mutation_allowed: bool = False
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    wiki_contribution: WikiContributionObservation | None = None
    answer_semantics_compatibility: AnswerSemanticsCompatibilityIdentity | None = None
    routing_safety_scope: RoutingSafetyScope | None = None

    def released_memory_limitations(self, outcome: TerminalOutcome) -> tuple[str, ...]:
        """Keep qualifications with the answer whose sources passed the release audit."""
        revision = self.selected_revision
        audit = self.exact_memory_audit
        if (
            revision is None
            or audit is None
            or not audit.passed
            or audit.revision_id != revision.revision_id
            or outcome.kind != TerminalOutcomeKind.completed
            or outcome.diagnostics.get("revision_id") != revision.revision_id
            or outcome.answer_text != revision.answer_text
        ):
            return ()
        return tuple(revision.limitations)


def _exact_release_stop(request: RunnerRequest, outcome: TerminalOutcome) -> TerminalOutcome | None:
    """An exact source audit can establish completeness only while the run remains eligible."""
    if request.cancellation.cancelled:
        expired = request.cancellation.deadline_expired
        return TerminalOutcome(
            request_id=request.request_id,
            generation_id=request.generation.generation_id,
            kind=TerminalOutcomeKind.timeout if expired else TerminalOutcomeKind.cancelled,
            status=CanonicalTerminalStatus.unavailable if expired else CanonicalTerminalStatus.refused,
            user_message=(
                "Time ran out while checking the earlier answer."
                if expired else "The question was cancelled while checking the earlier answer."
            ),
            diagnostics={"cause": "verified_answer_memory_check_interrupted"},
            retryable=expired,
        )
    # The provisional legacy reader may lack a complete interpretation of
    # an otherwise verified answer. It cannot waive a failed runtime check.
    if outcome.kind not in (
        TerminalOutcomeKind.completed, TerminalOutcomeKind.partial_answer,
        TerminalOutcomeKind.insufficient_evidence,
    ):
        return outcome
    return None


class _ExactAnswerProvider:
    def __init__(
        self,
        *,
        revision: WikiRevision,
        source_states: dict[str, CurrentSourceState],
        current_evidence_ids: tuple[str, ...],
    ) -> None:
        self.revision = revision
        self.source_states = source_states
        self.current_evidence_ids = current_evidence_ids
        self.name = (
            f"exact-answer-memory-{revision.revision_id.removeprefix('wiki-revision:')[:24]}"
        )

    def retrieve(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
        del query
        expected_ids = sorted(set(self.current_evidence_ids))
        states = [self.source_states[leaf_id] for leaf_id in expected_ids]
        wrong_generation = [
            state.source_leaf.evidence_id
            for state in states
            if state.source_leaf.generation_id != generation.generation_id
        ]
        if wrong_generation:
            raise ValueError(
                f"answer-memory source rehydration returned another generation: {wrong_generation}"
            )
        return RetrievalObservation(
            provider_name=self.name,
            source_leaves=tuple(state.source_leaf for state in states),
            answer_text=self.revision.answer_text,
            diagnostics={
                "lane": "strict_exact_verified_answer_memory",
                "revision_id": self.revision.revision_id,
                "source_rehydrated": True,
            },
            returned_text_by_evidence_id={
                state.source_leaf.evidence_id: state.source_text for state in states
            },
            source_policy_records=tuple(state.source_policy for state in states),
        )


class _AnswerMemoryLaneResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    states: tuple[CurrentSourceState, ...] = ()
    origins: tuple[AnswerMemoryEvidenceOrigin, ...] = ()
    candidate_revision_ids: tuple[str, ...] = ()
    candidate_evidence_ids: tuple[str, ...] = ()
    rejections: tuple[AnswerMemoryBindingRejection, ...] = ()
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True)
class _LaneSources:
    graph: tuple[str, ...]
    continuation: tuple[str, ...]
    returned: tuple[str, ...]
    fresh: dict[str, tuple[str, ...]]


class _LaneUnionProvider:
    """Union enabled lanes by current evidence identity, then rank by the current query."""

    name = "ragi-current-source-lane-union"

    def __init__(
        self,
        *,
        continuation_states: tuple[CurrentSourceState, ...],
        answer_memory: _AnswerMemoryLaneResult,
        graph_states: tuple[CurrentSourceState, ...],
        fresh_providers: Sequence[RuntimeRetrievalProvider],
        maximum_candidates: int,
        final_evidence_limit: int,
        graph_enabled: bool,
        fresh_enabled: bool,
        graph_diagnostics: dict[str, Any],
        fusion_policy_version: str,
        answer_memory_lane_policy_digest: str,
        passage_search_enabled: bool = False,
        verified_pair: connection_ranking.Preference | None = None,
    ) -> None:
        self.continuation_states = continuation_states
        self.answer_memory = answer_memory
        self.graph_states = graph_states
        self.fresh_providers = tuple(fresh_providers)
        self.maximum_candidates = maximum_candidates
        self.final_evidence_limit = final_evidence_limit
        self.passage_search_enabled = passage_search_enabled and fresh_enabled
        self.verified_pair = verified_pair if self.passage_search_enabled and not continuation_states else None
        self.graph_enabled = graph_enabled
        self.fresh_enabled = fresh_enabled
        self.graph_diagnostics = graph_diagnostics
        self.fusion_policy_version = fusion_policy_version
        self.answer_memory_lane_policy_digest = answer_memory_lane_policy_digest
        self.calls = 0
        self.initial_reading_limit: Callable[[], int] | None = None
        self.last_graph_evidence_ids: tuple[str, ...] = ()
        self.last_answer_memory_evidence_ids: tuple[str, ...] = ()
        self.last_continuation_evidence_ids: tuple[str, ...] = ()
        self.last_fresh_evidence_ids: tuple[str, ...] = ()
        self.last_returned_evidence_ids: tuple[str, ...] = ()
        self.last_fresh_provider_names_by_evidence_id: dict[str, tuple[str, ...]] = {}
        self._origin_lock = Lock()
        self._origins = _LaneSources((), (), (), {})

    def _record_sources(
        self, returned: list[str], providers: dict[str, list[str]], *,
        graph: tuple[str, ...] = (), memory: tuple[str, ...] = (), continuation: tuple[str, ...] = (),
        accumulate: bool = False,
    ) -> None:
        # Keep the per-call contract for provider diagnostics. The final answer
        # may combine a prior route, the first hit and several concurrent searches.
        fresh = {key: tuple(names) for key, names in providers.items()}
        with self._origin_lock:
            self.last_graph_evidence_ids = graph
            self.last_answer_memory_evidence_ids = memory
            self.last_continuation_evidence_ids = continuation
            self.last_returned_evidence_ids = tuple(returned)
            self.last_fresh_evidence_ids = tuple(fresh)
            self.last_fresh_provider_names_by_evidence_id = fresh
            if not self.passage_search_enabled and not accumulate:
                self._origins = _LaneSources(graph, continuation, tuple(returned), fresh)
                return
            old = self._origins
            # Neither attribution nor its serialized order depends on finish order.
            self._origins = _LaneSources(
                tuple(sorted(set(old.graph).union(graph))),
                tuple(sorted(set(old.continuation).union(continuation))),
                tuple(sorted(set(old.returned).union(returned))),
                {
                    key: tuple(sorted(set(old.fresh.get(key, ())).union(fresh.get(key, ()))))
                    for key in sorted(old.fresh.keys() | fresh.keys())
                },
            )

    def contribution_sources(self) -> _LaneSources:
        with self._origin_lock:
            return self._origins

    @property
    def supports_explicit_figure_reference_evidence(self) -> bool:
        """Expose figure lookup only when one local provider owns the lookup."""

        return len(self._explicit_figure_reference_lookup_owners()) == 1

    def resolve_explicit_figure_reference_evidence(self, **kwargs: Any) -> Any:
        """Delegate bounded figure lookup to the unique fresh local provider."""

        owners = self._explicit_figure_reference_lookup_owners()
        if len(owners) != 1:
            raise RuntimeError(
                "explicit figure lookup requires one unique local document provider"
            )
        return owners[0](**kwargs)

    def _explicit_figure_reference_lookup_owners(self) -> tuple[Any, ...]:
        owners: list[Any] = []
        seen_provider_ids: set[int] = set()
        for provider in self.fresh_providers:
            lookup_method = getattr(
                provider, "resolve_explicit_figure_reference_evidence", None
            )
            if (
                getattr(provider, "name", None) != "local-document-library"
                or not callable(lookup_method)
                or id(provider) in seen_provider_ids
            ):
                continue
            seen_provider_ids.add(id(provider))
            owners.append(lookup_method)
        return tuple(owners)

    def __getattr__(self, name: str) -> Any:
        """Let one enabled fresh source handle recovery under its own scope."""
        if name in {"prepare_reference_resolution", "recover_reference_context"}:
            names = {"local-document-library", "saved-project-search"}
            required = "recover_reference_context"
        elif name in {"recover_structural_context", "recover_publication_context"}:
            names = {"saved-project-search"}
            required = "recover_structural_context"
        else:
            raise AttributeError(name)
        if not self.fresh_enabled:
            raise AttributeError(name)
        owners = {
            id(provider): provider for provider in self.fresh_providers
            if provider.name in names and callable(getattr(provider, required, None))
        }
        if len(owners) != 1:
            raise AttributeError(name)
        owner = next(iter(owners.values()))
        method = getattr(owner, name, None)
        if not callable(method):
            raise AttributeError(name)
        if name == "prepare_reference_resolution" or owner.name == "local-document-library":
            return method

        def recover(*args: Any, **kwargs: Any) -> Any:
            observation, record = method(*args, **kwargs)
            if observation.provider_name != owner.name:
                raise ProviderExecutionError("recovery observation belongs to another provider")
            keys = [leaf.evidence_id for leaf in observation.source_leaves]
            self._record_sources(keys, {key: [owner.name] for key in keys}, accumulate=True)
            return observation, record

        return recover

    def retrieve(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
        self.calls += 1
        leaves: dict[str, Any] = {}
        texts: dict[str, str] = {}
        policies: dict[str, Any] = {}
        graph_ranks: dict[str, int] = {}
        answer_memory_ranks: dict[str, int] = {}
        continuation_ranks: dict[str, int] = {}
        fresh_ranks: dict[str, int] = {}
        fresh_provider_names: dict[str, list[str]] = {}
        fresh_diagnostics: dict[str, Any] = {}
        saved: RetrievalObservationLike | None = None
        obligation_groups: dict[str, tuple[str, ...]] = {}
        obligation_metadata_status: dict[str, str] = {}

        for continuation_rank, state in enumerate(self.continuation_states, start=1):
            _merge_source(
                leaves=leaves,
                texts=texts,
                policies=policies,
                source_leaf=state.source_leaf,
                source_text=state.source_text,
                source_policy=state.source_policy,
            )
            continuation_ranks.setdefault(state.source_leaf.evidence_id, continuation_rank)
        for memory_rank, state in enumerate(self.answer_memory.states, start=1):
            _merge_source(
                leaves=leaves,
                texts=texts,
                policies=policies,
                source_leaf=state.source_leaf,
                source_text=state.source_text,
                source_policy=state.source_policy,
            )
            answer_memory_ranks.setdefault(state.source_leaf.evidence_id, memory_rank)
        for graph_rank, state in enumerate(self.graph_states, start=1):
            _merge_source(
                leaves=leaves,
                texts=texts,
                policies=policies,
                source_leaf=state.source_leaf,
                source_text=state.source_text,
                source_policy=state.source_policy,
            )
            graph_ranks.setdefault(state.source_leaf.evidence_id, graph_rank)
        next_fresh_rank = 1
        for provider in self.fresh_providers:
            observation = provider.retrieve(query, generation=generation)
            if observation.provider_name != provider.name:
                raise ProviderExecutionError("fresh-provider result identity differs from invoked provider")
            fresh_diagnostics[provider.name] = observation.diagnostics
            groups, status = _fresh_obligation_groups(observation, query=query, generation=generation)
            obligation_metadata_status[provider.name] = status
            for obligation_id, evidence_ids in groups.items():
                obligation_groups[f"{provider.name}:{obligation_id}"] = evidence_ids
            policy_by_id = {
                record.evidence_id: record for record in observation.source_policy_records
            }
            if provider.name == "saved-project-search":
                if saved is not None:
                    raise ProviderExecutionError("ambiguous saved source provider")
                saved = observation
            candidates = (
                set(observation.candidate_source_leaf_ids)
                if self.passage_search_enabled or observation is saved else set()
            )
            for source_leaf in observation.source_leaves:
                if candidates and source_leaf.leaf_id not in candidates:
                    continue
                _merge_source(
                    leaves=leaves,
                    texts=texts,
                    policies=policies,
                    source_leaf=source_leaf,
                    source_text=observation.returned_text_by_evidence_id[source_leaf.evidence_id],
                    source_policy=policy_by_id[source_leaf.evidence_id],
                )
                fresh_ranks.setdefault(source_leaf.evidence_id, next_fresh_rank)
                names = fresh_provider_names.setdefault(source_leaf.evidence_id, [])
                if provider.name not in names:
                    names.append(provider.name)
                next_fresh_rank += 1

        ordered_ids = sorted(
            leaves,
            key=lambda evidence_id: (
                -_reciprocal_rank_fusion_score(
                    evidence_id,
                    continuation_ranks=continuation_ranks,
                    answer_memory_ranks=answer_memory_ranks,
                    graph_ranks=graph_ranks,
                    fresh_ranks=fresh_ranks,
                ),
                -_query_relevance(query, texts[evidence_id]),
                fresh_ranks.get(evidence_id, 1_000_000),
                answer_memory_ranks.get(evidence_id, 1_000_000),
                continuation_ranks.get(evidence_id, 1_000_000),
                graph_ranks.get(evidence_id, 1_000_000),
                evidence_id,
            ),
        )
        reading_limit = self.final_evidence_limit
        if self.calls == 1 and self.initial_reading_limit is not None:
            reading_limit = self.initial_reading_limit()
            if not 1 <= reading_limit <= self.maximum_candidates:
                raise ProviderExecutionError("invalid initial evidence allowance")
        ordered_ids = _select_union_evidence(
            ordered_ids, leaves=leaves, obligation_groups=obligation_groups, saved=saved,
            limit=min(self.maximum_candidates, max(
                reading_limit, PASSAGE_LIMIT if self.passage_search_enabled else 0,
            )),
        )
        preference: dict[str, Any] = {}
        if self.calls == 1 and self.verified_pair is not None:
            ordered_ids, preference = connection_ranking.prioritize(
                ordered_ids, self.verified_pair, query=query, fresh_ranks=fresh_ranks,
                reader_limit=self.final_evidence_limit, obligations=obligation_groups,
                saved_diagnostics=dict(saved.diagnostics) if saved is not None else None,
            )
        selected_leaves = tuple(leaves[evidence_id] for evidence_id in ordered_ids)
        self._record_sources(
            ordered_ids, fresh_provider_names, graph=tuple(graph_ranks),
            memory=tuple(answer_memory_ranks), continuation=tuple(continuation_ranks),
        )
        ranked = RetrievalObservation(
            provider_name=self.name,
            source_leaves=selected_leaves,
            answer_text="\n\n".join(
                f"{texts[evidence_id]} {leaves[evidence_id].citation_label}"
                for evidence_id in ordered_ids
            ),
            diagnostics={
                "lane": "current_raw_source_union",
                **({"verified_connection": preference} if preference else {}),
                **({"passage_search_enabled": True} if self.passage_search_enabled else {}),
                "graph_lane_ran": self.graph_enabled,
                "answer_memory_lane_ran": bool(self.answer_memory.candidate_revision_ids),
                "partial_continuation_lane_ran": bool(self.continuation_states),
                "fresh_lane_ran": self.fresh_enabled,
                "graph_candidate_count": len(self.graph_states),
                "answer_memory_candidate_revision_count": len(
                    self.answer_memory.candidate_revision_ids
                ),
                "answer_memory_candidate_count": len(self.answer_memory.candidate_evidence_ids),
                "answer_memory_surviving_count": len(self.answer_memory.states),
                "answer_memory_rejection_count": len(self.answer_memory.rejections),
                "partial_continuation_candidate_count": len(self.continuation_states),
                "fresh_unique_candidate_count": len(fresh_ranks),
                "union_unique_candidate_count": len(leaves),
                "returned_candidate_count": len(ordered_ids),
                "maximum_candidates": self.maximum_candidates,
                "final_evidence_limit": reading_limit,
                "ranking_signal": self.fusion_policy_version,
                "graph_membership_bonus": False,
                "graph_diagnostics": self.graph_diagnostics,
                "fresh_provider_diagnostics": fresh_diagnostics,
                "obligation_metadata_status": obligation_metadata_status,
                "obligation_evidence_selection": {
                    obligation_id: [evidence_id for evidence_id in evidence_ids if evidence_id in ordered_ids]
                    for obligation_id, evidence_ids in obligation_groups.items()
                },
                "union_provider_calls": self.calls,
            },
            returned_text_by_evidence_id={
                evidence_id: texts[evidence_id] for evidence_id in ordered_ids
            },
            source_policy_records=tuple(policies[evidence_id] for evidence_id in ordered_ids),
        )
        return retain_saved_context(ranked, saved, generation=generation, query=query)

    def retrieve_scoped(
        self,
        query: str,
        *,
        generation: GenerationRef,
        allowed_document_ids: frozenset[str],
    ) -> RetrievalObservation:
        """Refine authenticated documents without widening into memory or graph lanes."""

        if not allowed_document_ids:
            raise ValueError("scoped retrieval requires allowed documents")
        return self._retrieve_constrained_fresh(
            query,
            generation=generation,
            operation="scoped",
            document_ids=allowed_document_ids,
        )

    def retrieve_corrective(
        self,
        query: str,
        *,
        generation: GenerationRef,
    ) -> RetrievalObservation:
        """Search current raw sources for a gap without replaying cached lane evidence."""

        return self._retrieve_constrained_fresh(
            query,
            generation=generation,
            operation="corrective",
            document_ids=frozenset(),
        )

    def retrieve_corrective_scoped(
        self,
        query: str,
        *,
        generation: GenerationRef,
        allowed_document_ids: frozenset[str],
    ) -> RetrievalObservation:
        """Run focused corrective retrieval only through current raw-source providers."""

        if not allowed_document_ids:
            raise ValueError("corrective scoped retrieval requires allowed documents")
        return self._retrieve_constrained_fresh(
            query,
            generation=generation,
            operation="corrective_scoped",
            document_ids=allowed_document_ids,
        )

    def retrieve_excluding(
        self,
        query: str,
        *,
        generation: GenerationRef,
        excluded_document_ids: frozenset[str],
    ) -> RetrievalObservation:
        """Search new authenticated documents without reintroducing cached lane evidence."""

        if not excluded_document_ids:
            return self.retrieve(query, generation=generation)
        return self._retrieve_constrained_fresh(
            query,
            generation=generation,
            operation="excluding",
            document_ids=excluded_document_ids,
        )

    def _retrieve_constrained_fresh(
        self,
        query: str,
        *,
        generation: GenerationRef,
        operation: Literal["scoped", "corrective_scoped", "excluding", "corrective"],
        document_ids: frozenset[str],
    ) -> RetrievalObservation:
        self.calls += 1
        method_name = {
            "scoped": "retrieve_scoped",
            "corrective_scoped": "retrieve_corrective_scoped",
            "excluding": "retrieve_excluding",
            "corrective": "retrieve",
        }[operation]
        argument_name = (
            "excluded_document_ids"
            if operation == "excluding"
            else "allowed_document_ids"
        )
        leaves: dict[str, Any] = {}
        texts: dict[str, str] = {}
        policies: dict[str, Any] = {}
        fresh_ranks: dict[str, int] = {}
        fresh_provider_names: dict[str, list[str]] = {}
        fresh_diagnostics: dict[str, Any] = {}
        saved: RetrievalObservationLike | None = None
        obligation_groups: dict[str, tuple[str, ...]] = {}
        obligation_metadata_status: dict[str, str] = {}
        skipped_providers: list[str] = []
        charged_duration_ms = 0
        next_fresh_rank = 1

        for provider in self.fresh_providers:
            retrieve_constrained = getattr(provider, method_name, None)
            if operation == "corrective" and self.passage_search_enabled:
                retrieve_constrained = getattr(provider, "retrieve_corrective", retrieve_constrained)
            if not callable(retrieve_constrained):
                skipped_providers.append(provider.name)
                continue
            observation = retrieve_constrained(
                query,
                generation=generation,
                **({} if operation == "corrective" else {argument_name: document_ids}),
            )
            if observation.provider_name != provider.name:
                raise ProviderExecutionError(
                    "constrained fresh-provider result identity differs from invoked provider"
                )
            returned_document_ids = {leaf.document_id for leaf in observation.source_leaves}
            if operation in {"scoped", "corrective_scoped"} and not returned_document_ids <= document_ids:
                raise ProviderExecutionError(
                    "scoped fresh provider returned a document outside the authenticated scope"
                )
            if operation == "excluding" and returned_document_ids & document_ids:
                raise ProviderExecutionError(
                    "exclusion fresh provider returned an explicitly excluded document"
                )
            charged = observation.diagnostics.get("charged_duration_ms", 0)
            if not isinstance(charged, int) or charged < 0:
                raise ProviderExecutionError(
                    "constrained fresh provider charged duration must be an integer"
                )
            charged_duration_ms += charged
            fresh_diagnostics[provider.name] = observation.diagnostics
            groups, status = _fresh_obligation_groups(observation, query=query, generation=generation)
            obligation_metadata_status[provider.name] = status
            for obligation_id, evidence_ids in groups.items():
                obligation_groups[f"{provider.name}:{obligation_id}"] = evidence_ids
            policy_by_id = {
                record.evidence_id: record for record in observation.source_policy_records
            }
            if provider.name == "saved-project-search":
                if saved is not None:
                    raise ProviderExecutionError("ambiguous saved source provider")
                saved = observation
            candidates = (
                set(observation.candidate_source_leaf_ids)
                if self.passage_search_enabled or observation is saved else set()
            )
            for source_leaf in observation.source_leaves:
                if candidates and source_leaf.leaf_id not in candidates:
                    continue
                evidence_id = source_leaf.evidence_id
                try:
                    source_text = observation.returned_text_by_evidence_id[evidence_id]
                    source_policy = policy_by_id[evidence_id]
                except KeyError as exc:
                    raise ProviderExecutionError(
                        "constrained fresh provider returned an incomplete evidence binding"
                    ) from exc
                _merge_source(
                    leaves=leaves,
                    texts=texts,
                    policies=policies,
                    source_leaf=source_leaf,
                    source_text=source_text,
                    source_policy=source_policy,
                )
                fresh_ranks.setdefault(evidence_id, next_fresh_rank)
                names = fresh_provider_names.setdefault(evidence_id, [])
                if provider.name not in names:
                    names.append(provider.name)
                next_fresh_rank += 1

        if len(skipped_providers) == len(self.fresh_providers):
            raise ProviderExecutionError(
                f"no enabled fresh provider supports required document {operation}"
            )
        ordered_ids = sorted(
            leaves,
            key=lambda evidence_id: (
                -_query_relevance(query, texts[evidence_id]),
                fresh_ranks[evidence_id],
                evidence_id,
            ),
        )
        ordered_ids = _select_union_evidence(
            ordered_ids, leaves=leaves, obligation_groups=obligation_groups, saved=saved,
            limit=min(self.maximum_candidates, self.final_evidence_limit),
        )
        self._record_sources(ordered_ids, fresh_provider_names)
        ranked = RetrievalObservation(
            provider_name=self.name,
            source_leaves=tuple(leaves[evidence_id] for evidence_id in ordered_ids),
            answer_text="\n\n".join(
                f"{texts[evidence_id]} {leaves[evidence_id].citation_label}"
                for evidence_id in ordered_ids
            ),
            diagnostics={
                "lane": "current_raw_source_union",
                **({"passage_search_enabled": True} if self.passage_search_enabled else {}),
                "retrieval_kind": (
                    "fresh_corrective"
                    if operation == "corrective"
                    else f"authenticated_document_{operation}"
                ),
                **(
                    {} if operation == "corrective"
                    else {"constrained_document_count": len(document_ids)}
                ),
                "fresh_unique_candidate_count": len(fresh_ranks),
                "returned_candidate_count": len(ordered_ids),
                "maximum_candidates": self.maximum_candidates,
                "final_evidence_limit": self.final_evidence_limit,
                "fresh_provider_diagnostics": fresh_diagnostics,
                "obligation_metadata_status": obligation_metadata_status,
                "obligation_evidence_selection": {
                    obligation_id: [evidence_id for evidence_id in evidence_ids if evidence_id in ordered_ids]
                    for obligation_id, evidence_ids in obligation_groups.items()
                },
                "skipped_incapable_fresh_providers": skipped_providers,
                "union_provider_calls": self.calls,
                "charged_duration_ms": charged_duration_ms,
            },
            returned_text_by_evidence_id={
                evidence_id: texts[evidence_id] for evidence_id in ordered_ids
            },
            source_policy_records=tuple(policies[evidence_id] for evidence_id in ordered_ids),
        )
        return retain_saved_context(ranked, saved, generation=generation, query=query)


def fresh_lane_provider(
    provider: RuntimeRetrievalProvider, profile: EvidenceLaneProfile, *, passage_search: bool,
    initial_reading_limit: Callable[[], int] | None = None,
) -> RuntimeRetrievalProvider:
    """Apply ordinary current-source ranking without opening either history store."""
    if not profile.fresh_retrieval_enabled:
        raise ValueError("a current-source lane must be enabled")
    policy = PRODUCTION_ANSWER_MEMORY_LANE_POLICY
    current = _LaneUnionProvider(
        continuation_states=(), answer_memory=_AnswerMemoryLaneResult(), graph_states=(),
        fresh_providers=(provider,), maximum_candidates=profile.max_total_candidates,
        final_evidence_limit=profile.final_evidence_limit, passage_search_enabled=passage_search,
        graph_enabled=False, fresh_enabled=True, graph_diagnostics={},
        fusion_policy_version=policy.fusion_policy_version,
        answer_memory_lane_policy_digest=canonical_digest(policy),
    )
    current.initial_reading_limit = initial_reading_limit
    return cast(RuntimeRetrievalProvider, current)


class WikiMemoryCoordinator:
    def __init__(
        self,
        *,
        store: WikiStore,
        corpus_providers: Sequence[RuntimeRetrievalProvider],
        current_semantic_profile_digest: str | None = None,
        source_resolver: CurrentSourceResolver,
        now: Callable[[], str],
        graph_store: QuestionGraphStore | None = None,
        evidence_lane_profile: EvidenceLaneProfile = COMPATIBILITY_EVIDENCE_LANES,
        library_namespace: str = "default-library",
        logical_body_id: str = LEGACY_DEVELOPMENT_LOGICAL_BODY_ID,
        stages: RunnerStages | None = None,
        follow_up_proposer: FollowUpProposer | None = None,
        semantic_sufficiency_assessor: SemanticSufficiencyAssessor | None = None,
        semantic_answer_reviewer: SemanticAnswerReviewer | None = None,
        answer_repairer: BoundedAnswerRepairer | None = None,
        reader_variant: ReaderVariant = ReaderVariant.legacy,
        semantic_requirement_grounder: SemanticRequirementGrounder | None = None,
        semantic_answer_slice: SemanticAnswerSlice | None = None,
        disclosure_tracker: DisclosureTracker | None = None,
        progress: QuestionProgressCallback | None = None,
        structural_recovery_policy: StructuralContextRecoveryPolicy | None = None,
        reference_traversal_policy: ReferenceTraversalPolicy | None = None,
        semantic_reference_resolver: SemanticReferenceResolverProtocol | None = None,
        referenced_figure_dispatcher: ReferencedFigureDispatcher | None = None,
        referenced_figure_trace_sink: ReferencedFigureLifecycleTraceSink | None = None,
        partial_continuation_states: tuple[CurrentSourceState, ...] = (),
        answer_memory_lane_policy: AnswerMemoryLanePolicy = (PRODUCTION_ANSWER_MEMORY_LANE_POLICY),
        semantic_candidate_selector: WikiSemanticCandidateSelector | None = None,
        query_relationship_classifier: WikiQueryRelationshipClassifier | None = None,
        semantic_candidate_threshold: float = 0.55,
        semantic_relationship_candidate_limit: int = 1,
        permitted_exact_revisions: frozenset[str] | None = None,
    ) -> None:
        if evidence_lane_profile.fresh_retrieval_enabled and not corpus_providers:
            raise ValueError("enabled fresh retrieval requires a corpus provider")
        if not -1.0 <= semantic_candidate_threshold <= 1.0:
            raise ValueError("semantic candidate threshold must be a cosine score")
        if semantic_relationship_candidate_limit < 1:
            raise ValueError("semantic relationship candidate limit must be positive")
        self.permitted_exact_revisions = permitted_exact_revisions
        self.current_semantic_profile_digest = current_semantic_profile_digest
        self.store = store
        self.corpus_providers = tuple(corpus_providers)
        self.source_resolver = source_resolver
        self.now = now
        self.graph_store = graph_store
        self.evidence_lane_profile = evidence_lane_profile
        self.library_namespace = library_namespace
        self.logical_body_id = logical_body_id
        self.stages = stages
        self.follow_up_proposer = follow_up_proposer
        self.semantic_sufficiency_assessor = semantic_sufficiency_assessor
        self.semantic_answer_reviewer = semantic_answer_reviewer
        self.answer_repairer = answer_repairer
        self.reader_variant = reader_variant
        self.semantic_requirement_grounder = semantic_requirement_grounder
        self.semantic_answer_slice = semantic_answer_slice
        self.disclosure_tracker = disclosure_tracker or DisclosureTracker()
        self.progress = progress
        self.structural_recovery_policy = structural_recovery_policy
        self.reference_traversal_policy = reference_traversal_policy
        self.semantic_reference_resolver = semantic_reference_resolver
        self.referenced_figure_dispatcher = referenced_figure_dispatcher
        self.referenced_figure_trace_sink = referenced_figure_trace_sink
        self.partial_continuation_states = partial_continuation_states
        self.answer_memory_lane_policy = answer_memory_lane_policy
        self.semantic_candidate_selector = semantic_candidate_selector
        self.query_relationship_classifier = query_relationship_classifier
        self.semantic_candidate_threshold = semantic_candidate_threshold
        self.semantic_relationship_candidate_limit = semantic_relationship_candidate_limit

    def package_fresh_verified_run(
        self,
        run: DeterministicRunResult,
        request: RunnerRequest,
        *,
        allowed_access_scope: frozenset[str],
        requested_answer_shape: str = "source-grounded answer",
        requested_answer_detail: Literal["brief", "standard", "expanded"] = "standard",
        evidence_lane_profile: EvidenceLaneProfile | None = None,
    ) -> WikiMemoryRunResult:
        """Adopt one already canonical fresh run for normal memory publication policy."""

        if run.terminal_outcome.request_id != request.request_id:
            raise ValueError("preserved run belongs to another request")
        if run.canonical_run is None:
            raise ValueError("preserved run lacks a canonical request")
        canonical_request = run.canonical_run.request
        if (
            canonical_request.request_id != request.request_id
            or canonical_request.user_query != request.user_query
            or canonical_request.generation != request.generation
        ):
            raise ValueError("preserved run canonical request differs from its runner request")
        if request.allowed_access_scope != allowed_access_scope:
            raise ValueError("preserved run and coordinator access scopes differ")
        expected_scope_digest = pinned_request_scope_digest(
            generation=request.generation,
            tenant_scope=request.tenant_scope,
            allowed_access_scope=allowed_access_scope,
            allowed_document_ids=request.allowed_document_ids,
        )
        if request.pinned_scope_digest != expected_scope_digest:
            raise ValueError("preserved run source scope has changed")
        profile = evidence_lane_profile or self.evidence_lane_profile
        effective_answer_detail = (
            request.question_requirement_plan.effective_answer_detail.value
            if request.question_requirement_plan is not None
            and request.question_requirement_plan.effective_answer_detail is not None
            else requested_answer_detail
        )
        answer_semantics = current_answer_semantics_compatibility(
            logical_body_id=self.logical_body_id,
            effective_answer_shape=requested_answer_shape,
            effective_answer_detail=effective_answer_detail,
            linked_answer_review=linked_release_verified(run),
            answer_detail_policy_id=(
                request.question_requirement_plan.answer_detail_policy_id
                if request.question_requirement_plan is not None
                else None
            ),
        )
        routing_scope = routing_safety_scope_for_request(
            request=request,
            logical_body_id=self.logical_body_id,
            library_namespace=self.library_namespace,
            allowed_access_scope=allowed_access_scope,
            requested_answer_shape=requested_answer_shape,
        )
        graph_snapshot, graph_error = self._pin_graph(profile)
        return WikiMemoryRunResult(
            run=run,
            released_outcome=run.terminal_outcome,
            effective_disclosure=run.semantic_disclosure,
            wiki_reuse_decisions=(),
            wiki_lane_used=False,
            full_corpus_search_avoided=False,
            evidence_lane_profile=profile,
            request_constraints_digest=request_constraints_digest(
                request=request,
                allowed_access_scope=allowed_access_scope,
                requested_answer_shape=requested_answer_shape,
            ),
            pinned_graph_generation_id=(
                graph_snapshot.generation_id if graph_snapshot is not None else None
            ),
            candidate_lanes_ran=("fresh_retrieval", "hierarchical_document_reading"),
            answer_memory_searched=False,
            graph_mutation_allowed=(profile.graph_mutation == MemoryMutationMode.read_write),
            answer_memory_mutation_allowed=(
                profile.answer_memory_mutation == MemoryMutationMode.read_write
            ),
            diagnostics={
                "graph_error": graph_error,
                "preserved_hierarchical_answer": True,
                "previous_answer_prose_used_as_new_evidence": False,
            },
            answer_semantics_compatibility=answer_semantics,
            routing_safety_scope=routing_scope,
        )

    def run_preserved_fresh_answer(
        self,
        request: RunnerRequest,
        *,
        semantic_answer: SemanticVerticalAnswer,
        semantic_evidence_id_by_alias: Mapping[str, str],
        allowed_access_scope: frozenset[str],
        requested_answer_shape: str = "source-grounded answer",
        requested_answer_detail: Literal["brief", "standard", "expanded"] = "standard",
        evidence_lane_profile: EvidenceLaneProfile | None = None,
    ) -> WikiMemoryRunResult:
        """Canonicalize and package a fresh answer composed by hierarchical reading."""

        run = self._runner(
            self.corpus_providers,
            report_retrieval_progress=False,
            semantic_execution_enabled=False,
        ).run_preserved_semantic_answer(
            request,
            semantic_answer=semantic_answer,
            semantic_evidence_id_by_alias=semantic_evidence_id_by_alias,
        )
        return self.package_fresh_verified_run(
            run,
            request,
            allowed_access_scope=allowed_access_scope,
            requested_answer_shape=requested_answer_shape,
            requested_answer_detail=requested_answer_detail,
            evidence_lane_profile=evidence_lane_profile,
        )

    def run(
        self,
        request: RunnerRequest,
        *,
        allowed_access_scope: frozenset[str],
        requested_answer_shape: str = "source-grounded answer",
        requested_answer_detail: Literal["brief", "standard", "expanded"] = "standard",
        evidence_lane_profile: EvidenceLaneProfile | None = None,
    ) -> WikiMemoryRunResult:
        if request.pinned_scope_digest is not None:
            if request.allowed_access_scope != allowed_access_scope:
                raise ValueError("runner request and wiki coordinator access scopes differ")
            expected_scope_digest = pinned_request_scope_digest(
                generation=request.generation,
                tenant_scope=request.tenant_scope,
                allowed_access_scope=allowed_access_scope,
                allowed_document_ids=request.allowed_document_ids,
            )
            if request.pinned_scope_digest != expected_scope_digest:
                raise ValueError("runner request source scope has changed")
        elif request.question_requirement_plan is not None:
            raise ValueError("pre-retrieval requirements require a pinned source scope")
        profile = evidence_lane_profile or self.evidence_lane_profile
        effective_answer_detail = (
            request.question_requirement_plan.effective_answer_detail.value
            if request.question_requirement_plan is not None
            and request.question_requirement_plan.effective_answer_detail is not None
            else requested_answer_detail
        )
        current_answer_semantics = current_answer_semantics_compatibility(
            logical_body_id=self.logical_body_id,
            effective_answer_shape=requested_answer_shape,
            effective_answer_detail=effective_answer_detail,
            linked_answer_review=getattr(self.semantic_answer_slice, "linked_answer_review", False) is True,
            answer_detail_policy_id=(
                request.question_requirement_plan.answer_detail_policy_id
                if request.question_requirement_plan is not None
                else None
            ),
        )
        constraints_digest = request_constraints_digest(
            request=request,
            allowed_access_scope=allowed_access_scope,
            requested_answer_shape=requested_answer_shape,
        )
        routing_scope = routing_safety_scope_for_request(
            request=request,
            logical_body_id=self.logical_body_id,
            library_namespace=self.library_namespace,
            allowed_access_scope=allowed_access_scope,
            requested_answer_shape=requested_answer_shape,
        )
        if request.planning_terminal_kind is not None:
            for stage, message in (
                (
                    QuestionProgressStage.checking_memory,
                    "Verified answer memory was skipped after the planning decision.",
                ),
                (
                    QuestionProgressStage.exploring_graph,
                    "Question-graph routing was skipped after the planning decision.",
                ),
                (
                    QuestionProgressStage.searching_documents,
                    "Document retrieval was skipped after the planning decision.",
                ),
                (
                    QuestionProgressStage.searching_requirements,
                    "Requirement search was skipped after the planning decision.",
                ),
                (
                    QuestionProgressStage.corrective_retrieval,
                    "Corrective retrieval was skipped after the planning decision.",
                ),
            ):
                report_question_progress(
                    self.progress,
                    stage=stage,
                    status=QuestionProgressStatus.skipped,
                    safe_message=message,
                )
            run = self._runner(
                (),
                allow_no_evidence_lane=True,
                report_retrieval_progress=False,
            ).run(request)
            return WikiMemoryRunResult(
                run=run,
                released_outcome=run.terminal_outcome,
                wiki_reuse_decisions=(),
                wiki_lane_used=False,
                full_corpus_search_avoided=True,
                evidence_lane_profile=profile,
                request_constraints_digest=constraints_digest,
                diagnostics={"outcome": "pre_retrieval_planning_terminal"},
                answer_semantics_compatibility=current_answer_semantics,
                routing_safety_scope=routing_scope,
            )
        if not any(
            (
                profile.answer_memory_enabled,
                profile.graph_routing_enabled,
                profile.fresh_retrieval_enabled,
            )
        ):
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.checking_memory,
                status=QuestionProgressStatus.skipped,
                safe_message="Verified answer memory is disabled for this question.",
            )
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.exploring_graph,
                status=QuestionProgressStatus.skipped,
                safe_message="Question-graph routing is disabled for this question.",
            )
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.searching_documents,
                status=QuestionProgressStatus.skipped,
                safe_message="Document retrieval is disabled for this question.",
            )
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.searching_requirements,
                status=QuestionProgressStatus.skipped,
                safe_message="Requirement search is disabled for this question.",
            )
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.corrective_retrieval,
                status=QuestionProgressStatus.skipped,
                safe_message="Corrective retrieval is disabled for this question.",
            )
            run = self._runner(
                (),
                allow_no_evidence_lane=True,
                report_retrieval_progress=False,
            ).run(request)
            return WikiMemoryRunResult(
                run=run,
                released_outcome=run.terminal_outcome,
                wiki_reuse_decisions=(),
                wiki_lane_used=False,
                full_corpus_search_avoided=True,
                evidence_lane_profile=profile,
                request_constraints_digest=constraints_digest,
                diagnostics={"outcome": "no_evidence_lane_enabled"},
                answer_semantics_compatibility=current_answer_semantics,
                routing_safety_scope=routing_scope,
            )

        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.checking_memory,
            status=(
                QuestionProgressStatus.started
                if profile.answer_memory_enabled
                else QuestionProgressStatus.skipped
            ),
            safe_message=(
                (
                    "Checking verified answer memory and authenticated partial working "
                    "state against the current sources."
                    if self.partial_continuation_states
                    else "Checking verified answer memory against the current sources."
                )
                if profile.answer_memory_enabled
                else "Verified answer memory is disabled for this question."
            ),
        )
        source_states = (
            self.source_resolver.resolve(
                generation=request.generation,
                tenant_scope=request.tenant_scope,
                allowed_access_scope=allowed_access_scope,
            )
            if profile.answer_memory_enabled or profile.graph_routing_enabled
            else {}
        )
        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.exploring_graph,
            status=(
                QuestionProgressStatus.started
                if profile.graph_routing_enabled
                else QuestionProgressStatus.skipped
            ),
            safe_message=(
                (
                    "Checking familiar verified graph routes for relevant document sources."
                    if profile.semantic_seed_mode != SemanticSeedMode.off
                    else "Exploring the question graph for related verified evidence."
                )
                if profile.graph_routing_enabled
                else "Question-graph routing is disabled for this question."
            ),
        )
        graph_snapshot, graph_error = self._pin_graph(profile)

        def check_reuse_graph(revision: WikiRevision) -> bool:
            return not profile.graph_routing_enabled or graph_allows_exact_answer_reuse(
                graph_snapshot,
                revision,
                graph_store=self.graph_store,
            )

        predecisions: list[tuple[Any, WikiRevision, WikiReuseDecision]] = []
        exact_audits: dict[str, ExactMemoryAudit] = {}
        relationship_assessments: dict[str, WikiQueryRelationshipAssessment] = {}
        search: WikiSearchResult | None = None
        if profile.answer_memory_enabled:
            search = search_wiki(
                store=self.store,
                query=request.user_query,
                source_states=source_states,
                tenant_scope=request.tenant_scope,
                allowed_access_scope=allowed_access_scope,
                now=self.now(),
                include_noncurrent=True,
                semantic_selector=self.semantic_candidate_selector,
            )
            if search is not None:
                candidate_rows = [
                    (
                        candidate,
                        self.store.load_revision(candidate.revision_id),
                    )
                    for candidate in search.candidates
                ]
                reusable_semantic_candidates: list[tuple[str, float]] = []
                for candidate, revision in candidate_rows:
                    semantic_score = search.semantic_scores.get(revision.revision_id)
                    if (
                        normalize_query(request.user_query) != revision.normalized_query
                        and semantic_score is not None
                        and semantic_score >= self.semantic_candidate_threshold
                        and self.query_relationship_classifier is not None
                    ):
                        potential_reuse = decide_reuse(
                            candidate=candidate,
                            revision=revision,
                            query=request.user_query,
                            requested_answer_shape=requested_answer_shape,
                            source_states=source_states,
                            tenant_scope=request.tenant_scope,
                            allowed_access_scope=allowed_access_scope,
                            now=self.now(),
                            disclosure_passed=True,
                            current_corpus_generation_id=request.generation.generation_id,
                            graph_generation_compatible=check_reuse_graph,
                            independently_validated_equivalence=True,
                        )
                        if potential_reuse.outcome == WikiReuseOutcome.direct_reuse:
                            reusable_semantic_candidates.append(
                                (revision.revision_id, semantic_score)
                            )
                semantic_revision_ids_to_classify = {
                    revision_id
                    for revision_id, _score in sorted(
                        reusable_semantic_candidates,
                        key=lambda item: (-item[1], item[0]),
                    )[: self.semantic_relationship_candidate_limit]
                }
                for candidate, revision in candidate_rows:
                    semantic_score = search.semantic_scores.get(revision.revision_id)
                    if (
                        revision.revision_id in semantic_revision_ids_to_classify
                        and semantic_score is not None
                        and self.query_relationship_classifier is not None
                    ):
                        try:
                            relationship_assessments[revision.revision_id] = (
                                self.query_relationship_classifier.classify(
                                    request_id=request.request_id,
                                    query=request.user_query,
                                    candidate_question=revision.normalized_query,
                                    candidate_revision_id=revision.revision_id,
                                    semantic_similarity=semantic_score,
                                )
                            )
                        except (OSError, RuntimeError, ValueError):
                            pass
                    assessment = relationship_assessments.get(revision.revision_id)
                    equivalent = (
                        assessment is not None
                        and assessment.relationship
                        == SemanticWikiQueryRelationship.equivalent
                    )
                    related = (
                        assessment is not None
                        and assessment.relationship
                        == SemanticWikiQueryRelationship.related
                    )
                    decision = decide_reuse(
                        candidate=candidate,
                        revision=revision,
                        query=request.user_query,
                        requested_answer_shape=requested_answer_shape,
                        source_states=source_states,
                        tenant_scope=request.tenant_scope,
                        allowed_access_scope=allowed_access_scope,
                        now=self.now(),
                        disclosure_passed=True,
                        current_corpus_generation_id=request.generation.generation_id,
                        graph_generation_compatible=check_reuse_graph,
                        independently_validated_equivalence=equivalent,
                        independently_validated_relatedness=related,
                    )
                    predecisions.append((candidate, revision, decision))

                    if decision.outcome == WikiReuseOutcome.direct_reuse:
                        candidate_exact_audit = audit_exact_memory_revision(
                            revision=revision,
                            query=request.user_query,
                            requested_answer_shape=requested_answer_shape,
                            generation_id=request.generation.generation_id,
                            manifest_digest=request.generation.manifest_digest,
                            source_states=source_states,
                            current_answer_semantics=current_answer_semantics,
                            tenant_scope=request.tenant_scope,
                            allowed_access_scope=allowed_access_scope,
                            now=self.now(),
                            disclosure_passed=True,
                            independently_validated_equivalence=equivalent,
                            allow_content_addressed_rebind=True,
                        )
                        exact_audits[revision.revision_id] = candidate_exact_audit
                        if (
                            candidate_exact_audit.passed
                            and (self.permitted_exact_revisions is None
                                 or revision.revision_id in self.permitted_exact_revisions)
                            and normalize_query(request.user_query)
                            == revision.normalized_query
                        ):
                            # The ordered candidate list puts authenticated exact
                            # identities first. Once that candidate has passed the
                            # complete current-source audit, inspecting weaker lexical
                            # candidates cannot improve the reuse decision and may
                            # force expensive content-addressed scans of stale sources.
                            break

        direct = next(
            (
                item
                for item in predecisions
                if item[2].outcome == WikiReuseOutcome.direct_reuse
                and (self.permitted_exact_revisions is None or item[1].revision_id in self.permitted_exact_revisions)
                and profile.exact_memory_shortcut_enabled
                and request.allow_search_shortcuts
                and exact_audits[item[1].revision_id].passed
            ),
            None,
        )
        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.checking_memory,
            status=(
                QuestionProgressStatus.completed
                if profile.answer_memory_enabled
                else QuestionProgressStatus.skipped
            ),
            safe_message=(
                "Found a current verified answer in local memory."
                if direct is not None
                else (
                    (
                        "No completed answer qualified; continuing with "
                        f"{len(self.partial_continuation_states)} revalidated evidence "
                        "item(s) from a prior partial run, plus fresh retrieval."
                        if self.partial_continuation_states
                        else "Checked verified answer memory; fresh evidence is still needed."
                    )
                    if profile.answer_memory_enabled
                    else "Verified answer memory is disabled for this question."
                )
            ),
        )
        traversal: QuestionTraversalResult | None = None
        candidate_lanes: list[str] = []
        exact_provider: _ExactAnswerProvider | None = None
        union_provider: _LaneUnionProvider | None = None
        answer_memory = _AnswerMemoryLaneResult()
        answer_memory_research_reused = False
        fresh_retrieval_enabled = profile.fresh_retrieval_enabled
        if direct is not None:
            exact_provider = _ExactAnswerProvider(
                revision=direct[1],
                source_states=source_states,
                current_evidence_ids=tuple(direct[2].current_source_leaf_ids),
            )
            providers: tuple[RuntimeRetrievalProvider, ...] = (
                cast(RuntimeRetrievalProvider, exact_provider),
            )
            candidate_lanes.append("exact_answer_memory")
        else:
            if profile.answer_memory_enabled:
                answer_memory = _build_answer_memory_lane(
                    predecisions=predecisions,
                    source_states=source_states,
                    request=request,
                    routing_scope=routing_scope,
                    policy=self.answer_memory_lane_policy,
                    now=self.now(),
                )
                if answer_memory.candidate_revision_ids:
                    candidate_lanes.append("answer_memory")
                answer_memory_research_reused = request.allow_search_shortcuts and _reuses_current_research_across_answer_detail(
                    predecisions=predecisions,
                    answer_memory=answer_memory,
                    requested_answer_shape=requested_answer_shape,
                    current_answer_semantics=current_answer_semantics,
                )
                if answer_memory_research_reused:
                    fresh_retrieval_enabled = False
                    candidate_lanes.append("answer_memory_detail_reuse")
            graph_states: tuple[CurrentSourceState, ...] = ()
            graph_diagnostics: dict[str, Any] = {}
            if profile.graph_routing_enabled:
                candidate_lanes.append("question_graph")
                if graph_snapshot is not None:
                    routing_now = self.now()
                    seed_diagnostics: list[str] = []
                    seeds = select_question_seeds(
                        snapshot=graph_snapshot,
                        query=request.user_query,
                        current_scope=routing_scope,
                        now=routing_now,
                        limit=profile.max_question_seeds,
                        diagnostics=seed_diagnostics,
                    )
                    seed_shadow = None
                    utility_ranking: SeedRankingResult | None = None
                    preserve_seed_order = False
                    if profile.semantic_seed_mode != SemanticSeedMode.off:
                        proposed_seeds, seed_shadow = select_question_seed_candidates(
                            snapshot=graph_snapshot,
                            query=request.user_query,
                            current_scope=routing_scope,
                            now=routing_now,
                            limit=profile.max_question_seeds,
                            semantic_scores=(search.semantic_scores if search is not None else {}),
                            semantic_fallback=(
                                f"wiki_semantic_{search.semantic_status}"
                                if search is not None and search.semantic_status != "available"
                                else ("wiki_search_not_run" if search is None else None)
                            ),
                            live_seeds=seeds,
                        )
                        if profile.semantic_seed_mode in {
                            SemanticSeedMode.evaluation,
                            SemanticSeedMode.active,
                        }:
                            seeds = proposed_seeds
                        if profile.utility_seed_mode != UtilitySeedMode.off:
                            try:
                                utility_ranking = RelevanceFirstSeedRankingPolicy().rank(
                                    candidates=seed_shadow.candidates,
                                    utilities=AuthenticatedGraphSeedUtilityProvider().derive(
                                        graph_snapshot
                                    ),
                                    limit=profile.max_question_seeds,
                                )
                                # Ranking receives the complete compatible candidate pool,
                                # including the first candidate beyond the semantic seed cut.
                                # Map ranked IDs against the pinned graph rather than the
                                # already-truncated semantic selection so the bounded
                                # unproven-route opportunity can take effect.
                                ranked_nodes = resolve_ranked_seed_nodes(
                                    graph_snapshot,
                                    utility_ranking,
                                )
                                if profile.utility_seed_mode in {
                                    UtilitySeedMode.evaluation,
                                    UtilitySeedMode.active,
                                }:
                                    seeds = ranked_nodes
                                    preserve_seed_order = True
                            except (KeyError, RuntimeError, ValueError):
                                utility_ranking = SeedRankingResult(
                                    policy_version="wiki-seed-ranking.v1",
                                    ranked=(),
                                    fallback="integrity_fallback",
                                )
                    traversal = traverse_question_graph(
                        snapshot=graph_snapshot,
                        seeds=seeds,
                        current_source_states=source_states,
                        generation=request.generation,
                        current_scope=routing_scope,
                        now=routing_now,
                        profile=profile,
                        cancellation_requested=lambda: request.cancellation.cancelled,
                        preserve_seed_order=preserve_seed_order,
                    )
                    if seed_diagnostics:
                        traversal = QuestionTraversalResult.model_validate(
                            {
                                **traversal.model_dump(mode="json"),
                                "diagnostics": tuple(
                                    dict.fromkeys((*seed_diagnostics, *traversal.diagnostics))
                                ),
                            }
                        )
                    graph_states = resolved_traversal_states(
                        traversal, current_source_states=source_states
                    )
                    graph_diagnostics = traversal.model_dump(mode="json")
                    if seed_shadow is not None:
                        graph_diagnostics["seed_shadow"] = seed_shadow.model_dump(mode="json")
                    if utility_ranking is not None:
                        graph_diagnostics["seed_utility"] = utility_ranking.model_dump(mode="json")
                    if preserve_seed_order:
                        graph_diagnostics["ranked_traversal"] = (
                            ranked_question_traversal_result(traversal).model_dump(mode="json")
                        )
                elif graph_error is not None:
                    graph_diagnostics = {"graph_error": graph_error}
            if fresh_retrieval_enabled:
                candidate_lanes.append("fresh_retrieval")
            if self.partial_continuation_states:
                candidate_lanes.append("partial_continuation")
            verified_pair = None
            if (request.passage_informed_search and profile.answer_memory_enabled
                    and fresh_retrieval_enabled and not self.partial_continuation_states
                    and answer_memory.origins and self.current_semantic_profile_digest):
                verified_pair = connection_ranking.choose(
                    request=request, memory=answer_memory, predecisions=predecisions,
                    semantics=current_answer_semantics, profile_digest=self.current_semantic_profile_digest,
                    graph_allows=check_reuse_graph, now=self.now(),
                )
            union_provider = _LaneUnionProvider(
                continuation_states=self.partial_continuation_states,
                verified_pair=verified_pair,
                answer_memory=answer_memory,
                graph_states=graph_states,
                fresh_providers=(self.corpus_providers if fresh_retrieval_enabled else ()),
                maximum_candidates=profile.max_total_candidates,
                final_evidence_limit=profile.final_evidence_limit,
                passage_search_enabled=request.passage_informed_search and request.semantic_authoritative,
                graph_enabled=profile.graph_routing_enabled,
                fresh_enabled=fresh_retrieval_enabled,
                graph_diagnostics=graph_diagnostics,
                fusion_policy_version=(self.answer_memory_lane_policy.fusion_policy_version),
                answer_memory_lane_policy_digest=canonical_digest(self.answer_memory_lane_policy),
            )
            providers = (cast(RuntimeRetrievalProvider, union_provider),)

        report_question_progress(
            self.progress,
            stage=QuestionProgressStage.exploring_graph,
            status=(
                QuestionProgressStatus.completed
                if profile.graph_routing_enabled
                else QuestionProgressStatus.skipped
            ),
            safe_message=(
                (
                    "Familiar graph routes supplied current sources; wider search remains available."
                    if traversal is not None and traversal.surviving_source_leaf_ids
                    else "No familiar graph route supplied current sources; continuing safely."
                )
                if profile.graph_routing_enabled
                else "Question-graph routing is disabled for this question."
            ),
        )
        if direct is not None or not fresh_retrieval_enabled:
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.searching_documents,
                status=QuestionProgressStatus.skipped,
                safe_message=(
                    "A current verified memory answer avoided a full document search."
                    if direct is not None
                    else (
                        "Revalidated research from a prior verified answer avoided a "
                        "full document search."
                        if answer_memory_research_reused
                        else "Fresh document retrieval is disabled for this question."
                    )
                ),
            )
            report_question_progress(
                self.progress,
                stage=QuestionProgressStage.searching_requirements,
                status=QuestionProgressStatus.skipped,
                safe_message=(
                    "Verified memory avoided requirement search."
                    if direct is not None
                    else (
                        "Revalidated research covered the prior verified answer's requirements."
                        if answer_memory_research_reused
                        else "Requirement search is disabled for this question."
                    )
                ),
            )

        # The ordinary runner preserves the same runtime trace and source-admission
        # checks for an exact hit. The dedicated exact-memory audit above is the
        # authoritative completeness proof: it validates the immutable admitted answer
        # against current raw sources instead of asking the weaker legacy reader to
        # reinterpret a compound question. Its provisional disclosure decision must not
        # consume the real session allowance because the text considered for release is
        # the immutable wiki answer rather than newly generated prose.
        provisional_tracker = (
            DisclosureTracker(max_sessions=self.disclosure_tracker.max_sessions)
            if direct is not None
            else self.disclosure_tracker
        )
        execution_request = (
            replace(
                request,
                semantic_authoritative=False,
                allow_qualified_unresolved_answers=False,
                semantic_concurrency_policy=None,
                semantic_concurrency_limit=1,
            )
            if direct is not None
            else request
        )
        if execution_request.passage_informed_search:
            execution_request = replace(
                execution_request,
                passage_fresh_enabled=direct is None and fresh_retrieval_enabled,
                passage_evidence_limit=profile.final_evidence_limit,
            )
        run = self._runner(
            providers,
            disclosure_tracker=provisional_tracker,
            reader_variant=(ReaderVariant.legacy if direct is not None else None),
            report_retrieval_progress=(direct is None and fresh_retrieval_enabled),
            semantic_execution_enabled=(direct is None),
        ).run(execution_request)
        released_outcome = run.terminal_outcome
        effective_disclosure = (
            run.final_answer_artifacts.disclosure
            if run.final_answer_artifacts is not None
            else run.semantic_disclosure
        )
        exact_audit = exact_audits.get(direct[1].revision_id) if direct is not None else None
        current_source_audit_passed = (
            exact_audit.passed
            if exact_audit is not None
            else (
                (run.final_answer_artifacts is not None and run.final_answer_artifacts.audit.passed)
                or (run.semantic_answer is not None and run.semantic_answer.audit_passed)
            )
        )
        stopped = _exact_release_stop(request, released_outcome) if direct is not None else None
        if direct is not None and exact_audit is not None and current_source_audit_passed and stopped is None:
            effective_disclosure = self.disclosure_tracker.evaluate(
                subject_key=request.subject_key or request.request_id,
                tenant_scope=request.tenant_scope,
                query=request.user_query,
                answer_text=direct[1].answer_text,
                policy=request.disclosure_policy,
            )
            exact_audit = audit_exact_memory_revision(
                revision=direct[1],
                query=request.user_query,
                requested_answer_shape=requested_answer_shape,
                generation_id=request.generation.generation_id,
                manifest_digest=request.generation.manifest_digest,
                source_states=source_states,
                current_answer_semantics=current_answer_semantics,
                tenant_scope=request.tenant_scope,
                allowed_access_scope=allowed_access_scope,
                now=self.now(),
                disclosure_passed=(effective_disclosure.status == DisclosureStatus.approved),
                independently_validated_equivalence=(
                    relationship_assessments.get(direct[1].revision_id) is not None
                    and relationship_assessments[direct[1].revision_id].relationship
                    == SemanticWikiQueryRelationship.equivalent
                ),
                allow_content_addressed_rebind=True,
            )
            exact_audits[direct[1].revision_id] = exact_audit
            current_source_audit_passed = exact_audit.passed
        disclosure_passed = (
            effective_disclosure is not None
            and effective_disclosure.status == DisclosureStatus.approved
            and current_source_audit_passed
        )

        def revision_closure_passed(revision_id: str) -> bool:
            audit = exact_audits.get(revision_id)
            return audit is None or audit.passed

        final_decisions = tuple(
            decide_reuse(
                candidate=candidate,
                revision=revision,
                query=request.user_query,
                requested_answer_shape=requested_answer_shape,
                source_states=source_states,
                tenant_scope=request.tenant_scope,
                allowed_access_scope=allowed_access_scope,
                now=self.now(),
                disclosure_passed=(
                    disclosure_passed and revision_closure_passed(revision.revision_id)
                ),
                current_corpus_generation_id=request.generation.generation_id,
                graph_generation_compatible=check_reuse_graph,
                independently_validated_equivalence=(
                    relationship_assessments.get(revision.revision_id) is not None
                    and relationship_assessments[revision.revision_id].relationship
                    == SemanticWikiQueryRelationship.equivalent
                ),
                independently_validated_relatedness=(
                    relationship_assessments.get(revision.revision_id) is not None
                    and relationship_assessments[revision.revision_id].relationship
                    == SemanticWikiQueryRelationship.related
                ),
            )
            for candidate, revision, _decision in predecisions
        )
        if direct is not None:
            # The final source and graph checks can themselves run out of time.
            stopped = stopped or _exact_release_stop(request, released_outcome)
        if stopped is not None:
            released_outcome = stopped
            # Keep negative decisions for audit. An interrupted check cannot
            # authorise publication, even if the preceding lookup approved it.
            final_decisions = tuple(
                decision for decision in final_decisions
                if decision.outcome != WikiReuseOutcome.direct_reuse
            )
            if exact_audit is not None:
                reason = (
                    "current_disclosure_blocked"
                    if stopped.kind == TerminalOutcomeKind.security_blocked
                    and effective_disclosure is not None
                    and effective_disclosure.status != DisclosureStatus.approved
                    else f"current_source_check_{stopped.kind.value}"
                )
                exact_audit = ExactMemoryAudit.model_validate({
                    **exact_audit.model_dump(), "passed": False, "reasons": (reason,), "evidence_ids": (),
                })
        elif direct is not None and exact_audit is not None and effective_disclosure is not None:
            # A predecessor can disappear or a revision can expire during the
            # audit. Only the selected candidate can authorise this release.
            if exact_audit.passed and not any(
                decision.candidate_id == direct[0].candidate_id
                and decision.outcome == WikiReuseOutcome.direct_reuse
                and decision.current_source_leaf_ids == direct[2].current_source_leaf_ids
                for decision in final_decisions
            ):
                exact_audit = ExactMemoryAudit.model_validate({
                    **exact_audit.model_dump(),
                    "passed": False,
                    "reasons": ("final_reuse_decision_rejected",),
                    "evidence_ids": (),
                })
            if effective_disclosure.status == DisclosureStatus.approved and exact_audit.passed:
                evidence_ids = list(exact_audit.evidence_ids)
                released_outcome = TerminalOutcome(
                    request_id=request.request_id,
                    generation_id=request.generation.generation_id,
                    kind=TerminalOutcomeKind.completed,
                    status=CanonicalTerminalStatus.complete,
                    evidence_ids=evidence_ids,
                    answer_text=direct[1].answer_text,
                    diagnostics={
                        "cause": "verified_answer_memory_disclosure_approved",
                        "revision_id": direct[1].revision_id,
                        "current_source_reaudit_passed": True,
                        "exact_memory_audit_version": exact_audit.auditor_version,
                    },
                )
            elif effective_disclosure.status != DisclosureStatus.approved:
                released_outcome = TerminalOutcome(
                    request_id=request.request_id,
                    generation_id=request.generation.generation_id,
                    kind=TerminalOutcomeKind.security_blocked,
                    status=CanonicalTerminalStatus.security_blocked,
                    user_message=(
                        "The verified memory answer was blocked by the current disclosure "
                        "and extraction policy."
                    ),
                    diagnostics={
                        "cause": "verified_answer_memory_disclosure_blocked",
                        "revision_id": direct[1].revision_id,
                        "current_source_reaudit_passed": True,
                        "exact_memory_audit_version": exact_audit.auditor_version,
                        "disclosure_reasons": list(effective_disclosure.reasons),
                    },
                )
            else:
                released_outcome = TerminalOutcome(
                    request_id=request.request_id,
                    generation_id=request.generation.generation_id,
                    kind=TerminalOutcomeKind.insufficient_evidence,
                    status=CanonicalTerminalStatus.insufficient,
                    user_message=(
                        "The stored answer changed eligibility during its current-source "
                        "review and was not released."
                    ),
                    diagnostics={
                        "cause": "verified_answer_memory_reaudit_failed",
                        "revision_id": direct[1].revision_id,
                        "exact_memory_audit_version": exact_audit.auditor_version,
                        "exact_memory_audit_reasons": list(exact_audit.reasons),
                    },
                )
        released_semantics = current_answer_semantics
        if (
            direct is None and released_outcome.kind == TerminalOutcomeKind.completed
            and getattr(self.semantic_answer_slice, "linked_answer_review", False) is True
        ):
            try:
                verified = linked_release_verified(run)
            except ValueError:
                verified = False
            if not verified:
                # A missing identity means ordinary legacy checks in conversation
                # history. An invalid fresh proof must match neither review policy.
                released_semantics = AnswerSemanticsCompatibilityIdentity.create(
                    **current_answer_semantics.model_dump(exclude={"release_policy_version"}),
                    release_policy_version="ragi-release-proof-unavailable.v1",
                )
        contribution = _wiki_contribution_observation(
            store=self.store,
            profile=profile,
            final_decisions=final_decisions,
            selected_revision=(
                direct[1] if direct is not None and released_outcome.answer_text else None
            ),
            traversal=traversal,
            pinned_graph_generation_id=(
                graph_snapshot.generation_id if graph_snapshot is not None else None
            ),
            union_provider=union_provider,
            # Keep admitted originals available when withholding an answer, but
            # assign contribution only to evidence used by a released answer.
            final_evidence_ids=(
                tuple(released_outcome.evidence_ids) if released_outcome.answer_text else ()
            ),
            admitted_source_ids=(
                frozenset(run.admitted_evidence_ids)
                if union_provider is not None and union_provider.passage_search_enabled else None
            ),
        )
        return WikiMemoryRunResult(
            run=run,
            released_outcome=released_outcome,
            effective_disclosure=effective_disclosure,
            wiki_reuse_decisions=final_decisions,
            wiki_lane_used=(
                direct is not None
                or bool(contribution is not None and contribution.answer_memory_origins)
            ),
            full_corpus_search_avoided=not fresh_retrieval_enabled or direct is not None,
            selected_revision=(direct[1] if direct is not None else None),
            evidence_lane_profile=profile,
            request_constraints_digest=constraints_digest,
            pinned_graph_generation_id=(
                graph_snapshot.generation_id if graph_snapshot is not None else None
            ),
            graph_traversal=traversal,
            candidate_lanes_ran=tuple(candidate_lanes),
            exact_memory_shortcut_used=exact_provider is not None,
            exact_memory_audit=exact_audit,
            answer_memory_searched=profile.answer_memory_enabled,
            graph_mutation_allowed=(profile.graph_mutation == MemoryMutationMode.read_write),
            answer_memory_mutation_allowed=(
                profile.answer_memory_mutation == MemoryMutationMode.read_write
            ),
            diagnostics={
                "graph_error": graph_error,
                "previous_answer_prose_used_as_new_evidence": False,
                "answer_memory_candidate_revision_count": len(answer_memory.candidate_revision_ids),
                "answer_memory_surviving_evidence_count": len(answer_memory.states),
                "answer_memory_binding_rejection_count": len(answer_memory.rejections),
                "answer_memory_research_reused": answer_memory_research_reused,
                "wiki_query_relationships": {
                    revision_id: assessment.model_dump(mode="json")
                    for revision_id, assessment in relationship_assessments.items()
                },
                "exact_memory_audit": (
                    exact_audit.model_dump(mode="json") if exact_audit is not None else None
                ),
            },
            wiki_contribution=contribution,
            answer_semantics_compatibility=released_semantics,
            routing_safety_scope=routing_scope,
        )

    def _pin_graph(
        self, profile: EvidenceLaneProfile
    ) -> tuple[QuestionRoutingSnapshot | None, str | None]:
        if not profile.graph_routing_enabled:
            return None, None
        if self.graph_store is None:
            return None, "question_graph_store_unavailable"
        try:
            snapshot = self.graph_store.active_snapshot()
            if snapshot is not None and snapshot.policy_version != QUESTION_ROUTING_POLICY_VERSION:
                return None, "question_graph_rejected:unsupported_policy"
            return snapshot, None
        except (OSError, RuntimeError, ValueError) as exc:
            return None, f"question_graph_rejected:{type(exc).__name__}"

    def _runner(
        self,
        providers: Sequence[RuntimeRetrievalProvider],
        *,
        allow_no_evidence_lane: bool = False,
        disclosure_tracker: DisclosureTracker | None = None,
        reader_variant: ReaderVariant | None = None,
        report_retrieval_progress: bool = True,
        semantic_execution_enabled: bool = True,
    ) -> DeterministicRequestRunner:
        selected_reader = reader_variant or self.reader_variant
        return DeterministicRequestRunner(
            providers=providers,
            stages=self.stages,
            follow_up_proposer=(self.follow_up_proposer if semantic_execution_enabled else None),
            semantic_sufficiency_assessor=(
                self.semantic_sufficiency_assessor if semantic_execution_enabled else None
            ),
            semantic_answer_reviewer=(
                self.semantic_answer_reviewer if semantic_execution_enabled else None
            ),
            answer_repairer=self.answer_repairer if semantic_execution_enabled else None,
            reader_variant=selected_reader,
            semantic_requirement_grounder=(
                self.semantic_requirement_grounder
                if selected_reader != ReaderVariant.legacy
                else None
            ),
            semantic_answer_slice=(
                self.semantic_answer_slice if selected_reader != ReaderVariant.legacy else None
            ),
            disclosure_tracker=disclosure_tracker or self.disclosure_tracker,
            allow_no_evidence_lane=allow_no_evidence_lane,
            progress=self.progress,
            report_retrieval_progress=report_retrieval_progress,
            structural_recovery_policy=self.structural_recovery_policy,
            reference_traversal_policy=self.reference_traversal_policy,
            semantic_reference_resolver=(
                self.semantic_reference_resolver if semantic_execution_enabled else None
            ),
            referenced_figure_dispatcher=(
                self.referenced_figure_dispatcher if semantic_execution_enabled else None
            ),
            referenced_figure_trace_sink=(
                self.referenced_figure_trace_sink if semantic_execution_enabled else None
            ),
        )


def request_constraints_digest(
    *,
    request: RunnerRequest,
    allowed_access_scope: frozenset[str],
    requested_answer_shape: str,
) -> str:
    """Hash every durable request constraint that can change eligible evidence."""

    return canonical_digest(
        {
            "allowed_access_scope": sorted(allowed_access_scope),
            "allowed_access_classes": sorted(item.value for item in request.allowed_access_classes),
            "allowed_document_ids": sorted(request.allowed_document_ids),
            "minimum_source_authority": int(request.minimum_source_authority),
            "allow_unverified_extraction": request.allow_unverified_extraction,
            "minimum_query_term_overlap": request.minimum_query_term_overlap,
            "reader_profile_id": request.reader_profile_id,
            "requested_answer_shape": requested_answer_shape,
            "disclosure_policy": request.disclosure_policy.model_dump(mode="json"),
            "temporal_conflict_policy": request.temporal_conflict_policy.model_dump(mode="json"),
            "pinned_scope_digest": request.pinned_scope_digest,
            "question_requirement_plan_id": (
                request.question_requirement_plan.plan_id
                if request.question_requirement_plan is not None
                else None
            ),
            "answer_contract_digest": (
                request.question_requirement_plan.answer_contract_digest
                if request.question_requirement_plan is not None
                else None
            ),
            "answer_contract_review_digest": (
                request.question_requirement_plan.answer_contract_review_digest
                if request.question_requirement_plan is not None
                else None
            ),
            "semantic_pipeline_profile_id": request.semantic_pipeline_profile_id,
            "semantic_authoritative": request.semantic_authoritative,
        }
    )


def routing_safety_scope_for_request(
    *,
    request: RunnerRequest,
    logical_body_id: str,
    library_namespace: str,
    allowed_access_scope: frozenset[str],
    requested_answer_shape: str,
) -> RoutingSafetyScope:
    """Construct graph eligibility without sampled-plan or operational identities."""

    temporal_policy = request.temporal_conflict_policy
    return current_routing_safety_scope(
        logical_body_id=logical_body_id,
        tenant_scope=request.tenant_scope,
        library_namespace=library_namespace,
        corpus_generation_id=request.generation.generation_id,
        corpus_manifest_digest=request.generation.manifest_digest,
        allowed_access_scope=tuple(sorted(allowed_access_scope)),
        allowed_access_classes=tuple(sorted(item.value for item in request.allowed_access_classes)),
        allowed_document_ids=tuple(sorted(request.allowed_document_ids)),
        minimum_source_authority=int(request.minimum_source_authority),
        allow_unverified_extraction=request.allow_unverified_extraction,
        temporal_policy={
            "enabled": temporal_policy.enabled,
            "query_time": (
                temporal_policy.query_time.isoformat()
                if temporal_policy.query_time is not None
                else None
            ),
            "policy_version": temporal_policy.policy_version,
        },
        conflict_policy={
            "policy_version": temporal_policy.policy_version,
            "materiality_terms": sorted(
                tuple(sorted(item.required_terms)) for item in temporal_policy.materiality
            ),
        },
        pinned_scope_digest=request.pinned_scope_digest,
        effective_answer_shape=requested_answer_shape,
        disclosure_policy=request.disclosure_policy.model_dump(mode="json"),
    )


def _build_answer_memory_lane(
    *,
    predecisions: Sequence[tuple[Any, WikiRevision, WikiReuseDecision]],
    source_states: dict[str, CurrentSourceState],
    request: RunnerRequest,
    routing_scope: RoutingSafetyScope,
    policy: AnswerMemoryLanePolicy,
    now: str,
) -> _AnswerMemoryLaneResult:
    states: dict[str, CurrentSourceState] = {}
    origins: list[AnswerMemoryEvidenceOrigin] = []
    candidate_revisions: list[str] = []
    candidate_evidence: list[str] = []
    rejections: list[AnswerMemoryBindingRejection] = []
    diagnostics: list[str] = []
    selected = [
        (revision, decision)
        for _candidate, revision, decision in predecisions
        if decision.outcome in {WikiReuseOutcome.direct_reuse, WikiReuseOutcome.augment_rag}
    ]
    if len(selected) > policy.max_revisions:
        diagnostics.append("answer_memory_revision_limit_reached")
    for revision, decision in selected[: policy.max_revisions]:
        if request.cancellation.cancelled:
            diagnostics.append("answer_memory_cancelled")
            break
        candidate_revisions.append(revision.revision_id)
        common_reasons: list[str] = []
        try:
            revision_content_identity_valid = revision.revision_id == wiki_revision_id_for_payload(
                revision.model_dump(mode="json")
            )
        except ValueError:
            revision_content_identity_valid = False
        if not revision_content_identity_valid:
            common_reasons.append("revision_content_identity_invalid")
        identity = revision.answer_semantics_compatibility
        if identity is None or identity.logical_body_id != routing_scope.logical_body_id:
            common_reasons.append("logical_body_changed")
        if revision.status != WikiRevisionStatus.active or revision.legal_deletion:
            common_reasons.append("revision_inactive")
        if revision.conflicts:
            common_reasons.append("revision_conflicting")
        try:
            if _parse_memory_time(now) >= _parse_memory_time(revision.expires_at):
                common_reasons.append("revision_expired")
        except ValueError:
            common_reasons.append("revision_timestamp_invalid")
        if (
            revision.corpus_generation_id != request.generation.generation_id
            and not decision.source_rehydrated
        ):
            common_reasons.append("corpus_generation_changed")
        if (
            revision.corpus_manifest_digest != request.generation.manifest_digest
            and not (
                revision.corpus_generation_id != request.generation.generation_id
                and decision.source_rehydrated
            )
        ):
            common_reasons.append("corpus_manifest_changed")
        if revision.tenant_scope != request.tenant_scope:
            common_reasons.append("tenant_changed")
        if not set(revision.access_scope).issubset(routing_scope.allowed_access_scope):
            common_reasons.append("revision_access_changed")
        verified_claims_by_evidence_id = {
            evidence_id: tuple(
                claim for claim in revision.claim_bindings if evidence_id in claim.evidence_ids
            )
            for evidence_id in {
                evidence_id
                for claim in revision.claim_bindings
                for evidence_id in claim.evidence_ids
            }
        }
        for binding in revision.citation_bindings:
            state = source_states.get(binding.source_leaf_id)
            if (
                state is None
                and revision.corpus_generation_id
                != request.generation.generation_id
            ):
                matches = tuple(
                    candidate
                    for candidate in find_source_identity_matches(
                        source_states,
                        document_id=binding.document_id,
                        content_digest=binding.source_content_digest,
                        citation_label=binding.citation_label,
                    )
                    if candidate.source_leaf.evidence_id
                    in decision.current_source_leaf_ids
                )
                if len(matches) == 1:
                    state = matches[0]
            leaf_id = (
                state.source_leaf.evidence_id
                if state is not None
                else binding.source_leaf_id
            )
            if leaf_id not in candidate_evidence:
                candidate_evidence.append(leaf_id)
            reasons = list(common_reasons)
            verified_claims = verified_claims_by_evidence_id.get(binding.evidence_id, ())
            if not verified_claims:
                reasons.append("binding_not_in_verified_claim_closure")
            elif any(
                binding.source_leaf_id not in claim.source_leaf_ids
                or claim.source_content_digests.get(binding.source_leaf_id)
                != binding.source_content_digest
                for claim in verified_claims
            ):
                reasons.append("claim_binding_content_changed")
            if binding.evidence_id != leaf_id:
                if binding.evidence_id != binding.source_leaf_id:
                    reasons.append("binding_identity_changed")
            if state is None:
                reasons.append("current_source_missing")
            else:
                leaf = state.source_leaf
                source_policy = state.source_policy
                if leaf.document_id != binding.document_id:
                    reasons.append("source_document_changed")
                if source_policy.document_id != binding.document_id:
                    reasons.append("source_policy_document_changed")
                if leaf.content_digest != binding.source_content_digest:
                    reasons.append("source_content_changed")
                if source_policy.content_digest != binding.source_content_digest:
                    reasons.append("source_policy_content_changed")
                if leaf.citation_label != binding.citation_label:
                    reasons.append("citation_label_changed")
                if leaf.generation_id != request.generation.generation_id:
                    reasons.append("source_generation_changed")
                if state.tenant_scope != request.tenant_scope:
                    reasons.append("source_tenant_changed")
                if not set(state.access_scope).issubset(routing_scope.allowed_access_scope):
                    reasons.append("source_access_changed")
                if (
                    routing_scope.allowed_document_ids
                    and leaf.document_id not in routing_scope.allowed_document_ids
                ):
                    reasons.append("document_scope_changed")
                if source_policy.access_class.value not in routing_scope.allowed_access_classes:
                    reasons.append("access_class_changed")
                if int(source_policy.source_authority) < routing_scope.minimum_source_authority:
                    reasons.append("source_authority_insufficient")
                if (
                    leaf.extraction_assurance.value == "unverified"
                    and not routing_scope.allow_unverified_extraction
                ):
                    reasons.append("extraction_unverified")
                if source_policy.document_status.value != "active":
                    reasons.append("source_policy_inactive")
                for blocked, reason in (
                    (state.withdrawn, "source_withdrawn"),
                    (state.licence_expired, "source_licence_expired"),
                    (state.legal_deletion, "source_legally_deleted"),
                    (state.superseded, "source_superseded"),
                    (state.conflicting, "source_conflicting"),
                    (state.quarantined, "source_quarantined"),
                ):
                    if blocked:
                        reasons.append(reason)
            reasons = list(dict.fromkeys(reasons))
            if reasons:
                rejections.append(
                    AnswerMemoryBindingRejection.create(
                        revision_id=revision.revision_id,
                        decision_id=decision.decision_id,
                        source_leaf_id=leaf_id,
                        reasons=tuple(reasons),
                    )
                )
                continue
            assert state is not None
            if leaf_id not in states and len(states) >= policy.max_source_leaves:
                diagnostics.append("answer_memory_leaf_limit_reached")
                rejections.append(
                    AnswerMemoryBindingRejection.create(
                        revision_id=revision.revision_id,
                        decision_id=decision.decision_id,
                        source_leaf_id=leaf_id,
                        reasons=("answer_memory_leaf_limit_reached",),
                    )
                )
                continue
            states.setdefault(leaf_id, state)
            origins.append(
                AnswerMemoryEvidenceOrigin.create(
                    evidence_id=leaf_id,
                    source_leaf_id=leaf_id,
                    source_content_digest=state.source_leaf.content_digest,
                    revision_id=revision.revision_id,
                    decision_id=decision.decision_id,
                    binding_digest=canonical_digest(binding.model_dump(mode="json")),
                )
            )
    return _AnswerMemoryLaneResult(
        states=tuple(states.values()),
        origins=tuple({origin.origin_digest: origin for origin in origins}.values()),
        candidate_revision_ids=tuple(candidate_revisions),
        candidate_evidence_ids=tuple(candidate_evidence),
        rejections=tuple(rejections),
        diagnostics=tuple(dict.fromkeys(diagnostics)),
    )


def _reuses_current_research_across_answer_detail(
    *,
    predecisions: Sequence[tuple[Any, WikiRevision, WikiReuseDecision]],
    answer_memory: _AnswerMemoryLaneResult,
    requested_answer_shape: str,
    current_answer_semantics: AnswerSemanticsCompatibilityIdentity,
) -> bool:
    """Allow fresh prose at another detail only from a complete current evidence closure."""

    current_detail = _answer_detail_from_shape(requested_answer_shape)
    if current_detail is None:
        return False
    rejected_revisions = {rejection.revision_id for rejection in answer_memory.rejections}
    for _candidate, revision, decision in predecisions:
        stored_detail = _answer_detail_from_shape(revision.answer_shape)
        if (
            decision.outcome != WikiReuseOutcome.augment_rag
            or not decision.query_equivalent
            or not decision.source_rehydrated
            or stored_detail is None
            or stored_detail == current_detail
            or revision.revision_id in rejected_revisions
            or revision.answer_semantics_compatibility is None
        ):
            continue
        compatibility_reasons = revision.answer_semantics_compatibility.compare(
            current_answer_semantics
        )
        if any(
            reason
            not in {
                AnswerSemanticsCompatibilityReason.answer_shape_changed,
                AnswerSemanticsCompatibilityReason.answer_detail_changed,
            }
            for reason in compatibility_reasons
        ):
            continue
        retained_ids = {
            origin.source_leaf_id
            for origin in answer_memory.origins
            if origin.revision_id == revision.revision_id
        }
        if set(decision.current_source_leaf_ids).issubset(retained_ids):
            return True
    return False


def _answer_detail_from_shape(answer_shape: str) -> str | None:
    prefix = "source-grounded answer; answer-detail="
    if not answer_shape.startswith(prefix):
        return None
    detail = answer_shape.removeprefix(prefix)
    return detail if detail in {"brief", "standard", "expanded"} else None


def _parse_memory_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("answer-memory timestamps require an explicit timezone")
    return parsed.astimezone(UTC)


def _wiki_contribution_observation(
    *,
    store: WikiStore,
    profile: EvidenceLaneProfile,
    final_decisions: tuple[WikiReuseDecision, ...],
    selected_revision: WikiRevision | None,
    traversal: QuestionTraversalResult | None,
    pinned_graph_generation_id: str | None,
    union_provider: _LaneUnionProvider | None,
    final_evidence_ids: tuple[str, ...],
    admitted_source_ids: frozenset[str] | None = None,
) -> WikiContributionObservation:
    origins = union_provider.contribution_sources() if union_provider else _LaneSources((), (), (), {})
    routed_surviving_ids = origins.graph
    answer_memory_surviving_ids = (
        tuple(
            state.source_leaf.evidence_id for state in union_provider.answer_memory.states
        )
        if union_provider is not None
        else ()
    )
    routed_candidate_ids = traversal.candidate_source_leaf_ids if traversal is not None else ()
    fresh_ids = tuple(origins.fresh)
    continuation_ids = origins.continuation
    if selected_revision is not None:
        admitted_ids = tuple(
            dict.fromkeys(binding.source_leaf_id for binding in selected_revision.citation_bindings)
        )
    else:
        admitted_ids = tuple(
            key for key in origins.returned if admitted_source_ids is None or key in admitted_source_ids
        )
    final_ids = tuple(dict.fromkeys(final_evidence_ids))
    admitted_ids = tuple(dict.fromkeys((*admitted_ids, *final_ids)))
    routed = set(routed_surviving_ids)
    answer_memory_ids = set(answer_memory_surviving_ids)
    fresh = set(fresh_ids)
    continuations = set(continuation_ids)
    lineages: list[EvidenceContributionLineage] = []
    for evidence_id in admitted_ids:
        immediate: list[EvidenceImmediateOrigin] = []
        roots: list[EvidenceRootOrigin] = []
        providers: tuple[str, ...] = ()
        if selected_revision is not None:
            immediate.append(EvidenceImmediateOrigin.exact_answer_memory)
            roots.append(EvidenceRootOrigin.wiki_graph)
        if evidence_id in routed:
            immediate.append(EvidenceImmediateOrigin.question_graph)
            roots.append(EvidenceRootOrigin.wiki_graph)
        if evidence_id in answer_memory_ids:
            immediate.append(EvidenceImmediateOrigin.answer_memory)
            roots.append(EvidenceRootOrigin.wiki_graph)
        if evidence_id in fresh:
            immediate.append(EvidenceImmediateOrigin.fresh_retrieval)
            roots.append(EvidenceRootOrigin.fresh)
            providers = origins.fresh.get(evidence_id, ())
        if evidence_id in continuations:
            immediate.append(EvidenceImmediateOrigin.partial_continuation)
            roots.append(EvidenceRootOrigin.partial_continuation)
        if not immediate:
            immediate.append(EvidenceImmediateOrigin.unattributed)
            roots.append(EvidenceRootOrigin.unattributed)
        lineages.append(
            EvidenceContributionLineage(
                evidence_id=evidence_id,
                immediate_origins=tuple(dict.fromkeys(immediate)),
                root_origins=tuple(dict.fromkeys(roots)),
                provider_names=providers,
            )
        )
    lineage_by_id = {item.evidence_id: item for item in lineages}
    counts = {"routed": 0, "fresh": 0, "shared": 0, "unattributed": 0}
    for evidence_id in final_ids:
        lineage_roots = set(lineage_by_id[evidence_id].root_origins)
        is_routed = EvidenceRootOrigin.wiki_graph in lineage_roots
        is_fresh = EvidenceRootOrigin.fresh in lineage_roots
        if is_routed and is_fresh:
            counts["shared"] += 1
        elif is_routed:
            counts["routed"] += 1
        elif is_fresh:
            counts["fresh"] += 1
        else:
            counts["unattributed"] += 1
    direct = next(
        (item for item in final_decisions if item.outcome == WikiReuseOutcome.direct_reuse),
        None,
    )
    exact_revision = selected_revision if direct is not None else None
    return WikiContributionObservation(
        wiki_generation_id=store.active_generation_id(),
        question_graph_generation_id=pinned_graph_generation_id,
        answer_memory_enabled=profile.answer_memory_enabled,
        graph_routing_enabled=profile.graph_routing_enabled,
        fresh_retrieval_enabled=profile.fresh_retrieval_enabled,
        exact_memory_shortcut_enabled=profile.exact_memory_shortcut_enabled,
        candidates=tuple(
            WikiCandidateContribution(
                candidate_id=item.candidate_id,
                outcome=item.outcome.value,
                reasons=tuple(item.reasons),
            )
            for item in final_decisions
        ),
        matched_question_ids=(traversal.visited_question_ids if traversal is not None else ()),
        routed_candidate_evidence_ids=routed_candidate_ids,
        routed_surviving_evidence_ids=routed_surviving_ids,
        answer_memory_candidate_revision_ids=(
            union_provider.answer_memory.candidate_revision_ids
            if union_provider is not None
            else ()
        ),
        answer_memory_candidate_evidence_ids=(
            union_provider.answer_memory.candidate_evidence_ids
            if union_provider is not None
            else ()
        ),
        answer_memory_surviving_evidence_ids=answer_memory_surviving_ids,
        answer_memory_binding_rejections=(
            union_provider.answer_memory.rejections if union_provider is not None else ()
        ),
        answer_memory_diagnostics=(
            union_provider.answer_memory.diagnostics if union_provider is not None else ()
        ),
        answer_memory_lane_policy_digest=(
            union_provider.answer_memory_lane_policy_digest if union_provider is not None else None
        ),
        lane_fusion_policy_version=(
            union_provider.fusion_policy_version if union_provider is not None else None
        ),
        fresh_candidate_evidence_ids=fresh_ids,
        admitted_evidence_ids=admitted_ids,
        final_used_evidence_ids=final_ids,
        lineages=tuple(lineages),
        answer_memory_origins=tuple(
            origin
            for origin in (
                union_provider.answer_memory.origins if union_provider is not None else ()
            )
            if origin.evidence_id in admitted_ids
        ),
        exact_reused_revision_id=(
            exact_revision.revision_id if exact_revision is not None else None
        ),
        exact_reused_answer_digest=(
            text_digest(exact_revision.answer_text) if exact_revision is not None else None
        ),
        explicitly_skipped_stages=(
            ("fresh_retrieval", "answer_generation") if exact_revision is not None else ()
        ),
        routed_only_final_count=counts["routed"],
        fresh_only_final_count=counts["fresh"],
        shared_final_count=counts["shared"],
        unattributed_final_count=counts["unattributed"],
    )


def graph_allows_exact_answer_reuse(
    snapshot: QuestionRoutingSnapshot | None,
    revision: WikiRevision,
    *,
    graph_store: QuestionGraphStore | None,
) -> bool:
    """Allow exact reuse when this question's authenticated routes are unchanged.

    A graph successor may add entirely unrelated questions or incoming routes. Those
    changes cannot alter the evidence reachable from this exact question. Changes to
    the question's own outgoing closure remain a reuse blocker, including a changed
    descendant question, edge, or source-leaf identity.
    """

    if snapshot is None:
        return False
    node = next(
        (item for item in snapshot.nodes if item.active_revision_id == revision.revision_id),
        None,
    )
    audit = next(
        (item for item in snapshot.answer_audits if item.revision_id == revision.revision_id),
        None,
    )
    if node is None or audit is None or not audit.graph_written:
        return False
    if audit.published_graph_sequence == snapshot.sequence:
        return True
    if audit.published_graph_sequence > snapshot.sequence or graph_store is None:
        return False

    published_snapshot = _ancestor_graph_snapshot_at_sequence(
        graph_store=graph_store,
        active_snapshot=snapshot,
        sequence=audit.published_graph_sequence,
    )
    if published_snapshot is None:
        return False
    published_audit = next(
        (
            item
            for item in published_snapshot.answer_audits
            if item.revision_id == revision.revision_id
        ),
        None,
    )
    if published_audit != audit:
        return False
    return _outgoing_graph_projection(published_snapshot, audit.question_id) == (
        _outgoing_graph_projection(snapshot, audit.question_id)
    )


def _ancestor_graph_snapshot_at_sequence(
    *,
    graph_store: QuestionGraphStore,
    active_snapshot: QuestionRoutingSnapshot,
    sequence: int,
) -> QuestionRoutingSnapshot | None:
    current = active_snapshot
    visited = {current.generation_id}
    while current.sequence > sequence:
        predecessor_id = current.predecessor_generation_id
        if predecessor_id is None or predecessor_id in visited:
            return None
        visited.add(predecessor_id)
        try:
            current = graph_store.load_snapshot(predecessor_id)
        except (OSError, RuntimeError, ValueError):
            return None
    return current if current.sequence == sequence else None


def _outgoing_graph_projection(
    snapshot: QuestionRoutingSnapshot,
    root_question_id: str,
) -> str | None:
    nodes_by_id = {item.question_id: item for item in snapshot.nodes}
    edges_by_source: dict[str, list[Any]] = {}
    for edge in snapshot.edges:
        edges_by_source.setdefault(edge.source_question_id, []).append(edge)
    pending = [root_question_id]
    visited: set[str] = set()
    projected_nodes: list[dict[str, Any]] = []
    projected_edges: list[dict[str, Any]] = []
    while pending:
        question_id = pending.pop()
        if question_id in visited:
            continue
        node = nodes_by_id.get(question_id)
        if node is None:
            return None
        visited.add(question_id)
        projected_nodes.append(node.model_dump(mode="json"))
        for edge in sorted(
            edges_by_source.get(question_id, ()), key=lambda item: item.edge_id
        ):
            projected_edges.append(edge.model_dump(mode="json"))
            if edge.target_question_id is not None:
                pending.append(edge.target_question_id)
    return canonical_digest(
        {
            "nodes": sorted(projected_nodes, key=lambda item: str(item["question_id"])),
            "edges": sorted(projected_edges, key=lambda item: str(item["edge_id"])),
        }
    )


def _fresh_obligation_groups(
    observation: Any, *, query: str, generation: GenerationRef,
) -> tuple[dict[str, tuple[str, ...]], str]:
    """Map planned retrieval associations to actual returned candidate identities.

    These associations protect search coverage, not semantic support. Admission and
    the independent requirement assessment still judge whether a passage answers it.
    """

    diagnostics = observation.diagnostics
    raw_plan = diagnostics.get("retrieval_query_plan")
    if raw_plan is None:
        return {}, "not_supplied"
    try:
        plan = RetrievalQueryPlan.model_validate(raw_plan)
    except ValueError:
        return {}, "invalid_query_plan"
    if plan.query_digest != text_digest(query) or plan.lanes[0].query != query:
        return {}, "query_mismatch"
    contributions = diagnostics.get("obligation_lane_contributions")
    routes = diagnostics.get("selected_routes")
    if not isinstance(contributions, dict) or not isinstance(routes, (list, tuple)):
        return {}, "invalid_route_metadata"
    if set(contributions) - set(plan.obligation_ids):
        return {}, "unknown_obligation"
    by_leaf_id = {leaf.leaf_id: leaf for leaf in observation.source_leaves}
    candidate_ids = set(observation.candidate_source_leaf_ids)
    by_route: dict[str, tuple[str, ...]] = {}
    for route in routes:
        if not isinstance(route, dict) or not isinstance(route.get("index_document_id"), str):
            return {}, "invalid_route_metadata"
        source_ids = route.get("source_leaf_ids")
        if not isinstance(source_ids, (list, tuple)) or any(not isinstance(item, str) for item in source_ids):
            return {}, "invalid_route_metadata"
        if set(source_ids) - set(by_leaf_id):
            return {}, "unknown_route_source"
        leaves = tuple(by_leaf_id[item] for item in source_ids)
        if any(leaf.generation_id != generation.generation_id for leaf in leaves):
            return {}, "generation_mismatch"
        route_id = route["index_document_id"]
        if route_id in by_route:
            return {}, "duplicate_route"
        by_route[route_id] = tuple(
            leaf.evidence_id for leaf in leaves
            if leaf.leaf_id in candidate_ids and leaf.source_modality != "heading"
        )
    raw_hits = diagnostics.get("fused_retrieval_hits", [])
    if not isinstance(raw_hits, (list, tuple)):
        return {}, "invalid_fused_hits"
    try:
        hits = tuple(FusedRetrievalHit.model_validate(item) for item in raw_hits)
    except ValueError:
        return {}, "invalid_fused_hits"
    hits_by_route = {f"index-document:{hit.representation_id}": hit for hit in hits}
    if len(hits_by_route) != len(hits):
        return {}, "duplicate_fused_hit"
    groups: dict[str, tuple[str, ...]] = {}
    for obligation_id in plan.obligation_ids:
        route_ids = contributions.get(obligation_id, [])
        if not isinstance(route_ids, (list, tuple)) or any(not isinstance(item, str) for item in route_ids):
            return {}, "invalid_obligation_metadata"
        if set(route_ids) - set(by_route):
            return {}, "unknown_obligation_route"
        lane_ids = {lane.lane_id for lane in plan.lanes if obligation_id in lane.obligation_ids}

        rank_by_route: dict[str, tuple[int, int]] = {}
        for position, route_id in enumerate(route_ids):
            hit = hits_by_route.get(route_id)
            native_ranks = (
                [item.native_rank for item in hit.contributions if item.lane_id in lane_ids]
                if hit is not None else []
            )
            rank_by_route[route_id] = min(native_ranks, default=1_000_000), position
        ranked_routes = sorted(route_ids, key=rank_by_route.__getitem__)
        # Protect the strongest selected route for this particular obligation.
        # A weak incidental contribution to another lane is not a substitute.
        representative = next((by_route[route_id] for route_id in ranked_routes if by_route[route_id]), ())
        if representative:
            groups[obligation_id] = representative
    return groups, "validated_associations"


def _select_union_evidence(
    ordered_ids: list[str], *, leaves: dict[str, Any],
    obligation_groups: dict[str, tuple[str, ...]], limit: int, saved: RetrievalObservationLike | None = None,
) -> list[str]:
    """Keep distinct planned evidence representatives within the unchanged cap."""

    if not obligation_groups:
        return keep_required_companions(ordered_ids, saved, limit=limit)
    cap = limit
    if saved is not None:
        limit = len(ordered_ids)
    ranked = [item for item in ordered_ids if leaves[item].source_modality != "heading"]
    selected = ranked[:min(1, limit)]
    for associated_ids in obligation_groups.values():
        if len(selected) >= limit:
            break
        # Only the route's matched page represents this search obligation.
        # Other pages are context siblings, not interchangeable matches.
        if associated_ids and associated_ids[0] not in selected:
            selected.append(associated_ids[0])
    for evidence_id in (*ranked, *ordered_ids):
        if len(selected) >= limit:
            break
        if evidence_id not in selected:
            selected.append(evidence_id)
    return keep_required_companions(selected, saved, limit=cap)


def _merge_source(
    *,
    leaves: dict[str, Any],
    texts: dict[str, str],
    policies: dict[str, Any],
    source_leaf: Any,
    source_text: str,
    source_policy: Any,
) -> None:
    evidence_id = source_leaf.evidence_id
    if evidence_id in leaves and (
        leaves[evidence_id] != source_leaf
        or texts[evidence_id] != source_text
        or policies[evidence_id] != source_policy
    ):
        raise ValueError(f"candidate lanes disagree on source leaf {evidence_id!r}")
    leaves[evidence_id] = source_leaf
    texts[evidence_id] = source_text
    policies[evidence_id] = source_policy


def _query_relevance(query: str, source_text: str) -> float:
    query_terms = set(query.casefold().split())
    source_terms = set(source_text.casefold().split())
    return len(query_terms & source_terms) / len(query_terms) if query_terms else 0.0


def _reciprocal_rank_fusion_score(
    evidence_id: str,
    *,
    continuation_ranks: dict[str, int] | None = None,
    answer_memory_ranks: dict[str, int] | None = None,
    graph_ranks: dict[str, int],
    fresh_ranks: dict[str, int],
    rank_constant: int = 60,
) -> float:
    """Fuse lane order without replacing each lane's stronger native ranker."""

    return sum(
        1 / (rank_constant + ranks[evidence_id])
        for ranks in (
            continuation_ranks or {},
            answer_memory_ranks or {},
            graph_ranks,
            fresh_ranks,
        )
        if evidence_id in ranks
    )


__all__ = [
    "COMPATIBILITY_EVIDENCE_LANES",
    "CallableSourceResolver",
    "CurrentSourceResolver",
    "WikiMemoryCoordinator",
    "WikiMemoryRunResult",
    "request_constraints_digest",
    "routing_safety_scope_for_request",
]
