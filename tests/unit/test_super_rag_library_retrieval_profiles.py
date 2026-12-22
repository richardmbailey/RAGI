from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import super_rag.library.provider as provider_module
from super_rag.library.contracts import (
    CorpusSnapshot,
    QuestionPerformanceObservation,
    StoredDocument,
)
from super_rag.library.provider import (
    LEGACY_HYBRID_CONTROL_PROFILE,
    LOCAL_PARAGRAPH_RETRIEVAL_CAPABILITY,
    PRODUCTION_LIBRARY_EFFICIENCY,
    RAGI_BM25_PROFILE,
    RAGI_DECOMPOSED_JOINT_EVIDENCE_PROFILE,
    RAGI_DECOMPOSED_TABLE_ROUTING_PROFILE,
    RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE,
    RAGI_HYBRID_QWEN3_4B_CLEAN_DENSE_FLOOR_PROFILE,
    RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PARAGRAPH_V4_PROFILE,
    RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PILOT_DEPTH32_PROFILE,
    RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PROFILE,
    RAGI_JOINT_EVIDENCE_PROFILE,
    RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
    RAGI_SOURCE_QUOTA_PROFILE,
    THOROUGH_LIBRARY_EFFICIENCY_CONTROL,
    LocalLibraryIndexCache,
    LocalLibraryProvider,
    caption_discovery_enabled_for_profile,
    library_efficiency_profile_by_id,
    library_retrieval_profile_by_id,
)
from super_rag.library.workflow import _question_learned_retrieval_observation
from super_rag.retrieval.contracts import GenerationRef, canonical_digest, text_digest
from super_rag.retrieval.evidence_recovery import (
    CandidateRequirementAssessment,
    EvidenceContribution,
    EvidenceRecoveryProposal,
    EvidenceRecoverySelection,
    EvidenceSetResolution,
    JointEvidenceSetProposal,
    QueryDecompositionProposal,
    QuerySubqueryProposal,
    RetrievalPoolCandidate,
    RetrievalProfileKind,
    candidate_pool_digest,
    compile_query_decomposition,
    select_joint_evidence_set,
)
from super_rag.retrieval.learned_retrieval_contracts import (
    FusionKind,
    FusionMethodWeight,
    FusionProfile,
    RetrievalMethod,
)
from super_rag.retrieval.local_index import RAGI_PARAGRAPH_BM25_CONFIGURATION, IndexedLeaf
from super_rag.semantic.contracts import (
    SemanticDecisionAction,
    SemanticDecisionRecord,
    SemanticDecisionStage,
)


def test_caption_discovery_pilot_profile_is_a_fresh_depth32_qwen_identity() -> None:
    historical = RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PILOT_DEPTH32_PROFILE
    successor = RAGI_HYBRID_QWEN3_4B_CAPTION_DISCOVERY_PILOT_PROFILE

    assert canonical_digest(historical.model_dump(mode="json")) == (
        "sha256:508de4b97f81b522643e13bde0cfb695e2a75102d76953ae8a7428f3a0b8e280"
    )
    assert successor.profile_id == (
        "ragi-learned-hybrid-qwen3-4b-reranker-clean-pilot-depth32-caption-discovery.v1"
    )
    assert successor.model_dump(exclude={"profile_id"}) == historical.model_dump(
        exclude={"profile_id"}
    )
    assert library_retrieval_profile_by_id(successor.profile_id) == successor
    assert successor.reranker_profile is not None
    assert successor.reranker_profile == historical.reranker_profile
    assert caption_discovery_enabled_for_profile(successor)
    assert not caption_discovery_enabled_for_profile(historical)
    assert not caption_discovery_enabled_for_profile(
        successor.model_copy(update={"candidate_pool_depth": 31})
    )


def _document(suffix: str, name: str) -> StoredDocument:
    return StoredDocument(
        raw_digest="sha256:" + suffix * 64,
        document_id=f"document:{suffix}",
        document_version="v1",
        original_name=name,
        artifact_directory=f"filestore/{suffix}",
        reconstruction_id=f"reconstruction:{suffix}",
        ingested_at="2026-08-03T00:00:00Z",
    )


def _leaf(
    suffix: str,
    document: str,
    text: str,
    rank: int,
    *,
    heading: tuple[str, ...] = (),
    routing_context: tuple[str, ...] = (),
    page_index: int | None = None,
    modality: str = "text",
) -> IndexedLeaf:
    return IndexedLeaf(
        leaf_id=f"leaf:{suffix}",
        generation_id="generation:profiles",
        document_id=f"document:{document}",
        text=text,
        content_digest=text_digest(text),
        heading_path=heading,
        routing_context=routing_context,
        page_index=rank if page_index is None else page_index,
        element_ids=(f"element:{suffix}",),
        source_order=rank,
        modality=modality,
    )


def _snapshot() -> CorpusSnapshot:
    generation = GenerationRef(
        generation_id="generation:profiles",
        manifest_digest="sha256:" + "1" * 64,
        corpus_root_digest="sha256:" + "2" * 64,
        activation_sequence=1,
    )
    return CorpusSnapshot(
        generation=generation,
        created_at="2026-08-03T00:00:00Z",
        documents=(
            _document("a", "Alpha News.pdf"),
            _document("b", "Beta Report.pdf"),
            _document("c", "Gamma Review.pdf"),
        ),
        leaves=(
            _leaf("a1", "a", "common policy baseline", 0),
            _leaf("b1", "b", "common policy background", 1),
            _leaf("c1", "c", "common policy context", 2),
            _leaf("a2", "a", "common policy rare successor detail", 3),
            _leaf("b2", "b", "common policy effective date detail", 4),
            _leaf("c2", "c", "miscellaneous appendix", 5),
        ),
    )


def test_requirement_wave_declares_batch_scheduling_and_language_fallback() -> None:
    assert LOCAL_PARAGRAPH_RETRIEVAL_CAPABILITY.selected_mode == "batch"
    assert "concurrent" not in LOCAL_PARAGRAPH_RETRIEVAL_CAPABILITY.supported_modes

    english = (SimpleNamespace(declared_language="en"),)
    unknown = (SimpleNamespace(declared_language=None),)
    assert (
        provider_module._effective_paragraph_lexical_configuration(
            RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
            english,
        )
        == RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE.lexical_configuration
    )
    assert (
        provider_module._effective_paragraph_lexical_configuration(
            RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
            unknown,
        )
        == RAGI_PARAGRAPH_BM25_CONFIGURATION
    )
    assert provider_module._morphology_status(
        RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
        unknown,
    ).startswith("surface_fallback")


class _JointPlanner:
    def select(
        self,
        *,
        query: str,
        candidates: tuple[RetrievalPoolCandidate, ...],
        source_text_by_candidate_id: dict[str, str],
        final_evidence_depth: int,
        protected_lexical_count: int,
    ):
        del source_text_by_candidate_id
        requirement_ids = ("successor", "date")
        plan = compile_query_decomposition(
            query=query,
            proposal=QueryDecompositionProposal(
                query_digest=text_digest(query),
                requirement_ids=requirement_ids,
                proposer_version="test-joint-planner.v1",
            ),
        )
        by_leaf = {item.leaf_id: item.candidate_id for item in candidates}
        successor = by_leaf["leaf:a2"]
        date = by_leaf["leaf:b2"]
        proposal = EvidenceRecoveryProposal(
            query_digest=plan.query_digest,
            query_plan_id=plan.plan_id,
            candidate_pool_digest=candidate_pool_digest(candidates),
            assessments=(
                CandidateRequirementAssessment(
                    candidate_id=successor,
                    requirement_id="successor",
                    contribution=EvidenceContribution.partial,
                ),
                CandidateRequirementAssessment(
                    candidate_id=date,
                    requirement_id="successor",
                    contribution=EvidenceContribution.partial,
                ),
                CandidateRequirementAssessment(
                    candidate_id=successor,
                    requirement_id="date",
                    contribution=EvidenceContribution.partial,
                ),
                CandidateRequirementAssessment(
                    candidate_id=date,
                    requirement_id="date",
                    contribution=EvidenceContribution.partial,
                ),
            ),
            evidence_sets=(
                JointEvidenceSetProposal(
                    set_id="set:successor-date",
                    candidate_ids=(successor, date),
                    requirement_ids=requirement_ids,
                    resolution=EvidenceSetResolution.jointly_sufficient,
                ),
            ),
            proposer_version="test-joint-planner.v1",
        )
        return select_joint_evidence_set(
            query_plan=plan,
            candidates=candidates,
            proposal=proposal,
            final_evidence_depth=final_evidence_depth,
            protected_lexical_count=protected_lexical_count,
        )


class _ForgedRecoveryPlanner:
    def __init__(self, forgery: str) -> None:
        self.forgery = forgery

    def select(
        self,
        *,
        query: str,
        candidates: tuple[RetrievalPoolCandidate, ...],
        source_text_by_candidate_id: dict[str, str],
        final_evidence_depth: int,
        protected_lexical_count: int,
    ) -> EvidenceRecoverySelection:
        recovery = _JointPlanner().select(
            query=query,
            candidates=candidates,
            source_text_by_candidate_id=source_text_by_candidate_id,
            final_evidence_depth=final_evidence_depth,
            protected_lexical_count=protected_lexical_count,
        )
        if self.forgery == "candidate-pool-digest":
            return recovery.model_copy(update={"candidate_pool_digest": "sha256:" + "f" * 64})
        if self.forgery == "profile":
            return recovery.model_copy(
                update={"profile": RetrievalProfileKind.decomposed_joint_evidence}
            )
        if self.forgery == "effective-depth":
            return recovery.model_copy(update={"final_evidence_depth": final_evidence_depth - 1})
        if self.forgery == "outside-candidate":
            return recovery.model_copy(
                update={
                    "final_candidate_ids": (
                        *recovery.final_candidate_ids[:-1],
                        "retrieval-candidate:leaf:outside",
                    )
                }
            )
        if self.forgery == "protected-identities":
            return recovery.model_copy(
                update={"protected_candidate_ids": recovery.final_candidate_ids[1:2]}
            )
        if self.forgery == "protected-prefix-order":
            first, second, *remaining = recovery.final_candidate_ids
            return recovery.model_copy(update={"final_candidate_ids": (second, first, *remaining)})
        raise AssertionError(f"unknown test forgery: {self.forgery}")


class _BridgeQueryPlanner:
    def plan(
        self,
        *,
        query: str,
        candidates: tuple[RetrievalPoolCandidate, ...],
        source_text_by_candidate_id: dict[str, str],
    ):
        assert candidates
        assert set(source_text_by_candidate_id) == {
            candidate.candidate_id for candidate in candidates
        }
        return compile_query_decomposition(
            query=query,
            proposal=QueryDecompositionProposal(
                query_digest=text_digest(query),
                requirement_ids=("bridge",),
                subqueries=(
                    QuerySubqueryProposal(
                        subquery_id="retrieval-lane:bridge",
                        query="Orion successor decree",
                        missing_information="the named successor record",
                        query_anchors=("Alpha", "Beta"),
                        requirement_ids=("bridge",),
                    ),
                ),
                proposer_version="test-query-planner.v1",
            ),
        )


class _ExpandedPoolPlanner:
    def select_with_query_plan(
        self,
        *,
        query: str,
        query_plan,
        candidates: tuple[RetrievalPoolCandidate, ...],
        source_text_by_candidate_id: dict[str, str],
        final_evidence_depth: int,
        protected_lexical_count: int,
    ) -> EvidenceRecoverySelection:
        del query, source_text_by_candidate_id
        assert query_plan.lanes[1].lane_id == "retrieval-lane:bridge"
        protected = tuple(item.candidate_id for item in candidates[:protected_lexical_count])
        bridge = next(
            item.candidate_id
            for item in candidates
            if "retrieval-lane:bridge" in item.lane_ranks
            and "retrieval-lane:original" not in item.lane_ranks
        )
        final = tuple((*protected, bridge))[:final_evidence_depth]
        return EvidenceRecoverySelection(
            selection_id="evidence-recovery:test-decomposed",
            profile=RetrievalProfileKind.decomposed_joint_evidence,
            proposer_version="test-expanded-pool.v1",
            candidate_pool_digest=candidate_pool_digest(candidates),
            final_candidate_ids=final,
            protected_candidate_ids=protected,
            direct_candidate_ids=(bridge,),
            selected_set_ids=(),
            covered_requirement_ids=("bridge",),
            unresolved_requirement_ids=(),
            final_evidence_depth=final_evidence_depth,
        )

    def select(
        self,
        *,
        query: str,
        candidates: tuple[RetrievalPoolCandidate, ...],
        source_text_by_candidate_id: dict[str, str],
        final_evidence_depth: int,
        protected_lexical_count: int,
    ) -> EvidenceRecoverySelection:
        del (
            query,
            candidates,
            source_text_by_candidate_id,
            final_evidence_depth,
            protected_lexical_count,
        )
        raise AssertionError("decomposed fixture must use its frozen query plan")


class _PrefixDecomposedPlanner:
    def plan(self, *, query, candidates, source_text_by_candidate_id):
        del candidates, source_text_by_candidate_id
        return compile_query_decomposition(
            query=query,
            proposal=QueryDecompositionProposal(
                query_digest=text_digest(query),
                requirement_ids=("answer",),
                proposer_version="test-prefix-decomposed-planner.v1",
            ),
        )

    def select_with_query_plan(
        self,
        *,
        query,
        query_plan,
        candidates,
        source_text_by_candidate_id,
        final_evidence_depth,
        protected_lexical_count,
    ):
        del query, query_plan, source_text_by_candidate_id
        selected = tuple(item.candidate_id for item in candidates[:final_evidence_depth])
        return EvidenceRecoverySelection(
            selection_id="evidence-recovery:test-prefix-decomposed",
            profile=RetrievalProfileKind.decomposed_joint_evidence,
            candidate_pool_digest=candidate_pool_digest(candidates),
            final_candidate_ids=selected,
            protected_candidate_ids=selected[:protected_lexical_count],
            selected_set_ids=(),
            covered_requirement_ids=(),
            unresolved_requirement_ids=("answer",),
            final_evidence_depth=final_evidence_depth,
        )

    def select(self, **_kwargs):
        raise AssertionError("decomposed fixture must use its frozen query plan")


def test_application_profiles_expose_matched_bm25_and_hybrid_controls() -> None:
    snapshot = _snapshot()
    query = "common policy"

    bm25 = LocalLibraryProvider(snapshot, top_k=3, profile=RAGI_BM25_PROFILE).retrieve(
        query, generation=snapshot.generation
    )
    hybrid = LocalLibraryProvider(
        snapshot, top_k=3, profile=LEGACY_HYBRID_CONTROL_PROFILE
    ).retrieve(query, generation=snapshot.generation)

    assert bm25.diagnostics["retrieval_kind"] == "bm25_floor"
    assert hybrid.diagnostics["retrieval_kind"] == "hybrid_hash_control"
    assert bm25.diagnostics["dense_candidate_ids"] == []
    assert hybrid.diagnostics["dense_candidate_ids"]
    assert len(bm25.source_leaves) == len(hybrid.source_leaves) == 3


def test_generation_bound_index_cache_reuses_bm25_without_building_unused_dense_index() -> None:
    snapshot = _snapshot()
    cache = LocalLibraryIndexCache(max_entries=2)

    first = LocalLibraryProvider(
        snapshot, top_k=3, profile=RAGI_BM25_PROFILE, index_cache=cache
    ).retrieve("common policy", generation=snapshot.generation)
    second = LocalLibraryProvider(
        snapshot, top_k=3, profile=RAGI_BM25_PROFILE, index_cache=cache
    ).retrieve("common policy", generation=snapshot.generation)

    assert first.source_leaves == second.source_leaves
    assert first.diagnostics["index_cache_hit"] is False
    assert second.diagnostics["index_cache_hit"] is True
    assert first.diagnostics["dense_index_built"] is False
    assert first.diagnostics["dense_index_digest"] is None
    stats = cache.stats()
    assert stats.hits == 1
    assert stats.misses == 1
    assert stats.lexical_builds == 1
    assert stats.dense_builds == 0


def test_visual_pdf_lines_are_reconstructed_into_coherent_retrieval_evidence() -> None:
    base = _snapshot()
    lines = (
        _leaf(
            "line-1",
            "a",
            "How can we improve our abilities to model complex systems? The answer might be",
            100,
            page_index=37,
            modality="paragraph",
        ),
        _leaf(
            "line-2",
            "a",
            "as simple as this: We need to become experienced and familiar with various dynamics",
            101,
            page_index=37,
            modality="paragraph",
        ),
        _leaf(
            "line-3",
            "a",
            "of complex systems to become a good modeler of them. How can we become experi-",
            102,
            page_index=37,
            modality="paragraph",
        ),
        _leaf(
            "line-4",
            "a",
            "enced? Computational modeling lets us build experience through practice.",
            103,
            page_index=37,
            modality="paragraph",
        ),
    )
    snapshot = base.model_copy(update={"leaves": lines})
    provider = LocalLibraryProvider(snapshot, top_k=1, profile=RAGI_BM25_PROFILE)

    observation = provider.retrieve(
        "How can we improve our abilities to model complex systems?",
        generation=snapshot.generation,
    )
    states = provider.current_source_states(
        tenant_scope="public",
        access_scope=("public",),
    )

    expected = (
        "How can we improve our abilities to model complex systems? The answer might be "
        "as simple as this: We need to become experienced and familiar with various dynamics "
        "of complex systems to become a good modeler of them. How can we become experienced? "
        "Computational modeling lets us build experience through practice."
    )
    assert len(states) == 1
    assert (
        observation.returned_text_by_evidence_id[observation.source_leaves[0].evidence_id]
        == expected
    )
    state = next(iter(states.values()))
    assert state.source_text == expected
    assert state.source_leaf.element_ids == [f"element:line-{index}" for index in range(1, 5)]
    assert state.source_leaf.leaf_id not in {leaf.leaf_id for leaf in lines}


def test_index_build_latency_is_disjoint_from_fresh_retrieval_latency(monkeypatch) -> None:
    ticks = iter(value * 1_000_000 for value in (0, 10, 40, 50, 70, 90))
    monkeypatch.setattr(provider_module, "perf_counter_ns", lambda: next(ticks))
    snapshot = _snapshot()
    provider = LocalLibraryProvider(snapshot, top_k=3, profile=RAGI_BM25_PROFILE)

    provider.retrieve("common policy", generation=snapshot.generation)

    performance = provider.performance_observation()
    assert performance["index_build_ms"] == 30.0
    assert performance["retrieval_latency_ms"] == 40.0


def test_question_performance_rejects_overlapping_stage_latencies() -> None:
    with pytest.raises(ValueError, match="exceed total query latency"):
        QuestionPerformanceObservation(
            total_latency_ms=10.0,
            stage_latency_semantics="disjoint.v1",
            stage_latency_ms={"local_index_build": 6.0, "fresh_retrieval": 6.0},
            retrieval_calls=1,
            model_calls=0,
            context_chars=0,
            index_build_ms=6.0,
        )

    legacy = QuestionPerformanceObservation(
        total_latency_ms=10.0,
        stage_latency_ms={"local_index_build": 6.0, "fresh_retrieval": 6.0},
        retrieval_calls=1,
        model_calls=0,
        context_chars=0,
        index_build_ms=6.0,
    )
    assert legacy.stage_latency_semantics is None


def test_question_performance_preserves_content_safe_semantic_decisions() -> None:
    decision = SemanticDecisionRecord(
        sequence=1,
        stage=SemanticDecisionStage.factual_review,
        round_number=1,
        proposed_action=SemanticDecisionAction.recompose_same_evidence,
        selected_action=SemanticDecisionAction.recompose_same_evidence,
        reason_codes=("unsupported_generalization",),
        requirement_aliases=("R1",),
    )
    performance = QuestionPerformanceObservation(
        total_latency_ms=10.0,
        retrieval_calls=1,
        model_calls=1,
        semantic_decision_records=(decision,),
        context_chars=100,
        index_build_ms=0.0,
    )

    assert performance.model_dump(mode="json")["semantic_decision_records"] == [
        {
            "schema_version": "ragi-semantic-decision.v1",
            "sequence": 1,
            "stage": "factual_review",
            "round_number": 1,
            "proposed_action": "recompose_same_evidence",
            "selected_action": "recompose_same_evidence",
            "reason_codes": ["unsupported_generalization"],
            "requirement_aliases": ["R1"],
            "answer_unit_indexes": [],
            "release_checkpoint_available": False,
        }
    ]

    with pytest.raises(ValueError):
        SemanticDecisionRecord(
            sequence=2,
            stage=SemanticDecisionStage.usefulness_review,
            round_number=1,
            selected_action=SemanticDecisionAction.retry,
            reason_codes=("The answer needs more detail from page 12.",),
        )


def test_learned_retrieval_diagnostics_preserve_method_and_fusion_identity() -> None:
    observation = _question_learned_retrieval_observation(
        {
            "learned_dense_observations": [
                {
                    "index_id": "dense-index:fixture",
                    "model_profile_digest": "sha256:" + "a" * 64,
                },
                {
                    "index_id": "dense-index:fixture",
                    "model_profile_digest": "sha256:" + "a" * 64,
                },
            ],
            "fusion_profile": {
                "profile_id": "ragi-fusion-fixture.v1",
                "kind": "protected_rrf",
            },
            "fused_retrieval_hits": [
                {
                    "contributions": [
                        {"method": "bm25"},
                        {"method": "learned_dense"},
                    ]
                },
                {"contributions": [{"method": "learned_dense"}]},
            ],
        }
    )

    assert observation.retrieval_methods == ("bm25", "learned_dense")
    assert observation.learned_index_id == "dense-index:fixture"
    assert observation.learned_dense_lane_count == 2
    assert observation.fusion_profile_id == "ragi-fusion-fixture.v1"
    assert observation.fusion_profile_digest is not None
    assert observation.fused_result_count == 2
    assert observation.fused_bm25_result_count == 1
    assert observation.fused_dense_result_count == 2


def test_learned_retrieval_diagnostics_include_nested_corrective_waves() -> None:
    fusion = {"profile_id": "ragi-fusion-fixture.v1", "kind": "protected_rrf"}
    observation = _question_learned_retrieval_observation(
        {
            "implementation": "document-complete-initial-route",
            "follow_up": {
                "providers": {
                    "q1:local-document-library": {
                        "learned_dense_observations": [
                            {
                                "index_id": "dense-index:fixture",
                                "model_profile_digest": "sha256:" + "a" * 64,
                            }
                        ],
                        "fusion_profile": fusion,
                        "fused_retrieval_hits": [
                            {
                                "contributions": [
                                    {"method": "bm25"},
                                    {"method": "learned_dense"},
                                ]
                            }
                        ],
                    },
                    "q2:local-document-library": {
                        "learned_dense_observations": [
                            {
                                "index_id": "dense-index:fixture",
                                "model_profile_digest": "sha256:" + "a" * 64,
                            }
                        ],
                        "fusion_profile": fusion,
                        "fused_retrieval_hits": [
                            {"contributions": [{"method": "learned_dense"}]}
                        ],
                    },
                }
            },
        }
    )

    assert observation.retrieval_methods == ("bm25", "learned_dense")
    assert observation.learned_index_id == "dense-index:fixture"
    assert observation.learned_dense_lane_count == 2
    assert observation.fusion_profile_id == "ragi-fusion-fixture.v1"
    assert observation.fused_result_count == 2
    assert observation.fused_bm25_result_count == 1
    assert observation.fused_dense_result_count == 2


def test_known_retrieval_planner_calls_survive_an_unknown_reader_counter() -> None:
    performance = QuestionPerformanceObservation(
        total_latency_ms=10.0,
        stage_latency_semantics="disjoint.v1",
        stage_latency_ms={"fresh_retrieval": 4.0},
        retrieval_calls=2,
        retrieval_planner_calls=2,
        model_calls=None,
        model_call_breakdown={
            "retrieval_query_planner": 1,
            "retrieval_evidence_planner": 1,
            "requirement_grounder": None,
        },
        context_chars=100,
        index_build_ms=0.0,
    )

    assert performance.retrieval_planner_calls == 2
    assert performance.model_call_breakdown["requirement_grounder"] is None
    assert performance.model_calls is None


def test_question_performance_records_content_free_semantic_failures() -> None:
    performance = QuestionPerformanceObservation(
        total_latency_ms=301_000.0,
        retrieval_calls=3,
        model_calls=5,
        model_call_breakdown={"semantic_evidence-assessment": 5},
        semantic_model_attempts=6,
        semantic_failed_attempts=1,
        semantic_failure_codes={"timeout": 1},
        context_chars=0,
        index_build_ms=100.0,
    )

    assert performance.semantic_model_attempts == 6
    assert performance.semantic_failed_attempts == 1
    assert performance.semantic_failure_codes == {"timeout": 1}


def test_index_cache_separates_profiles_and_corpus_generations() -> None:
    snapshot = _snapshot()
    cache = LocalLibraryIndexCache(max_entries=4)
    LocalLibraryProvider(snapshot, profile=RAGI_BM25_PROFILE, index_cache=cache).retrieve(
        "common policy", generation=snapshot.generation
    )
    LocalLibraryProvider(
        snapshot, profile=LEGACY_HYBRID_CONTROL_PROFILE, index_cache=cache
    ).retrieve("common policy", generation=snapshot.generation)
    successor = snapshot.model_copy(
        update={
            "generation": snapshot.generation.model_copy(
                update={
                    "generation_id": "generation:profiles:successor",
                    "activation_sequence": 2,
                }
            ),
            "leaves": tuple(
                leaf.model_copy(update={"generation_id": "generation:profiles:successor"})
                for leaf in snapshot.leaves
            ),
        }
    )
    LocalLibraryProvider(successor, profile=RAGI_BM25_PROFILE, index_cache=cache).retrieve(
        "common policy", generation=successor.generation
    )

    stats = cache.stats()
    assert stats.entries == 3
    assert stats.misses == 3
    assert stats.lexical_builds == 3
    assert stats.dense_builds == 1


def test_concurrent_requests_share_one_immutable_index_build() -> None:
    snapshot = _snapshot()
    cache = LocalLibraryIndexCache(max_entries=2)

    def retrieve(index: int):
        return LocalLibraryProvider(
            snapshot,
            top_k=3,
            profile=RAGI_BM25_PROFILE,
            index_cache=cache,
        ).retrieve(f"common policy {index % 2}", generation=snapshot.generation)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(retrieve, range(16)))

    stats = cache.stats()
    assert stats.lexical_builds == 1
    assert stats.misses == 1
    assert stats.hits == 15
    assert all(
        result.diagnostics["index_cache_key"] == results[0].diagnostics["index_cache_key"]
        for result in results
    )


def test_efficiency_profiles_make_index_reuse_explicit_and_reversible() -> None:
    assert (
        library_efficiency_profile_by_id(
            PRODUCTION_LIBRARY_EFFICIENCY.profile_id
        ).generation_index_cache_enabled
        is True
    )
    assert (
        library_efficiency_profile_by_id(
            THOROUGH_LIBRARY_EFFICIENCY_CONTROL.profile_id
        ).generation_index_cache_enabled
        is False
    )


def test_source_quota_profile_is_opt_in_and_preserves_protected_floor() -> None:
    snapshot = _snapshot()
    query = "Do the Alpha News articles differ from the Beta Report on common policy?"
    result = LocalLibraryProvider(snapshot, top_k=4, profile=RAGI_SOURCE_QUOTA_PROFILE).retrieve(
        query, generation=snapshot.generation
    )

    returned = result.diagnostics["returned_leaf_ids"]
    lexical = result.diagnostics["lexical_candidate_ids"]
    assert returned[: min(4, len(lexical))] != []
    assert "leaf:a1" in returned and "leaf:a2" in returned
    assert result.diagnostics["retrieval_kind"] == "bm25_source_quota"


def test_joint_profile_selects_a_complete_group_without_expanding_budget() -> None:
    snapshot = _snapshot()
    result = LocalLibraryProvider(
        snapshot,
        top_k=4,
        profile=RAGI_JOINT_EVIDENCE_PROFILE.model_copy(update={"protected_lexical_count": 2}),
        joint_evidence_planner=_JointPlanner(),
    ).retrieve(
        "What successor policy and effective date replaced the baseline?",
        generation=snapshot.generation,
    )

    returned = result.diagnostics["returned_leaf_ids"]
    recovery = result.diagnostics["joint_evidence_selection"]
    assert len(returned) == 4
    assert "leaf:a2" in returned and "leaf:b2" in returned
    assert recovery["selected_set_ids"] == ["set:successor-date"]
    assert recovery["covered_requirement_ids"] == ["date", "successor"]


def test_decomposed_profile_executes_subqueries_as_real_fixed_budget_lanes() -> None:
    base = _snapshot()
    snapshot = base.model_copy(
        update={
            "leaves": (
                _leaf("d1", "a", "Alpha and Beta records contain a general index.", 0),
                _leaf("d2", "b", "Unrelated archival notes.", 1),
                _leaf("d3", "c", "Miscellaneous cover sheet.", 2),
                _leaf("bridge", "c", "Orion successor decree establishes continuity.", 3),
            )
        }
    )
    profile = RAGI_DECOMPOSED_JOINT_EVIDENCE_PROFILE.model_copy(
        update={"candidate_pool_depth": 3, "protected_lexical_count": 4}
    )

    provider = LocalLibraryProvider(
        snapshot,
        top_k=2,
        profile=profile,
        joint_evidence_planner=_ExpandedPoolPlanner(),
        query_planner=_BridgeQueryPlanner(),
    )
    result = provider.retrieve(
        "What links the Alpha and Beta records?",
        generation=snapshot.generation,
    )

    lanes = result.diagnostics["retrieval_lane_candidate_ids"]
    returned = result.diagnostics["returned_leaf_ids"]
    assert "leaf:bridge" not in lanes["retrieval-lane:original"]
    assert lanes["retrieval-lane:bridge"][0] == "leaf:bridge"
    assert returned[0] in lanes["retrieval-lane:original"]
    assert "leaf:bridge" in returned
    assert len(returned) == 2
    assert result.diagnostics["candidate_pool_depth"] == 3
    assert result.diagnostics["retrieval_query_plan"]["lanes"][0]["original_query"] is True
    assert result.diagnostics["joint_evidence_selection"]["profile"] == (
        "decomposed_joint_evidence"
    )
    assert len(result.diagnostics["joint_evidence_selection"]["protected_candidate_ids"]) == 1
    assert result.diagnostics["retrieval_lane_search_calls"] == 2
    assert provider.search_calls == 2
    assert result.diagnostics["retrieval_planner_calls"] == 2


def test_decomposed_table_profile_preserves_routing_and_exact_source_identity() -> None:
    base = _snapshot()
    value_text = "Accuracy 16 percent"
    snapshot = base.model_copy(
        update={
            "leaves": (
                _leaf(
                    "table-value",
                    "a",
                    value_text,
                    0,
                    routing_context=(
                        "Table 7: Evaluation results",
                        "CRAG",
                        "Codex cold",
                    ),
                ),
                _leaf("caption", "b", "Table 7: Evaluation results", 1),
                _leaf("row", "c", "CRAG", 2),
                _leaf("column", "c", "Codex cold", 3),
            )
        }
    )
    planner = _PrefixDecomposedPlanner()
    profile = RAGI_DECOMPOSED_TABLE_ROUTING_PROFILE.model_copy(
        update={"protected_lexical_count": 1}
    )
    reference_profile = RAGI_DECOMPOSED_JOINT_EVIDENCE_PROFILE.model_copy(
        update={"protected_lexical_count": 1}
    )
    query = "What was CRAG accuracy with Codex cold?"

    reference = LocalLibraryProvider(
        snapshot,
        top_k=1,
        profile=reference_profile,
        joint_evidence_planner=planner,
        query_planner=planner,
    ).retrieve(query, generation=snapshot.generation)

    result = LocalLibraryProvider(
        snapshot,
        top_k=1,
        profile=profile,
        joint_evidence_planner=planner,
        query_planner=planner,
    ).retrieve(query, generation=snapshot.generation)

    source = result.source_leaves[0]
    assert reference.source_leaves[0].leaf_id != "leaf:table-value"
    assert result.diagnostics["lexical_candidate_ids"][0] == "leaf:table-value"
    assert source.leaf_id == "leaf:table-value"
    assert source.content_digest == text_digest(value_text)
    assert result.returned_text_by_evidence_id[source.evidence_id] == value_text


@pytest.mark.parametrize(
    ("profile", "expected_search_calls"),
    (
        (RAGI_BM25_PROFILE, 1),
        (LEGACY_HYBRID_CONTROL_PROFILE, 2),
    ),
)
def test_retrieval_call_accounting_counts_actual_index_searches(
    profile,
    expected_search_calls: int,
) -> None:
    snapshot = _snapshot()
    provider = LocalLibraryProvider(snapshot, top_k=3, profile=profile)

    provider.retrieve("common policy", generation=snapshot.generation)

    assert provider.search_calls == expected_search_calls
    assert provider.performance_observation()["retrieval_search_calls"] == (expected_search_calls)


def test_joint_profiles_return_an_empty_result_instead_of_crashing_on_a_total_miss() -> None:
    class _ExplodingPlanner:
        def select(self, **_kwargs):
            raise AssertionError("an empty first pass must not invoke semantic planning")

    snapshot = _snapshot()
    result = LocalLibraryProvider(
        snapshot,
        top_k=8,
        profile=RAGI_JOINT_EVIDENCE_PROFILE,
        joint_evidence_planner=_ExplodingPlanner(),
    ).retrieve("zzzxxyyqqq", generation=snapshot.generation)

    assert result.source_leaves == ()
    assert result.diagnostics["joint_evidence_selection"] is None
    assert result.diagnostics["retrieval_planner_calls"] == 0


def test_joint_profile_binds_recovery_to_the_canonical_live_pool() -> None:
    base = _snapshot()
    duplicate_text = base.leaves[0].text
    snapshot = base.model_copy(
        update={
            "leaves": tuple(
                leaf.model_copy(
                    update={
                        "text": duplicate_text,
                        "content_digest": text_digest(duplicate_text),
                    }
                )
                if leaf.leaf_id == "leaf:c1"
                else leaf
                for leaf in base.leaves
            )
        }
    )

    result = LocalLibraryProvider(
        snapshot,
        top_k=6,
        profile=RAGI_JOINT_EVIDENCE_PROFILE,
        joint_evidence_planner=_JointPlanner(),
    ).retrieve(
        "What successor policy and effective date replaced the common policy baseline?",
        generation=snapshot.generation,
    )

    recovery = result.diagnostics["joint_evidence_selection"]
    assert len(result.diagnostics["lexical_candidate_ids"]) == 5
    assert len(result.source_leaves) == 4
    assert recovery["final_evidence_depth"] == 4
    assert len(recovery["final_candidate_ids"]) == 4


@pytest.mark.parametrize(
    ("forgery", "message"),
    (
        ("candidate-pool-digest", "candidate pool digest"),
        ("profile", "retrieval profile"),
        ("effective-depth", "effective evidence depth"),
        ("outside-candidate", "outside the live candidate pool"),
        ("protected-identities", "protected original-query candidates"),
        ("protected-prefix-order", "protected original-query prefix"),
    ),
)
def test_joint_profile_rejects_forged_planner_recovery_artifacts(
    forgery: str,
    message: str,
) -> None:
    snapshot = _snapshot()
    provider = LocalLibraryProvider(
        snapshot,
        top_k=4,
        profile=RAGI_JOINT_EVIDENCE_PROFILE.model_copy(update={"protected_lexical_count": 2}),
        joint_evidence_planner=_ForgedRecoveryPlanner(forgery),
    )

    with pytest.raises(ValueError, match=message):
        provider.retrieve(
            "What successor policy and effective date replaced the baseline?",
            generation=snapshot.generation,
        )


def test_opt_in_original_dense_floor_preserves_frozen_profile_serialization() -> None:
    clean = RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PROFILE
    fusion = clean.learned_fusion_profile
    assert fusion is not None
    assert fusion.model_dump(mode="json") == {
        "profile_id": "ragi-bm25-learned-protected-rrf.v1",
        "kind": "protected_rrf",
        "rrf_constant": 60,
        "method_weights": [
            {"method": "bm25", "weight": 1.0},
            {"method": "learned_dense", "weight": 1.0},
        ],
        "protected_lexical_depth": 4,
        "candidate_depth": 50,
        "result_depth": 20,
        "deduplicate_within_method_and_lane": True,
        "tie_breaker": "fused_score_then_best_native_rank_then_source_order_then_candidate_id",
    }
    assert fusion.digest == (
        "sha256:23fb2896214ff47062f5746c1a8eec13a32d8c5abc2bfeb4f26def035bebc670"
    )
    assert clean.paragraph_reconstruction_version == "super-rag-logical-paragraphs.v3"
    assert canonical_digest(clean.model_dump(mode="json")) == (
        "sha256:735bfa4446209c7fccbf08a7973ccb7b2510f301366bab3349d2dd6999197d46"
    )

    paragraph_v4 = RAGI_HYBRID_QWEN3_4B_CLEAN_RERANKER_PARAGRAPH_V4_PROFILE
    assert paragraph_v4.profile_id == (
        "ragi-learned-hybrid-qwen3-4b-reranker-clean.v2"
    )
    assert paragraph_v4.paragraph_reconstruction_version == (
        "super-rag-logical-paragraphs.v4"
    )
    assert paragraph_v4.reranker_profile == clean.reranker_profile
    assert paragraph_v4.model_dump(
        mode="json", exclude={"profile_id", "paragraph_reconstruction_version"}
    ) == clean.model_dump(
        mode="json", exclude={"profile_id", "paragraph_reconstruction_version"}
    )
    assert canonical_digest(paragraph_v4) == (
        "sha256:d86cbc2a7218a4fb1c526753f8d3c2b27889afed7566c5daf7b34eb158ce7736"
    )

    floor = RAGI_HYBRID_QWEN3_4B_CLEAN_DENSE_FLOOR_PROFILE
    assert floor.learned_fusion_profile is not None
    assert floor.learned_fusion_profile.kind == FusionKind.protected_rrf
    assert floor.learned_fusion_profile.protected_original_dense_depth == 1
    assert floor.reranker_profile == clean.reranker_profile
    assert floor.paragraph_reconstruction_version == "super-rag-logical-paragraphs.v4"
    assert canonical_digest(floor) == (
        "sha256:a958997e447c24fddf083ec286a3dd4850431d777cc6b18b2f361f617ee169fb"
    )


def test_original_dense_floor_is_bounded_and_only_available_on_protected_rrf() -> None:
    weights = (
        FusionMethodWeight(method=RetrievalMethod.bm25, weight=1.0),
        FusionMethodWeight(method=RetrievalMethod.learned_dense, weight=1.0),
    )
    with pytest.raises(ValueError, match="floors exceed the result depth"):
        FusionProfile(
            profile_id="invalid-dense-floor-too-deep.v1",
            kind=FusionKind.protected_rrf,
            rrf_constant=60,
            method_weights=weights,
            protected_lexical_depth=4,
            protected_original_dense_depth=1,
            candidate_depth=10,
            result_depth=4,
        )

    with pytest.raises(ValueError, match="only protected RRF"):
        FusionProfile(
            profile_id="invalid-dense-floor-unprotected.v1",
            kind=FusionKind.equal_rrf,
            rrf_constant=60,
            method_weights=weights,
            protected_lexical_depth=0,
            protected_original_dense_depth=1,
            candidate_depth=10,
            result_depth=5,
        )
