"""Deterministic fusion of independent BM25 and learned dense query lanes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

from super_rag.retrieval.learned_fusion_diagnostics import (
    MAX_DIAGNOSTIC_CANDIDATES_PER_WAVE,
    MAX_DIAGNOSTIC_HITS_PER_LANE,
    MAX_DIAGNOSTIC_LANES_PER_METHOD,
    FusedCandidateDiagnostic,
    RetrievalLaneHitDiagnostic,
    RetrievalLanePoolDiagnostic,
)
from super_rag.retrieval.learned_retrieval_contracts import (
    DenseLaneObservation,
    FusedRetrievalHit,
    FusionContribution,
    FusionKind,
    FusionProfile,
    RetrievalMethod,
)
from super_rag.retrieval.local_index import LocalIndexDocument, LocalIndexDocumentSearchHit


@dataclass(frozen=True, slots=True)
class FusedRetrievalWave:
    hits: tuple[FusedRetrievalHit, ...]
    ranked_candidate_ids: tuple[str, ...]
    lexical_candidate_ids_by_lane: Mapping[str, tuple[str, ...]]
    dense_candidate_ids_by_lane: Mapping[str, tuple[str, ...]]
    diagnostic_lane_pools: tuple[RetrievalLanePoolDiagnostic, ...] = ()
    diagnostic_candidates: tuple[FusedCandidateDiagnostic, ...] = ()
    diagnostic_omitted_lane_pool_count: int = 0
    diagnostic_omitted_candidate_count: int = 0
    diagnostic_truncated: bool = False


def fuse_learned_retrieval_wave(
    *,
    lexical_hits_by_lane: Mapping[str, tuple[LocalIndexDocumentSearchHit, ...]],
    dense_observations: tuple[DenseLaneObservation, ...],
    documents_by_index_id: Mapping[str, LocalIndexDocument],
    profile: FusionProfile,
    original_lane_id: str,
    protect_distinct_documents: bool = False,
    capture_diagnostics: bool = False,
) -> FusedRetrievalWave:
    """Fuse one fixed wave while keeping the protected lexical floor explicit."""

    if original_lane_id not in lexical_hits_by_lane:
        raise ValueError("fusion wave has no original lexical lane")
    dense_by_lane = {item.lane_id: item for item in dense_observations}
    if len(dense_by_lane) != len(dense_observations):
        raise ValueError("fusion wave repeats a dense lane")
    if set(dense_by_lane) != set(lexical_hits_by_lane):
        raise ValueError("lexical and dense fusion lanes differ")
    weights = {item.method: item.weight for item in profile.method_weights}
    contributions: dict[str, list[FusionContribution]] = defaultdict(list)
    protected_order: list[str] = []
    protected_lexical_ids: set[str] = set()

    for lane_id, lane_hits in lexical_hits_by_lane.items():
        seen: set[str] = set()
        for hit in lane_hits[: profile.candidate_depth]:
            identity = hit.index_document_id
            if identity in seen:
                continue
            seen.add(identity)
            _document(documents_by_index_id, identity)
            if RetrievalMethod.bm25 not in weights:
                continue
            contributions[identity].append(
                FusionContribution(
                    method=RetrievalMethod.bm25,
                    lane_id=lane_id,
                    native_rank=hit.rank,
                    native_score=hit.score,
                    method_weight=weights[RetrievalMethod.bm25],
                    rrf_contribution=_contribution(
                        profile, weights[RetrievalMethod.bm25], hit.rank
                    ),
                )
            )
            if (
                profile.kind in {FusionKind.protected_rrf, FusionKind.protected_ranked_rrf}
                and lane_id == original_lane_id
                and hit.rank <= profile.protected_lexical_depth
                and identity not in protected_order
            ):
                protected_order.append(identity)
                protected_lexical_ids.add(identity)

    for observation in dense_observations:
        dense_seen: set[str] = set()
        for dense_hit in observation.hits[: profile.candidate_depth]:
            identity = dense_hit.index_document_id
            if identity in dense_seen:
                continue
            dense_seen.add(identity)
            document = _document(documents_by_index_id, identity)
            if (
                document.document_id != dense_hit.document_id
                or document.representation_id != dense_hit.representation_id
                or document.source_leaf_ids != dense_hit.source_leaf_ids
            ):
                raise ValueError("dense hit source closure differs from the lexical catalogue")
            if RetrievalMethod.learned_dense not in weights:
                continue
            contributions[identity].append(
                FusionContribution(
                    method=RetrievalMethod.learned_dense,
                    lane_id=observation.lane_id,
                    native_rank=dense_hit.native_rank,
                    native_score=dense_hit.native_score,
                    method_weight=weights[RetrievalMethod.learned_dense],
                    rrf_contribution=_contribution(
                        profile,
                        weights[RetrievalMethod.learned_dense],
                        dense_hit.native_rank,
                    ),
                )
            )
            if (
                profile.kind in {FusionKind.protected_rrf, FusionKind.protected_ranked_rrf}
                and observation.lane_id == original_lane_id
                and dense_hit.native_rank <= profile.protected_original_dense_depth
                and identity not in protected_order
            ):
                protected_order.append(identity)

    if profile.kind in {FusionKind.protected_rrf, FusionKind.protected_ranked_rrf}:
        protected_document_ids = {
            _document(documents_by_index_id, identity).document_id
            for identity in protected_order
        }
        for lane_id, lane_hits in lexical_hits_by_lane.items():
            if lane_id == original_lane_id:
                continue
            representative = next(
                (
                    hit.index_document_id
                    for hit in lane_hits[: profile.candidate_depth]
                    if hit.index_document_id not in protected_order
                    and (
                        not protect_distinct_documents
                        or _document(
                            documents_by_index_id,
                            hit.index_document_id,
                        ).document_id
                        not in protected_document_ids
                    )
                ),
                None,
            )
            if representative is None and protect_distinct_documents:
                representative = next(
                    (
                        hit.index_document_id
                        for hit in lane_hits[: profile.candidate_depth]
                        if hit.index_document_id not in protected_order
                    ),
                    None,
                )
            if representative is not None:
                protected_order.append(representative)
                protected_lexical_ids.add(representative)
                protected_document_ids.add(
                    _document(documents_by_index_id, representative).document_id
                )

    candidates = []
    for identity, items in contributions.items():
        document = _document(documents_by_index_id, identity)
        candidates.append(
            (
                identity,
                document,
                tuple(items),
                sum(item.rrf_contribution for item in items),
                min(item.native_rank for item in items),
            )
        )
    candidates.sort(key=lambda item: (-item[3], item[4], item[1].source_order, item[0]))
    ordered_ids = [*protected_order]
    ordered_ids.extend(item[0] for item in candidates if item[0] not in set(protected_order))
    selection_rank_by_id = (
        {identity: rank for rank, identity in enumerate(ordered_ids, start=1)}
        if capture_diagnostics
        else {}
    )
    selected = ordered_ids[: profile.result_depth]
    if profile.kind == FusionKind.protected_ranked_rrf:
        # Protection determines membership of this bounded fusion pool, not an
        # unconditional rank advantage over stronger combined retrieval evidence.
        # Keep exactly the legacy pool; the existing comparator above orders it.
        selected_ids = set(selected)
        selected = [item[0] for item in candidates if item[0] in selected_ids]
        ordered_ids = [
            *selected,
            *(identity for identity in ordered_ids if identity not in selected_ids),
        ]
    candidate_map = {item[0]: item for item in candidates}
    if capture_diagnostics:
        (
            diagnostic_lane_pools,
            diagnostic_candidates,
            omitted_lane_pool_count,
            omitted_candidate_count,
            diagnostic_truncated,
        ) = _build_fusion_diagnostics(
            lexical_hits_by_lane=lexical_hits_by_lane,
            dense_observations=dense_observations,
            profile=profile,
            ordered_ids=ordered_ids,
            selection_rank_by_id=selection_rank_by_id,
            selected_ids=set(selected),
            candidate_map=candidate_map,
        )
    else:
        diagnostic_lane_pools = ()
        diagnostic_candidates = ()
        omitted_lane_pool_count = 0
        omitted_candidate_count = 0
        diagnostic_truncated = False

    fused = tuple(
        FusedRetrievalHit(
            candidate_id=f"fused-retrieval:{identity}",
            document_id=candidate_map[identity][1].document_id,
            representation_id=candidate_map[identity][1].representation_id or "",
            source_leaf_ids=candidate_map[identity][1].source_leaf_ids,
            source_order=candidate_map[identity][1].source_order,
            fused_score=candidate_map[identity][3],
            fused_rank=rank,
            protected_lexical=identity in protected_lexical_ids,
            contributions=candidate_map[identity][2],
        )
        for rank, identity in enumerate(selected, start=1)
    )
    return FusedRetrievalWave(
        hits=fused,
        ranked_candidate_ids=tuple(ordered_ids),
        lexical_candidate_ids_by_lane={
            lane: tuple(dict.fromkeys(item.index_document_id for item in hits))
            for lane, hits in lexical_hits_by_lane.items()
        },
        dense_candidate_ids_by_lane={
            item.lane_id: tuple(hit.index_document_id for hit in item.hits)
            for item in dense_observations
        },
        diagnostic_lane_pools=diagnostic_lane_pools,
        diagnostic_candidates=diagnostic_candidates,
        diagnostic_omitted_lane_pool_count=omitted_lane_pool_count,
        diagnostic_omitted_candidate_count=omitted_candidate_count,
        diagnostic_truncated=(diagnostic_truncated or omitted_candidate_count > 0),
    )


def _build_fusion_diagnostics(
    *,
    lexical_hits_by_lane: Mapping[str, tuple[LocalIndexDocumentSearchHit, ...]],
    dense_observations: tuple[DenseLaneObservation, ...],
    profile: FusionProfile,
    ordered_ids: list[str],
    selection_rank_by_id: Mapping[str, int],
    selected_ids: set[str],
    candidate_map: Mapping[
        str,
        tuple[
            str,
            LocalIndexDocument,
            tuple[FusionContribution, ...],
            float,
            int,
        ],
    ],
) -> tuple[
    tuple[RetrievalLanePoolDiagnostic, ...],
    tuple[FusedCandidateDiagnostic, ...],
    int,
    int,
    bool,
]:
    candidate_ids = tuple(ordered_ids[:MAX_DIAGNOSTIC_CANDIDATES_PER_WAVE])
    candidate_id_set = set(candidate_ids)
    lane_hits_by_candidate: dict[str, list[RetrievalLaneHitDiagnostic]] = defaultdict(list)
    lane_pools: list[RetrievalLanePoolDiagnostic] = []
    omitted_lane_pool_count = 0
    truncated = len(ordered_ids) > MAX_DIAGNOSTIC_CANDIDATES_PER_WAVE

    lexical_lanes = tuple(lexical_hits_by_lane.items())
    for lane_id, lane_hits in lexical_lanes[:MAX_DIAGNOSTIC_LANES_PER_METHOD]:
        lane_records: list[RetrievalLaneHitDiagnostic] = []
        seen: set[str] = set()
        for hit in lane_hits[: profile.candidate_depth]:
            identity = hit.index_document_id
            if identity in seen:
                continue
            seen.add(identity)
            record = RetrievalLaneHitDiagnostic(
                method=RetrievalMethod.bm25,
                lane_id=lane_id,
                index_document_id=identity,
                native_rank=hit.rank,
                native_score=hit.score,
            )
            if len(lane_records) < MAX_DIAGNOSTIC_HITS_PER_LANE:
                lane_records.append(record)
            if identity in candidate_id_set:
                lane_hits_by_candidate[identity].append(record)
        omitted = len(seen) - len(lane_records)
        truncated = truncated or omitted > 0
        lane_pools.append(
            RetrievalLanePoolDiagnostic(
                method=RetrievalMethod.bm25,
                lane_id=lane_id,
                hits=tuple(lane_records),
                omitted_hit_count=omitted,
            )
        )
    omitted_lane_pool_count += max(0, len(lexical_lanes) - MAX_DIAGNOSTIC_LANES_PER_METHOD)

    dense_lanes = tuple(dense_observations)
    for observation in dense_lanes[:MAX_DIAGNOSTIC_LANES_PER_METHOD]:
        lane_records = []
        seen = set()
        for dense_hit in observation.hits[: profile.candidate_depth]:
            identity = dense_hit.index_document_id
            if identity in seen:
                continue
            seen.add(identity)
            record = RetrievalLaneHitDiagnostic(
                method=RetrievalMethod.learned_dense,
                lane_id=observation.lane_id,
                index_document_id=identity,
                native_rank=dense_hit.native_rank,
                native_score=dense_hit.native_score,
            )
            if len(lane_records) < MAX_DIAGNOSTIC_HITS_PER_LANE:
                lane_records.append(record)
            if identity in candidate_id_set:
                lane_hits_by_candidate[identity].append(record)
        omitted = len(seen) - len(lane_records)
        truncated = truncated or omitted > 0
        lane_pools.append(
            RetrievalLanePoolDiagnostic(
                method=RetrievalMethod.learned_dense,
                lane_id=observation.lane_id,
                hits=tuple(lane_records),
                omitted_hit_count=omitted,
            )
        )
    omitted_lane_pool_count += max(0, len(dense_lanes) - MAX_DIAGNOSTIC_LANES_PER_METHOD)
    truncated = truncated or omitted_lane_pool_count > 0

    diagnostic_candidates: list[FusedCandidateDiagnostic] = []
    for fused_rank, identity in enumerate(candidate_ids, start=1):
        candidate = candidate_map[identity]
        contributions = candidate[2]
        candidate_lane_hits = tuple(lane_hits_by_candidate.get(identity, ()))
        details_truncated = (
            len(contributions) > 2 * MAX_DIAGNOSTIC_LANES_PER_METHOD
            or len(candidate_lane_hits) > 2 * MAX_DIAGNOSTIC_LANES_PER_METHOD
        )
        truncated = truncated or details_truncated
        diagnostic_candidates.append(
            FusedCandidateDiagnostic(
                index_document_id=identity,
                lane_hits=candidate_lane_hits[: 2 * MAX_DIAGNOSTIC_LANES_PER_METHOD],
                contributions=contributions[: 2 * MAX_DIAGNOSTIC_LANES_PER_METHOD],
                total_score=candidate[3],
                selection_rank=selection_rank_by_id[identity],
                fused_rank=fused_rank,
                selection_status=(
                    "selected" if identity in selected_ids else "below_result_depth"
                ),
                details_truncated=details_truncated,
            )
        )
    omitted_candidate_count = len(ordered_ids) - len(diagnostic_candidates)
    return (
        tuple(lane_pools),
        tuple(diagnostic_candidates),
        omitted_lane_pool_count,
        omitted_candidate_count,
        truncated or omitted_candidate_count > 0,
    )


def _document(documents: Mapping[str, LocalIndexDocument], identity: str) -> LocalIndexDocument:
    try:
        document = documents[identity]
    except KeyError as exc:
        raise ValueError("fusion candidate is absent from the authenticated catalogue") from exc
    if document.representation_id is None:
        raise ValueError("learned fusion requires representation-backed candidates")
    return document


def _contribution(profile: FusionProfile, weight: float, rank: int) -> float:
    if profile.kind in {
        FusionKind.protected_rrf,
        FusionKind.protected_ranked_rrf,
        FusionKind.equal_rrf,
        FusionKind.weighted_rrf,
    }:
        assert profile.rrf_constant is not None
        return weight / (profile.rrf_constant + rank)
    if profile.kind in {FusionKind.union, FusionKind.none}:
        return weight / rank
    raise ValueError("unknown fusion kind")


__all__ = ["FusedRetrievalWave", "fuse_learned_retrieval_wave"]
