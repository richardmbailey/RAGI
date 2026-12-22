"""Provider-neutral retrieval results and identity admission."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.admission import SourcePolicyRecord
from super_rag.retrieval.contracts import (
    GenerationRef,
    RepresentationKind,
    RetrievalCandidate,
    RetrievalLane,
    SourceLeafRef,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.representations import RepresentationArtifact


class RetrievalObservationLike(Protocol):
    provider_name: str
    source_leaves: tuple[SourceLeafRef, ...]
    answer_text: str
    diagnostics: dict[str, Any]
    returned_text_by_evidence_id: dict[str, str]
    source_policy_records: tuple[SourcePolicyRecord, ...]
    retrieval_context: tuple[RepresentationArtifact, ...]
    candidate_source_leaf_ids: tuple[str, ...]
    candidate_representation_id_by_source_leaf_id: dict[str, str]


class ProviderCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str = Field(min_length=1, max_length=300)
    provider_name: str = Field(min_length=1, max_length=200)
    generation_id: str = Field(min_length=1, max_length=200)
    lane: RetrievalLane
    representation_id: str = Field(min_length=1, max_length=300)
    representation_kind: RepresentationKind
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=500)
    returned_text_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    score: float | None = Field(default=None, allow_inf_nan=False)
    rank: int = Field(ge=1)
    diagnostics: dict[str, Any] = Field(default_factory=dict, max_length=100)


class AdaptedProviderResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider_name: str = Field(min_length=1, max_length=200)
    generation: GenerationRef
    candidates: tuple[ProviderCandidate, ...]
    source_leaves: tuple[SourceLeafRef, ...]
    answer_text: str = Field(max_length=100_000)
    returned_text_by_candidate_id: dict[str, str] = Field(max_length=1_000)
    source_policy_records: tuple[SourcePolicyRecord, ...]
    retrieval_context: tuple[RepresentationArtifact, ...] = ()
    diagnostics: dict[str, Any] = Field(default_factory=dict, max_length=100)
    charged_duration_ms: int = Field(default=0, ge=0, le=3_600_000)

    @model_validator(mode="after")
    def _identities_are_closed(self) -> AdaptedProviderResult:
        leaf_ids = {leaf.evidence_id for leaf in self.source_leaves}
        if len(leaf_ids) != len(self.source_leaves):
            raise ValueError("provider result contains duplicate source-leaf IDs")
        wrong_leaf_generation = sorted(
            leaf.evidence_id
            for leaf in self.source_leaves
            if leaf.generation_id != self.generation.generation_id
        )
        if wrong_leaf_generation:
            raise ValueError(
                f"provider returned source leaves from another generation: {wrong_leaf_generation}"
            )
        record_ids = [record.evidence_id for record in self.source_policy_records]
        if len(record_ids) != len(set(record_ids)):
            raise ValueError("provider result contains duplicate source policy records")
        if set(record_ids) != leaf_ids:
            raise ValueError("provider result must include one policy record per source leaf")
        candidate_ids = [candidate.candidate_id for candidate in self.candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("provider result contains duplicate candidate IDs")
        for candidate in self.candidates:
            if candidate.provider_name != self.provider_name:
                raise ValueError("candidate provider identity differs from provider result")
            if candidate.generation_id != self.generation.generation_id:
                raise ValueError("candidate belongs to another generation")
            unknown = sorted(set(candidate.source_leaf_ids) - leaf_ids)
            if unknown:
                raise ValueError(f"candidate references unresolved source leaves: {unknown}")
            returned_text = self.returned_text_by_candidate_id.get(candidate.candidate_id)
            if returned_text is None:
                raise ValueError("provider candidate has no returned source text")
            if text_digest(returned_text) != candidate.returned_text_digest:
                raise ValueError("provider candidate returned-text digest does not match its text")
        unknown_texts = sorted(set(self.returned_text_by_candidate_id) - set(candidate_ids))
        if unknown_texts:
            raise ValueError(f"provider text references unknown candidates: {unknown_texts}")
        available_leaf_ids = {leaf.leaf_id for leaf in self.source_leaves}
        available_element_ids = {
            element_id for leaf in self.source_leaves for element_id in leaf.element_ids
        }
        context_ids: set[str] = set()
        for context in self.retrieval_context:
            context_id = context.reference.representation_id
            if context_id in context_ids:
                raise ValueError("provider result contains duplicate retrieval context")
            context_ids.add(context_id)
            if context.reference.generation_id != self.generation.generation_id:
                raise ValueError("retrieval context belongs to another generation")
            closed_by_leaf = set(context.reference.source_leaf_ids).issubset(
                available_leaf_ids
            )
            closed_by_mapping = bool(
                context.mapping_digest
                and set(context.source_element_ids).issubset(available_element_ids)
            )
            if not closed_by_leaf and not closed_by_mapping:
                raise ValueError(
                    "retrieval context is not closed over returned mapped evidence"
                )
        return self

    def canonical_candidates(self) -> tuple[RetrievalCandidate, ...]:
        return tuple(
            RetrievalCandidate(
                candidate_id=candidate.candidate_id,
                generation_id=candidate.generation_id,
                lane=candidate.lane,
                representation_id=candidate.representation_id,
                source_leaf_ids=list(candidate.source_leaf_ids),
                rank=candidate.rank,
                score=candidate.score,
                diagnostics={
                    "provider_name": candidate.provider_name,
                    "returned_text_digest": candidate.returned_text_digest,
                    **candidate.diagnostics,
                },
            )
            for candidate in self.candidates
        )


class ProviderExecutionError(RuntimeError):
    """A provider result failed its generation or leaf-identity boundary."""


def adapt_provider_observation(
    observation: RetrievalObservationLike,
    *,
    generation: GenerationRef,
    query: str,
    lane: RetrievalLane = RetrievalLane.dense,
    representation_kind: RepresentationKind = RepresentationKind.contextual_text,
    charged_duration_ms: int = 0,
) -> AdaptedProviderResult:
    leaves = tuple(observation.source_leaves)
    try:
        declared_candidate_leaf_ids = tuple(observation.candidate_source_leaf_ids)
        if len(declared_candidate_leaf_ids) != len(set(declared_candidate_leaf_ids)):
            raise ProviderExecutionError("provider declared duplicate candidate source leaves")
        available_leaf_ids = {leaf.leaf_id for leaf in leaves}
        unknown_candidate_leaf_ids = sorted(
            set(declared_candidate_leaf_ids) - available_leaf_ids
        )
        if unknown_candidate_leaf_ids:
            raise ProviderExecutionError(
                "provider declared unavailable candidate source leaves: "
                f"{unknown_candidate_leaf_ids}"
            )
        candidate_leaves = (
            tuple(leaf for leaf in leaves if leaf.leaf_id in declared_candidate_leaf_ids)
            if declared_candidate_leaf_ids
            else leaves
        )
        representation_by_source_leaf_id = getattr(
            observation,
            "candidate_representation_id_by_source_leaf_id",
            {},
        )
        unknown_representation_mappings = sorted(
            set(representation_by_source_leaf_id) - set(declared_candidate_leaf_ids)
        )
        if unknown_representation_mappings:
            raise ProviderExecutionError(
                "provider mapped representations for undeclared candidate source leaves: "
                f"{unknown_representation_mappings}"
            )
        context_ids = {
            item.reference.representation_id for item in observation.retrieval_context
        }
        unknown_context_mappings = sorted(
            set(representation_by_source_leaf_id.values()) - context_ids
        )
        if unknown_context_mappings:
            raise ProviderExecutionError(
                "provider candidate representation mapping is outside retrieval context: "
                f"{unknown_context_mappings}"
            )
        returned_by_evidence = observation.returned_text_by_evidence_id
        missing = sorted(
            leaf.evidence_id
            for leaf in leaves
            if leaf.evidence_id not in returned_by_evidence
        )
        if missing:
            raise ProviderExecutionError(
                f"provider omitted returned source text for leaves: {missing}"
            )
        # Recovery can return a source already found at the same search rank.
        # Scope the candidate to its recovery route while preserving search IDs.
        route_identity = {}
        if lane == RetrievalLane.structural:
            retrieval_kind = observation.diagnostics.get("retrieval_kind")
            route_identity["structural_route"] = (
                retrieval_kind if isinstance(retrieval_kind, str) else lane.value
            )
        candidates = tuple(
            ProviderCandidate(
                candidate_id=(
                    "candidate:"
                    + canonical_digest(
                        {
                            "provider": observation.provider_name,
                            "generation_id": generation.generation_id,
                            "query_digest": text_digest(query.casefold().strip()),
                            "leaf_id": leaf.evidence_id,
                            "rank": rank,
                            **route_identity,
                        }
                    ).removeprefix("sha256:")[:32]
                ),
                provider_name=observation.provider_name,
                generation_id=generation.generation_id,
                lane=lane,
                representation_id=representation_by_source_leaf_id.get(
                    leaf.leaf_id,
                    f"representation:{leaf.leaf_id}",
                ),
                representation_kind=representation_kind,
                source_leaf_ids=(leaf.evidence_id,),
                returned_text_digest=text_digest(returned_by_evidence[leaf.evidence_id]),
                score=None,
                rank=rank,
                diagnostics={"adapter": "typed_observation"},
            )
            for rank, leaf in enumerate(candidate_leaves, start=1)
        )
        returned_text_by_candidate_id = {
            candidate.candidate_id: returned_by_evidence[candidate.source_leaf_ids[0]]
            for candidate in candidates
        }
        return AdaptedProviderResult(
            provider_name=observation.provider_name,
            generation=generation,
            candidates=candidates,
            source_leaves=leaves,
            answer_text=observation.answer_text,
            returned_text_by_candidate_id=returned_text_by_candidate_id,
            source_policy_records=observation.source_policy_records,
            retrieval_context=observation.retrieval_context,
            diagnostics=observation.diagnostics,
            charged_duration_ms=charged_duration_ms,
        )
    except ValueError as exc:
        raise ProviderExecutionError(str(exc)) from exc


__all__ = [
    "AdaptedProviderResult",
    "ProviderCandidate",
    "ProviderExecutionError",
    "RetrievalObservationLike",
    "adapt_provider_observation",
]
