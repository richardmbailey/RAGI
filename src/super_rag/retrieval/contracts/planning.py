"""Canonical request-plan contracts preserving current planning constraints."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, field_validator, model_validator

from super_rag.retrieval.contracts.base import CanonicalContract
from super_rag.retrieval.contracts.identifiers import GenerationRef
from super_rag.retrieval.contracts.requirements import (
    DocumentRetrievalScope,
    RetrievalObligation,
)


class EvidenceKind(StrEnum):
    guideline = "guideline"
    registry = "registry"
    study = "study"
    dictionary = "dictionary"
    form = "form"
    policy = "policy"
    table = "table"
    figure = "figure"
    formula = "formula"
    other = "other"


class MultiHopStrategy(StrEnum):
    none = "none"
    independent_parallel = "independent_parallel"
    sequential_followup = "sequential_followup"
    mixed = "mixed"


class CanonicalSourceScope(CanonicalContract):
    scope_id: str = Field(min_length=1, max_length=200)
    label: str = Field(min_length=1, max_length=500)
    document_ids: list[str] = Field(default_factory=list, max_length=100)
    rationale: str = Field(min_length=1, max_length=4_000)


class PlanHop(CanonicalContract):
    hop_id: str = Field(min_length=1, max_length=200)
    question: str = Field(min_length=1, max_length=8_000)
    evaluates_options: bool = Field(default=False, exclude_if=lambda value: not value)
    search_queries: list[str] = Field(default_factory=list, max_length=8)
    depends_on_hops: list[str] = Field(default_factory=list, max_length=16)
    use_verified_findings: bool = False
    source_document_ids: list[str] = Field(default_factory=list, max_length=100)
    source_scopes: list[CanonicalSourceScope] = Field(default_factory=list, max_length=20)
    evidence_kinds: list[EvidenceKind] = Field(
        default_factory=lambda: [EvidenceKind.other], max_length=12
    )
    max_documents: int = Field(default=12, ge=1, le=100)
    max_passages: int = Field(default=5, ge=1, le=100)

    @field_validator("hop_id", "question")
    @classmethod
    def _clean_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("value must be non-empty")
        return cleaned

    @field_validator("search_queries", "depends_on_hops", "source_document_ids")
    @classmethod
    def _clean_unique_list(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        return list(dict.fromkeys(cleaned))

    @model_validator(mode="after")
    def _derive_and_validate(self) -> PlanHop:
        if not self.search_queries:
            object.__setattr__(self, "search_queries", [self.question])
        if self.hop_id in self.depends_on_hops:
            raise ValueError("a hop cannot depend on itself")
        scope_docs = [doc_id for scope in self.source_scopes for doc_id in scope.document_ids]
        merged_docs = list(dict.fromkeys([*self.source_document_ids, *scope_docs]))
        object.__setattr__(self, "source_document_ids", merged_docs)
        return self


class CanonicalPlan(CanonicalContract):
    request_id: str = Field(min_length=1, max_length=200)
    generation: GenerationRef
    hops: list[PlanHop] = Field(min_length=1, max_length=16)
    multi_hop_strategy: MultiHopStrategy = MultiHopStrategy.none
    rationale: str = Field(min_length=1, max_length=8_000)
    required_answer_shape: str = Field(min_length=1, max_length=8_000)
    retrieval_scope: DocumentRetrievalScope = DocumentRetrievalScope.focused
    complete_document_ids: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    retrieval_obligations: list[RetrievalObligation] = Field(
        default_factory=list,
        max_length=8,
        exclude_if=lambda value: not value,
    )

    @field_validator("rationale", "required_answer_shape")
    @classmethod
    def _non_empty_description(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("plan descriptions must be non-empty")
        return cleaned

    @model_validator(mode="after")
    def _validate_graph(self) -> CanonicalPlan:
        hop_ids = [hop.hop_id for hop in self.hops]
        duplicates = sorted({hop_id for hop_id in hop_ids if hop_ids.count(hop_id) > 1})
        if duplicates:
            raise ValueError(f"duplicate hop IDs: {duplicates}")
        known = set(hop_ids)
        for hop in self.hops:
            unknown = sorted(set(hop.depends_on_hops) - known)
            if unknown:
                raise ValueError(f"hop {hop.hop_id} depends on unknown hops: {unknown}")
        self._raise_for_cycles()
        return self

    def _raise_for_cycles(self) -> None:
        dependencies = {hop.hop_id: set(hop.depends_on_hops) for hop in self.hops}
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(hop_id: str) -> None:
            if hop_id in visited:
                return
            if hop_id in visiting:
                raise ValueError(f"circular hop dependency detected at {hop_id}")
            visiting.add(hop_id)
            for dependency_id in dependencies[hop_id]:
                visit(dependency_id)
            visiting.remove(hop_id)
            visited.add(hop_id)

        for hop_id in dependencies:
            visit(hop_id)


ReasoningPlan = CanonicalPlan


__all__ = [
    "CanonicalPlan",
    "CanonicalSourceScope",
    "EvidenceKind",
    "MultiHopStrategy",
    "PlanHop",
    "ReasoningPlan",
]
