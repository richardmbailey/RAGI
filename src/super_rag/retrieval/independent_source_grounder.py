"""Independently assess each source against one frozen question plan."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from enum import StrEnum
from threading import Event, Lock
from typing import Annotated, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.claim_verification import ClaimEvidence
from super_rag.retrieval.contracts import (
    AnswerRequirement,
    AtomicClaim,
    QuestionRequirementPlan,
    RelationSupport,
    RequirementGrounding,
    VerifiedClaimGraph,
    text_digest,
)
from super_rag.retrieval.requirement_planning import (
    ClaimAllocationProposal,
    RequirementProposalItem,
    SemanticRequirementProposal,
    SourceSpanProposal,
    build_requirement_grounding,
    compile_requirement_plan,
)
from super_rag.retrieval.semantic_control import SemanticGroundingControl

INDEPENDENT_SOURCE_GROUNDER_VERSION = "independent-source-requirement-grounder.v1"
_RequirementSlot = Annotated[int, Field(ge=1, le=500)]
_LocalIndex = Annotated[int, Field(ge=0, le=4_999)]


class IndependentSourceDecision(StrEnum):
    """A decision made with access to exactly one supplied source."""

    direct_support = "direct-support"
    clearly_not_direct = "clearly-not-direct"
    uncertain_retain = "uncertain-retain"


class _Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FrozenRequirementPlanOutput(_Proposal):
    """Query-only semantic proposal compiled once before source assessment."""

    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    answer_shape: str = Field(min_length=1, max_length=4_000)
    requirements: tuple[RequirementProposalItem, ...] = Field(min_length=1, max_length=500)
    planner_version: str = Field(min_length=1, max_length=200)


class IndependentSourceSpanProposal(_Proposal):
    """Exact support selected from the one source visible to an assessor."""

    exact_quote: str = Field(min_length=1, max_length=20_000)
    requirement_slots: tuple[_RequirementSlot, ...] = Field(min_length=1, max_length=100)


class IndependentClaimAllocationProposal(_Proposal):
    """Bind one source-local verified claim to source-local exact spans."""

    claim_index: _LocalIndex
    requirement_slots: tuple[_RequirementSlot, ...] = Field(min_length=1, max_length=100)
    span_indices: tuple[_LocalIndex, ...] = Field(min_length=1, max_length=500)


class IndependentSourceAssessmentOutput(_Proposal):
    """One source-isolated assessment bound to an immutable query plan and source."""

    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    plan_id: str = Field(min_length=1, max_length=300)
    source_text_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    decision: IndependentSourceDecision
    spans: tuple[IndependentSourceSpanProposal, ...] = Field(
        default_factory=tuple,
        max_length=5_000,
    )
    claim_allocations: tuple[IndependentClaimAllocationProposal, ...] = Field(
        default_factory=tuple,
        max_length=500,
    )
    assessor_version: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def _decision_matches_allocations(self) -> IndependentSourceAssessmentOutput:
        if self.decision == IndependentSourceDecision.clearly_not_direct:
            if self.spans or self.claim_allocations:
                raise ValueError("clearly non-supporting source cannot allocate support")
        elif self.decision == IndependentSourceDecision.direct_support:
            if not self.spans or not self.claim_allocations:
                raise ValueError(
                    "direct source assessment requires an exact verified claim allocation"
                )
        return self


class IndependentSourceProposer(Protocol):
    """Plan from the query, then assess sources one at a time."""

    def plan(
        self,
        *,
        user_query: str,
        control: SemanticGroundingControl,
    ) -> FrozenRequirementPlanOutput: ...

    def assess_source(
        self,
        *,
        user_query: str,
        plan: QuestionRequirementPlan,
        evidence: ClaimEvidence,
        verified_claims: tuple[AtomicClaim, ...],
        control: SemanticGroundingControl,
    ) -> IndependentSourceAssessmentOutput: ...


class IndependentSourceRequirementGrounder:
    """Compile one plan and deterministically union isolated exact allocations."""

    def __init__(
        self,
        proposer: IndependentSourceProposer,
        *,
        max_sources: int = 100,
        max_concurrency: int = 4,
        max_material_claims: int = 50,
        max_output_characters: int = 50_000,
    ) -> None:
        if max_sources < 1:
            raise ValueError("max_sources must be positive")
        if max_concurrency < 1 or max_concurrency > 8:
            raise ValueError("max_concurrency must be between one and eight")
        if max_material_claims < 1:
            raise ValueError("max_material_claims must be positive")
        if max_output_characters < 1:
            raise ValueError("max_output_characters must be positive")
        self.proposer = proposer
        self.max_sources = max_sources
        self.max_concurrency = max_concurrency
        self.max_material_claims = max_material_claims
        self.max_output_characters = max_output_characters
        self.call_count = 0
        self.last_diagnostics: dict[str, object] = {}
        self._call_count_lock = Lock()

    def ground(
        self,
        *,
        user_query: str,
        graph: VerifiedClaimGraph,
        evidence: tuple[ClaimEvidence, ...],
        control: SemanticGroundingControl,
    ) -> RequirementGrounding:
        calls_before = self.call_count
        proposer_calls_before = _proposer_call_count(self.proposer)
        try:
            grounding = self._ground_once(
                user_query=user_query,
                graph=graph,
                evidence=evidence,
                control=control,
            )
        except Exception as exc:
            self.last_diagnostics = {
                "grounder_version": INDEPENDENT_SOURCE_GROUNDER_VERSION,
                "status": "failed",
                "failure_type": type(exc).__name__,
                "model_call_count": self.call_count - calls_before,
                "proposal_diagnostics": _proposer_diagnostics_since(
                    self.proposer,
                    call_number=proposer_calls_before,
                ),
            }
            raise
        self.last_diagnostics = {
            **self.last_diagnostics,
            "status": "completed",
            "model_call_count": self.call_count - calls_before,
            "proposal_diagnostics": _proposer_diagnostics_since(
                self.proposer,
                call_number=proposer_calls_before,
            ),
        }
        return grounding

    def _ground_once(
        self,
        *,
        user_query: str,
        graph: VerifiedClaimGraph,
        evidence: tuple[ClaimEvidence, ...],
        control: SemanticGroundingControl,
    ) -> RequirementGrounding:
        if len(evidence) > self.max_sources:
            raise ValueError("independent source assessment exceeds its source budget")
        evidence_ids = [item.source_leaf.evidence_id for item in evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("independent source assessment contains duplicate sources")
        control.raise_if_stopped()
        self.call_count += 1
        plan_output = self.proposer.plan(user_query=user_query, control=control)
        control.raise_if_stopped()
        plan = compile_requirement_plan(
            query=user_query,
            proposal=SemanticRequirementProposal(
                query_digest=plan_output.query_digest,
                answer_shape=plan_output.answer_shape,
                requirements=plan_output.requirements,
                proposer_version=plan_output.planner_version,
            ),
            max_material_claims=self.max_material_claims,
            max_output_characters=self.max_output_characters,
        )
        requirements_by_slot = {item.slot: item for item in plan.requirements}
        verified_ids = set(graph.verified_claim_ids)
        verified_claims = tuple(claim for claim in graph.claims if claim.claim_id in verified_ids)

        span_proposals: list[SourceSpanProposal] = []
        pending_allocations: list[tuple[str, tuple[str, ...], tuple[int, ...]]] = []
        decisions: Counter[str] = Counter()
        assessment_versions: set[str] = set()
        local_claims_by_source = tuple(
            tuple(
                claim
                for claim in verified_claims
                if source.source_leaf.evidence_id in claim.source_evidence_ids
            )
            for source in evidence
        )
        outputs = self._assess_sources(
            user_query=user_query,
            plan=plan,
            evidence=evidence,
            local_claims_by_source=local_claims_by_source,
            control=control,
        )
        for source, local_claims, output in zip(
            evidence,
            local_claims_by_source,
            outputs,
            strict=True,
        ):
            control.raise_if_stopped()
            if output.query_digest != plan.query_digest:
                raise ValueError("source assessment is bound to another query")
            if output.plan_id != plan.plan_id:
                raise ValueError("source assessment is bound to another requirement plan")
            if output.source_text_digest != text_digest(source.source_text):
                raise ValueError("source assessment is bound to another source")
            decisions[output.decision.value] += 1
            assessment_versions.add(output.assessor_version)
            self._close_source_assessment(
                output=output,
                source=source,
                local_claims=local_claims,
                requirements_by_slot=requirements_by_slot,
                span_proposals=span_proposals,
                pending_allocations=pending_allocations,
            )

        spans_only = build_requirement_grounding(
            plan=plan,
            evidence=evidence,
            graph=graph,
            span_proposals=tuple(span_proposals),
            claim_allocations=(),
        )
        allocations = _merge_allocations(
            pending_allocations=pending_allocations,
            span_ids=tuple(span.span_id for span in spans_only.spans),
        )
        if len(allocations) > self.max_material_claims:
            raise ValueError("independent allocations exceed the material-claim budget")
        grounding = build_requirement_grounding(
            plan=plan,
            evidence=evidence,
            graph=graph,
            span_proposals=tuple(span_proposals),
            claim_allocations=allocations,
        )
        self.last_diagnostics = {
            "grounder_version": INDEPENDENT_SOURCE_GROUNDER_VERSION,
            "planner_version": plan.proposal_version,
            "assessment_versions": sorted(assessment_versions),
            "source_count": len(evidence),
            "assessment_order": evidence_ids,
            "maximum_concurrency": min(self.max_concurrency, len(evidence)),
            "source_decisions": dict(sorted(decisions.items())),
            "span_count": len(grounding.spans),
            "claim_allocation_count": len(grounding.claim_bindings),
            "model_call_count": 1 + len(evidence),
        }
        return grounding

    def _assess_sources(
        self,
        *,
        user_query: str,
        plan: QuestionRequirementPlan,
        evidence: tuple[ClaimEvidence, ...],
        local_claims_by_source: tuple[tuple[AtomicClaim, ...], ...],
        control: SemanticGroundingControl,
    ) -> tuple[IndependentSourceAssessmentOutput, ...]:
        if not evidence:
            return ()
        internal_cancel = Event()

        def assess(index: int) -> IndependentSourceAssessmentOutput:
            child_control = SemanticGroundingControl(
                deadline_ns=control.deadline_ns,
                cancel_requested=lambda: (
                    internal_cancel.is_set() or control.cancel_requested()
                ),
            )
            child_control.raise_if_stopped()
            with self._call_count_lock:
                self.call_count += 1
            return self.proposer.assess_source(
                user_query=user_query,
                plan=plan,
                evidence=evidence[index],
                verified_claims=local_claims_by_source[index],
                control=child_control,
            )

        results: list[IndependentSourceAssessmentOutput | None] = [None] * len(evidence)
        maximum_workers = min(self.max_concurrency, len(evidence))
        with ThreadPoolExecutor(
            max_workers=maximum_workers,
            thread_name_prefix="ragi-independent-source",
        ) as executor:
            futures: dict[Future[IndependentSourceAssessmentOutput], int] = {
                executor.submit(assess, index): index for index in range(len(evidence))
            }
            try:
                for future in as_completed(futures):
                    results[futures[future]] = future.result()
            except Exception:
                internal_cancel.set()
                for future in futures:
                    future.cancel()
                raise
        if any(result is None for result in results):
            raise RuntimeError("independent source assessment ended without every result")
        return tuple(result for result in results if result is not None)

    @staticmethod
    def _close_source_assessment(
        *,
        output: IndependentSourceAssessmentOutput,
        source: ClaimEvidence,
        local_claims: tuple[AtomicClaim, ...],
        requirements_by_slot: dict[int, AnswerRequirement],
        span_proposals: list[SourceSpanProposal],
        pending_allocations: list[tuple[str, tuple[str, ...], tuple[int, ...]]],
    ) -> None:
        source_span_offset = len(span_proposals)
        local_requirement_ids: list[tuple[str, ...]] = []
        for span in output.spans:
            requirement_ids = _resolve_slots(
                span.requirement_slots,
                requirements_by_slot=requirements_by_slot,
            )
            start = source.source_text.find(span.exact_quote)
            if start < 0:
                raise ValueError("independent exact quote is absent from its source")
            if source.source_text.find(span.exact_quote, start + 1) >= 0:
                raise ValueError("independent exact quote is ambiguous within its source")
            span_proposals.append(
                SourceSpanProposal(
                    evidence_id=source.source_leaf.evidence_id,
                    start_character=start,
                    end_character=start + len(span.exact_quote),
                    exact_quote=span.exact_quote,
                    requirement_ids=requirement_ids,
                    relation_support=RelationSupport.supports,
                )
            )
            local_requirement_ids.append(requirement_ids)

        used_span_indices: set[int] = set()
        allocated_claim_indices: set[int] = set()
        for allocation in output.claim_allocations:
            if allocation.claim_index in allocated_claim_indices:
                raise ValueError("independent assessment allocates one local claim twice")
            allocated_claim_indices.add(allocation.claim_index)
            if len(allocation.span_indices) != len(set(allocation.span_indices)):
                raise ValueError("independent allocation repeats a local span")
            try:
                claim = local_claims[allocation.claim_index]
            except IndexError as exc:
                raise ValueError(
                    "independent allocation references an unverified local claim"
                ) from exc
            requirement_ids = _resolve_slots(
                allocation.requirement_slots,
                requirements_by_slot=requirements_by_slot,
            )
            try:
                selected_spans = tuple(output.spans[index] for index in allocation.span_indices)
                selected_requirements = tuple(
                    local_requirement_ids[index] for index in allocation.span_indices
                )
            except IndexError as exc:
                raise ValueError("independent allocation references an unknown local span") from exc
            if any(not set(requirement_ids) <= set(values) for values in selected_requirements):
                raise ValueError("independent allocation widens a source span's requirements")
            if not all(
                _normalized(span.exact_quote) == _normalized(claim.text)
                for span in selected_spans
            ):
                raise ValueError(
                    "independent allocation requires an exact source-bound verified claim"
                )
            used_span_indices.update(allocation.span_indices)
            pending_allocations.append(
                (
                    claim.claim_id,
                    requirement_ids,
                    tuple(source_span_offset + index for index in allocation.span_indices),
                )
            )
        if used_span_indices != set(range(len(output.spans))):
            raise ValueError("independent source spans must belong to a verified claim allocation")


def _resolve_slots(
    slots: tuple[int, ...],
    *,
    requirements_by_slot: dict[int, AnswerRequirement],
) -> tuple[str, ...]:
    if len(slots) != len(set(slots)):
        raise ValueError("independent assessment repeats a requirement slot")
    try:
        return tuple(requirements_by_slot[slot].requirement_id for slot in slots)
    except KeyError as exc:
        raise ValueError("independent assessment references an unknown requirement slot") from exc


def _merge_allocations(
    *,
    pending_allocations: list[tuple[str, tuple[str, ...], tuple[int, ...]]],
    span_ids: tuple[str, ...],
) -> tuple[ClaimAllocationProposal, ...]:
    order: list[str] = []
    requirements: dict[str, list[str]] = {}
    spans: dict[str, list[str]] = {}
    for claim_id, requirement_ids, span_indices in pending_allocations:
        if claim_id not in requirements:
            order.append(claim_id)
            requirements[claim_id] = []
            spans[claim_id] = []
        requirements[claim_id].extend(
            value for value in requirement_ids if value not in requirements[claim_id]
        )
        try:
            resolved_spans = tuple(span_ids[index] for index in span_indices)
        except IndexError as exc:
            raise ValueError("independent allocation references an unknown union span") from exc
        spans[claim_id].extend(value for value in resolved_spans if value not in spans[claim_id])
    return tuple(
        ClaimAllocationProposal(
            claim_id=claim_id,
            requirement_ids=tuple(requirements[claim_id]),
            span_ids=tuple(spans[claim_id]),
        )
        for claim_id in order
    )


def _normalized(value: str) -> str:
    return " ".join(value.split()).casefold()


def _proposer_call_count(proposer: object) -> int:
    value = getattr(proposer, "call_count", 0)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _proposer_diagnostics_since(
    proposer: object,
    *,
    call_number: int,
) -> dict[str, object]:
    value = getattr(proposer, "last_diagnostics", None)
    if not isinstance(value, dict):
        return {}
    result = dict(value)
    attempts = result.get("attempts")
    if isinstance(attempts, list):
        selected = [
            dict(item)
            for item in attempts
            if isinstance(item, dict)
            and isinstance(item.get("call_number"), int)
            and item["call_number"] > call_number
        ]
        selected.sort(key=lambda item: (item.get("stage"), item.get("prompt_digest")))
        result["attempts"] = selected
        result["call_count"] = len(selected)
    return result


__all__ = [
    "INDEPENDENT_SOURCE_GROUNDER_VERSION",
    "FrozenRequirementPlanOutput",
    "IndependentClaimAllocationProposal",
    "IndependentSourceAssessmentOutput",
    "IndependentSourceDecision",
    "IndependentSourceProposer",
    "IndependentSourceRequirementGrounder",
    "IndependentSourceSpanProposal",
]
