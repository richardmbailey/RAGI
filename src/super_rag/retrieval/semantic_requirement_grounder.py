"""Source-bound semantic requirement grounding with deterministic closure."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Protocol

from pydantic import BaseModel, ConfigDict, Field

from super_rag.retrieval.claim_verification import ClaimEvidence
from super_rag.retrieval.contracts import (
    AnswerRequirement,
    AtomicClaim,
    QuestionRequirementPlan,
    RelationSupport,
    RequirementGrounding,
    RequirementKind,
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

VALIDATED_REQUIREMENT_GROUNDER_VERSION = "validated-semantic-requirement-grounder.v1"
_RequirementSlot = Annotated[int, Field(ge=1, le=500)]
_SpanIndex = Annotated[int, Field(ge=0, le=4_999)]


class SupportingEvidencePolicy(StrEnum):
    """How broadly a semantic reader should retain direct source support."""

    minimum_complete = "minimum-complete"
    all_direct_sources = "all-direct-sources"
    conservative_source_triage = "conservative-source-triage"


class SourceSupportDecision(StrEnum):
    """A source-level decision made before claim allocation."""

    direct_support = "direct-support"
    clearly_not_direct = "clearly-not-direct"
    uncertain_retain = "uncertain-retain"


class _Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class IndexedSourceSpanProposal(_Proposal):
    """A semantic exact-quote proposal whose offsets are resolved locally."""

    evidence_index: _SpanIndex
    exact_quote: str = Field(min_length=1, max_length=20_000)
    requirement_slots: tuple[_RequirementSlot, ...] = Field(min_length=1, max_length=100)
    relation_support: RelationSupport


class IndexedClaimAllocationProposal(_Proposal):
    """Allocate an accepted claim by stable requirement slots and span positions."""

    claim_index: _SpanIndex
    requirement_slots: tuple[_RequirementSlot, ...] = Field(min_length=1, max_length=100)
    span_indices: tuple[_SpanIndex, ...] = Field(min_length=1, max_length=500)


class IndexedSourceSupportDecision(_Proposal):
    """Account for one supplied source without exposing its immutable identity."""

    evidence_index: _SpanIndex
    decision: SourceSupportDecision
    requirement_slots: tuple[_RequirementSlot, ...] = Field(default_factory=tuple, max_length=100)


class SemanticRequirementGrounderOutput(_Proposal):
    """One gold-free semantic proposal closed by the deterministic grounder."""

    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    answer_shape: str = Field(min_length=1, max_length=4_000)
    requirements: tuple[RequirementProposalItem, ...] = Field(min_length=1, max_length=500)
    spans: tuple[IndexedSourceSpanProposal, ...] = Field(default_factory=tuple, max_length=5_000)
    claim_allocations: tuple[IndexedClaimAllocationProposal, ...] = Field(
        default_factory=tuple,
        max_length=500,
    )
    source_decisions: tuple[IndexedSourceSupportDecision, ...] = Field(
        default_factory=tuple,
        max_length=5_000,
    )
    proposer_version: str = Field(min_length=1, max_length=200)


class SemanticRequirementProposer(Protocol):
    """Return typed judgements using only the live question, sources, and claims."""

    def propose(
        self,
        *,
        user_query: str,
        graph: VerifiedClaimGraph,
        evidence: tuple[ClaimEvidence, ...],
        control: SemanticGroundingControl,
    ) -> SemanticRequirementGrounderOutput: ...


class ValidatedSemanticRequirementGrounder:
    """Convert semantic proposals into exact, source-closed grounding artifacts."""

    def __init__(
        self,
        proposer: SemanticRequirementProposer,
        *,
        max_material_claims: int = 50,
        max_output_characters: int = 50_000,
    ) -> None:
        if max_material_claims < 1:
            raise ValueError("max_material_claims must be positive")
        if max_output_characters < 1:
            raise ValueError("max_output_characters must be positive")
        self.proposer = proposer
        self.max_material_claims = max_material_claims
        self.max_output_characters = max_output_characters
        self.call_count = 0
        self.last_diagnostics: dict[str, object] = {}

    def ground(
        self,
        *,
        user_query: str,
        graph: VerifiedClaimGraph,
        evidence: tuple[ClaimEvidence, ...],
        control: SemanticGroundingControl,
    ) -> RequirementGrounding:
        control.raise_if_stopped()
        proposer_calls_before = _observed_call_count(self.proposer)
        try:
            output = self.proposer.propose(
                user_query=user_query,
                graph=graph,
                evidence=evidence,
                control=control,
            )
        finally:
            proposer_calls_after = _observed_call_count(self.proposer)
            observed_calls = (
                proposer_calls_after - proposer_calls_before
                if proposer_calls_before is not None
                and proposer_calls_after is not None
                and proposer_calls_after >= proposer_calls_before
                else 1
            )
            self.call_count += observed_calls
        control.raise_if_stopped()
        if output.query_digest != text_digest(user_query):
            raise ValueError("semantic requirement proposal is bound to another query")
        folded_query = user_query.casefold()
        repaired_query_anchor_slots = tuple(
            item.slot
            for item in output.requirements
            if item.query_anchor.casefold() not in folded_query
        )
        repaired_requirement_kind_slots = tuple(
            item.slot
            for item in output.requirements
            if (
                item.kind == RequirementKind.relation
                and item.relation is None
            )
            or (
                item.kind == RequirementKind.comparison_axis
                and item.comparison_axis is None
            )
        )
        requirements = tuple(
            item.model_copy(
                update={
                    **(
                        {"query_anchor": user_query}
                        if item.slot in repaired_query_anchor_slots
                        else {}
                    ),
                    **(
                        {"kind": RequirementKind.requested_item}
                        if item.slot in repaired_requirement_kind_slots
                        else {}
                    ),
                }
            )
            for item in output.requirements
        )
        semantic_proposal = SemanticRequirementProposal(
            query_digest=output.query_digest,
            answer_shape=output.answer_shape,
            requirements=requirements,
            proposer_version=output.proposer_version,
        )
        plan = compile_requirement_plan(
            query=user_query,
            proposal=semantic_proposal,
            max_material_claims=self.max_material_claims,
            max_output_characters=self.max_output_characters,
        )
        requirements_by_slot = {item.slot: item for item in plan.requirements}
        if len(requirements_by_slot) != len(plan.requirements):
            raise ValueError("semantic requirement proposal contains duplicate slots")
        evidence_ids = [item.source_leaf.evidence_id for item in evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("semantic grounding evidence contains duplicate identities")

        span_proposals: list[SourceSpanProposal] = []
        for proposed_span in output.spans:
            try:
                item = evidence[proposed_span.evidence_index]
            except IndexError as exc:
                raise ValueError("semantic source span references unselected evidence") from exc
            requirement_ids = _resolve_requirement_slots(
                proposed_span.requirement_slots,
                requirements_by_slot=requirements_by_slot,
            )
            start = item.source_text.find(proposed_span.exact_quote)
            if start < 0:
                raise ValueError("semantic exact quote is absent from its selected source")
            if item.source_text.find(proposed_span.exact_quote, start + 1) >= 0:
                raise ValueError("semantic exact quote is ambiguous within its selected source")
            span_proposals.append(
                SourceSpanProposal(
                    evidence_id=item.source_leaf.evidence_id,
                    start_character=start,
                    end_character=start + len(proposed_span.exact_quote),
                    exact_quote=proposed_span.exact_quote,
                    requirement_ids=requirement_ids,
                    relation_support=proposed_span.relation_support,
                )
            )

        spans_only = build_requirement_grounding(
            plan=plan,
            evidence=evidence,
            graph=graph,
            span_proposals=tuple(span_proposals),
            claim_allocations=(),
        )
        known_claims = set(graph.verified_claim_ids)
        verified_claims = tuple(
            claim for claim in graph.claims if claim.claim_id in known_claims
        )
        allocations: list[ClaimAllocationProposal] = []
        for proposed_allocation in output.claim_allocations:
            try:
                claim = verified_claims[proposed_allocation.claim_index]
            except IndexError as exc:
                raise ValueError("semantic allocation references an unverified claim") from exc
            requirement_ids = _resolve_requirement_slots(
                proposed_allocation.requirement_slots,
                requirements_by_slot=requirements_by_slot,
            )
            try:
                span_ids = tuple(
                    spans_only.spans[index].span_id
                    for index in proposed_allocation.span_indices
                )
            except IndexError as exc:
                raise ValueError("semantic allocation references an unknown span index") from exc
            allocations.append(
                ClaimAllocationProposal(
                    claim_id=claim.claim_id,
                    requirement_ids=requirement_ids,
                    span_ids=span_ids,
                )
            )

        _validate_source_decisions(
            decisions=output.source_decisions,
            evidence=evidence,
            requirements_by_slot=requirements_by_slot,
            verified_claims=verified_claims,
            proposed_allocations=output.claim_allocations,
            required=(
                getattr(self.proposer, "supporting_evidence_policy", None)
                == SupportingEvidencePolicy.conservative_source_triage
            ),
        )

        closed_span_proposals = _close_claim_allocation_spans(
            span_proposals=tuple(span_proposals),
            proposed_allocations=output.claim_allocations,
            allocations=tuple(allocations),
            graph=graph,
            evidence=evidence,
        )
        if closed_span_proposals != tuple(span_proposals):
            spans_only = build_requirement_grounding(
                plan=plan,
                evidence=evidence,
                graph=graph,
                span_proposals=closed_span_proposals,
                claim_allocations=(),
            )
            allocations = [
                allocation.model_copy(
                    update={
                        "span_ids": tuple(
                            spans_only.spans[index].span_id
                            for index in proposed.span_indices
                        )
                    }
                )
                for proposed, allocation in zip(
                    output.claim_allocations,
                    allocations,
                    strict=True,
                )
            ]

        grounding = build_requirement_grounding(
            plan=plan,
            evidence=evidence,
            graph=graph,
            span_proposals=closed_span_proposals,
            claim_allocations=tuple(allocations),
        )
        proposer_diagnostics = getattr(self.proposer, "last_diagnostics", None)
        self.last_diagnostics = {
            "grounder_version": VALIDATED_REQUIREMENT_GROUNDER_VERSION,
            "proposer_version": output.proposer_version,
            "requirement_count": len(plan.requirements),
            "span_count": len(grounding.spans),
            "claim_allocation_count": len(grounding.claim_bindings),
            "source_decision_count": len(output.source_decisions),
            "repaired_query_anchor_slots": list(repaired_query_anchor_slots),
            "repaired_requirement_kind_slots": list(
                repaired_requirement_kind_slots
            ),
            "proposal_diagnostics": (
                dict(proposer_diagnostics) if isinstance(proposer_diagnostics, dict) else {}
            ),
        }
        return grounding

    def ground_with_plan(
        self,
        *,
        user_query: str,
        requirement_plan: QuestionRequirementPlan,
        graph: VerifiedClaimGraph,
        evidence: tuple[ClaimEvidence, ...],
        control: SemanticGroundingControl,
    ) -> RequirementGrounding:
        """Bind semantic source judgements to a plan compiled before retrieval."""

        propose_with_plan = getattr(self.proposer, "propose_with_plan", None)
        if not callable(propose_with_plan):
            raise TypeError("the semantic proposer does not support preplanned requirements")
        control.raise_if_stopped()
        proposer_calls_before = _observed_call_count(self.proposer)
        try:
            output = propose_with_plan(
                user_query=user_query,
                requirement_plan=requirement_plan,
                graph=graph,
                evidence=evidence,
                control=control,
            )
        finally:
            proposer_calls_after = _observed_call_count(self.proposer)
            observed_calls = (
                proposer_calls_after - proposer_calls_before
                if proposer_calls_before is not None
                and proposer_calls_after is not None
                and proposer_calls_after >= proposer_calls_before
                else 1
            )
            self.call_count += observed_calls
        expected = {
            item.slot: (
                item.kind,
                item.query_anchor,
                item.requested_value,
                item.relation,
                item.comparison_axis,
                item.material,
                item.citation_decision,
            )
            for item in requirement_plan.requirements
        }
        proposed = {
            item.slot: (
                item.kind,
                item.query_anchor,
                item.requested_value,
                item.relation,
                item.comparison_axis,
                item.material,
                item.citation_decision,
            )
            for item in output.requirements
        }
        if proposed != expected:
            raise ValueError("semantic proposer changed the preplanned requirements")

        class _FixedOutputProposer:
            call_count = 0

            def propose(self, **_kwargs: object) -> SemanticRequirementGrounderOutput:
                self.call_count += 1
                return output

        generated = ValidatedSemanticRequirementGrounder(
            _FixedOutputProposer(),
            max_material_claims=self.max_material_claims,
            max_output_characters=self.max_output_characters,
        ).ground(
            user_query=user_query,
            graph=graph,
            evidence=evidence,
            control=control,
        )
        rebound = _rebind_grounding_plan(
            grounding=generated,
            requirement_plan=requirement_plan,
            graph=graph,
            evidence=evidence,
        )
        self.last_diagnostics = {
            "grounder_version": VALIDATED_REQUIREMENT_GROUNDER_VERSION,
            "preplanned_requirement_plan_id": requirement_plan.plan_id,
            "requirement_count": len(requirement_plan.requirements),
            "span_count": len(rebound.spans),
            "claim_allocation_count": len(rebound.claim_bindings),
            "proposal_diagnostics": dict(
                getattr(self.proposer, "last_diagnostics", {}) or {}
            ),
        }
        return rebound


def _rebind_grounding_plan(
    *,
    grounding: RequirementGrounding,
    requirement_plan: QuestionRequirementPlan,
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
) -> RequirementGrounding:
    old_by_slot = {
        item.slot: item.requirement_id for item in grounding.requirement_plan.requirements
    }
    new_by_slot = {item.slot: item.requirement_id for item in requirement_plan.requirements}
    if set(old_by_slot) != set(new_by_slot):
        raise ValueError("semantic grounding slots differ from the preplanned requirements")
    translated = {
        old_by_slot[slot]: new_by_slot[slot] for slot in sorted(old_by_slot)
    }
    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    span_proposals = []
    for span in grounding.spans:
        source = evidence_by_id[span.evidence_id]
        exact_quote = source.source_text[span.start_character : span.end_character]
        span_proposals.append(
            SourceSpanProposal(
                evidence_id=span.evidence_id,
                start_character=span.start_character,
                end_character=span.end_character,
                exact_quote=exact_quote,
                requirement_ids=tuple(translated[item] for item in span.requirement_ids),
                relation_support=span.relation_support,
            )
        )
    spans_only = build_requirement_grounding(
        plan=requirement_plan,
        evidence=evidence,
        graph=graph,
        span_proposals=tuple(span_proposals),
        claim_allocations=(),
    )
    rebound_span_ids = {
        old.span_id: new.span_id
        for old, new in zip(grounding.spans, spans_only.spans, strict=True)
    }
    allocations = tuple(
        ClaimAllocationProposal(
            claim_id=item.claim_id,
            requirement_ids=tuple(translated[value] for value in item.requirement_ids),
            span_ids=tuple(rebound_span_ids[value] for value in item.span_ids),
        )
        for item in grounding.claim_bindings
    )
    return build_requirement_grounding(
        plan=requirement_plan,
        evidence=evidence,
        graph=graph,
        span_proposals=tuple(span_proposals),
        claim_allocations=allocations,
    )


def semantic_requirement_grounding_prompt(
    *,
    user_query: str,
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
    proposer_version: str,
    supporting_evidence_policy: SupportingEvidencePolicy = (
        SupportingEvidencePolicy.minimum_complete
    ),
) -> str:
    """Build a model-neutral prompt that can only point into selected sources."""

    sources = "\n\n".join(
        f"SOURCE INDEX {index}\nEVIDENCE_ID {item.source_leaf.evidence_id}\n{item.source_text}"
        for index, item in enumerate(evidence)
    )
    accepted_claim_ids = set(graph.verified_claim_ids)
    claims = "\n".join(
        f"CLAIM INDEX {index}\nCLAIM_ID {claim.claim_id}\n{claim.text}"
        for index, claim in enumerate(
            claim for claim in graph.claims if claim.claim_id in accepted_claim_ids
        )
    )
    if supporting_evidence_policy == SupportingEvidencePolicy.minimum_complete:
        support_instruction = (
            "For each material requirement, retain the minimum complete set of verified "
            "claims needed to answer it. For a broad explanatory question, completeness "
            "means retaining the main distinct supported steps, mechanisms, or "
            "recommendations that make the answer useful, rather than stopping at one "
            "example. Minimum complete means the smallest useful complete answer, not "
            "the smallest possible number of claims. When the question asks how, and "
            "the selected sources support both, create material requirements for the "
            "method or process and for its purpose, mechanism, or outcome. Leave "
            "source_decisions empty. For a narrow question, one to three claims will "
            "normally be enough. Do not collect every true fact about the requested "
            "subject. Stop once the allocated claims directly and completely answer "
            "the declared requirements."
        )
    elif supporting_evidence_policy == SupportingEvidencePolicy.all_direct_sources:
        support_instruction = """For each material requirement, examine every supplied source before
returning. Retain every verified claim from a distinct source that directly
establishes at least one requested fact or relation, including independent
support for a fact already established by another source. Do not stop after the
first sufficient source. Do not retain a source merely because it shares the
topic, supplies background, speculates, is stale, or contradicts the answer.
Leave source_decisions empty."""
    else:
        support_instruction = """Account for every supplied source exactly once in
source_decisions, in SOURCE INDEX order. Use direct-support when its full listed
claim establishes at least one requested fact or relation. Use clearly-not-direct
only when the source clearly cannot establish any requested fact or relation;
shared topic alone is not enough to retain it. Use uncertain-retain whenever the
source is plausible, partial, ambiguous, or you are not confident it is safely
discardable. Both direct-support and uncertain-retain are conservative retained
decisions: give them requirement_slots and emit matching full-claim spans and
claim_allocations. A clearly-not-direct decision has no requirement_slots and
must have no claim allocation. Do not stop after finding a sufficient answer."""
    return f"""You are the source-grounding stage of a retrieval system.

Use only the question, selected sources, and already verified extractive claims
below. Do not answer the question and do not use outside knowledge. Produce the
required JSON object.

Break the question into the smallest distinct material requirements needed for
a complete answer. Every query_anchor must be copied exactly from the question.
Give requirements unique integer slots starting at 1. Do not add a requirement
that the question does not ask for. Use citation_required for a source-backed
material answer slot; use unresolved only when the citation decision itself
cannot safely be determined. Keep one comparison over the same entities as one
material comparison requirement even when the question names several axes; the
comparison_axis string can name all requested axes.

Create a separate material requirement for every distinct concept, entity, or
operation that the question explicitly asks to define, explain, or relate. In
particular, a question asking for X and Y needs requirements for both X and Y,
plus a relation requirement when it also asks how they are related. Do not hide
several explicitly requested concepts inside one broad requirement. For a
question asking for qualities, properties, criteria, steps, or other members of
a list, one list requirement may cover the requested list. Prefer an exact
claim that directly enumerates that list. Add explanatory claims only when they
define or clarify the requested members.

For a definition, a claim that merely says the requested term is also called
another name is not a complete definition when a verified claim explaining the
phenomenon is available. For a comparison, select claims that establish the
contrasting properties of the requested entities; do not substitute an example
that discusses only one side.

For each requirement, point to the shortest exact_quote that establishes,
contradicts, or is relevant to the requested relation. Every exact_quote must
be copied verbatim from one listed source and must occur exactly once in that
source. Set evidence_index to the zero-based integer printed after SOURCE INDEX;
deterministic code will resolve it to the immutable evidence identity. Identify
requirements by one or more of their integer slots. Every emitted span must name
at least one requirement slot. Omit headings, labels, or other context-only spans
that do not support or contradict a material requirement. Use supports, rather
than relevant_only, when the exact quote directly supplies a requested value. A
relevant_only span does not establish a requirement. Omit a span when the
requested information is absent; do not invent placeholder text.

Allocate only listed verified claims. Set claim_index to the zero-based integer
printed after CLAIM INDEX; deterministic code will resolve it to the immutable
claim identity. Allocate a claim only when its content
answers the allocated requirement and every referenced zero-based span index
supports that same claim and requirement. A span used for a claim allocation
must use an exact_quote equal to the entire listed CLAIM text, including any
leading label and punctuation. Never allocate a claim to a shortened quotation,
even when that shorter quotation would otherwise establish the requirement.
Do not allocate a contradicted, absent, merely relevant, or unsupported claim.
Read each allocated claim immediately after the question as a final answer. If
it would be background, a chapter announcement, a transition, a dangling text
continuation, or an example that the question did not request, do not allocate
it. Repeating the subject of the question is not enough. Put direct definitions,
requested lists, and requested values before supporting explanations, relations,
mechanisms, and limitations.
Empty span and allocation arrays are valid when the evidence cannot answer the
question. {support_instruction} When the evidence does answer a material
requirement, allocate each retained claim to that requirement.
A comparison can require two or more allocated claims. If one claim contains
values for more than one requested comparison axis, allocate it to every axis it
actually supports. Do not leave claim_allocations empty when full listed claims
directly answer one or more material requirements.

Before returning, perform this mechanical consistency pass for every supports
span: find the one listed CLAIM whose complete text equals exact_quote, then add
a claim_allocation with that CLAIM INDEX, the same requirement_slots, and the
zero-based position of that span in spans. If no listed claim has exactly that
text, omit the supports span. Thus every supports span has a matching allocation,
and every allocation points back to its matching full-claim span.

Set query_digest to {text_digest(user_query)} and proposer_version to
{proposer_version}.

Return exactly one JSON object with this shape and no other keys:
{{
  "query_digest": "{text_digest(user_query)}",
  "answer_shape": "short description of the requested answer form",
  "requirements": [
    {{
      "kind": "requested_item | relation | comparison_axis | list_slot | answer_shape",
      "query_anchor": "exact question substring",
      "requested_value": "what this slot must answer",
      "relation": "requested relation or null",
      "comparison_axis": "requested comparison axis or null",
      "slot": 1,
      "material": true,
      "citation_decision": "citation_required | citation_not_required | unresolved"
    }}
  ],
  "spans": [
    {{
      "evidence_index": 0,
      "exact_quote": "exact source substring",
      "requirement_slots": [1],
      "relation_support": "relevant_only | supports | contradicts | absent | unresolved"
    }}
  ],
  "claim_allocations": [
    {{
      "claim_index": 0,
      "requirement_slots": [1],
      "span_indices": [0]
    }}
  ],
  "source_decisions": [
    {{
      "evidence_index": 0,
      "decision": "direct-support | clearly-not-direct | uncertain-retain",
      "requirement_slots": [1]
    }}
  ],
  "proposer_version": "{proposer_version}"
}}

QUESTION
{user_query}

SELECTED SOURCES
{sources}

VERIFIED EXTRACTIVE CLAIMS
{claims}
"""


def _resolve_requirement_slots(
    slots: tuple[int, ...],
    *,
    requirements_by_slot: dict[int, AnswerRequirement],
) -> tuple[str, ...]:
    if len(slots) != len(set(slots)):
        raise ValueError("semantic proposal repeats a requirement slot")
    try:
        return tuple(requirements_by_slot[slot].requirement_id for slot in slots)
    except KeyError as exc:
        raise ValueError("semantic proposal references an unknown requirement slot") from exc


def _validate_source_decisions(
    *,
    decisions: tuple[IndexedSourceSupportDecision, ...],
    evidence: tuple[ClaimEvidence, ...],
    requirements_by_slot: dict[int, AnswerRequirement],
    verified_claims: tuple[AtomicClaim, ...],
    proposed_allocations: tuple[IndexedClaimAllocationProposal, ...],
    required: bool,
) -> None:
    if not decisions:
        if required:
            raise ValueError("conservative source triage must account for every supplied source")
        return
    indices = [item.evidence_index for item in decisions]
    if indices != list(range(len(evidence))):
        raise ValueError("source triage must account for every supplied source in order")
    retained_requirements: dict[str, set[int]] = {}
    rejected_evidence_ids: set[str] = set()
    for decision in decisions:
        evidence_id = evidence[decision.evidence_index].source_leaf.evidence_id
        _resolve_requirement_slots(
            decision.requirement_slots,
            requirements_by_slot=requirements_by_slot,
        )
        if decision.decision == SourceSupportDecision.clearly_not_direct:
            if decision.requirement_slots:
                raise ValueError("clearly non-supporting source cannot name requirements")
            rejected_evidence_ids.add(evidence_id)
        else:
            if not decision.requirement_slots:
                raise ValueError("retained source decision must name a requirement")
            retained_requirements[evidence_id] = set(decision.requirement_slots)
    allocated_requirements: dict[str, set[int]] = {}
    for allocation in proposed_allocations:
        claim = verified_claims[allocation.claim_index]
        for evidence_id in claim.source_evidence_ids:
            allocated_requirements.setdefault(evidence_id, set()).update(
                allocation.requirement_slots
            )
    if rejected_evidence_ids & set(allocated_requirements):
        raise ValueError("clearly non-supporting source cannot have a claim allocation")
    for evidence_id, required_slots in retained_requirements.items():
        if not required_slots <= allocated_requirements.get(evidence_id, set()):
            raise ValueError("retained source decision lacks a matching claim allocation")


def _observed_call_count(value: object) -> int | None:
    count = getattr(value, "call_count", None)
    return (
        count
        if isinstance(count, int) and not isinstance(count, bool) and count >= 0
        else None
    )


def _close_claim_allocation_spans(
    *,
    span_proposals: tuple[SourceSpanProposal, ...],
    proposed_allocations: tuple[IndexedClaimAllocationProposal, ...],
    allocations: tuple[ClaimAllocationProposal, ...],
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
) -> tuple[SourceSpanProposal, ...]:
    """Expand only a model-shortened claim quote to its exact verified source claim."""

    closed = list(span_proposals)
    claims = {claim.claim_id: claim for claim in graph.claims}
    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    for proposed, allocation in zip(proposed_allocations, allocations, strict=True):
        claim = claims[allocation.claim_id]
        normalized_claim = " ".join(claim.text.split()).casefold()
        for index in proposed.span_indices:
            span = closed[index]
            normalized_quote = " ".join(span.exact_quote.split()).casefold()
            if normalized_claim in normalized_quote:
                continue
            if (
                not normalized_quote
                or normalized_quote not in normalized_claim
                or span.relation_support != RelationSupport.supports
                or span.evidence_id not in claim.source_evidence_ids
            ):
                raise ValueError("claim allocation span does not contain the extractive claim")
            source = evidence_by_id[span.evidence_id].source_text
            start = source.find(claim.text)
            if start < 0 or source.find(claim.text, start + 1) >= 0:
                raise ValueError("verified extractive claim is not unique in its source")
            replacement = SourceSpanProposal(
                evidence_id=span.evidence_id,
                start_character=start,
                end_character=start + len(claim.text),
                exact_quote=claim.text,
                requirement_ids=span.requirement_ids,
                relation_support=span.relation_support,
            )
            prior = span_proposals[index]
            if closed[index] != prior and closed[index] != replacement:
                raise ValueError("one source span cannot close two different claims")
            closed[index] = replacement
    return tuple(closed)


__all__ = [
    "VALIDATED_REQUIREMENT_GROUNDER_VERSION",
    "IndexedClaimAllocationProposal",
    "IndexedSourceSpanProposal",
    "IndexedSourceSupportDecision",
    "SemanticRequirementGrounderOutput",
    "SemanticRequirementProposer",
    "SourceSupportDecision",
    "SupportingEvidencePolicy",
    "ValidatedSemanticRequirementGrounder",
    "semantic_requirement_grounding_prompt",
]
