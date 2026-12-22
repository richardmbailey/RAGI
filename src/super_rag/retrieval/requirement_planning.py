"""Gold-free semantic proposals with deterministic requirement and span closure."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.answer_surface import (
    has_terminal_answer_surface,
    is_obvious_non_answer_surface,
)
from super_rag.retrieval.claim_verification import ClaimEvidence
from super_rag.retrieval.contracts import (
    AnswerPlan,
    AnswerPlanItem,
    AnswerPlanItemKind,
    AnswerRequirement,
    AtomicClaim,
    CitationDecision,
    ClaimQualifiers,
    ClaimRequirementBinding,
    ClaimRisk,
    ClaimType,
    DocumentRetrievalScope,
    ExactSourceSpan,
    QuestionRequirementPlan,
    RelationSupport,
    RequirementGrounding,
    RequirementKind,
    RequirementResolution,
    RequirementSpanBinding,
    VerifiedClaimGraph,
    canonical_digest,
    text_digest,
)

REQUIREMENT_PLANNER_VERSION = "question-requirement-plan.v1"
SOURCE_SPAN_BINDER_VERSION = "question-relation-source-span.v1"
CLAIM_ALLOCATION_VERSION = "requirement-claim-allocation.v1"


class _Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RequirementProposalItem(_Proposal):
    kind: RequirementKind
    query_anchor: str = Field(min_length=1, max_length=2_000)
    requested_value: str = Field(min_length=1, max_length=2_000)
    relation: str | None = Field(default=None, max_length=2_000)
    comparison_axis: str | None = Field(default=None, max_length=2_000)
    slot: int = Field(ge=1, le=500)
    material: bool = True
    citation_decision: CitationDecision = CitationDecision.required


class SemanticRequirementProposal(_Proposal):
    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    answer_shape: str = Field(min_length=1, max_length=4_000)
    requirements: tuple[RequirementProposalItem, ...] = Field(min_length=1, max_length=500)
    proposer_version: str = Field(min_length=1, max_length=200)


class SourceSpanProposal(_Proposal):
    evidence_id: str = Field(min_length=1, max_length=300)
    start_character: int = Field(ge=0)
    end_character: int = Field(gt=0)
    exact_quote: str = Field(min_length=1, max_length=20_000)
    requirement_ids: tuple[str, ...] = Field(min_length=1, max_length=100)
    relation_support: RelationSupport

    @model_validator(mode="after")
    def _ordered(self) -> SourceSpanProposal:
        if self.end_character <= self.start_character:
            raise ValueError("proposed source spans must have positive width")
        return self


class ClaimAllocationProposal(_Proposal):
    claim_id: str = Field(min_length=1, max_length=300)
    requirement_ids: tuple[str, ...] = Field(min_length=1, max_length=100)
    span_ids: tuple[str, ...] = Field(min_length=1, max_length=500)


class StructuredClaimProposal(_Proposal):
    text: str = Field(min_length=1, max_length=20_000)
    claim_type: ClaimType = ClaimType.observation
    requirement_ids: tuple[str, ...] = Field(min_length=1, max_length=100)
    span_ids: tuple[str, ...] = Field(min_length=1, max_length=500)
    qualifiers: ClaimQualifiers = Field(default_factory=ClaimQualifiers)
    prohibited_generalisations: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    risk: ClaimRisk = ClaimRisk.ordinary
    exact_quote: str | None = Field(default=None, max_length=20_000)


def compile_requirement_plan(
    *,
    query: str,
    proposal: SemanticRequirementProposal,
    max_material_claims: int = 50,
    max_output_characters: int = 50_000,
) -> QuestionRequirementPlan:
    """Validate a semantic proposal against only the query and declared budgets."""

    query_digest = text_digest(query)
    if proposal.query_digest != query_digest:
        raise ValueError("semantic requirement proposal is bound to another query")
    folded_query = query.casefold()
    requirements: list[AnswerRequirement] = []
    for item in proposal.requirements:
        if item.query_anchor.casefold() not in folded_query:
            raise ValueError("requirement query anchor is not an exact query span")
        identity = canonical_digest(
            {
                "planner": REQUIREMENT_PLANNER_VERSION,
                "query_digest": query_digest,
                "slot": item.slot,
                "kind": item.kind,
                "query_anchor": item.query_anchor,
                "requested_value": item.requested_value,
                "relation": item.relation,
                "comparison_axis": item.comparison_axis,
            }
        ).removeprefix("sha256:")[:32]
        requirements.append(
            AnswerRequirement(
                requirement_id=f"answer-requirement:{identity}",
                kind=item.kind,
                query_anchor=item.query_anchor,
                requested_value=item.requested_value,
                relation=item.relation,
                comparison_axis=item.comparison_axis,
                slot=item.slot,
                material=item.material,
                citation_decision=item.citation_decision,
            )
        )
    identity = canonical_digest(
        {
            "planner": REQUIREMENT_PLANNER_VERSION,
            "proposal_version": proposal.proposer_version,
            "query_digest": query_digest,
            "answer_shape": proposal.answer_shape,
            "retrieval_scope": DocumentRetrievalScope.focused,
            "requirements": [item.model_dump(mode="json") for item in requirements],
            "budgets": [max_material_claims, max_output_characters],
        }
    ).removeprefix("sha256:")[:32]
    return QuestionRequirementPlan(
        plan_id=f"question-requirement-plan:{identity}",
        query_digest=query_digest,
        answer_shape=proposal.answer_shape,
        requirements=requirements,
        max_material_claims=max_material_claims,
        max_output_characters=max_output_characters,
        planner_version=REQUIREMENT_PLANNER_VERSION,
        proposal_version=proposal.proposer_version,
    )


def build_requirement_grounding(
    *,
    plan: QuestionRequirementPlan,
    evidence: tuple[ClaimEvidence, ...],
    graph: VerifiedClaimGraph,
    span_proposals: tuple[SourceSpanProposal, ...],
    claim_allocations: tuple[ClaimAllocationProposal, ...],
) -> RequirementGrounding:
    """Close exact source spans, requirement decisions, and accepted-claim allocations."""

    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    if len(evidence_by_id) != len(evidence):
        raise ValueError("requirement evidence contains duplicate identities")
    requirement_by_id = {item.requirement_id: item for item in plan.requirements}
    spans: list[ExactSourceSpan] = []
    for proposal in span_proposals:
        item = evidence_by_id.get(proposal.evidence_id)
        if item is None:
            raise ValueError("source span proposal references unselected evidence")
        if not set(proposal.requirement_ids) <= set(requirement_by_id):
            raise ValueError("source span proposal references an unknown requirement")
        if proposal.end_character > len(item.source_text):
            raise ValueError("source span proposal extends beyond source text")
        observed = item.source_text[proposal.start_character : proposal.end_character]
        if observed != proposal.exact_quote:
            raise ValueError("source span proposal is not an exact source substring")
        identity = canonical_digest(
            {
                "binder": SOURCE_SPAN_BINDER_VERSION,
                "evidence_id": proposal.evidence_id,
                "start": proposal.start_character,
                "end": proposal.end_character,
                "quote_digest": text_digest(observed),
                "requirements": proposal.requirement_ids,
                "relation_support": proposal.relation_support,
            }
        ).removeprefix("sha256:")[:32]
        spans.append(
            ExactSourceSpan(
                span_id=f"source-span:{identity}",
                evidence_id=proposal.evidence_id,
                start_character=proposal.start_character,
                end_character=proposal.end_character,
                text_digest=text_digest(observed),
                requirement_ids=list(proposal.requirement_ids),
                relation_support=proposal.relation_support,
            )
        )
    _reject_nonminimal_spans(spans)
    bindings = _requirement_bindings(plan, spans)
    claim_bindings = _claim_bindings(
        plan=plan,
        graph=graph,
        spans=spans,
        allocations=claim_allocations,
        evidence_by_id=evidence_by_id,
    )
    unresolved = [
        item.requirement_id
        for item in bindings
        if item.resolution == RequirementResolution.unresolved
    ]
    duplicates = _duplicate_requirements(plan)
    return RequirementGrounding(
        requirement_plan=plan,
        spans=spans,
        requirement_bindings=bindings,
        claim_bindings=claim_bindings,
        unresolved_requirement_ids=unresolved,
        duplicate_requirement_ids=duplicates,
    )


def revalidate_requirement_grounding(
    *,
    query: str,
    grounding: RequirementGrounding,
    evidence: tuple[ClaimEvidence, ...],
    graph: VerifiedClaimGraph,
) -> RequirementGrounding:
    """Rebuild a semantic grounding against the live query, evidence, and graph."""

    if grounding.requirement_plan.query_digest != text_digest(query):
        raise ValueError("semantic requirement grounding is bound to another query")
    supplied_plan = grounding.requirement_plan
    proposal = SemanticRequirementProposal(
        query_digest=supplied_plan.query_digest,
        answer_shape=supplied_plan.answer_shape,
        requirements=tuple(
            RequirementProposalItem(
                kind=requirement.kind,
                query_anchor=requirement.query_anchor,
                requested_value=requirement.requested_value,
                relation=requirement.relation,
                comparison_axis=requirement.comparison_axis,
                slot=requirement.slot,
                material=requirement.material,
                citation_decision=requirement.citation_decision,
            )
            for requirement in supplied_plan.requirements
        ),
        proposer_version=supplied_plan.proposal_version,
    )
    if supplied_plan.planner_version == "query-planning-compiler.v1":
        from super_rag.retrieval.query_planning import validate_query_requirement_plan

        validate_query_requirement_plan(user_query=query, plan=supplied_plan)
    else:
        rebuilt_plan = compile_requirement_plan(
            query=query,
            proposal=proposal,
            max_material_claims=supplied_plan.max_material_claims,
            max_output_characters=supplied_plan.max_output_characters,
        )
        if rebuilt_plan != supplied_plan:
            raise ValueError("semantic requirement plan differs from deterministic closure")
    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    span_proposals: list[SourceSpanProposal] = []
    for span in grounding.spans:
        item = evidence_by_id.get(span.evidence_id)
        if item is None:
            raise ValueError("semantic requirement grounding references unselected evidence")
        if span.end_character > len(item.source_text):
            raise ValueError("semantic requirement grounding span escapes source text")
        exact_quote = item.source_text[span.start_character : span.end_character]
        if text_digest(exact_quote) != span.text_digest:
            raise ValueError("semantic requirement grounding span digest changed")
        span_proposals.append(
            SourceSpanProposal(
                evidence_id=span.evidence_id,
                start_character=span.start_character,
                end_character=span.end_character,
                exact_quote=exact_quote,
                requirement_ids=tuple(span.requirement_ids),
                relation_support=span.relation_support,
            )
        )
    rebuilt = build_requirement_grounding(
        plan=grounding.requirement_plan,
        evidence=evidence,
        graph=graph,
        span_proposals=tuple(span_proposals),
        claim_allocations=tuple(
            ClaimAllocationProposal(
                claim_id=binding.claim_id,
                requirement_ids=tuple(binding.requirement_ids),
                span_ids=tuple(binding.span_ids),
            )
            for binding in grounding.claim_bindings
        ),
    )
    if rebuilt != grounding:
        raise ValueError("semantic requirement grounding differs from deterministic closure")
    return rebuilt


def build_requirement_answer_plan(
    *,
    graph: VerifiedClaimGraph,
    grounding: RequirementGrounding,
    evidence: tuple[ClaimEvidence, ...] = (),
) -> AnswerPlan:
    """Allocate accepted claims to requested slots before prose is rendered."""

    accepted = set(graph.verified_claim_ids)
    claims = {item.claim_id: item for item in graph.claims}
    requirements = {
        item.requirement_id: item for item in grounding.requirement_plan.requirements
    }
    allocations = {item.claim_id: item for item in grounding.claim_bindings}
    spans = {item.span_id: item for item in grounding.spans}
    if not set(allocations) <= accepted:
        raise ValueError("answer allocation contains an unaccepted claim")
    if len(allocations) > grounding.requirement_plan.max_material_claims:
        raise ValueError("answer allocation exceeds the material-claim budget")
    claim_order = {claim.claim_id: index for index, claim in enumerate(graph.claims)}
    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    sorted_allocations = sorted(
        grounding.claim_bindings,
        key=lambda item: (
            min(requirements[value].slot for value in item.requirement_ids),
            claim_order[item.claim_id],
        ),
    )
    items: list[AnswerPlanItem] = []
    for allocation in sorted_allocations:
        claim = claims[allocation.claim_id]
        if evidence_by_id and not _complete_claim_surface(
            claim,
            evidence_by_id=evidence_by_id,
        ):
            continue
        kind = (
            AnswerPlanItemKind.limitation
            if claim.claim_type.value == "limitation"
            else AnswerPlanItemKind.comparison
            if claim.claim_type.value == "comparison"
            else AnswerPlanItemKind.statement
        )
        items.append(
            AnswerPlanItem(
                item_id=f"answer-item:{allocation.claim_id}",
                kind=kind,
                claim_ids=[allocation.claim_id],
                evidence_ids=list(
                    dict.fromkeys(spans[span_id].evidence_id for span_id in allocation.span_ids)
                ),
                requirement_ids=list(allocation.requirement_ids),
                span_ids=list(allocation.span_ids),
                citation_decision=allocation.citation_decision,
                order=len(items) + 1,
                required=any(requirements[value].material for value in allocation.requirement_ids),
            )
        )
    items = _deduplicate_allocated_answer_items(items, claims=claims)
    items = _bound_allocated_answer_items(items, requirements=requirements)
    identity = canonical_digest(
        {
            "allocator": CLAIM_ALLOCATION_VERSION,
            "requirement_plan": grounding.requirement_plan.plan_id,
            "items": [item.model_dump(mode="json") for item in items],
        }
    ).removeprefix("sha256:")[:32]
    selected_claim_ids = {
        claim_id for item in items for claim_id in item.claim_ids
    }
    return AnswerPlan(
        plan_id=f"answer-plan:{identity}",
        items=items,
        available_claim_ids=list(graph.verified_claim_ids),
        available_evidence_ids=list(graph.available_source_evidence_ids),
        available_requirement_ids=list(requirements),
        available_span_ids=[item.span_id for item in grounding.spans],
        limitation_claim_ids=[
            item.claim_id
            for item in graph.claims
            if item.claim_id in selected_claim_ids
            and item.claim_type.value == "limitation"
        ],
        prohibited_statements=sorted(
            {
                statement
                for item in graph.claims
                if item.claim_id in allocations
                for statement in item.prohibited_generalisations
            }
        ),
    )


def _bound_allocated_answer_items(
    items: list[AnswerPlanItem],
    *,
    requirements: dict[str, AnswerRequirement],
) -> list[AnswerPlanItem]:
    """Keep a bounded, ordered answer surface for each requested role."""

    limits = {
        RequirementKind.requested_item: 3,
        RequirementKind.relation: 4,
        RequirementKind.comparison_axis: 6,
        RequirementKind.list_slot: 12,
        RequirementKind.answer_shape: 3,
    }
    retained: list[AnswerPlanItem] = []
    counts = {requirement_id: 0 for requirement_id in requirements}
    for item in items:
        if not any(
            counts[requirement_id] < limits[requirements[requirement_id].kind]
            for requirement_id in item.requirement_ids
        ):
            continue
        retained.append(item.model_copy(update={"order": len(retained) + 1}))
        for requirement_id in item.requirement_ids:
            counts[requirement_id] += 1
    global_limit = (
        12
        if any(
            requirement.kind == RequirementKind.list_slot
            for requirement in requirements.values()
        )
        else 6
    )
    return retained[:global_limit]


def _complete_claim_surface(
    claim: AtomicClaim,
    *,
    evidence_by_id: dict[str, ClaimEvidence],
) -> bool:
    material = claim.text.rstrip()
    if is_obvious_non_answer_surface(material):
        return False
    if has_terminal_answer_surface(material):
        return True
    if any(
        evidence_id in evidence_by_id
        and evidence_by_id[evidence_id].source_leaf.citation_label.rstrip().endswith(
            "table cell]"
        )
        for evidence_id in claim.source_evidence_ids
    ):
        return True
    normalized = _normalize_for_exact_support(material)
    return not any(
        normalized in candidate
        and len(normalized) < len(candidate)
        for candidate in (
            _normalize_for_exact_support(item.source_text)
            for item in evidence_by_id.values()
        )
    )


def _deduplicate_allocated_answer_items(
    items: list[AnswerPlanItem],
    *,
    claims: dict[str, AtomicClaim],
) -> list[AnswerPlanItem]:
    """Fold exact or contained material into the strongest selected claim."""

    materials = [
        _normalize_for_exact_support(claims[item.claim_ids[0]].text) for item in items
    ]
    dominant_indices: list[int] = []
    for index, item in enumerate(items):
        candidates = [
            other_index
            for other_index, other in enumerate(items)
            if other_index != index
            and item.kind == other.kind
            and item.citation_decision == other.citation_decision
            and materials[index] in materials[other_index]
            and (
                len(materials[index]) < len(materials[other_index])
                or (materials[index] == materials[other_index] and other_index < index)
            )
        ]
        dominant_indices.append(
            min(candidates, key=lambda value: (-len(materials[value]), value))
            if candidates
            else index
        )

    retained_original_indices = [
        index for index, dominant in enumerate(dominant_indices) if index == dominant
    ]
    retained = [
        items[index].model_copy(update={"order": order})
        for order, index in enumerate(retained_original_indices, start=1)
    ]
    retained_position = {
        original_index: position
        for position, original_index in enumerate(retained_original_indices)
    }
    for index, dominant in enumerate(dominant_indices):
        if index == dominant:
            continue
        position = retained_position[dominant]
        prior = retained[position]
        item = items[index]
        retained[position] = prior.model_copy(
            update={
                "requirement_ids": list(
                    dict.fromkeys((*prior.requirement_ids, *item.requirement_ids))
                ),
                "required": prior.required or item.required,
            }
        )
    return retained


def build_requirement_claims(
    *,
    grounding: RequirementGrounding,
    proposals: tuple[StructuredClaimProposal, ...],
) -> tuple[AtomicClaim, ...]:
    """Turn bounded semantic claim proposals into source-span-bound atomic claims."""

    requirements = {
        item.requirement_id: item for item in grounding.requirement_plan.requirements
    }
    spans = {item.span_id: item for item in grounding.spans}
    claims: list[AtomicClaim] = []
    for position, proposal in enumerate(proposals, start=1):
        if not set(proposal.requirement_ids) <= set(requirements):
            raise ValueError("structured claim references an unknown requirement")
        selected = [spans.get(value) for value in proposal.span_ids]
        if any(item is None for item in selected):
            raise ValueError("structured claim references an unknown source span")
        bound_spans = [item for item in selected if item is not None]
        if any(item.relation_support != RelationSupport.supports for item in bound_spans):
            raise ValueError("structured claims require relation-supporting source spans")
        if any(
            not set(proposal.requirement_ids) <= set(item.requirement_ids)
            for item in bound_spans
        ):
            raise ValueError("structured claim widens a source span's requirement scope")
        source_evidence_ids = list(
            dict.fromkeys(item.evidence_id for item in bound_spans)
        )
        identity = canonical_digest(
            {
                "allocator": CLAIM_ALLOCATION_VERSION,
                "position": position,
                "text": proposal.text,
                "claim_type": proposal.claim_type,
                "requirements": proposal.requirement_ids,
                "spans": proposal.span_ids,
            }
        ).removeprefix("sha256:")[:32]
        claims.append(
            AtomicClaim(
                claim_id=f"claim:{identity}",
                text=proposal.text,
                claim_type=proposal.claim_type,
                source_evidence_ids=source_evidence_ids,
                source_span_ids=list(proposal.span_ids),
                requirement_ids=list(proposal.requirement_ids),
                qualifiers=proposal.qualifiers,
                prohibited_generalisations=list(proposal.prohibited_generalisations),
                risk=proposal.risk,
                exact_quote=proposal.exact_quote,
            )
        )
    if len(claims) > grounding.requirement_plan.max_material_claims:
        raise ValueError("structured claims exceed the material-claim budget")
    return tuple(claims)


def _requirement_bindings(
    plan: QuestionRequirementPlan, spans: list[ExactSourceSpan]
) -> list[RequirementSpanBinding]:
    result: list[RequirementSpanBinding] = []
    for requirement in sorted(plan.requirements, key=lambda item: item.slot):
        relevant = [item for item in spans if requirement.requirement_id in item.requirement_ids]
        supporting = [
            item.span_id for item in relevant if item.relation_support == RelationSupport.supports
        ]
        contradicting = [
            item.span_id
            for item in relevant
            if item.relation_support == RelationSupport.contradicts
        ]
        if contradicting:
            resolution = RequirementResolution.contradicted
        elif supporting:
            resolution = RequirementResolution.supported
        elif relevant and all(item.relation_support == RelationSupport.absent for item in relevant):
            resolution = RequirementResolution.absent
        else:
            resolution = RequirementResolution.unresolved
        result.append(
            RequirementSpanBinding(
                requirement_id=requirement.requirement_id,
                resolution=resolution,
                supporting_span_ids=supporting,
                contradicting_span_ids=contradicting,
                citation_decision=requirement.citation_decision,
            )
        )
    return result


def _claim_bindings(
    *,
    plan: QuestionRequirementPlan,
    graph: VerifiedClaimGraph,
    spans: list[ExactSourceSpan],
    allocations: tuple[ClaimAllocationProposal, ...],
    evidence_by_id: dict[str, ClaimEvidence],
) -> list[ClaimRequirementBinding]:
    requirements = {item.requirement_id: item for item in plan.requirements}
    span_by_id = {item.span_id: item for item in spans}
    claims = {item.claim_id: item for item in graph.claims}
    accepted = set(graph.verified_claim_ids)
    result: list[ClaimRequirementBinding] = []
    for allocation in allocations:
        if allocation.claim_id not in accepted:
            raise ValueError("claim allocation references an unaccepted claim")
        if not set(allocation.requirement_ids) <= set(requirements):
            raise ValueError("claim allocation references an unknown requirement")
        selected_spans = [span_by_id.get(value) for value in allocation.span_ids]
        if any(item is None for item in selected_spans):
            raise ValueError("claim allocation references an unknown source span")
        bound_spans = [item for item in selected_spans if item is not None]
        if any(item.relation_support != RelationSupport.supports for item in bound_spans):
            raise ValueError("claims may use only relation-supporting source spans")
        allocation_requirements = set(allocation.requirement_ids)
        if any(
            not allocation_requirements & set(item.requirement_ids)
            for item in bound_spans
        ) or not allocation_requirements <= {
            requirement_id
            for item in bound_spans
            for requirement_id in item.requirement_ids
        }:
            raise ValueError("claim allocation widens its supporting span requirements")
        claim = claims[allocation.claim_id]
        if not {item.evidence_id for item in bound_spans} <= set(claim.source_evidence_ids):
            raise ValueError("claim allocation introduces evidence outside the verified claim")
        if not _supporting_spans_contain_claim(
            claim_text=claim.text,
            spans=bound_spans,
            evidence_by_id=evidence_by_id,
        ):
            raise ValueError("claim allocation span does not contain the extractive claim")
        decisions = {
            requirements[requirement_id].citation_decision
            for requirement_id in allocation.requirement_ids
        }
        if CitationDecision.unresolved in decisions:
            raise ValueError("unresolved citation requirements cannot enter synthesis")
        citation_decision = (
            CitationDecision.required
            if CitationDecision.required in decisions
            else CitationDecision.not_required
        )
        result.append(
            ClaimRequirementBinding(
                claim_id=allocation.claim_id,
                requirement_ids=list(allocation.requirement_ids),
                span_ids=list(allocation.span_ids),
                citation_decision=citation_decision,
            )
        )
    return result


def _normalize_for_exact_support(value: str) -> str:
    return " ".join(value.split()).casefold()


def _supporting_spans_contain_claim(
    *,
    claim_text: str,
    spans: list[ExactSourceSpan],
    evidence_by_id: dict[str, ClaimEvidence],
) -> bool:
    """Accept an exact claim in one span or a whitespace-contiguous same-source run."""

    normalized_claim = _normalize_for_exact_support(claim_text)
    spans_by_evidence: dict[str, list[ExactSourceSpan]] = {}
    for span in spans:
        spans_by_evidence.setdefault(span.evidence_id, []).append(span)
    if len(spans_by_evidence) != 1:
        return False
    evidence_id, source_spans = next(iter(spans_by_evidence.items()))
    source_text = evidence_by_id[evidence_id].source_text
    ordered = sorted(
        source_spans,
        key=lambda item: (item.start_character, item.end_character, item.span_id),
    )
    run_start = ordered[0].start_character
    run_end = ordered[0].end_character
    for span in ordered[1:]:
        gap = source_text[run_end : span.start_character]
        if span.start_character > run_end and gap.strip():
            return False
        run_end = max(run_end, span.end_character)
    return normalized_claim in _normalize_for_exact_support(
        source_text[run_start:run_end]
    )


def _reject_nonminimal_spans(spans: list[ExactSourceSpan]) -> None:
    for outer in spans:
        for inner in spans:
            if outer.span_id == inner.span_id:
                continue
            same_scope = (
                outer.evidence_id == inner.evidence_id
                and outer.relation_support == inner.relation_support
                and set(outer.requirement_ids) == set(inner.requirement_ids)
            )
            contains = (
                outer.start_character <= inner.start_character
                and outer.end_character >= inner.end_character
            )
            if same_scope and contains:
                raise ValueError("source span proposal is not the smallest supplied support span")


def _duplicate_requirements(plan: QuestionRequirementPlan) -> list[str]:
    seen: dict[tuple[object, ...], str] = {}
    duplicates: list[str] = []
    for item in sorted(plan.requirements, key=lambda value: value.slot):
        key = (
            item.kind,
            item.requested_value.casefold(),
            (item.relation or "").casefold(),
            (item.comparison_axis or "").casefold(),
        )
        if key in seen:
            duplicates.append(item.requirement_id)
        else:
            seen[key] = item.requirement_id
    return duplicates


__all__ = [
    "CLAIM_ALLOCATION_VERSION",
    "REQUIREMENT_PLANNER_VERSION",
    "SOURCE_SPAN_BINDER_VERSION",
    "ClaimAllocationProposal",
    "RequirementProposalItem",
    "SemanticRequirementProposal",
    "SourceSpanProposal",
    "StructuredClaimProposal",
    "build_requirement_answer_plan",
    "build_requirement_claims",
    "build_requirement_grounding",
    "compile_requirement_plan",
    "revalidate_requirement_grounding",
]
