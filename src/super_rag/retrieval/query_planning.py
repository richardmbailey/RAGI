"""Query-only planning contracts and deterministic closure into existing owners."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import (
    AnswerRequirementPlanning,
    EvidenceKind,
    GenerationRef,
    MultiHopStrategy,
    PlanHop,
    QuestionRequirementPlan,
    ReasoningPlan,
    RequirementAmbiguity,
    RequirementOrigin,
    RequirementTaskRole,
    RetrievalObligation,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.evidence_recovery import (
    QueryDecompositionProposal,
    QuerySubqueryProposal,
    RetrievalQueryLane,
    RetrievalQueryPlan,
    compile_query_decomposition,
)
from super_rag.retrieval.requirement_planning import (
    SemanticRequirementProposal,
    compile_requirement_plan,
)
from super_rag.retrieval.sufficiency import (
    CoverageReport,
    EvidenceRequirement,
    FollowUpProposal,
    RequirementCoverageState,
)

QUERY_PLANNING_COMPILER_VERSION = "query-planning-compiler.v1"
SEMANTIC_QUESTION_PLANNING_COMPILER_VERSION = "semantic-question-planner.v1"
SEMANTIC_QUESTION_PLANNING_COMPILER_V2_VERSION = "semantic-question-planner.v2"
SEMANTIC_QUESTION_PLANNING_COMPILER_V3_VERSION = "semantic-question-planner.v3"
SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION = "semantic-question-planner.v4"
SEMANTIC_QUESTION_PLANNING_COMPILER_V5_VERSION = "semantic-question-planner.v5"
SEMANTIC_QUESTION_PLANNING_COMPILER_V6_VERSION = "semantic-question-planner.v6"
SEMANTIC_QUESTION_PLANNING_COMPILER_V7_VERSION = "semantic-question-planner.v7"
SEMANTIC_QUESTION_PLANNING_COMPILER_V8_VERSION = "semantic-question-planner.v8"
SEMANTIC_QUESTION_PLANNING_COMPILER_V9_VERSION = "semantic-question-planner.v9"
SEMANTIC_QUESTION_PLANNING_COMPILER_V10_VERSION = "semantic-question-planner.v10"
MAXIMUM_REQUIREMENT_QUERY_LANES = 6
RETRIEVAL_OBLIGATION_QUERY_COMPILER_VERSION = "retrieval-obligation-query-compiler.v2"


class QueryTaskType(StrEnum):
    fact = "fact"
    definition = "definition"
    explanation = "explanation"
    comparison = "comparison"
    list = "list"
    calculation = "calculation"
    broad_overview = "broad_overview"
    multi_hop = "multi_hop"


class QueryScopeStatus(StrEnum):
    clear = "clear"
    broad_but_answerable = "broad_but_answerable"
    materially_ambiguous = "materially_ambiguous"
    unsupported = "unsupported"


class QueryEffortClass(StrEnum):
    simple = "simple"
    standard = "standard"
    complex = "complex"


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class QueryClassification(_FrozenModel):
    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    task_type: QueryTaskType
    scope_status: QueryScopeStatus
    expected_answer_shape: str = Field(min_length=1, max_length=4_000)
    structure_discovery_permitted: bool = False
    clarification_recommended: bool = False
    effort_class: QueryEffortClass = QueryEffortClass.simple
    max_requirements: int = Field(default=1, ge=1, le=8)
    classifier_version: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def _scope_controls_are_coherent(self) -> QueryClassification:
        if (
            self.scope_status
            in {
                QueryScopeStatus.materially_ambiguous,
                QueryScopeStatus.unsupported,
            }
            and not self.clarification_recommended
        ):
            raise ValueError("ambiguous or unsupported queries require clarification")
        if self.structure_discovery_permitted and self.scope_status != (
            QueryScopeStatus.broad_but_answerable
        ):
            raise ValueError("structure discovery requires a broad answerable query")
        if self.effort_class == QueryEffortClass.simple and self.max_requirements != 1:
            raise ValueError("simple query classifications require one requirement")
        return self


class QueryPlanningProposal(_FrozenModel):
    classification: QueryClassification
    requirement_proposal: SemanticRequirementProposal
    proposal_round: int = Field(default=1, ge=1, le=2)
    structure_record_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=12)
    proposer_version: str = Field(min_length=1, max_length=200)
    requirement_metadata: tuple[QueryRequirementMetadataProposal, ...] = Field(
        default_factory=tuple,
        max_length=8,
    )

    @model_validator(mode="after")
    def _proposal_is_query_bound(self) -> QueryPlanningProposal:
        if self.classification.query_digest != self.requirement_proposal.query_digest:
            raise ValueError("query classification and requirements use different queries")
        if len(self.requirement_proposal.requirements) > (self.classification.max_requirements):
            raise ValueError("query proposal exceeds its requirement budget")
        if self.structure_record_ids and not (self.classification.structure_discovery_permitted):
            raise ValueError("query proposal references unauthorized structure records")
        if self.proposal_round == 1 and self.structure_record_ids:
            raise ValueError("initial query-only proposals cannot cite structure records")
        if self.requirement_metadata:
            requirement_slots = {item.slot for item in self.requirement_proposal.requirements}
            metadata_slots = [item.slot for item in self.requirement_metadata]
            if set(metadata_slots) != requirement_slots or len(metadata_slots) != len(
                set(metadata_slots)
            ):
                raise ValueError("planning metadata must bind every requirement slot once")
        return self


class StructureRecordKind(StrEnum):
    document_title = "document_title"
    heading = "heading"
    section_path = "section_path"
    table_of_contents = "table_of_contents"


class StructureDiscoveryRecord(_FrozenModel):
    record_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=300)
    document_id: str = Field(min_length=1, max_length=300)
    source_leaf_id: str | None = Field(default=None, min_length=1, max_length=500)
    kind: StructureRecordKind
    label: str = Field(min_length=1, max_length=2_000)
    label_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    access_scope: tuple[str, ...] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def _label_identity_matches(self) -> StructureDiscoveryRecord:
        if self.label_digest != text_digest(self.label):
            raise ValueError("structure record label digest does not match")
        return self


class QueryRequirementMetadataProposal(_FrozenModel):
    slot: int = Field(ge=1, le=8)
    origin: RequirementOrigin
    task_role: RequirementTaskRole = RequirementTaskRole.direct
    expected_contribution: str = Field(min_length=1, max_length=2_000)
    dependency_slots: tuple[int, ...] = Field(default_factory=tuple, max_length=5)
    discovery_record_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=12)
    semantic_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=4)
    allowed_document_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    allowed_evidence_kinds: tuple[str, ...] = Field(default=("other",), max_length=20)
    allowed_modalities: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    allowed_granularities: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    completion_criterion: str = Field(min_length=1, max_length=2_000)
    ambiguity: RequirementAmbiguity = RequirementAmbiguity.clear
    max_query_lanes: int = Field(default=2, ge=1, le=2)
    earliest_retrieval_round: int = Field(default=1, ge=1, le=2)

    @model_validator(mode="after")
    def _origin_and_dependencies_are_coherent(self) -> QueryRequirementMetadataProposal:
        if self.slot in self.dependency_slots:
            raise ValueError("a requirement cannot depend on itself")
        if self.origin == RequirementOrigin.structure_discovered:
            if not self.discovery_record_ids:
                raise ValueError("structure-discovered metadata requires a structure record")
        elif self.discovery_record_ids:
            raise ValueError("only structure-discovered metadata can cite structure records")
        return self


class PlanCompletenessAction(StrEnum):
    accept = "accept"
    revise = "revise"
    clarify = "clarify"


class PlanCompletenessReview(_FrozenModel):
    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    proposed_plan_id: str = Field(min_length=1, max_length=300)
    action: PlanCompletenessAction
    missing_query_anchors: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    reviewer_version: str = Field(min_length=1, max_length=200)


class PlanCompletenessReviewer(Protocol):
    call_count: int

    def review(
        self,
        *,
        user_query: str,
        plan: QuestionRequirementPlan,
    ) -> PlanCompletenessReview: ...


class QueryClarificationRequiredError(ValueError):
    """The query has several material scopes and needs a new user request."""


class SemanticQueryPlanningProposer(Protocol):
    call_count: int

    def propose(
        self,
        *,
        user_query: str,
        structure_records: tuple[StructureDiscoveryRecord, ...],
        proposal_round: int,
    ) -> QueryPlanningProposal: ...


class QuestionRequirementPlanner(Protocol):
    """Produce one validated, query-only requirement plan before source reads."""

    call_count: int

    def plan(
        self,
        *,
        user_query: str,
        structure_records: tuple[StructureDiscoveryRecord, ...] = (),
    ) -> QuestionRequirementPlan: ...


def compile_query_planning_proposal(
    *,
    user_query: str,
    proposal: QueryPlanningProposal,
    structure_records: tuple[StructureDiscoveryRecord, ...] = (),
) -> QuestionRequirementPlan:
    """Close a query-only proposal without consulting document or answer content."""

    query_digest = text_digest(user_query)
    if proposal.classification.query_digest != query_digest:
        raise ValueError("query planning proposal is bound to another query")
    if (
        proposal.classification.scope_status
        in {
            QueryScopeStatus.materially_ambiguous,
            QueryScopeStatus.unsupported,
        }
        or proposal.classification.clarification_recommended
    ):
        raise QueryClarificationRequiredError(
            "The question has more than one material interpretation; please narrow its scope."
        )
    if len(proposal.requirement_proposal.requirements) > 6:
        raise ValueError("query planning exceeds the six-requirement ceiling")
    if proposal.requirement_proposal.answer_shape != proposal.classification.expected_answer_shape:
        raise ValueError("classification and requirement answer shapes differ")
    records_by_id = {item.record_id: item for item in structure_records}
    if len(records_by_id) != len(structure_records):
        raise ValueError("structure discovery contains duplicate record identities")
    if set(proposal.structure_record_ids) != set(records_by_id):
        raise ValueError("query proposal and supplied structure records differ")
    base_plan = compile_requirement_plan(
        query=user_query,
        proposal=proposal.requirement_proposal,
    )
    metadata_by_slot = {item.slot: item for item in proposal.requirement_metadata}
    if not metadata_by_slot:
        if len(base_plan.requirements) != 1 or proposal.classification.scope_status != (
            QueryScopeStatus.clear
        ):
            raise ValueError("non-simple query plans require planning metadata")
        only = base_plan.requirements[0]
        metadata_by_slot[only.slot] = QueryRequirementMetadataProposal(
            slot=only.slot,
            origin=RequirementOrigin.explicit_query,
            expected_contribution=proposal.classification.expected_answer_shape,
            completion_criterion=f"Provide source evidence for: {only.requested_value}",
        )
    slot_to_requirement_id = {item.slot: item.requirement_id for item in base_plan.requirements}
    _validate_dependency_graph(metadata_by_slot, known_slots=set(slot_to_requirement_id))
    allowed_anchor_material = user_query.casefold()
    if records_by_id:
        allowed_anchor_material += " " + " ".join(
            item.label.casefold() for item in records_by_id.values()
        )
    planned_requirements = []
    for requirement in base_plan.requirements:
        metadata = metadata_by_slot[requirement.slot]
        if requirement.requested_value.casefold() not in allowed_anchor_material:
            raise ValueError(
                "planned requirement introduces text outside its authenticated anchors"
            )
        for alias in metadata.semantic_aliases:
            if alias.casefold() not in allowed_anchor_material:
                raise ValueError("semantic alias is not bound to the query or structure discovery")
        if not set(metadata.discovery_record_ids) <= set(records_by_id):
            raise ValueError("requirement cites an unknown structure record")
        if metadata.origin == RequirementOrigin.structure_discovered and not (
            proposal.classification.structure_discovery_permitted
        ):
            raise ValueError("structure-discovered requirement is not permitted")
        planning = AnswerRequirementPlanning(
            origin=metadata.origin,
            task_role=metadata.task_role,
            expected_contribution=metadata.expected_contribution,
            dependency_requirement_ids=[
                slot_to_requirement_id[slot] for slot in metadata.dependency_slots
            ],
            discovery_record_ids=list(metadata.discovery_record_ids),
            semantic_aliases=list(metadata.semantic_aliases),
            allowed_document_ids=list(metadata.allowed_document_ids),
            allowed_evidence_kinds=list(metadata.allowed_evidence_kinds),
            allowed_modalities=list(metadata.allowed_modalities),
            allowed_granularities=list(metadata.allowed_granularities),
            completion_criterion=metadata.completion_criterion,
            ambiguity=metadata.ambiguity,
            max_query_lanes=metadata.max_query_lanes,
            earliest_retrieval_round=metadata.earliest_retrieval_round,
        )
        planned_requirements.append(requirement.model_copy(update={"planning": planning}))
    plan_identity = canonical_digest(
        {
            "compiler": QUERY_PLANNING_COMPILER_VERSION,
            "query_digest": query_digest,
            "answer_shape": base_plan.answer_shape,
            "retrieval_scope": base_plan.retrieval_scope,
            "requirements": [item.model_dump(mode="json") for item in planned_requirements],
        }
    ).removeprefix("sha256:")[:32]
    return base_plan.model_copy(
        update={
            "plan_id": f"question-requirement-plan:{plan_identity}",
            "requirements": planned_requirements,
            "planner_version": QUERY_PLANNING_COMPILER_VERSION,
        }
    )


def validate_query_requirement_plan(
    *,
    user_query: str,
    plan: QuestionRequirementPlan,
) -> None:
    """Reauthenticate a compiled query plan without consulting source content."""

    if plan.planner_version not in {
        QUERY_PLANNING_COMPILER_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V2_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V3_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V5_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V6_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V7_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V8_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V9_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V10_VERSION,
    }:
        raise ValueError("question requirement plan uses another compiler")
    if plan.query_digest != text_digest(user_query):
        raise ValueError("question requirement plan is bound to another query")
    maximum_requirements = (
        8
        if plan.planner_version
        in {
            SEMANTIC_QUESTION_PLANNING_COMPILER_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V2_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V3_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V5_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V6_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V7_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V8_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V9_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V10_VERSION,
        }
        else 6
    )
    if not 1 <= len(plan.requirements) <= maximum_requirements:
        raise ValueError("question requirement plan exceeds its requirement budget")
    requirement_ids = {item.requirement_id for item in plan.requirements}
    for requirement in plan.requirements:
        if requirement.planning is None:
            raise ValueError("query-planned requirements require planning metadata")
        if not set(requirement.planning.dependency_requirement_ids) <= requirement_ids:
            raise ValueError("query-planned requirement has an unknown dependency")
    identity_payload: dict[str, object] = {
        "compiler": plan.planner_version,
        "query_digest": plan.query_digest,
        "answer_shape": plan.answer_shape,
        "retrieval_scope": plan.retrieval_scope,
        "requirements": [item.model_dump(mode="json") for item in plan.requirements],
    }
    if plan.planner_version in {
        SEMANTIC_QUESTION_PLANNING_COMPILER_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V2_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V3_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V5_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V6_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V7_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V8_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V9_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V10_VERSION,
    }:
        identity_payload = {
            **identity_payload,
            "answer_contract_version": plan.answer_contract_version,
            "user_goal": plan.user_goal,
            "scope_and_depth": plan.scope_and_depth,
            "organization_guidance": plan.organization_guidance,
        }
    if plan.planner_version in {
        SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V5_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V6_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V7_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V8_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V9_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V10_VERSION,
    }:
        if not plan.retrieval_obligations:
            raise ValueError("semantic question planner v4 requires retrieval obligations")
        identity_payload = {
            **identity_payload,
            "retrieval_obligations": [
                item.model_dump(mode="json") for item in plan.retrieval_obligations
            ],
            "retrieval_plan_defects": [
                item.model_dump(mode="json") for item in plan.retrieval_plan_defects
            ],
        }
    if plan.requested_answer_detail is not None:
        identity_payload = {
            **identity_payload,
            "requested_answer_detail": plan.requested_answer_detail,
            "effective_answer_detail": plan.effective_answer_detail,
            "answer_detail_policy_id": plan.answer_detail_policy_id,
            "adaptive_context_modes": plan.adaptive_context_modes,
            "adaptive_context_document_ids": plan.adaptive_context_document_ids,
            "adaptive_context_section_labels": plan.adaptive_context_section_labels,
            "decomposed_scope_reading_required": plan.decomposed_scope_reading_required,
            "long_form_architecture": (
                plan.long_form_architecture.model_dump(mode="json")
                if plan.long_form_architecture is not None
                else None
            ),
        }
    identity = canonical_digest(identity_payload).removeprefix("sha256:")[:32]
    if plan.plan_id != f"question-requirement-plan:{identity}":
        raise ValueError("query-planned requirement identity does not match its contents")


class ValidatedQuestionRequirementPlanner:
    """Run at most two semantic proposals and close them through deterministic policy."""

    def __init__(
        self,
        proposer: SemanticQueryPlanningProposer,
        *,
        completeness_reviewer: PlanCompletenessReviewer | None = None,
    ) -> None:
        self.proposer = proposer
        self.completeness_reviewer = completeness_reviewer
        self.call_count = 0
        self._initial: dict[str, QueryPlanningProposal] = {}

    def classify(self, *, user_query: str) -> QueryClassification:
        proposal = self.proposer.propose(
            user_query=user_query,
            structure_records=(),
            proposal_round=1,
        )
        self.call_count += 1
        if proposal.classification.query_digest != text_digest(user_query):
            raise ValueError("query classifier is bound to another query")
        self._initial[text_digest(user_query)] = proposal
        return proposal.classification

    def plan(
        self,
        *,
        user_query: str,
        structure_records: tuple[StructureDiscoveryRecord, ...] = (),
    ) -> QuestionRequirementPlan:
        query_digest = text_digest(user_query)
        initial = self._initial.pop(query_digest, None)
        if initial is None:
            self.classify(user_query=user_query)
            initial = self._initial.pop(query_digest)
        proposal = initial
        if initial.classification.structure_discovery_permitted:
            if not structure_records:
                raise QueryClarificationRequiredError(
                    "The corpus structure does not provide enough scope for this broad question."
                )
            proposal = self.proposer.propose(
                user_query=user_query,
                structure_records=structure_records,
                proposal_round=2,
            )
            self.call_count += 1
        plan = compile_query_planning_proposal(
            user_query=user_query,
            proposal=proposal,
            structure_records=structure_records,
        )
        if (
            self.completeness_reviewer is not None
            and proposal.classification.effort_class != QueryEffortClass.simple
        ):
            review = self.completeness_reviewer.review(user_query=user_query, plan=plan)
            if review.query_digest != query_digest or review.proposed_plan_id != plan.plan_id:
                raise ValueError("plan-completeness review is bound to another plan")
            if review.action == PlanCompletenessAction.clarify:
                raise QueryClarificationRequiredError(
                    "The planned answer cannot cover the question without clarification."
                )
            if review.action == PlanCompletenessAction.revise:
                raise ValueError("the bounded planner has no proposal round remaining")
        return plan


def _validate_dependency_graph(
    metadata_by_slot: dict[int, QueryRequirementMetadataProposal],
    *,
    known_slots: set[int],
) -> None:
    if set(metadata_by_slot) != known_slots:
        raise ValueError("planning metadata does not close over requirement slots")
    colours: dict[int, str] = {}

    def visit(slot: int) -> None:
        if colours.get(slot) == "active":
            raise ValueError("requirement dependencies contain a cycle")
        if colours.get(slot) == "complete":
            return
        colours[slot] = "active"
        for dependency in metadata_by_slot[slot].dependency_slots:
            if dependency not in known_slots:
                raise ValueError("requirement depends on an unknown slot")
            visit(dependency)
        colours[slot] = "complete"

    for slot in sorted(known_slots):
        visit(slot)


def reasoning_plan_from_requirements(
    *,
    request_id: str,
    generation: GenerationRef,
    user_query: str,
    requirement_plan: QuestionRequirementPlan,
) -> ReasoningPlan:
    """Compile canonical answer requirements into the existing reasoning graph."""

    if requirement_plan.query_digest != text_digest(user_query):
        raise ValueError("question requirement plan is bound to another query")
    ordered_requirements = sorted(
        requirement_plan.requirements,
        key=lambda item: item.slot,
    )
    hops = []
    for requirement in ordered_requirements:
        planning = requirement.planning
        dependencies = planning.dependency_requirement_ids if planning is not None else []
        search_queries = [user_query]
        if (
            len(ordered_requirements) > 1
            and not dependencies
            and requirement.query_anchor != user_query
        ):
            search_queries.append(requirement.query_anchor)
        hops.append(
            PlanHop(
                hop_id=requirement.requirement_id,
                question=requirement.requested_value,
                evaluates_options=bool(planning and planning.task_role == RequirementTaskRole.recommendation),
                search_queries=search_queries,
                depends_on_hops=dependencies,
                use_verified_findings=bool(dependencies),
                source_document_ids=(planning.allowed_document_ids if planning is not None else []),
                evidence_kinds=[EvidenceKind.other],
            )
        )
    dependency_count = sum(bool(hop.depends_on_hops) for hop in hops)
    if dependency_count:
        strategy = (
            MultiHopStrategy.sequential_followup if len(hops) == 1 else MultiHopStrategy.mixed
        )
    elif len(hops) > 1:
        strategy = MultiHopStrategy.independent_parallel
    else:
        strategy = MultiHopStrategy.none
    return ReasoningPlan(
        request_id=request_id,
        generation=generation,
        hops=hops,
        multi_hop_strategy=strategy,
        rationale=(
            "The query-bound requirement plan compiles into bounded source-evidence "
            "retrieval while preserving the exact original question."
        ),
        required_answer_shape=requirement_plan.answer_shape,
        retrieval_scope=requirement_plan.retrieval_scope,
        retrieval_obligations=requirement_plan.retrieval_obligations,
    )


class DeterministicRequirementFollowUpProposer:
    """Propose one query-only corrective search for named uncovered requirements."""

    proposer_version = "requirement-gap-follow-up.v1"

    def __init__(self) -> None:
        self.proposal_count = 0
        self.last_diagnostics: dict[str, object] = {}

    def propose(
        self,
        *,
        plan: ReasoningPlan,
        coverage: CoverageReport,
        round_number: int,
    ) -> FollowUpProposal | None:
        coverage_by_id = {item.requirement_id: item for item in coverage.requirements}
        target_states = {
            RequirementCoverageState.missing,
            RequirementCoverageState.weak,
        }
        targets = []
        for hop in plan.hops:
            item = coverage_by_id.get(hop.hop_id)
            if item is None or item.state not in target_states:
                continue
            if any(
                coverage_by_id.get(dependency) is None
                or coverage_by_id[dependency].state != RequirementCoverageState.covered
                for dependency in hop.depends_on_hops
            ):
                continue
            targets.append(hop)
        if not targets:
            self.last_diagnostics = {
                "action": "skipped",
                "round_number": round_number,
                "reason": "no_ready_missing_requirement",
            }
            return None
        query = "; ".join(dict.fromkeys(hop.question for hop in targets))
        requirement_ids = tuple(hop.hop_id for hop in targets)
        document_ids = tuple(
            dict.fromkeys(document_id for hop in targets for document_id in hop.source_document_ids)
        )
        identity = canonical_digest(
            {
                "proposer": self.proposer_version,
                "request_id": plan.request_id,
                "round_number": round_number,
                "query_digest": text_digest(query),
                "requirement_ids": requirement_ids,
                "document_ids": document_ids,
            }
        ).removeprefix("sha256:")[:32]
        self.proposal_count += 1
        self.last_diagnostics = {
            "action": "proposed",
            "round_number": round_number,
            "requirement_ids": requirement_ids,
            "document_ids": document_ids,
        }
        return FollowUpProposal(
            proposal_id=f"follow-up-proposal:{identity}",
            query=query,
            requirement_ids=requirement_ids,
            document_ids=document_ids,
        )


def evidence_requirements_from_question_plan(
    *,
    requirement_plan: QuestionRequirementPlan,
    reasoning_plan: ReasoningPlan,
) -> tuple[EvidenceRequirement, ...]:
    """Map answer requirements to coverage without changing their identities."""

    hops = {hop.hop_id: hop for hop in reasoning_plan.hops}
    if set(hops) != {requirement.requirement_id for requirement in requirement_plan.requirements}:
        raise ValueError("reasoning hops do not close over the answer requirements")
    return tuple(
        EvidenceRequirement(
            requirement_id=requirement.requirement_id,
            hop_id=requirement.requirement_id,
            evidence_kinds=frozenset(hops[requirement.requirement_id].evidence_kinds),
            allowed_document_ids=frozenset(
                requirement.planning.allowed_document_ids
                if requirement.planning is not None
                else hops[requirement.requirement_id].source_document_ids
            ),
        )
        for requirement in sorted(
            requirement_plan.requirements,
            key=lambda item: item.slot,
        )
    )


def recommendation_consumers(
    recommendation_ids: tuple[str, ...], dependencies: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Map each contributing requirement to the recommendations that depend on it."""
    consumers: dict[str, list[str]] = {}
    for decision_id in recommendation_ids:
        pending = [decision_id]
        visited: set[str] = set()
        while pending:
            requirement_id = pending.pop()
            if requirement_id in visited:
                continue
            visited.add(requirement_id)
            consumers.setdefault(requirement_id, []).append(decision_id)
            pending.extend(dependencies[requirement_id])
    return consumers


def retrieval_query_plan_from_requirements(
    *,
    user_query: str,
    requirement_plan: QuestionRequirementPlan,
) -> RetrievalQueryPlan:
    """Compile one protected original lane plus one lane per ready requirement."""

    validate_query_requirement_plan(user_query=user_query, plan=requirement_plan)
    requirement_ids = tuple(
        item.requirement_id
        for item in sorted(requirement_plan.requirements, key=lambda item: item.slot)
    )
    if requirement_plan.planner_version in {
        SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V5_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V6_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V7_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V8_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V9_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V10_VERSION,
    }:
        obligations = sorted(
            requirement_plan.retrieval_obligations,
            key=lambda item: item.slot,
        )
        material = [
            item
            for item in obligations
            if item.materiality.value == "material"
        ]
        if len(material) > MAXIMUM_REQUIREMENT_QUERY_LANES:
            raise ValueError(
                "material retrieval obligations exceed the protected lane budget"
            )
        enriching = [item for item in obligations if item not in material]
        scheduled_queries: list[tuple[RetrievalObligation, int, str]] = []
        for obligation in (*material, *enriching):
            if len(scheduled_queries) == MAXIMUM_REQUIREMENT_QUERY_LANES:
                break
            scheduled_queries.append((obligation, 1, obligation.query_expansions[0]))
        for expansion_index in range(2, 5):
            for obligation in obligations:
                if len(scheduled_queries) == MAXIMUM_REQUIREMENT_QUERY_LANES:
                    break
                if len(obligation.query_expansions) >= expansion_index:
                    scheduled_queries.append(
                        (
                            obligation,
                            expansion_index,
                            obligation.query_expansions[expansion_index - 1],
                        )
                    )
            if len(scheduled_queries) == MAXIMUM_REQUIREMENT_QUERY_LANES:
                break
        scheduled_count_by_obligation: dict[str, int] = {}
        for obligation, _expansion_index, _query in scheduled_queries:
            scheduled_count_by_obligation[obligation.obligation_id] = (
                scheduled_count_by_obligation.get(obligation.obligation_id, 0) + 1
            )
        scheduled_queries = [
            (
                obligation,
                expansion_index,
                " ".join(dict.fromkeys(obligation.query_expansions))
                if scheduled_count_by_obligation[obligation.obligation_id] == 1
                else query,
            )
            for obligation, expansion_index, query in scheduled_queries
        ]
        scheduled_obligation_ids = {
            obligation.obligation_id
            for obligation, _index, _query in scheduled_queries
        }
        missing_material = {
            item.obligation_id for item in material
        } - scheduled_obligation_ids
        if missing_material:
            raise ValueError("a material retrieval obligation was not scheduled")
        lanes = [
            RetrievalQueryLane(
                lane_id="retrieval-lane:original",
                query=user_query,
                original_query=True,
                requirement_ids=requirement_ids,
            )
        ]
        recommendation_ids = tuple(
            item.requirement_id for item in requirement_plan.requirements
            if item.material and item.planning and item.planning.task_role == RequirementTaskRole.recommendation
        )
        consumers = recommendation_consumers(recommendation_ids, {
            item.requirement_id: item.planning.dependency_requirement_ids if item.planning else []
            for item in requirement_plan.requirements
        }) if recommendation_ids else {}
        for obligation, expansion_index, query in scheduled_queries:
            lanes.append(
                RetrievalQueryLane(
                    lane_id=(
                        f"retrieval-lane:obligation:{obligation.slot}:{expansion_index}"
                    ),
                    query=query,
                    original_query=False,
                    preserve_candidate_lead=(
                        expansion_index > 1 and obligation.materiality.value == "material"
                        and any(parent in consumers for parent in obligation.parent_requirement_ids)
                    ),
                    requirement_ids=tuple(obligation.parent_requirement_ids),
                    obligation_ids=(obligation.obligation_id,),
                    missing_information=obligation.evidence_need,
                    query_anchors=(
                        (obligation.question_anchor,)
                        if obligation.question_anchor is not None
                        else ()
                    ),
                )
            )
        unscheduled = tuple(
            item.obligation_id
            for item in obligations
            if item.obligation_id not in scheduled_obligation_ids
        )
        identity_payload = {
            "compiler": RETRIEVAL_OBLIGATION_QUERY_COMPILER_VERSION,
            "question_plan_id": requirement_plan.plan_id,
            "query_digest": requirement_plan.query_digest,
            "lanes": [item.model_dump(mode="json") for item in lanes],
            "obligation_ids": [item.obligation_id for item in obligations],
            "unscheduled_obligation_ids": unscheduled,
        }
        identity = canonical_digest(identity_payload).removeprefix("sha256:")[:32]
        return RetrievalQueryPlan(
            plan_id=f"retrieval-query-plan:{identity}",
            query_digest=requirement_plan.query_digest,
            lanes=tuple(lanes),
            requirement_ids=requirement_ids,
            obligation_ids=tuple(item.obligation_id for item in obligations),
            unscheduled_obligation_ids=unscheduled,
            planner_version=RETRIEVAL_OBLIGATION_QUERY_COMPILER_VERSION,
        )
    subqueries: list[QuerySubqueryProposal] = []
    ready_requirements = [
        requirement
        for requirement in sorted(requirement_plan.requirements, key=lambda item: item.slot)
        if requirement.planning is not None
        and not requirement.planning.dependency_requirement_ids
        and requirement.planning.earliest_retrieval_round <= 1
    ]
    diversified_semantic_compiler = requirement_plan.planner_version in {
        SEMANTIC_QUESTION_PLANNING_COMPILER_V2_VERSION,
        SEMANTIC_QUESTION_PLANNING_COMPILER_V3_VERSION,
    }
    scheduled_requirements = (
        ready_requirements[:MAXIMUM_REQUIREMENT_QUERY_LANES]
        if diversified_semantic_compiler
        else ready_requirements
    )
    lane_queries: dict[str, list[str]] = {}
    if diversified_semantic_compiler:
        # The model supplies semantic alternatives; deterministic code only schedules
        # them fairly within the six requirement-lane limit. Together with the
        # protected original question this fits the local retriever's seven-task
        # batch capability. Separate lexical lanes prevent one useful phrase being
        # diluted by unrelated alternative wording.
        for requirement in scheduled_requirements:
            planning = requirement.planning
            assert planning is not None
            alternatives = list(
                dict.fromkeys(
                    item.strip() for item in planning.semantic_aliases if item.strip()
                )
            ) or [requirement.query_anchor]
            lane_queries[requirement.requirement_id] = alternatives[:1]
        remaining_lane_count = max(
            0,
            MAXIMUM_REQUIREMENT_QUERY_LANES - len(lane_queries),
        )
        for requirement in scheduled_requirements:
            if remaining_lane_count == 0:
                break
            planning = requirement.planning
            assert planning is not None
            alternatives = list(
                dict.fromkeys(
                    item.strip() for item in planning.semantic_aliases if item.strip()
                )
            ) or [requirement.query_anchor]
            maximum = min(planning.max_query_lanes, len(alternatives))
            for alternative in alternatives[1:maximum]:
                if remaining_lane_count == 0:
                    break
                lane_queries[requirement.requirement_id].append(alternative)
                remaining_lane_count -= 1

    for requirement in scheduled_requirements:
        planning = requirement.planning
        assert planning is not None
        semantic_compiler = requirement_plan.planner_version in {
            SEMANTIC_QUESTION_PLANNING_COMPILER_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V2_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V3_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V4_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V5_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V6_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V7_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V8_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V9_VERSION,
            SEMANTIC_QUESTION_PLANNING_COMPILER_V10_VERSION,
        }
        queries = (
            lane_queries[requirement.requirement_id]
            if diversified_semantic_compiler
            else [
                " ".join(
                    dict.fromkeys((requirement.query_anchor, *planning.semantic_aliases))
                )
                if semantic_compiler
                else requirement.query_anchor
            ]
        )
        for lane_index, query in enumerate(queries, start=1):
            if (
                planning.origin == RequirementOrigin.structure_discovered
                and requirement.requested_value.casefold() not in query.casefold()
            ):
                query = f"{query} {requirement.requested_value}"
            identity = requirement.requirement_id.removeprefix("answer-requirement:")
            suffix = f":{lane_index}" if diversified_semantic_compiler else ""
            subqueries.append(
                QuerySubqueryProposal(
                    subquery_id=f"retrieval-lane:requirement:{identity}{suffix}",
                    query=query,
                    missing_information=planning.completion_criterion,
                    query_anchors=(
                        (user_query,) if semantic_compiler else (requirement.query_anchor,)
                    ),
                    requirement_ids=(requirement.requirement_id,),
                )
            )
    return compile_query_decomposition(
        query=user_query,
        proposal=QueryDecompositionProposal(
            query_digest=requirement_plan.query_digest,
            requirement_ids=requirement_ids,
            subqueries=tuple(subqueries),
            proposer_version=QUERY_PLANNING_COMPILER_VERSION,
        ),
    )


def blocked_retrieval_requirement_ids(
    requirement_plan: QuestionRequirementPlan,
) -> tuple[str, ...]:
    """Return requirements that cannot enter the first retrieval wave."""

    return tuple(
        requirement.requirement_id
        for requirement in sorted(requirement_plan.requirements, key=lambda item: item.slot)
        if requirement.planning is not None
        and (
            requirement.planning.dependency_requirement_ids
            or requirement.planning.earliest_retrieval_round > 1
        )
    )


def query_planning_trace_digest(
    *,
    classification: QueryClassification,
    requirement_plan: QuestionRequirementPlan,
) -> str:
    """Return a text-free trace identity for safe progress and replay records."""

    return canonical_digest(
        {
            "compiler": QUERY_PLANNING_COMPILER_VERSION,
            "classification": classification.model_dump(mode="json"),
            "requirement_plan_id": requirement_plan.plan_id,
        }
    )


def pinned_request_scope_digest(
    *,
    generation: GenerationRef,
    tenant_scope: str,
    allowed_access_scope: frozenset[str],
    allowed_document_ids: frozenset[str] = frozenset(),
) -> str:
    """Authenticate the source scope that every pre-retrieval read must share."""

    if not tenant_scope.strip() or not allowed_access_scope:
        raise ValueError("pinned request scope requires tenant and access identities")
    return canonical_digest(
        {
            "generation": generation.model_dump(mode="json"),
            "tenant_scope": tenant_scope,
            "allowed_access_scope": sorted(allowed_access_scope),
            "allowed_document_ids": sorted(allowed_document_ids),
        }
    )


__all__ = [
    "QUERY_PLANNING_COMPILER_VERSION",
    "SEMANTIC_QUESTION_PLANNING_COMPILER_V5_VERSION",
    "SEMANTIC_QUESTION_PLANNING_COMPILER_V6_VERSION",
    "SEMANTIC_QUESTION_PLANNING_COMPILER_V7_VERSION",
    "SEMANTIC_QUESTION_PLANNING_COMPILER_V8_VERSION",
    "SEMANTIC_QUESTION_PLANNING_COMPILER_V9_VERSION",
    "SEMANTIC_QUESTION_PLANNING_COMPILER_V10_VERSION",
    "DeterministicRequirementFollowUpProposer",
    "PlanCompletenessAction",
    "PlanCompletenessReview",
    "PlanCompletenessReviewer",
    "QueryClarificationRequiredError",
    "QueryClassification",
    "QueryEffortClass",
    "QueryPlanningProposal",
    "QueryRequirementMetadataProposal",
    "QueryScopeStatus",
    "QueryTaskType",
    "QuestionRequirementPlanner",
    "SemanticQueryPlanningProposer",
    "StructureDiscoveryRecord",
    "StructureRecordKind",
    "ValidatedQuestionRequirementPlanner",
    "blocked_retrieval_requirement_ids",
    "compile_query_planning_proposal",
    "evidence_requirements_from_question_plan",
    "pinned_request_scope_digest",
    "query_planning_trace_digest",
    "reasoning_plan_from_requirements",
    "retrieval_query_plan_from_requirements",
    "validate_query_requirement_plan",
]
