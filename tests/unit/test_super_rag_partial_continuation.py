from __future__ import annotations

from super_rag.library.partial_continuation import (
    ContinuationEvidenceBinding,
    PartialAnswerWorkingCheckpoint,
    PartialContinuationIdentity,
    PartialContinuationRejection,
    partial_continuation_discovery_key,
    select_partial_continuation,
)
from super_rag.retrieval.answer_detail import AnswerDetailPreference
from super_rag.retrieval.contracts import (
    AnswerRequirement,
    CitationDecision,
    QuestionRequirementPlan,
    RequirementKind,
    canonical_digest,
    text_digest,
)


def _digest(label: str) -> str:
    return canonical_digest({"label": label})


def _plan(question: str = "How does it work?") -> QuestionRequirementPlan:
    return QuestionRequirementPlan(
        plan_id="plan:fixture",
        query_digest=text_digest(question),
        answer_shape="Explain the mechanism and limitation.",
        requirements=[
            AnswerRequirement(
                requirement_id="requirement:mechanism",
                kind=RequirementKind.requested_item,
                query_anchor="mechanism",
                requested_value="How it works",
                slot=1,
                citation_decision=CitationDecision.required,
            ),
            AnswerRequirement(
                requirement_id="requirement:limitation",
                kind=RequirementKind.requested_item,
                query_anchor="limitation",
                requested_value="Its limitation",
                slot=2,
                citation_decision=CitationDecision.required,
            ),
        ],
        planner_version="fixture-planner.v1",
        proposal_version="fixture-proposal.v1",
        answer_contract_version="fixture-contract.v1",
        answer_contract_digest=_digest("contract"),
        answer_contract_review_digest=_digest("contract-review"),
        requested_answer_detail=AnswerDetailPreference.expanded,
        effective_answer_detail=AnswerDetailPreference.expanded,
        answer_detail_policy_id="fixture-detail-policy.v1",
    )


def _identity(**updates: object) -> PartialContinuationIdentity:
    values: dict[str, object] = {
        "question_digest": _plan().query_digest,
        "requested_answer_detail": AnswerDetailPreference.expanded,
        "library_namespace_digest": _digest("library"),
        "access_scope_digest": _digest("access"),
        "corpus_generation_id": "generation:one",
        "corpus_manifest_digest": _digest("manifest"),
        "corpus_root_digest": _digest("root"),
        "application_profile_id": "application:v47",
        "application_profile_digest": _digest("application"),
        "retrieval_profile_id": "retrieval:learned",
        "evidence_lane_profile_id": "evidence:production",
        "semantic_profile_id": "semantic:v44",
        "semantic_profile_digest": _digest("semantic"),
        "integrated_profile_id": "integrated:v44",
        "integrated_profile_digest": _digest("integrated"),
        "answer_contract_version": "fixture-contract.v1",
        "answer_contract_digest": _digest("contract"),
        "answer_contract_review_digest": _digest("contract-review"),
    }
    values.update(updates)
    return PartialContinuationIdentity.model_validate(values)


def _evidence(number: int, *requirements: str) -> ContinuationEvidenceBinding:
    return ContinuationEvidenceBinding(
        evidence_id=f"evidence:{number}",
        source_leaf_id=f"leaf:{number}",
        document_id="document:one",
        content_digest=_digest(f"evidence:{number}"),
        requirement_ids=requirements,
    )


def _checkpoint(
    name: str,
    *,
    identity: PartialContinuationIdentity | None = None,
    plan: QuestionRequirementPlan | None = None,
    evidence: tuple[ContinuationEvidenceBinding, ...] | None = None,
    covered: tuple[str, ...] = ("requirement:mechanism",),
    unresolved: tuple[str, ...] = ("requirement:limitation",),
    lineage_depth: int = 1,
    created_at: str = "2026-08-16T10:00:00Z",
) -> PartialAnswerWorkingCheckpoint:
    bound_identity = identity or _identity()
    bound_evidence = evidence or (_evidence(1, "requirement:mechanism"),)
    return PartialAnswerWorkingCheckpoint.create(
        checkpoint_id=f"partial-checkpoint:{name}",
        discovery_key=bound_identity.discovery_key,
        predecessor_message_id=f"message:{name}",
        predecessor_request_id=f"request:{name}",
        predecessor_run_id=f"run:{name}",
        predecessor_checkpoint_digest=_digest(f"release:{name}"),
        identity=bound_identity,
        question_plan=plan or _plan(),
        evidence_bindings=bound_evidence,
        covered_requirement_ids=covered,
        unresolved_requirement_ids=unresolved,
        shortfall_ids=(f"shortfall:{name}",),
        corrective_retrieval_count=1,
        lineage_depth=lineage_depth,
        created_at=created_at,
    )


def test_selection_prefers_retained_supported_coverage_over_recency() -> None:
    first = _checkpoint("broad", evidence=(
        _evidence(1, "requirement:mechanism"),
        _evidence(2, "requirement:limitation"),
    ), covered=("requirement:mechanism", "requirement:limitation"), unresolved=())
    recent = _checkpoint("recent", created_at="2026-08-16T11:00:00Z")
    current = {item.evidence_id: item for item in first.evidence_bindings}

    selection = select_partial_continuation(
        candidates=(recent, first), current_identity=_identity(), current_evidence_by_id=current
    )

    assert selection.selected == first
    assert tuple(item.accepted for item in selection.decisions) == (True, True)


def test_selection_rejects_profile_generation_detail_and_lineage_changes() -> None:
    candidates = (
        _checkpoint("generation", identity=_identity(corpus_generation_id="generation:old")),
        _checkpoint("detail", identity=_identity(
            requested_answer_detail=AnswerDetailPreference.brief
        )),
        _checkpoint("profile", identity=_identity(retrieval_profile_id="retrieval:old")),
        _checkpoint("lineage", lineage_depth=3),
    )
    current_evidence = {"evidence:1": _evidence(1, "requirement:mechanism")}

    selection = select_partial_continuation(
        candidates=candidates,
        current_identity=_identity(),
        current_evidence_by_id=current_evidence,
    )

    assert selection.selected is None
    assert tuple(item.reason for item in selection.decisions) == (
        PartialContinuationRejection.source_generation_changed,
        PartialContinuationRejection.answer_detail_changed,
        PartialContinuationRejection.profile_changed,
        PartialContinuationRejection.lineage_limit_reached,
    )


def test_checkpoint_rejects_transplant_and_contains_no_answer_prose() -> None:
    checkpoint = _checkpoint("safe")
    payload = checkpoint.model_dump(mode="json")
    assert "answer_text" not in payload
    assert "draft" not in payload
    assert "factual_review" not in payload
    assert "usefulness_review" not in payload

    payload["predecessor_message_id"] = "message:transplanted"
    try:
        PartialAnswerWorkingCheckpoint.model_validate(payload)
    except ValueError as error:
        assert "digest differs" in str(error)
    else:
        raise AssertionError("transplanted checkpoint was accepted")


def test_discovery_key_is_exact_but_leaves_qualification_changes_auditable() -> None:
    identity = _identity()
    assert identity.discovery_key == partial_continuation_discovery_key(
        question_digest=identity.question_digest,
        requested_answer_detail=identity.requested_answer_detail,
        library_namespace_digest=identity.library_namespace_digest,
        access_scope_digest=identity.access_scope_digest,
    )
    assert identity.model_copy(
        update={"corpus_generation_id": "generation:new"}
    ).discovery_key == identity.discovery_key
    assert identity.model_copy(
        update={"requested_answer_detail": AnswerDetailPreference.brief}
    ).discovery_key != identity.discovery_key


def test_selection_rejects_stale_evidence_contract_and_access_changes() -> None:
    old_contract = _digest("old-contract")
    candidates = (
        _checkpoint("stale"),
        _checkpoint(
            "contract",
            identity=_identity(answer_contract_digest=old_contract),
            plan=_plan().model_copy(update={"answer_contract_digest": old_contract}),
        ),
        _checkpoint(
            "access",
            identity=_identity(access_scope_digest=_digest("other-access")),
        ),
    )

    selection = select_partial_continuation(
        candidates=candidates,
        current_identity=_identity(),
        current_evidence_by_id={},
    )

    assert selection.selected is None
    assert tuple(item.reason for item in selection.decisions) == (
        PartialContinuationRejection.source_generation_changed,
        PartialContinuationRejection.contract_changed,
        PartialContinuationRejection.access_scope_changed,
    )


def test_equal_candidates_use_newer_creation_time_then_stable_checkpoint_id() -> None:
    older = _checkpoint("older", created_at="2026-08-16T09:00:00Z")
    newer = _checkpoint("newer", created_at="2026-08-16T10:00:00Z")
    evidence = {"evidence:1": _evidence(1, "requirement:mechanism")}

    selection = select_partial_continuation(
        candidates=(older, newer),
        current_identity=_identity(),
        current_evidence_by_id=evidence,
    )

    assert selection.selected == newer
