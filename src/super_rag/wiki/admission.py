"""Deterministic admission of fully audited RAG answers into wiki memory."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval import linked_answer
from super_rag.retrieval.answer_pipeline import DisclosureStatus
from super_rag.retrieval.contracts import (
    TerminalOutcomeKind,
    canonical_digest,
    text_digest,
)
from super_rag.runtime.executor import DeterministicRunResult
from super_rag.wiki.contracts import (
    AnswerSemanticsCompatibilityIdentity,
    WikiAdmissionDecision,
    WikiAdmissionStatus,
    WikiAnswerUnitBinding,
    WikiCitationBinding,
    WikiClaimBinding,
    WikiKnowledgeBodyProvenance,
    WikiRevision,
    current_answer_semantics_compatibility,
    wiki_revision_id_for_payload,
)
from super_rag.wiki.verified_connection import verified_roles

WIKI_ADMISSION_POLICY_VERSION = "wiki-admission.v2"
LEGACY_DEVELOPMENT_LOGICAL_BODY_ID = "knowledge-body:legacy-development"


class WikiRetentionPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_version: str = WIKI_ADMISSION_POLICY_VERSION
    durable_retention_allowed: bool = True
    allowed_tenant_scopes: frozenset[str] = frozenset({"public"})
    maximum_lifetime_days: int = Field(default=365, ge=1, le=3_650)


class WikiAdmissionBundle(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: WikiAdmissionDecision
    revision: WikiRevision | None = None

    @model_validator(mode="after")
    def _bundle_matches_decision(self) -> WikiAdmissionBundle:
        if self.decision.status == WikiAdmissionStatus.accepted:
            if self.revision is None or self.decision.revision_id != self.revision.revision_id:
                raise ValueError("accepted wiki bundle requires its exact revision")
        elif self.revision is not None:
            raise ValueError("rejected wiki bundle cannot carry a revision")
        return self


def linked_release_verified(result: DeterministicRunResult) -> bool:
    """Resolve the originating review policy, never that of a later reader."""
    receipt = result.provider_diagnostics.get("semantic_answer")
    answer = result.semantic_answer
    if not isinstance(receipt, dict) or "linked_review_digest" not in receipt:
        if answer is not None and answer.terminal_outcome == "completed" and answer.linked_review_invocation:
            raise ValueError("The linked release has lost its receipt.")
        return False
    run = result.canonical_run
    if (
        answer is None or run is None or run.outcome != result.terminal_outcome
        or receipt["linked_review_digest"] != linked_answer.release_digest(
            run, answer, result.semantic_evidence_id_by_alias,
        )
    ):
        raise ValueError("The linked review differs from the released answer.")
    return True


def admit_verified_answer(
    *,
    result: DeterministicRunResult,
    title: str,
    aliases: tuple[str, ...] = (),
    tenant_scope: str,
    access_scope: tuple[str, ...],
    verified_at: str,
    expires_at: str,
    retention_policy: WikiRetentionPolicy,
    answer_shape: str,
    entry_id: str | None = None,
    supersedes_revision_id: str | None = None,
    semantic_pipeline_profile_digest: str | None = None,
    integrated_profile_digest: str | None = None,
    answer_contract_planner_prompt_version: str | None = None,
    logical_body_id: str = LEGACY_DEVELOPMENT_LOGICAL_BODY_ID,
    knowledge_body_provenance: WikiKnowledgeBodyProvenance | None = None,
) -> WikiAdmissionBundle:
    if (
        knowledge_body_provenance is not None
        and knowledge_body_provenance.body_id != logical_body_id
    ):
        raise ValueError("Wiki body provenance differs from the logical body identity")
    reasons = _admission_reasons(
        result=result,
        title=title,
        tenant_scope=tenant_scope,
        access_scope=access_scope,
        verified_at=verified_at,
        expires_at=expires_at,
        retention_policy=retention_policy,
    )
    request_id = (
        result.canonical_run.request.request_id
        if result.canonical_run is not None
        else result.terminal_outcome.request_id
    )
    try:
        linked = linked_release_verified(result)
    except ValueError:
        linked = False
        reasons.append("linked_review_identity_mismatch")
    if reasons:
        return WikiAdmissionBundle(
            decision=WikiAdmissionDecision(
                decision_id=_decision_id(request_id, None, reasons),
                status=WikiAdmissionStatus.rejected,
                originating_request_id=request_id,
                reasons=reasons,
                policy_version=retention_policy.policy_version,
                decided_at=verified_at,
            )
        )

    answer_semantics_compatibility = current_answer_semantics_compatibility(
        logical_body_id=logical_body_id,
        effective_answer_shape=answer_shape,
        effective_answer_detail=_effective_answer_detail(result),
        linked_answer_review=linked,
        answer_detail_policy_id=(
            result.question_requirement_plan.answer_detail_policy_id
            if result.question_requirement_plan is not None
            else None
        ),
    )

    if result.semantic_answer is not None:
        return _admit_semantic_answer(
            result=result,
            title=title,
            aliases=aliases,
            tenant_scope=tenant_scope,
            access_scope=access_scope,
            verified_at=verified_at,
            expires_at=expires_at,
            retention_policy=retention_policy,
            answer_shape=answer_shape,
            entry_id=entry_id,
            supersedes_revision_id=supersedes_revision_id,
            semantic_pipeline_profile_digest=semantic_pipeline_profile_digest,
            integrated_profile_digest=integrated_profile_digest,
            answer_contract_planner_prompt_version=answer_contract_planner_prompt_version,
            answer_semantics_compatibility=answer_semantics_compatibility,
            knowledge_body_provenance=knowledge_body_provenance,
        )

    assert result.canonical_run is not None
    assert result.verified_claim_graph is not None
    assert result.final_answer_artifacts is not None
    run = result.canonical_run
    graph = result.verified_claim_graph
    artifacts = result.final_answer_artifacts
    leaves = {leaf.evidence_id: leaf for leaf in run.evidence.source_leaves}
    decisions = {decision.claim_id: decision for decision in graph.support_decisions}
    claims = {claim.claim_id: claim for claim in graph.claims}
    material_claim_ids = list(
        dict.fromkeys(
            claim_id
            for sentence in artifacts.binding.sentences
            for claim_id in sentence.claim_ids
        )
    )
    claim_bindings = [
        WikiClaimBinding(
            claim_id=claim_id,
            claim_text=claims[claim_id].text,
            evidence_ids=list(claims[claim_id].source_evidence_ids),
            source_leaf_ids=list(decisions[claim_id].source_leaf_ids),
            source_content_digests={
                evidence_id: leaves[evidence_id].content_digest
                for evidence_id in decisions[claim_id].source_leaf_ids
            },
            verifier_versions=list(decisions[claim_id].verifier_versions),
        )
        for claim_id in material_claim_ids
    ]
    used_evidence_ids = list(
        dict.fromkeys(
            evidence_id
            for sentence in artifacts.binding.sentences
            for evidence_id in sentence.evidence_ids
        )
    )
    citation_bindings = [
        WikiCitationBinding(
            evidence_id=evidence_id,
            source_leaf_id=evidence_id,
            document_id=leaves[evidence_id].document_id,
            citation_label=leaves[evidence_id].citation_label,
            source_content_digest=leaves[evidence_id].content_digest,
        )
        for evidence_id in used_evidence_ids
    ]
    answer_unit_bindings = [
        WikiAnswerUnitBinding(
            unit_index=index,
            unit_text=sentence.text,
            unit_digest=text_digest(sentence.text),
            evidence_ids=list(dict.fromkeys(sentence.evidence_ids)),
        )
        for index, sentence in enumerate(artifacts.binding.sentences)
        if sentence.evidence_ids
    ]
    normalized_title = _clean_title(title)
    selected_entry_id = entry_id or (
        "wiki-entry:"
        + canonical_digest(
            {"tenant_scope": tenant_scope, "title": normalized_title.casefold()}
        ).removeprefix("sha256:")[:32]
    )
    normalized_query = normalize_query(run.request.user_query)
    limitations = [
        claims[claim_id].text
        for claim_id in artifacts.answer_plan.limitation_claim_ids
        if claim_id in claims
    ]
    conflicts = [
        claims[claim_id].text
        for claim_id in artifacts.answer_plan.conflict_claim_ids
        if claim_id in claims
    ]
    revision_payload = {
        "entry_id": selected_entry_id,
        "title": normalized_title,
        "aliases": sorted({_clean_title(alias) for alias in aliases}),
        "answer_text": artifacts.binding.answer_text,
        "normalized_query": normalized_query,
        "query_digest": text_digest(normalized_query),
        "answer_shape": answer_shape,
        "answer_semantics_compatibility": answer_semantics_compatibility.model_dump(mode="json"),
        "claim_bindings": [item.model_dump(mode="json") for item in claim_bindings],
        "citation_bindings": [item.model_dump(mode="json") for item in citation_bindings],
        "answer_unit_bindings": [
            item.model_dump(mode="json") for item in answer_unit_bindings
        ],
        "limitations": limitations,
        "conflicts": conflicts,
        "originating_request_id": request_id,
        "answer_binding_id": artifacts.binding.binding_id,
        "corpus_generation_id": run.request.generation.generation_id,
        "corpus_manifest_digest": run.request.generation.manifest_digest,
        "access_scope": sorted(set(access_scope)),
        "tenant_scope": tenant_scope,
        "verified_at": verified_at,
        "expires_at": expires_at,
        "audit_report_id": artifacts.audit.report_id,
        "disclosure_decision_id": artifacts.disclosure.decision_id,
        "sealed_audit_relative_path": _sealed_audit_relative_path(
            artifacts.audit.report_id,
            request_id,
        ),
        "knowledge_body_provenance": (
            knowledge_body_provenance.model_dump(mode="json")
            if knowledge_body_provenance is not None
            else None
        ),
        "supersedes_revision_id": supersedes_revision_id,
    }
    revision_id = wiki_revision_id_for_payload(revision_payload)
    revision = WikiRevision.model_validate(
        {"revision_id": revision_id, **revision_payload}
    )
    return WikiAdmissionBundle(
        decision=WikiAdmissionDecision(
            decision_id=_decision_id(request_id, revision_id, ["all_admission_gates_passed"]),
            status=WikiAdmissionStatus.accepted,
            originating_request_id=request_id,
            revision_id=revision_id,
            reasons=["all_admission_gates_passed"],
            policy_version=retention_policy.policy_version,
            decided_at=verified_at,
        ),
        revision=revision,
    )


def normalize_query(query: str) -> str:
    # These tokens establish exact reuse, including during tie breaking. Keep
    # operators and decimal points so e.g. ≤ 4.2 cannot become ≥ 4 2.
    return " ".join(re.findall(r"[\w'-]+|[^\s?]", query.casefold()))


def _admit_semantic_answer(
    *,
    result: DeterministicRunResult,
    title: str,
    aliases: tuple[str, ...],
    tenant_scope: str,
    access_scope: tuple[str, ...],
    verified_at: str,
    expires_at: str,
    retention_policy: WikiRetentionPolicy,
    answer_shape: str,
    entry_id: str | None,
    supersedes_revision_id: str | None,
    semantic_pipeline_profile_digest: str | None,
    integrated_profile_digest: str | None,
    answer_contract_planner_prompt_version: str | None,
    answer_semantics_compatibility: AnswerSemanticsCompatibilityIdentity,
    knowledge_body_provenance: WikiKnowledgeBodyProvenance | None,
) -> WikiAdmissionBundle:
    assert result.canonical_run is not None
    assert result.semantic_answer is not None
    assert result.semantic_disclosure is not None
    run = result.canonical_run
    answer = result.semantic_answer
    alias_to_evidence_id = result.semantic_evidence_id_by_alias
    leaves = {leaf.evidence_id: leaf for leaf in run.evidence.source_leaves}
    used_claim_aliases = tuple(
        dict.fromkeys(
            claim_alias
            for unit in answer.draft.units
            for claim_alias in unit.claim_aliases
        )
    )
    claims = {claim.claim_alias: claim for claim in answer.claims.claims}
    claim_bindings = []
    used_evidence_ids: list[str] = []
    roles = verified_roles(result, semantic_pipeline_profile_digest)
    for claim_alias in used_claim_aliases:
        claim = claims[claim_alias]
        evidence_ids = list(
            dict.fromkeys(alias_to_evidence_id[alias] for alias in claim.evidence_aliases)
        )
        used_evidence_ids.extend(evidence_ids)
        claim_bindings.append(
            WikiClaimBinding(
                claim_id=f"semantic-claim:{claim_alias}:{text_digest(claim.text)[-24:]}",
                claim_text=claim.text,
                evidence_ids=evidence_ids,
                source_leaf_ids=evidence_ids,
                source_content_digests={
                    evidence_id: leaves[evidence_id].content_digest
                    for evidence_id in evidence_ids
                },
                verifier_versions=[
                    "semantic-claim-extraction.v1",
                    "semantic-factual-review.v1",
                    *(roles[key] for key in evidence_ids if key in roles),
                ],
            )
        )
    used_evidence_ids = list(dict.fromkeys(used_evidence_ids))
    citation_bindings = [
        WikiCitationBinding(
            evidence_id=evidence_id,
            source_leaf_id=evidence_id,
            document_id=leaves[evidence_id].document_id,
            citation_label=leaves[evidence_id].citation_label,
            source_content_digest=leaves[evidence_id].content_digest,
        )
        for evidence_id in used_evidence_ids
    ]
    answer_unit_bindings = (
        [
            WikiAnswerUnitBinding(
                unit_index=binding.unit_index,
                unit_text=binding.answer_text,
                unit_digest=binding.answer_text_digest,
                evidence_ids=list(
                    dict.fromkeys(
                        alias_to_evidence_id[alias] for alias in binding.evidence_aliases
                    )
                ),
            )
            for binding in answer.assurance_bindings
            if binding.answer_text is not None
        ]
        if all(binding.answer_text is not None for binding in answer.assurance_bindings)
        else []
    )
    normalized_title = _clean_title(title)
    selected_entry_id = entry_id or (
        "wiki-entry:"
        + canonical_digest(
            {"tenant_scope": tenant_scope, "title": normalized_title.casefold()}
        ).removeprefix("sha256:")[:32]
    )
    normalized_query = normalize_query(run.request.user_query)
    revision_payload = {
        "entry_id": selected_entry_id,
        "title": normalized_title,
        "aliases": sorted({_clean_title(alias) for alias in aliases}),
        "answer_text": answer.answer_text,
        "normalized_query": normalized_query,
        "query_digest": text_digest(normalized_query),
        "answer_shape": answer_shape,
        "answer_contract_digest": answer.evidence_pack.answer_contract_digest,
        "answer_contract_review_digest": (
            answer.evidence_pack.answer_contract_review_digest
        ),
        "semantic_pipeline_profile_id": answer.assurance_bindings[0].semantic_profile_id,
        "semantic_pipeline_profile_digest": semantic_pipeline_profile_digest,
        "integrated_profile_digest": integrated_profile_digest,
        "answer_contract_planner_prompt_version": answer_contract_planner_prompt_version,
        "question_requirement_plan": (
            result.question_requirement_plan.model_dump(mode="json")
            if result.question_requirement_plan is not None
            else None
        ),
        "answer_semantics_compatibility": answer_semantics_compatibility.model_dump(mode="json"),
        "claim_bindings": [item.model_dump(mode="json") for item in claim_bindings],
        "citation_bindings": [item.model_dump(mode="json") for item in citation_bindings],
        "answer_unit_bindings": [
            item.model_dump(mode="json") for item in answer_unit_bindings
        ],
        "limitations": list(dict.fromkeys((*answer.evidence_limitations, *answer.draft.limitations))),
        "conflicts": [],
        "originating_request_id": run.request.request_id,
        "answer_binding_id": f"semantic-binding:{answer.evidence_pack.pack_digest[-32:]}",
        "corpus_generation_id": run.request.generation.generation_id,
        "corpus_manifest_digest": run.request.generation.manifest_digest,
        "access_scope": sorted(set(access_scope)),
        "tenant_scope": tenant_scope,
        "verified_at": verified_at,
        "expires_at": expires_at,
        "audit_report_id": f"semantic-audit:{answer.invocation_digests[-1][-32:]}",
        "disclosure_decision_id": result.semantic_disclosure.decision_id,
        "sealed_audit_relative_path": _sealed_audit_relative_path(
            f"semantic-audit:{answer.invocation_digests[-1][-32:]}",
            run.request.request_id,
        ),
        "knowledge_body_provenance": (
            knowledge_body_provenance.model_dump(mode="json")
            if knowledge_body_provenance is not None
            else None
        ),
        "supersedes_revision_id": supersedes_revision_id,
    }
    revision_id = wiki_revision_id_for_payload(revision_payload)
    revision = WikiRevision.model_validate({"revision_id": revision_id, **revision_payload})
    return WikiAdmissionBundle(
        decision=WikiAdmissionDecision(
            decision_id=_decision_id(
                run.request.request_id,
                revision_id,
                ["all_semantic_admission_gates_passed"],
            ),
            status=WikiAdmissionStatus.accepted,
            originating_request_id=run.request.request_id,
            revision_id=revision_id,
            reasons=["all_semantic_admission_gates_passed"],
            policy_version=retention_policy.policy_version,
            decided_at=verified_at,
        ),
        revision=revision,
    )


def _sealed_audit_relative_path(audit_report_id: str, originating_request_id: str) -> str:
    digest = canonical_digest(
        {
            "audit_report_id": audit_report_id,
            "originating_request_id": originating_request_id,
        }
    ).removeprefix("sha256:")
    return f"sealed-audit/question-records/{digest}.json"


def _effective_answer_detail(
    result: DeterministicRunResult,
) -> Literal["brief", "standard", "expanded"]:
    plan = result.question_requirement_plan
    if plan is not None and plan.effective_answer_detail is not None:
        return plan.effective_answer_detail.value
    if plan is not None and plan.requested_answer_detail is not None:
        return plan.requested_answer_detail.value
    return "standard"


def _admission_reasons(
    *,
    result: DeterministicRunResult,
    title: str,
    tenant_scope: str,
    access_scope: tuple[str, ...],
    verified_at: str,
    expires_at: str,
    retention_policy: WikiRetentionPolicy,
) -> list[str]:
    reasons: list[str] = []
    if result.terminal_outcome.kind != TerminalOutcomeKind.completed:
        reasons.append(f"terminal_outcome_not_complete:{result.terminal_outcome.kind.value}")
    if result.canonical_run is None:
        reasons.append("canonical_run_missing")
    graph = result.verified_claim_graph
    artifacts = result.final_answer_artifacts
    semantic_answer = result.semantic_answer
    if semantic_answer is not None:
        if not semantic_answer.audit_passed:
            reasons.append("semantic_answer_audit_failed")
        if (
            result.semantic_disclosure is None
            or result.semantic_disclosure.status != DisclosureStatus.approved
        ):
            reasons.append("semantic_answer_disclosure_not_approved")
        if not semantic_answer.assurance_bindings:
            reasons.append("semantic_answer_has_no_assurance_bindings")
        known_aliases = set(result.semantic_evidence_id_by_alias)
        referenced_aliases = {
            alias
            for binding in semantic_answer.assurance_bindings
            for alias in binding.evidence_aliases
        }
        if not referenced_aliases or not referenced_aliases <= known_aliases:
            reasons.append("semantic_answer_evidence_alias_closure_failed")
    elif artifacts is None:
        reasons.append("final_answer_artifacts_missing")
    else:
        if graph is None or not graph.verified_claim_ids:
            reasons.append("verified_claim_graph_missing_or_empty")
        if not artifacts.audit.passed:
            reasons.append("final_answer_audit_failed")
        if artifacts.disclosure.status != DisclosureStatus.approved:
            reasons.append("final_disclosure_not_approved")
        if not artifacts.binding.sentences:
            reasons.append("answer_has_no_bound_sentences")
        if graph is not None:
            accepted = set(graph.verified_claim_ids)
            for sentence in artifacts.binding.sentences:
                if not sentence.claim_ids or not sentence.evidence_ids:
                    reasons.append(f"unbound_sentence:{sentence.sentence_id}")
                if not set(sentence.claim_ids).issubset(accepted):
                    reasons.append(f"sentence_uses_unverified_claim:{sentence.sentence_id}")
    if not retention_policy.durable_retention_allowed:
        reasons.append("durable_retention_not_permitted")
    if tenant_scope not in retention_policy.allowed_tenant_scopes:
        reasons.append("tenant_scope_not_permitted")
    if not access_scope:
        reasons.append("access_scope_missing")
    try:
        _clean_title(title)
    except ValueError:
        reasons.append("unsafe_or_empty_title")
    try:
        verified = _parse_time(verified_at)
        expires = _parse_time(expires_at)
        lifetime_days = (expires - verified).total_seconds() / 86_400
        if lifetime_days <= 0:
            reasons.append("verification_expiry_not_after_verification")
        if lifetime_days > retention_policy.maximum_lifetime_days:
            reasons.append("verification_lifetime_exceeds_policy")
    except ValueError:
        reasons.append("invalid_verification_timestamp")
    return list(dict.fromkeys(reasons))


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamps require an explicit timezone")
    return parsed.astimezone(UTC)


def _clean_title(value: str) -> str:
    cleaned = " ".join(value.split())
    if not cleaned or len(cleaned) > 500:
        raise ValueError("wiki titles must be non-empty and bounded")
    if any(
        token in value
        for token in ("\n", "\r", "\x00", "../", "..\\", "<", ">", "[", "]")
    ):
        raise ValueError(
            "wiki titles cannot contain control lines, traversal sequences, or markup"
        )
    return cleaned


def _decision_id(request_id: str, revision_id: str | None, reasons: list[str]) -> str:
    return (
        "wiki-admission:"
        + canonical_digest(
            {"request_id": request_id, "revision_id": revision_id, "reasons": reasons}
        ).removeprefix("sha256:")[:40]
    )


__all__ = [
    "WIKI_ADMISSION_POLICY_VERSION",
    "WikiAdmissionBundle",
    "WikiRetentionPolicy",
    "admit_verified_answer",
    "normalize_query",
]
