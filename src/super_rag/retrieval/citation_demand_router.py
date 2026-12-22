"""Route citation visibility without allowing semantic evidence deletion."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.answer_pipeline import (
    FinalAnswerArtifacts,
    audit_answer,
    compile_context,
    write_extractive_answer,
)
from super_rag.retrieval.claim_verification import ClaimEvidence
from super_rag.retrieval.contracts import (
    AnswerPlan,
    CitationDecision,
    VerifiedClaimGraph,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.semantic_control import (
    SemanticGroundingCancelledError,
    SemanticGroundingControl,
)

CITATION_DEMAND_ROUTER_VERSION = "citation-demand-router.v1"


class CitationDemand(StrEnum):
    """A query-level decision about whether citation labels should be visible."""

    required = "required"
    not_required = "not_required"
    unresolved = "unresolved"


class TrustedCitationPolicy(StrEnum):
    """Citation policy supplied by the trusted application, not by user text."""

    unspecified = "unspecified"
    required = "required"
    not_required = "not_required"


class CitationDemandBasis(StrEnum):
    """Bounded reasons a query-only proposer may use for its decision."""

    explicit_user_format = "explicit_user_format"
    inferred_output_contract = "inferred_output_contract"
    ambiguous = "ambiguous"


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CitationDemandProposal(_FrozenModel):
    """One source-free proposal bound to the exact query."""

    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    decision: CitationDemand
    basis: CitationDemandBasis
    query_anchor: str | None = Field(default=None, max_length=2_000)
    proposer_version: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def _explicit_basis_has_anchor(self) -> CitationDemandProposal:
        if (
            self.basis == CitationDemandBasis.explicit_user_format
            and (self.query_anchor is None or not self.query_anchor.strip())
        ):
            raise ValueError("explicit citation demand requires an exact query anchor")
        return self


class CitationDemandProposer(Protocol):
    call_count: int
    last_diagnostics: dict[str, object]

    def propose(
        self,
        *,
        user_query: str,
        control: SemanticGroundingControl,
    ) -> CitationDemandProposal: ...


class CitationRouteDiagnostics(_FrozenModel):
    router_version: str = CITATION_DEMAND_ROUTER_VERSION
    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    trusted_policy: TrustedCitationPolicy
    proposed_demand: CitationDemand | None
    proposed_basis: CitationDemandBasis | None
    proposed_query_anchor_digest: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$"
    )
    effective_demand: CitationDemand
    policy_override_applied: bool
    fallback_reason: str | None
    model_calls: int = Field(ge=0, le=1)
    legacy_artifact_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    final_artifact_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    legacy_claim_order_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    final_claim_order_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    legacy_evidence_order_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    final_evidence_order_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    legacy_visible_citation_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    final_visible_citation_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    source_content_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    legacy_context_lineage_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    final_context_lineage_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    legacy_provenance_whitelist_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    final_provenance_whitelist_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    invariant_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    claim_order_preserved: bool
    evidence_order_preserved: bool
    visible_citation_order_preserved: bool
    internal_provenance_preserved: bool
    proposer_diagnostics: dict[str, object]


class CitationDemandRoute(_FrozenModel):
    """Final artifacts plus an auditable proof of what the router changed."""

    effective_demand: CitationDemand
    artifacts: FinalAnswerArtifacts
    diagnostics: CitationRouteDiagnostics


class CitationDemandRouter:
    """Keep the legacy evidence closure and route citation visibility only."""

    def __init__(self, proposer: CitationDemandProposer) -> None:
        self.proposer = proposer
        self.call_count = 0
        self.last_diagnostics: dict[str, object] = {}

    def route(
        self,
        *,
        user_query: str,
        graph: VerifiedClaimGraph,
        evidence: tuple[ClaimEvidence, ...],
        legacy_artifacts: FinalAnswerArtifacts,
        trusted_policy: TrustedCitationPolicy,
        control: SemanticGroundingControl,
    ) -> CitationDemandRoute:
        """Apply one query-only policy decision after sealing the legacy answer."""

        if not legacy_artifacts.audit.passed or not legacy_artifacts.releasable:
            raise ValueError("citation routing requires a releasable legacy answer")
        _validate_legacy_closure(
            graph=graph,
            evidence=evidence,
            artifacts=legacy_artifacts,
        )
        calls_before = self.proposer.call_count
        self.last_diagnostics = {}
        proposal: CitationDemandProposal | None = None
        fallback_reason: str | None = None
        override = trusted_policy != TrustedCitationPolicy.unspecified
        if trusted_policy == TrustedCitationPolicy.required:
            effective = CitationDemand.required
        elif trusted_policy == TrustedCitationPolicy.not_required:
            effective = CitationDemand.not_required
        else:
            try:
                self.proposer.last_diagnostics = {}
                proposal = self.proposer.propose(
                    user_query=user_query,
                    control=control,
                )
                _validate_proposal(user_query=user_query, proposal=proposal)
                effective = _effective_proposal_demand(proposal)
            except SemanticGroundingCancelledError:
                raise
            except Exception as exc:
                effective = CitationDemand.required
                fallback_reason = type(exc).__name__
        model_calls = self.proposer.call_count - calls_before
        if model_calls < 0 or model_calls > 1:
            raise RuntimeError("citation demand routing exceeded its one-call budget")
        self.call_count += model_calls
        final_artifacts = legacy_artifacts
        if effective == CitationDemand.not_required:
            try:
                final_artifacts = _without_visible_citations(
                    graph=graph,
                    evidence=evidence,
                    legacy=legacy_artifacts,
                )
            except Exception as exc:
                effective = CitationDemand.required
                fallback_reason = type(exc).__name__
        raw_proposer_diagnostics = (
            self.proposer.last_diagnostics if model_calls == 1 else {}
        )
        diagnostics = _diagnostics(
            user_query=user_query,
            trusted_policy=trusted_policy,
            proposal=proposal,
            effective=effective,
            policy_override_applied=override,
            fallback_reason=fallback_reason,
            model_calls=model_calls,
            legacy=legacy_artifacts,
            final=final_artifacts,
            evidence=evidence,
            proposer_diagnostics=(
                dict(raw_proposer_diagnostics)
                if isinstance(raw_proposer_diagnostics, dict)
                else {}
            ),
        )
        if not diagnostics.claim_order_preserved or not diagnostics.evidence_order_preserved:
            raise RuntimeError("citation routing changed the legacy evidence closure")
        if effective == CitationDemand.required and not diagnostics.visible_citation_order_preserved:
            raise RuntimeError("required citation routing changed legacy citations")
        if not diagnostics.internal_provenance_preserved:
            raise RuntimeError("citation routing changed internal provenance")
        self.last_diagnostics = diagnostics.model_dump(mode="json")
        return CitationDemandRoute(
            effective_demand=effective,
            artifacts=final_artifacts,
            diagnostics=diagnostics,
        )


def _validate_proposal(*, user_query: str, proposal: CitationDemandProposal) -> None:
    if proposal.query_digest != text_digest(user_query):
        raise ValueError("citation demand proposal is bound to another query")
    if proposal.query_anchor is not None and proposal.query_anchor not in user_query:
        raise ValueError("citation demand anchor is not an exact query substring")


def _effective_proposal_demand(proposal: CitationDemandProposal) -> CitationDemand:
    if (
        proposal.decision == CitationDemand.not_required
        and proposal.basis == CitationDemandBasis.explicit_user_format
        and proposal.query_anchor
    ):
        return CitationDemand.not_required
    return CitationDemand.required


def _validate_legacy_closure(
    *,
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
    artifacts: FinalAnswerArtifacts,
) -> None:
    claims = set(graph.verified_claim_ids)
    evidence_ids = {item.source_leaf.evidence_id for item in evidence}
    for sentence in artifacts.binding.sentences:
        if not set(sentence.claim_ids) <= claims:
            raise ValueError("legacy answer contains a claim outside the verified graph")
        if not set(sentence.evidence_ids) <= evidence_ids:
            raise ValueError("legacy answer contains evidence outside the supplied closure")


def _without_visible_citations(
    *,
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
    legacy: FinalAnswerArtifacts,
) -> FinalAnswerArtifacts:
    updated_items = [
        item.model_copy(update={"citation_decision": CitationDecision.not_required})
        for item in legacy.answer_plan.items
    ]
    plan_payload = legacy.answer_plan.model_dump(mode="json")
    plan_payload["items"] = [item.model_dump(mode="json") for item in updated_items]
    plan_payload["plan_id"] = "answer-plan:citation-visibility:" + canonical_digest(
        {
            "router": CITATION_DEMAND_ROUTER_VERSION,
            "legacy_plan": legacy.answer_plan.plan_id,
            "citation_decision": CitationDecision.not_required,
        }
    ).removeprefix("sha256:")[:32]
    plan = AnswerPlan.model_validate(plan_payload)
    context = compile_context(
        plan=plan,
        graph=graph,
        evidence=evidence,
        reader_profile_id=legacy.context.bundle.reader_profile_id,
        context_budget_chars=legacy.context.context_budget_chars,
    )
    binding = write_extractive_answer(
        plan=plan,
        graph=graph,
        evidence=evidence,
        context=context,
    )
    audit = audit_answer(
        plan=plan,
        graph=graph,
        evidence=evidence,
        binding=binding,
    )
    if not audit.passed:
        raise ValueError("citation-free rendering failed deterministic answer audit")
    return legacy.model_copy(
        update={
            "answer_plan": plan,
            "context": context,
            "binding": binding,
            "audit": audit,
        }
    )


def _claim_order(artifacts: FinalAnswerArtifacts) -> tuple[str, ...]:
    return tuple(
        claim_id for sentence in artifacts.binding.sentences for claim_id in sentence.claim_ids
    )


def _evidence_order(artifacts: FinalAnswerArtifacts) -> tuple[str, ...]:
    return tuple(
        evidence_id
        for sentence in artifacts.binding.sentences
        for evidence_id in sentence.evidence_ids
    )


def _visible_citation_order(artifacts: FinalAnswerArtifacts) -> tuple[str, ...]:
    return tuple(
        evidence_id
        for sentence in artifacts.binding.sentences
        if sentence.citation_decision == CitationDecision.required
        for evidence_id in sentence.evidence_ids
    )


def _context_lineage(artifacts: FinalAnswerArtifacts) -> dict[str, object]:
    return {
        "rendered_context_digest": text_digest(artifacts.context.rendered_context),
        "operations": [
            {
                "order": order,
                "operation": item.operation,
                "claim_ids": list(item.claim_ids),
                "evidence_ids": list(item.evidence_ids),
                "start": item.output_start_byte,
                "end": item.output_end_byte,
            }
            for order, item in enumerate(artifacts.context.operations)
        ],
        "bundle_items": [
            {
                "order": item.order,
                "reference_ids": list(item.reference_ids),
                "content_digest": item.content_digest,
            }
            for item in artifacts.context.bundle.items
        ],
        "available_reference_ids": list(
            artifacts.context.bundle.available_reference_ids
        ),
    }


def _provenance_whitelist_payload(
    artifacts: FinalAnswerArtifacts,
    evidence: tuple[ClaimEvidence, ...],
) -> dict[str, Any]:
    """Remove only fields that citation visibility is permitted to derive."""

    payload = artifacts.model_dump(mode="json")
    plan = payload["answer_plan"]
    plan["plan_id"] = "<derived-plan-id>"
    for item in plan["items"]:
        item["citation_decision"] = "<visible-citation-decision>"
    context = payload["context"]
    context["bundle"]["bundle_id"] = "<derived-context-bundle-id>"
    binding = payload["binding"]
    binding["binding_id"] = "<derived-answer-binding-id>"
    binding["answer_plan_id"] = "<derived-plan-id>"
    binding["context_bundle_id"] = "<derived-context-bundle-id>"
    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    original_sentence_texts = [str(sentence["text"]) for sentence in binding["sentences"]]
    if binding["answer_text"] != "\n\n".join(original_sentence_texts):
        raise ValueError("answer text is not the ordered sentence rendering")
    normalized_sentence_texts: list[str] = []
    for sentence in binding["sentences"]:
        sentence["citation_decision"] = "<visible-citation-decision>"
        labels = [
            evidence_by_id[evidence_id].source_leaf.citation_label
            for evidence_id in sentence["evidence_ids"]
        ]
        label_suffix = " " + " ".join(labels) if labels else ""
        sentence_text = str(sentence["text"])
        if label_suffix and sentence_text.endswith(label_suffix):
            sentence_text = sentence_text[: -len(label_suffix)].rstrip()
        sentence["text"] = sentence_text
        normalized_sentence_texts.append(sentence_text)
    binding["answer_text"] = "\n\n".join(normalized_sentence_texts)
    audit = payload["audit"]
    audit["answer_binding_id"] = "<derived-answer-binding-id>"
    audit["report_id"] = "<derived-audit-id>"
    return payload


def _diagnostics(
    *,
    user_query: str,
    trusted_policy: TrustedCitationPolicy,
    proposal: CitationDemandProposal | None,
    effective: CitationDemand,
    policy_override_applied: bool,
    fallback_reason: str | None,
    model_calls: int,
    legacy: FinalAnswerArtifacts,
    final: FinalAnswerArtifacts,
    evidence: tuple[ClaimEvidence, ...],
    proposer_diagnostics: dict[str, object],
) -> CitationRouteDiagnostics:
    legacy_claims = _claim_order(legacy)
    final_claims = _claim_order(final)
    legacy_evidence = _evidence_order(legacy)
    final_evidence = _evidence_order(final)
    legacy_visible = _visible_citation_order(legacy)
    final_visible = _visible_citation_order(final)
    legacy_context_lineage = _context_lineage(legacy)
    final_context_lineage = _context_lineage(final)
    legacy_provenance = _provenance_whitelist_payload(legacy, evidence)
    final_provenance = _provenance_whitelist_payload(final, evidence)
    source_content = [
        {
            "evidence_id": item.source_leaf.evidence_id,
            "leaf_content_digest": item.source_leaf.content_digest,
            "source_text_digest": text_digest(item.source_text),
        }
        for item in evidence
    ]
    internal_provenance_preserved = (
        legacy_provenance == final_provenance
        and legacy_context_lineage == final_context_lineage
    )
    invariant = {
        "router": CITATION_DEMAND_ROUTER_VERSION,
        "query_digest": text_digest(user_query),
        "effective_demand": effective,
        "legacy_claim_order": legacy_claims,
        "final_claim_order": final_claims,
        "legacy_evidence_order": legacy_evidence,
        "final_evidence_order": final_evidence,
        "legacy_visible_citations": legacy_visible,
        "final_visible_citations": final_visible,
        "source_content": source_content,
        "legacy_context_lineage": legacy_context_lineage,
        "final_context_lineage": final_context_lineage,
        "legacy_provenance_whitelist": legacy_provenance,
        "final_provenance_whitelist": final_provenance,
        "internal_provenance_preserved": internal_provenance_preserved,
    }
    return CitationRouteDiagnostics(
        query_digest=text_digest(user_query),
        trusted_policy=trusted_policy,
        proposed_demand=proposal.decision if proposal is not None else None,
        proposed_basis=proposal.basis if proposal is not None else None,
        proposed_query_anchor_digest=(
            text_digest(proposal.query_anchor)
            if proposal is not None and proposal.query_anchor is not None
            else None
        ),
        effective_demand=effective,
        policy_override_applied=policy_override_applied,
        fallback_reason=fallback_reason,
        model_calls=model_calls,
        legacy_artifact_digest=canonical_digest(legacy.model_dump(mode="json")),
        final_artifact_digest=canonical_digest(final.model_dump(mode="json")),
        legacy_claim_order_digest=canonical_digest(list(legacy_claims)),
        final_claim_order_digest=canonical_digest(list(final_claims)),
        legacy_evidence_order_digest=canonical_digest(list(legacy_evidence)),
        final_evidence_order_digest=canonical_digest(list(final_evidence)),
        legacy_visible_citation_digest=canonical_digest(list(legacy_visible)),
        final_visible_citation_digest=canonical_digest(list(final_visible)),
        source_content_digest=canonical_digest(source_content),
        legacy_context_lineage_digest=canonical_digest(legacy_context_lineage),
        final_context_lineage_digest=canonical_digest(final_context_lineage),
        legacy_provenance_whitelist_digest=canonical_digest(legacy_provenance),
        final_provenance_whitelist_digest=canonical_digest(final_provenance),
        invariant_digest=canonical_digest(invariant),
        claim_order_preserved=legacy_claims == final_claims,
        evidence_order_preserved=legacy_evidence == final_evidence,
        visible_citation_order_preserved=legacy_visible == final_visible,
        internal_provenance_preserved=internal_provenance_preserved,
        proposer_diagnostics=proposer_diagnostics,
    )


__all__ = [
    "CITATION_DEMAND_ROUTER_VERSION",
    "CitationDemand",
    "CitationDemandBasis",
    "CitationDemandProposal",
    "CitationDemandProposer",
    "CitationDemandRoute",
    "CitationDemandRouter",
    "CitationRouteDiagnostics",
    "TrustedCitationPolicy",
]
