"""Typed answer planning, context, binding, disclosure, and audit contracts."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, field_validator, model_validator

from super_rag.retrieval.contracts.base import SHA256_PATTERN, CanonicalContract
from super_rag.retrieval.contracts.requirements import CitationDecision


class AnswerPlanItemKind(StrEnum):
    statement = "statement"
    comparison = "comparison"
    limitation = "limitation"
    disclosure = "disclosure"


class ContextItemRole(StrEnum):
    source_evidence = "source_evidence"
    retrieval_context = "retrieval_context"
    verified_claim = "verified_claim"
    conflicting_evidence = "conflicting_evidence"
    extraction_warning = "extraction_warning"
    insufficiency = "insufficiency"
    disclosure = "disclosure"
    compiler_material = "compiler_material"


class DisclosureKind(StrEnum):
    none = "none"
    limitation = "limitation"
    uncertainty = "uncertainty"
    refusal = "refusal"
    safety_warning = "safety_warning"


class AuditSeverity(StrEnum):
    info = "info"
    warning = "warning"
    error = "error"
    critical = "critical"


class AnswerPlanItem(CanonicalContract):
    item_id: str = Field(min_length=1, max_length=300)
    kind: AnswerPlanItemKind = AnswerPlanItemKind.statement
    claim_ids: list[str] = Field(default_factory=list, max_length=100)
    evidence_ids: list[str] = Field(default_factory=list, max_length=500)
    requirement_ids: list[str] = Field(default_factory=list, max_length=100)
    span_ids: list[str] = Field(default_factory=list, max_length=500)
    citation_decision: CitationDecision = CitationDecision.required
    order: int = Field(ge=1)
    required: bool = True

    @model_validator(mode="after")
    def _statement_has_claims(self) -> AnswerPlanItem:
        if (
            self.kind in {AnswerPlanItemKind.statement, AnswerPlanItemKind.comparison}
            and not self.claim_ids
        ):
            raise ValueError("material answer-plan items require claim IDs")
        return self


class AnswerPlan(CanonicalContract):
    plan_id: str = Field(min_length=1, max_length=300)
    items: list[AnswerPlanItem] = Field(default_factory=list, max_length=500)
    available_claim_ids: list[str] = Field(default_factory=list, max_length=500)
    available_evidence_ids: list[str] = Field(default_factory=list, max_length=1_000)
    available_requirement_ids: list[str] = Field(default_factory=list, max_length=500)
    available_span_ids: list[str] = Field(default_factory=list, max_length=5_000)
    conflict_claim_ids: list[str] = Field(default_factory=list, max_length=500)
    limitation_claim_ids: list[str] = Field(default_factory=list, max_length=500)
    prohibited_statements: list[str] = Field(default_factory=list, max_length=500)

    @model_validator(mode="after")
    def _validate_items(self) -> AnswerPlan:
        item_ids = [item.item_id for item in self.items]
        orders = [item.order for item in self.items]
        if len(item_ids) != len(set(item_ids)):
            raise ValueError("answer plan contains duplicate item IDs")
        if len(orders) != len(set(orders)):
            raise ValueError("answer plan contains duplicate order positions")
        unknown = sorted(
            {
                claim_id
                for item in self.items
                for claim_id in item.claim_ids
                if claim_id not in self.available_claim_ids
            }
        )
        if unknown:
            raise ValueError(f"answer plan references unknown claim IDs: {unknown}")
        unknown_evidence = sorted(
            {
                evidence_id
                for item in self.items
                for evidence_id in item.evidence_ids
                if evidence_id not in self.available_evidence_ids
            }
        )
        if unknown_evidence:
            raise ValueError(f"answer plan references unknown evidence IDs: {unknown_evidence}")
        unknown_requirements = sorted(
            {
                requirement_id
                for item in self.items
                for requirement_id in item.requirement_ids
                if requirement_id not in self.available_requirement_ids
            }
        )
        if unknown_requirements:
            raise ValueError(
                f"answer plan references unknown requirement IDs: {unknown_requirements}"
            )
        unknown_spans = sorted(
            {
                span_id
                for item in self.items
                for span_id in item.span_ids
                if span_id not in self.available_span_ids
            }
        )
        if unknown_spans:
            raise ValueError(f"answer plan references unknown source spans: {unknown_spans}")
        unknown_special = sorted(
            (set(self.conflict_claim_ids) | set(self.limitation_claim_ids))
            - set(self.available_claim_ids)
        )
        if unknown_special:
            raise ValueError(f"answer plan special fields reference unknown claims: {unknown_special}")
        return self


class ContextBundleItem(CanonicalContract):
    item_id: str = Field(min_length=1, max_length=300)
    role: ContextItemRole
    reference_ids: list[str] = Field(min_length=1, max_length=500)
    content_digest: str = Field(pattern=SHA256_PATTERN)
    order: int = Field(ge=1)
    mandatory: bool = False


class ContextBundle(CanonicalContract):
    bundle_id: str = Field(min_length=1, max_length=300)
    reader_profile_id: str = Field(min_length=1, max_length=300)
    items: list[ContextBundleItem] = Field(default_factory=list, max_length=1_000)
    available_reference_ids: list[str] = Field(default_factory=list, max_length=2_000)

    @model_validator(mode="after")
    def _validate_items(self) -> ContextBundle:
        item_ids = [item.item_id for item in self.items]
        orders = [item.order for item in self.items]
        if len(item_ids) != len(set(item_ids)):
            raise ValueError("context bundle contains duplicate item IDs")
        if len(orders) != len(set(orders)):
            raise ValueError("context bundle contains duplicate order positions")
        unknown = sorted(
            {
                reference_id
                for item in self.items
                for reference_id in item.reference_ids
                if reference_id not in self.available_reference_ids
            }
        )
        if unknown:
            raise ValueError(f"context bundle references unknown IDs: {unknown}")
        return self


class AnswerSentence(CanonicalContract):
    sentence_id: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=20_000)
    claim_ids: list[str] = Field(default_factory=list, max_length=100)
    evidence_ids: list[str] = Field(default_factory=list, max_length=500)
    requirement_ids: list[str] = Field(default_factory=list, max_length=100)
    span_ids: list[str] = Field(default_factory=list, max_length=500)
    citation_decision: CitationDecision = CitationDecision.required


class AnswerBinding(CanonicalContract):
    binding_id: str = Field(min_length=1, max_length=300)
    answer_text: str = Field(min_length=1, max_length=100_000)
    sentences: list[AnswerSentence] = Field(min_length=1, max_length=1_000)
    available_claim_ids: list[str] = Field(default_factory=list, max_length=500)
    available_evidence_ids: list[str] = Field(default_factory=list, max_length=1_000)
    answer_plan_id: str = Field(min_length=1, max_length=300)
    context_bundle_id: str = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def _validate_references(self) -> AnswerBinding:
        sentence_ids = [sentence.sentence_id for sentence in self.sentences]
        if len(sentence_ids) != len(set(sentence_ids)):
            raise ValueError("answer binding contains duplicate sentence IDs")
        unknown_claims = sorted(
            {
                claim_id
                for sentence in self.sentences
                for claim_id in sentence.claim_ids
                if claim_id not in self.available_claim_ids
            }
        )
        if unknown_claims:
            raise ValueError(f"answer binding references unknown claim IDs: {unknown_claims}")
        unknown_evidence = sorted(
            {
                evidence_id
                for sentence in self.sentences
                for evidence_id in sentence.evidence_ids
                if evidence_id not in self.available_evidence_ids
            }
        )
        if unknown_evidence:
            raise ValueError(f"answer binding references unknown evidence IDs: {unknown_evidence}")
        return self


class DisclosureDecision(CanonicalContract):
    decision_id: str = Field(min_length=1, max_length=300)
    kind: DisclosureKind
    message: str = Field(min_length=1, max_length=20_000)
    applies_to_claim_ids: list[str] = Field(default_factory=list, max_length=500)
    available_claim_ids: list[str] = Field(default_factory=list, max_length=500)
    required: bool = True

    @model_validator(mode="after")
    def _validate_claim_references(self) -> DisclosureDecision:
        unknown = sorted(set(self.applies_to_claim_ids) - set(self.available_claim_ids))
        if unknown:
            raise ValueError(f"disclosure references unknown claim IDs: {unknown}")
        return self


class AuditFinding(CanonicalContract):
    finding_id: str = Field(min_length=1, max_length=300)
    severity: AuditSeverity
    code: str = Field(min_length=1, max_length=200)
    message: str = Field(min_length=1, max_length=20_000)
    related_ids: list[str] = Field(default_factory=list, max_length=1_000)

    @field_validator("code")
    @classmethod
    def _normalized_code(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or any(char.isspace() for char in cleaned):
            raise ValueError("audit finding code must be a non-empty token")
        return cleaned


class AnswerAuditReport(CanonicalContract):
    report_id: str = Field(min_length=1, max_length=300)
    answer_binding_id: str = Field(min_length=1, max_length=300)
    passed: bool
    findings: list[AuditFinding] = Field(default_factory=list, max_length=1_000)
    auditor_versions: list[str] = Field(min_length=1, max_length=20)
    revision_number: int = Field(default=0, ge=0, le=10)

    @model_validator(mode="after")
    def _pass_matches_findings(self) -> AnswerAuditReport:
        blocking = {
            AuditSeverity.error,
            AuditSeverity.critical,
        }
        has_blocker = any(finding.severity in blocking for finding in self.findings)
        if self.passed == has_blocker:
            raise ValueError("answer audit pass flag contradicts its findings")
        return self


__all__ = [
    "AnswerAuditReport",
    "AnswerBinding",
    "AnswerPlan",
    "AnswerPlanItem",
    "AnswerPlanItemKind",
    "AnswerSentence",
    "AuditFinding",
    "AuditSeverity",
    "ContextBundle",
    "ContextBundleItem",
    "ContextItemRole",
    "DisclosureDecision",
    "DisclosureKind",
]
