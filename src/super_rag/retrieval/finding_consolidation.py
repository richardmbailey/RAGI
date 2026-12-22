"""Deterministic dossier joining and source-safe answer-slice handoff."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from super_rag.retrieval.answer_detail import LongFormAnswerArchitecture
from super_rag.retrieval.context_inventory import InventoryAccountingDisposition
from super_rag.retrieval.contracts import (
    DocumentRetrievalScope,
    canonical_digest,
    canonical_json_bytes,
    text_digest,
)
from super_rag.retrieval.contracts.base import SHA256_PATTERN
from super_rag.retrieval.hierarchical_reading import HierarchicalReadingPlan
from super_rag.retrieval.semantic_answer_slice import (
    SemanticAnswerRequirement,
    SemanticAnswerRequirementCoverage,
    SemanticAnswerSliceEvidence,
)
from super_rag.retrieval.source_scope_dossiers import (
    CompiledSourceScopeWork,
    SourceFindingConfidence,
    SourceQuotationAlignment,
    SourceScopeCompiledSource,
    SourceScopeConflictRole,
    SourceScopeDossierCheckpoint,
    SourceScopeFailureRecord,
    SourceScopeFindingDossier,
    SourceScopeSourceBinding,
    SourceScopeWorkItemV2,
    ValidatedSourceFinding,
)
from super_rag.retrieval.sufficiency import AnswerDisposition


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FindingConsolidationDisposition(StrEnum):
    ready = "ready"
    partial_ready = "partial_ready"
    reduction_required = "reduction_required"
    incomplete_scope_set = "incomplete_scope_set"
    no_findings = "no_findings"
    impossible_fit = "impossible_fit"


class HierarchicalAnswerContract(_FrozenModel):
    """Reviewed ordinary answer contract supplied to final hierarchical synthesis."""

    answer_brief: str = Field(min_length=1, max_length=8_000)
    user_goal: str = Field(min_length=1, max_length=4_000)
    scope_and_depth: str = Field(min_length=1, max_length=4_000)
    organization_guidance: str = Field(min_length=1, max_length=4_000)
    long_form_architecture: LongFormAnswerArchitecture | None = None
    answer_contract_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    answer_contract_review_digest: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
    )
    maximum_output_characters: int = Field(ge=1, le=100_000)
    answer_detail_label: str = Field(min_length=1, max_length=100)


def _strip_legacy_span_confidence(payload: dict[str, Any]) -> dict[str, Any]:
    """Restore the exact serialized shape used by retained version-1 records."""

    for finding in payload.get("findings", ()):  # body payload
        for span in finding.get("source_spans", ()):
            span.pop("quotation_alignment", None)
            span.pop("confidence", None)
    for span in payload.get("source_spans", ()):  # finding payload
        span.pop("quotation_alignment", None)
        span.pop("confidence", None)
    return payload


def _strip_legacy_body_recovery(payload: dict[str, Any]) -> dict[str, Any]:
    for field in (
        "missing_work_item_ids",
        "failed_scope_ordinals",
        "failed_scope_record_digests",
        "failed_scope_codes",
        "rejected_finding_count",
        "reduced_confidence_source_span_count",
    ):
        payload.pop(field, None)
    return payload


class ConsolidatedSourceSpan(_FrozenModel):
    dossier_id: str = Field(min_length=1, max_length=500)
    finding_digest: str = Field(pattern=SHA256_PATTERN)
    evidence_alias: str = Field(min_length=1, max_length=20)
    evidence_id: str = Field(min_length=1, max_length=500)
    source_leaf_id: str = Field(min_length=1, max_length=500)
    source_content_digest: str = Field(pattern=SHA256_PATTERN)
    quotation: str = Field(min_length=1, max_length=2_000)
    quote_start: int = Field(ge=0)
    quote_end: int = Field(ge=1)
    source_order: int = Field(ge=0)
    quotation_alignment: SourceQuotationAlignment | None = None
    confidence: SourceFindingConfidence | None = None


class ConsolidatedFinding(_FrozenModel):
    consolidated_finding_id: str = Field(min_length=1, max_length=500)
    finding_digest: str = Field(pattern=SHA256_PATTERN)
    stable_ordinal: int = Field(ge=1, le=128)
    document_id: str = Field(min_length=1, max_length=300)
    proposition: str = Field(min_length=1, max_length=2_000)
    requirement_aliases: tuple[str, ...] = Field(min_length=1, max_length=8)
    qualifiers: tuple[str, ...] = Field(default_factory=tuple, max_length=64)
    finding_types: tuple[str, ...] = Field(min_length=1, max_length=4)
    conflict_roles: tuple[SourceScopeConflictRole, ...] = Field(min_length=1, max_length=4)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=64)
    evidence_aliases: tuple[str, ...] = Field(min_length=1, max_length=64)
    contributing_dossier_ids: tuple[str, ...] = Field(min_length=1, max_length=8)
    contributing_finding_digests: tuple[str, ...] = Field(min_length=1, max_length=128)
    source_spans: tuple[ConsolidatedSourceSpan, ...] = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def _finding_identity_is_closed(self) -> ConsolidatedFinding:
        for label, values in (
            ("requirements", self.requirement_aliases),
            ("qualifiers", self.qualifiers),
            ("types", self.finding_types),
            ("conflict roles", self.conflict_roles),
            ("source leaves", self.source_leaf_ids),
            ("evidence aliases", self.evidence_aliases),
            ("dossiers", self.contributing_dossier_ids),
            ("finding digests", self.contributing_finding_digests),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"consolidated finding repeats {label}")
        span_identities = tuple(
            (item.dossier_id, item.finding_digest) for item in self.source_spans
        )
        if len(span_identities) != len(set(span_identities)):
            raise ValueError("consolidated finding repeats a source span")
        confidence_states = {
            (item.quotation_alignment is None, item.confidence is None)
            for item in self.source_spans
        }
        if confidence_states - {(True, True), (False, False)}:
            raise ValueError("consolidated span confidence is incomplete")
        if len(confidence_states) != 1:
            raise ValueError("consolidated finding mixes historical and current spans")
        for span in self.source_spans:
            if span.quotation_alignment is None:
                continue
            expected_confidence = (
                SourceFindingConfidence.high
                if span.quotation_alignment == SourceQuotationAlignment.exact
                else SourceFindingConfidence.reduced
            )
            if span.confidence != expected_confidence:
                raise ValueError("consolidated span confidence differs from alignment")
        payload = self.model_dump(
            mode="json", exclude={"consolidated_finding_id", "finding_digest"}
        )
        if confidence_states == {(True, True)}:
            payload = _strip_legacy_span_confidence(payload)
        expected = canonical_digest(payload)
        if self.finding_digest != expected:
            raise ValueError("consolidated finding digest differs")
        if (
            self.consolidated_finding_id
            != "consolidated-finding:" + expected.removeprefix("sha256:")[:48]
        ):
            raise ValueError("consolidated finding identity differs")
        return self


class ConsolidatedFindingBody(_FrozenModel):
    schema_version: Literal[
        "ragi-consolidated-finding-body.v1",
        "ragi-consolidated-finding-body.v2",
        "ragi-consolidated-finding-body.v3",
    ] = "ragi-consolidated-finding-body.v3"
    body_id: str = Field(min_length=1, max_length=500)
    body_digest: str = Field(pattern=SHA256_PATTERN)
    request_id: str = Field(min_length=1, max_length=300)
    generation_id: str = Field(min_length=1, max_length=500)
    access_scope_digest: str = Field(pattern=SHA256_PATTERN)
    plan_ids: tuple[str, ...] = Field(min_length=1, max_length=4)
    plan_digests: tuple[str, ...] = Field(min_length=1, max_length=4)
    inventory_manifest_digests: tuple[str, ...] = Field(min_length=1, max_length=4)
    checkpoint_ids: tuple[str, ...] = Field(min_length=1, max_length=8)
    checkpoint_digests: tuple[str, ...] = Field(min_length=1, max_length=8)
    findings: tuple[ConsolidatedFinding, ...] = Field(default_factory=tuple, max_length=128)
    covered_requirement_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    uncovered_requirement_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    conflict_finding_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=128)
    limitations: tuple[str, ...] = Field(default_factory=tuple, max_length=128)
    input_scope_complete: bool = True
    missing_work_item_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    failed_scope_ordinals: tuple[int, ...] = Field(default_factory=tuple, max_length=8)
    failed_scope_record_digests: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    failed_scope_codes: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    rejected_finding_count: int | None = Field(default=None, ge=0, le=256)
    reduced_confidence_source_span_count: int | None = Field(default=None, ge=0, le=128)
    semantic_recall_certified: Literal[False] = False
    proposition_support_validated: Literal[False] = False
    reduction_level: Literal[0, 1] = 0
    rendered_body: str = Field(max_length=1_000_000)
    rendered_body_characters: int = Field(ge=0, le=1_000_000)
    rendered_body_tokens: int = Field(ge=0, le=50_000_000)

    @model_validator(mode="after")
    def _body_identity_is_closed(self) -> ConsolidatedFindingBody:
        if self.rendered_body_characters != len(self.rendered_body):
            raise ValueError("consolidated body character accounting differs")
        if tuple(item.stable_ordinal for item in self.findings) != tuple(
            range(1, len(self.findings) + 1)
        ):
            raise ValueError("consolidated finding order is not contiguous")
        if not (
            len(self.plan_ids) == len(self.plan_digests) == len(self.inventory_manifest_digests)
        ):
            raise ValueError("consolidated plan bindings differ in length")
        if len(self.checkpoint_ids) != len(self.checkpoint_digests):
            raise ValueError("consolidated checkpoint bindings differ in length")
        for label, values in (
            ("plans", self.plan_ids),
            ("checkpoints", self.checkpoint_ids),
            ("checkpoint digests", self.checkpoint_digests),
            (
                "findings",
                tuple(item.consolidated_finding_id for item in self.findings),
            ),
            ("covered requirements", self.covered_requirement_aliases),
            ("uncovered requirements", self.uncovered_requirement_aliases),
            ("conflicts", self.conflict_finding_ids),
            ("limitations", self.limitations),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"consolidated body repeats {label}")
        if set(self.covered_requirement_aliases) & set(self.uncovered_requirement_aliases):
            raise ValueError("consolidated requirement coverage overlaps")
        finding_ids = {item.consolidated_finding_id for item in self.findings}
        if not set(self.conflict_finding_ids).issubset(finding_ids):
            raise ValueError("consolidated conflict inventory names a foreign finding")
        spans = tuple(span for finding in self.findings for span in finding.source_spans)
        if self.schema_version == "ragi-consolidated-finding-body.v1":
            if any(span.confidence is not None for span in spans):
                raise ValueError("version-1 body cannot claim confidence metadata")
        elif any(span.confidence is None for span in spans):
            raise ValueError("current body requires confidence metadata")
        failure_lengths = {
            len(self.missing_work_item_ids),
            len(self.failed_scope_ordinals),
            len(self.failed_scope_record_digests),
            len(self.failed_scope_codes),
        }
        if self.schema_version in {
            "ragi-consolidated-finding-body.v1",
            "ragi-consolidated-finding-body.v2",
        }:
            if not self.input_scope_complete or failure_lengths != {0}:
                raise ValueError("historical body cannot claim partial scope recovery")
            if self.rejected_finding_count is not None or (
                self.reduced_confidence_source_span_count is not None
            ):
                raise ValueError("historical body cannot claim recovery counts")
        else:
            if len(failure_lengths) != 1:
                raise ValueError("partial body failure bindings differ")
            if self.input_scope_complete != (not self.missing_work_item_ids):
                raise ValueError("consolidated body input-scope completion differs")
            if self.rejected_finding_count is None or (
                self.reduced_confidence_source_span_count is None
            ):
                raise ValueError("version-3 body requires recovery counts")
            expected_reduced = sum(
                span.confidence == SourceFindingConfidence.reduced for span in spans
            )
            if self.reduced_confidence_source_span_count != expected_reduced:
                raise ValueError("consolidated body reduced-confidence count differs")
        payload = self.model_dump(mode="json", exclude={"body_id", "body_digest"})
        if self.schema_version == "ragi-consolidated-finding-body.v1":
            payload = _strip_legacy_span_confidence(payload)
        if self.schema_version in {
            "ragi-consolidated-finding-body.v1",
            "ragi-consolidated-finding-body.v2",
        }:
            payload = _strip_legacy_body_recovery(payload)
        expected = canonical_digest(payload)
        if self.body_digest != expected:
            raise ValueError("consolidated body digest differs")
        if self.body_id != "consolidated-body:" + expected.removeprefix("sha256:")[:48]:
            raise ValueError("consolidated body identity differs")
        return self


class FindingConsolidationResult(_FrozenModel):
    schema_version: Literal[
        "ragi-finding-consolidation-result.v1",
        "ragi-finding-consolidation-result.v2",
        "ragi-finding-consolidation-result.v3",
    ] = "ragi-finding-consolidation-result.v3"
    disposition: FindingConsolidationDisposition
    reason_code: str = Field(min_length=1, max_length=200)
    body: ConsolidatedFindingBody | None = None
    missing_work_item_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)

    @model_validator(mode="after")
    def _disposition_is_closed(self) -> FindingConsolidationResult:
        has_body = self.body is not None
        body_dispositions = {
            FindingConsolidationDisposition.ready,
            FindingConsolidationDisposition.partial_ready,
            FindingConsolidationDisposition.reduction_required,
            FindingConsolidationDisposition.no_findings,
        }
        if (self.disposition in body_dispositions) != has_body:
            raise ValueError("consolidation disposition differs from body availability")
        body_is_partial = self.body is not None and not self.body.input_scope_complete
        if self.disposition == FindingConsolidationDisposition.incomplete_scope_set or (
            body_is_partial
        ):
            if not self.missing_work_item_ids:
                raise ValueError("incomplete consolidation requires missing work identities")
        elif self.missing_work_item_ids:
            raise ValueError("complete consolidation cannot name missing work")
        if self.body is not None:
            expected_body_version = self.schema_version.replace(
                "ragi-finding-consolidation-result",
                "ragi-consolidated-finding-body",
            )
            if self.body.schema_version != expected_body_version:
                raise ValueError("consolidation result and body versions differ")
            if self.body.missing_work_item_ids != self.missing_work_item_ids:
                raise ValueError("consolidation result missing work differs from body")
            if self.disposition == FindingConsolidationDisposition.partial_ready and (
                self.body.input_scope_complete
            ):
                raise ValueError("partial consolidation cannot claim complete input")
        return self


class SemanticAnswerAuthority(Protocol):
    def answer(self, **kwargs: Any) -> Any: ...


def _unique(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _consolidate_findings(
    ordered_dossiers: Sequence[SourceScopeFindingDossier],
    source_by_alias: dict[str, tuple[str, SourceScopeSourceBinding]],
) -> tuple[ConsolidatedFinding, ...]:
    groups: dict[
        tuple[str, str, str], list[tuple[SourceScopeFindingDossier, ValidatedSourceFinding]]
    ] = {}
    order: list[tuple[str, str, str]] = []
    for dossier in ordered_dossiers:
        for finding in dossier.findings:
            key = (dossier.work_item.document_id, finding.source_leaf_id, finding.proposition)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append((dossier, finding))
    output: list[ConsolidatedFinding] = []
    for ordinal, key in enumerate(order, start=1):
        items = groups[key]
        document_id, _leaf_id, proposition = key
        spans = tuple(
            ConsolidatedSourceSpan(
                dossier_id=dossier.dossier_id,
                finding_digest=finding.finding_digest,
                evidence_alias=finding.evidence_alias,
                evidence_id=finding.evidence_id,
                source_leaf_id=finding.source_leaf_id,
                source_content_digest=source_by_alias[finding.evidence_alias][1].content_digest,
                quotation=finding.quotation,
                quote_start=finding.quote_start,
                quote_end=finding.quote_end,
                source_order=finding.source_order,
                quotation_alignment=finding.quotation_alignment,
                confidence=finding.confidence,
            )
            for dossier, finding in items
        )
        seed = {
            "stable_ordinal": ordinal,
            "document_id": document_id,
            "proposition": proposition,
            "requirement_aliases": list(
                _unique(
                    tuple(
                        alias
                        for _dossier, finding in items
                        for alias in finding.requirement_aliases
                    )
                )
            ),
            "qualifiers": list(
                _unique(
                    tuple(
                        qualifier for _dossier, finding in items for qualifier in finding.qualifiers
                    )
                )
            ),
            "finding_types": list(
                _unique(tuple(finding.finding_type.value for _dossier, finding in items))
            ),
            "conflict_roles": list(
                _unique(tuple(finding.conflict_role.value for _dossier, finding in items))
            ),
            "source_leaf_ids": list(
                _unique(tuple(finding.source_leaf_id for _dossier, finding in items))
            ),
            "evidence_aliases": list(
                _unique(tuple(finding.evidence_alias for _dossier, finding in items))
            ),
            "contributing_dossier_ids": list(
                _unique(tuple(dossier.dossier_id for dossier, _finding in items))
            ),
            "contributing_finding_digests": list(
                _unique(tuple(finding.finding_digest for _dossier, finding in items))
            ),
            "source_spans": [span.model_dump(mode="json") for span in spans],
        }
        digest = canonical_digest(seed)
        output.append(
            ConsolidatedFinding.model_validate(
                seed
                | {
                    "consolidated_finding_id": "consolidated-finding:"
                    + digest.removeprefix("sha256:")[:48],
                    "finding_digest": digest,
                }
            )
        )
    return tuple(output)


def _consolidated_finding_count(
    ordered_dossiers: Sequence[SourceScopeFindingDossier],
) -> int:
    return len(
        {
            (dossier.work_item.document_id, finding.source_leaf_id, finding.proposition)
            for dossier in ordered_dossiers
            for finding in dossier.findings
        }
    )


def _validate_plan_and_work_closure(
    *,
    plans: tuple[HierarchicalReadingPlan, ...],
    compiled_work: tuple[CompiledSourceScopeWork, ...],
) -> tuple[
    tuple[HierarchicalReadingPlan, ...],
    tuple[CompiledSourceScopeWork, ...],
    dict[str, tuple[str, SourceScopeSourceBinding]],
]:
    """Revalidate and close the complete plan-to-source work relationship."""

    try:
        validated_plans = tuple(
            HierarchicalReadingPlan.model_validate(plan.model_dump(mode="python")) for plan in plans
        )
    except ValidationError as exc:
        raise ValueError("finding consolidation plan validation failed") from exc
    if len({plan.plan_id for plan in validated_plans}) != len(validated_plans):
        raise ValueError("finding consolidation repeats an admitted plan")
    if len({plan.document_id for plan in validated_plans}) != len(validated_plans):
        raise ValueError("finding consolidation repeats an admitted document")

    expected_scopes = tuple((plan, scope) for plan in validated_plans for scope in plan.scopes)
    if len(expected_scopes) != len(compiled_work):
        raise ValueError("finding consolidation work omits or adds an admitted scope")

    validated_work: list[CompiledSourceScopeWork] = []
    source_by_alias: dict[str, tuple[str, SourceScopeSourceBinding]] = {}
    shared_identities: set[tuple[object, ...]] = set()
    for global_ordinal, ((plan, scope), compiled) in enumerate(
        zip(expected_scopes, compiled_work, strict=True), start=1
    ):
        try:
            work_item = SourceScopeWorkItemV2.model_validate(
                compiled.work_item.model_dump(mode="python")
            )
        except ValidationError as exc:
            raise ValueError("finding consolidation work validation failed") from exc
        if (
            work_item.plan_id != plan.plan_id
            or work_item.plan_digest != plan.plan_digest
            or work_item.request_id != plan.request_id
            or work_item.corpus_generation_id != plan.generation_id
            or work_item.document_id != plan.document_id
            or work_item.stable_ordinal != global_ordinal
            or work_item.scope_id != scope.scope_id
            or work_item.scope_kind != scope.kind
            or work_item.section_node_id != scope.section_node_id
        ):
            raise ValueError("finding consolidation work differs from admitted scope order")
        try:
            validated_sources = tuple(
                SourceScopeCompiledSource.model_validate(
                    source.model_dump(mode="python") | {"text": source.text}
                )
                for source in compiled.sources
            )
        except ValidationError as exc:
            raise ValueError("finding consolidation source validation failed") from exc
        if tuple(source.source_leaf_id for source in validated_sources) != tuple(
            scope.source_leaf_ids
        ):
            raise ValueError("finding consolidation source closure differs from its scope")
        bindings = tuple(
            SourceScopeSourceBinding.model_validate(
                source.model_dump(mode="python", exclude={"text"})
            )
            for source in validated_sources
        )
        if bindings != work_item.source_bindings:
            raise ValueError("finding consolidation compiled sources differ from work")
        if text_digest(compiled.prompt) != work_item.rendered_input_digest:
            raise ValueError("finding consolidation prompt differs from work")
        shared_identities.add(
            (
                work_item.request_id,
                work_item.corpus_generation_id,
                work_item.access_scope_digest,
                work_item.application_profile_id,
                work_item.application_profile_digest,
                work_item.semantic_profile_id,
                work_item.semantic_profile_digest,
                work_item.disclosure_policy_digest,
                work_item.accounting_profile_id,
                work_item.accounting_profile_digest,
                work_item.accounting_disposition,
                work_item.maximum_tokens_per_utf8_byte,
                work_item.question_digest,
                work_item.requirement_contract_digest,
                work_item.requirement_aliases,
                work_item.cumulative_budget_lease_id,
            )
        )
        for binding in bindings:
            if binding.evidence_alias in source_by_alias:
                raise ValueError("finding consolidation repeats a source alias")
            source_by_alias[binding.evidence_alias] = (work_item.document_id, binding)
        validated_work.append(
            CompiledSourceScopeWork(
                work_item=work_item,
                sources=validated_sources,
                prompt=compiled.prompt,
                source_disclosures=compiled.source_disclosures,
            )
        )
    if len(shared_identities) != 1:
        raise ValueError("finding consolidation work identities disagree")
    return validated_plans, tuple(validated_work), source_by_alias


def _render_finding_navigation(
    *,
    findings: tuple[ConsolidatedFinding, ...],
    covered: tuple[str, ...],
    uncovered: tuple[str, ...],
    conflict_ids: tuple[str, ...],
    limitations: tuple[str, ...],
    input_scope_complete: bool,
    missing_work_item_ids: tuple[str, ...],
    failed_scopes: tuple[SourceScopeFailureRecord, ...],
    rejected_finding_count: int,
    reduced_confidence_source_span_count: int,
    reduction_level: Literal[0, 1],
) -> str:
    if reduction_level == 0:
        payload: dict[str, object] = {
            "schema_version": "ragi-consolidated-finding-navigation.v3",
            "findings": [
                {
                    "finding_id": item.consolidated_finding_id,
                    "proposition": item.proposition,
                    "requirement_aliases": item.requirement_aliases,
                    "qualifiers": item.qualifiers,
                    "conflict_roles": [role.value for role in item.conflict_roles],
                    "evidence_aliases": item.evidence_aliases,
                    "source_leaf_ids": item.source_leaf_ids,
                    "source_spans": [
                        {
                            "evidence_alias": span.evidence_alias,
                            "source_leaf_id": span.source_leaf_id,
                            "quotation_alignment": span.quotation_alignment.value,
                            "confidence": span.confidence.value,
                        }
                        for span in item.source_spans
                        if span.quotation_alignment is not None and span.confidence is not None
                    ],
                }
                for item in findings
            ],
            "covered_requirement_aliases": covered,
            "uncovered_requirement_aliases": uncovered,
            "conflict_finding_ids": conflict_ids,
            "limitations": limitations,
            "input_scope_complete": input_scope_complete,
            "missing_work_item_ids": missing_work_item_ids,
            "failed_scopes": [
                {
                    "stable_ordinal": item.stable_ordinal,
                    "work_item_id": item.work_item_id,
                    "failure_code": item.failure_code,
                    "failure_digest": item.failure_digest,
                }
                for item in failed_scopes
            ],
            "rejected_finding_count": rejected_finding_count,
            "reduced_confidence_source_span_count": (reduced_confidence_source_span_count),
            "semantic_recall_certified": False,
            "proposition_support_validated": False,
        }
    else:
        requirement_order = _unique(
            tuple(alias for item in findings for alias in item.requirement_aliases)
        )
        grouped = {
            alias: tuple(item for item in findings if item.requirement_aliases[0] == alias)
            for alias in requirement_order
        }
        payload = {
            "schema_version": "ragi-requirement-grouped-finding-navigation.v3",
            "requirement_groups": [
                {
                    "requirement_alias": alias,
                    "findings": [
                        {
                            "finding_id": item.consolidated_finding_id,
                            "proposition": item.proposition,
                            "requirement_aliases": item.requirement_aliases,
                            "qualifiers": item.qualifiers,
                            "conflict_roles": [role.value for role in item.conflict_roles],
                            "evidence_aliases": item.evidence_aliases,
                            "source_spans": [
                                {
                                    "evidence_alias": span.evidence_alias,
                                    "source_leaf_id": span.source_leaf_id,
                                    "quotation_alignment": span.quotation_alignment.value,
                                    "confidence": span.confidence.value,
                                }
                                for span in item.source_spans
                                if span.quotation_alignment is not None
                                and span.confidence is not None
                            ],
                        }
                        for item in grouped[alias]
                    ],
                }
                for alias in requirement_order
            ],
            "uncovered_requirement_aliases": uncovered,
            "limitations": limitations,
            "input_scope_complete": input_scope_complete,
            "missing_work_item_ids": missing_work_item_ids,
            "failed_scopes": [
                {
                    "stable_ordinal": item.stable_ordinal,
                    "work_item_id": item.work_item_id,
                    "failure_code": item.failure_code,
                    "failure_digest": item.failure_digest,
                }
                for item in failed_scopes
            ],
            "rejected_finding_count": rejected_finding_count,
            "reduced_confidence_source_span_count": (reduced_confidence_source_span_count),
            "semantic_recall_certified": False,
            "proposition_support_validated": False,
        }
    return canonical_json_bytes(payload).decode("utf-8")


def consolidate_source_scope_findings(
    *,
    plans: tuple[HierarchicalReadingPlan, ...],
    compiled_work: tuple[CompiledSourceScopeWork, ...],
    checkpoints: tuple[SourceScopeDossierCheckpoint, ...],
    scope_failures: tuple[SourceScopeFailureRecord, ...] = (),
    maximum_final_body_characters: int = 100_000,
) -> FindingConsolidationResult:
    if not plans or len(plans) > 4 or not compiled_work or len(compiled_work) > 8:
        raise ValueError("finding consolidation is outside the admitted plan bounds")
    if not 1 <= maximum_final_body_characters <= 100_000:
        raise ValueError("final body limit is outside the frozen envelope")
    plans, compiled_work, source_by_alias = _validate_plan_and_work_closure(
        plans=plans,
        compiled_work=compiled_work,
    )
    expected_by_id = {item.work_item.work_item_id: item for item in compiled_work}
    if len(expected_by_id) != len(compiled_work):
        raise ValueError("finding consolidation repeats admitted work")
    received_by_id: dict[str, SourceScopeDossierCheckpoint] = {}
    for raw_checkpoint in checkpoints:
        try:
            checkpoint = SourceScopeDossierCheckpoint.model_validate(
                raw_checkpoint.model_dump(mode="python")
            )
        except ValidationError as exc:
            raise ValueError("finding consolidation checkpoint validation failed") from exc
        work_id = checkpoint.dossier.work_item.work_item_id
        if work_id in received_by_id:
            raise ValueError("finding consolidation repeats a checkpoint")
        if work_id not in expected_by_id:
            raise ValueError("finding consolidation received a foreign checkpoint")
        if checkpoint.dossier.work_item != expected_by_id[work_id].work_item:
            raise ValueError("finding consolidation checkpoint identity differs")
        received_by_id[work_id] = checkpoint
    failures_by_id: dict[str, SourceScopeFailureRecord] = {}
    for raw_failure in scope_failures:
        try:
            failure = SourceScopeFailureRecord.model_validate(raw_failure.model_dump(mode="python"))
        except ValidationError as exc:
            raise ValueError("finding consolidation failure validation failed") from exc
        expected = expected_by_id.get(failure.work_item_id)
        if expected is None:
            raise ValueError("finding consolidation received a foreign failure")
        if failure.work_item_id in received_by_id:
            raise ValueError("finding consolidation work is both successful and failed")
        if failure.work_item_id in failures_by_id:
            raise ValueError("finding consolidation repeats a failure")
        if (
            failure.work_item_digest != expected.work_item.work_item_digest
            or failure.stable_ordinal != expected.work_item.stable_ordinal
        ):
            raise ValueError("finding consolidation failure identity differs")
        failures_by_id[failure.work_item_id] = failure
    missing = tuple(
        item.work_item.work_item_id
        for item in compiled_work
        if item.work_item.work_item_id not in received_by_id
    )
    unsettled = tuple(item for item in missing if item not in failures_by_id)
    if unsettled or (missing and not failures_by_id):
        return FindingConsolidationResult(
            schema_version="ragi-finding-consolidation-result.v2",
            disposition=FindingConsolidationDisposition.incomplete_scope_set,
            reason_code="required_source_scope_checkpoint_missing",
            missing_work_item_ids=missing,
        )
    ordered_checkpoints = tuple(
        received_by_id[item.work_item.work_item_id]
        for item in compiled_work
        if item.work_item.work_item_id in received_by_id
    )
    ordered_failures = tuple(
        failures_by_id[item.work_item.work_item_id]
        for item in compiled_work
        if item.work_item.work_item_id in failures_by_id
    )
    partial_scope = bool(ordered_failures)
    request_ids = {item.work_item.request_id for item in compiled_work}
    generations = {item.work_item.corpus_generation_id for item in compiled_work}
    access_digests = {item.work_item.access_scope_digest for item in compiled_work}
    plan_ids = tuple(plan.plan_id for plan in plans)
    plan_digests = tuple(plan.plan_digest for plan in plans)
    inventory_digests = tuple(plan.inventory_manifest_digest for plan in plans)
    ordered_dossiers = tuple(item.dossier for item in ordered_checkpoints)
    if _consolidated_finding_count(ordered_dossiers) > 128:
        return FindingConsolidationResult(
            disposition=FindingConsolidationDisposition.impossible_fit,
            reason_code="joined_finding_count_exceeds_frozen_bound",
        )
    findings = _consolidate_findings(ordered_dossiers, source_by_alias)
    if partial_scope and not findings:
        return FindingConsolidationResult(
            disposition=FindingConsolidationDisposition.incomplete_scope_set,
            reason_code="guarded_partial_has_no_supported_finding",
            missing_work_item_ids=missing,
        )
    covered = _unique(tuple(alias for finding in findings for alias in finding.requirement_aliases))
    admitted_requirements = compiled_work[0].work_item.requirement_aliases
    uncovered = tuple(alias for alias in admitted_requirements if alias not in covered)
    conflict_ids = tuple(
        item.consolidated_finding_id
        for item in findings
        if any(role != SourceScopeConflictRole.none for role in item.conflict_roles)
    )
    limitations = _unique(
        tuple(
            limitation
            for checkpoint in ordered_checkpoints
            for limitation in checkpoint.dossier.extraction_limitations
        )
        + tuple(
            f"Document scope {item.stable_ordinal} failed with {item.failure_code}."
            for item in ordered_failures
        )
        + tuple(
            "Document "
            f"{plan.document_id} omitted {plan.excluded_source_record_count} source "
            "record(s) during extraction "
            f"({', '.join(plan.excluded_source_reason_codes)}); the answer covers only "
            "authenticated included source records."
            for plan in plans
            if plan.excluded_source_record_count
        )
    )
    rejected_finding_count = sum(
        len(item.dossier.rejected_findings) for item in ordered_checkpoints
    )
    reduced_confidence_source_span_count = sum(
        span.confidence == SourceFindingConfidence.reduced
        for finding in findings
        for span in finding.source_spans
    )
    rendered = _render_finding_navigation(
        findings=findings,
        covered=covered,
        uncovered=uncovered,
        conflict_ids=conflict_ids,
        limitations=limitations,
        input_scope_complete=not partial_scope,
        missing_work_item_ids=missing,
        failed_scopes=ordered_failures,
        rejected_finding_count=rejected_finding_count,
        reduced_confidence_source_span_count=reduced_confidence_source_span_count,
        reduction_level=0,
    )
    reduction_level: Literal[0, 1] = 0
    if len(rendered) > maximum_final_body_characters:
        reduction_level = 1
        rendered = _render_finding_navigation(
            findings=findings,
            covered=covered,
            uncovered=uncovered,
            conflict_ids=conflict_ids,
            limitations=limitations,
            input_scope_complete=not partial_scope,
            missing_work_item_ids=missing,
            failed_scopes=ordered_failures,
            rejected_finding_count=rejected_finding_count,
            reduced_confidence_source_span_count=reduced_confidence_source_span_count,
            reduction_level=1,
        )
    first_work = compiled_work[0].work_item
    if first_work.accounting_disposition == InventoryAccountingDisposition.exact_tokenizer:
        tokens = len(rendered)
    elif first_work.maximum_tokens_per_utf8_byte is not None:
        tokens = len(rendered.encode("utf-8")) * first_work.maximum_tokens_per_utf8_byte
    else:
        return FindingConsolidationResult(
            disposition=FindingConsolidationDisposition.impossible_fit,
            reason_code="consolidated_body_accounting_unavailable",
        )
    seed = {
        "schema_version": "ragi-consolidated-finding-body.v3",
        "request_id": next(iter(request_ids)),
        "generation_id": next(iter(generations)),
        "access_scope_digest": next(iter(access_digests)),
        "plan_ids": list(plan_ids),
        "plan_digests": list(plan_digests),
        "inventory_manifest_digests": list(inventory_digests),
        "checkpoint_ids": [item.checkpoint_id for item in ordered_checkpoints],
        "checkpoint_digests": [item.checkpoint_digest for item in ordered_checkpoints],
        "findings": [item.model_dump(mode="json") for item in findings],
        "covered_requirement_aliases": list(covered),
        "uncovered_requirement_aliases": list(uncovered),
        "conflict_finding_ids": list(conflict_ids),
        "limitations": list(limitations),
        "input_scope_complete": not partial_scope,
        "missing_work_item_ids": list(missing),
        "failed_scope_ordinals": [item.stable_ordinal for item in ordered_failures],
        "failed_scope_record_digests": [item.failure_digest for item in ordered_failures],
        "failed_scope_codes": [item.failure_code for item in ordered_failures],
        "rejected_finding_count": rejected_finding_count,
        "reduced_confidence_source_span_count": (reduced_confidence_source_span_count),
        "semantic_recall_certified": False,
        "proposition_support_validated": False,
        "reduction_level": reduction_level,
        "rendered_body": rendered,
        "rendered_body_characters": len(rendered),
        "rendered_body_tokens": tokens,
    }
    digest = canonical_digest(seed)
    body = ConsolidatedFindingBody.model_validate(
        seed
        | {
            "body_id": "consolidated-body:" + digest.removeprefix("sha256:")[:48],
            "body_digest": digest,
        }
    )
    evidence_count = len({alias for finding in findings for alias in finding.evidence_aliases})
    if not findings:
        disposition = FindingConsolidationDisposition.no_findings
        reason = "validated_scope_set_contains_no_findings"
    elif len(rendered) > maximum_final_body_characters or evidence_count > 64:
        disposition = FindingConsolidationDisposition.reduction_required
        reason = "one_bounded_requirement_reduction_did_not_fit"
    elif partial_scope:
        disposition = FindingConsolidationDisposition.partial_ready
        reason = "supported_partial_finding_body_ready"
    elif reduction_level == 1:
        disposition = FindingConsolidationDisposition.ready
        reason = "one_bounded_requirement_reduction_ready"
    else:
        disposition = FindingConsolidationDisposition.ready
        reason = "consolidated_finding_body_ready"
    return FindingConsolidationResult(
        disposition=disposition,
        reason_code=reason,
        body=body,
        missing_work_item_ids=missing,
    )


def synthesize_consolidated_answer(
    *,
    consolidation: FindingConsolidationResult,
    compiled_work: tuple[CompiledSourceScopeWork, ...],
    question: str,
    requirements: tuple[SemanticAnswerRequirement, ...],
    answer_slice: SemanticAnswerAuthority,
    answer_contract: HierarchicalAnswerContract | None = None,
    citation_label_by_source_leaf_id: Mapping[str, str] | None = None,
) -> Any:
    try:
        consolidation = FindingConsolidationResult.model_validate(
            consolidation.model_dump(mode="python")
        )
    except ValidationError as exc:
        raise ValueError("consolidated answer body validation failed") from exc
    if consolidation.disposition not in {
        FindingConsolidationDisposition.ready,
        FindingConsolidationDisposition.partial_ready,
    }:
        raise ValueError("only a ready consolidated body may enter answer synthesis")
    body = consolidation.body
    if body is None:
        raise ValueError("ready consolidation is missing its body")
    partial_scope = consolidation.disposition == FindingConsolidationDisposition.partial_ready
    if partial_scope == body.input_scope_complete:
        raise ValueError("consolidated answer partial state differs from its body")
    source_by_alias: dict[str, tuple[str, SourceScopeCompiledSource]] = {}
    work_plan_ids: list[str] = []
    work_plan_digests: list[str] = []
    for item in compiled_work:
        try:
            work_item = SourceScopeWorkItemV2.model_validate(
                item.work_item.model_dump(mode="python")
            )
        except ValidationError as exc:
            raise ValueError("consolidated answer work validation failed") from exc
        if not work_plan_ids or work_plan_ids[-1] != work_item.plan_id:
            work_plan_ids.append(work_item.plan_id)
            work_plan_digests.append(work_item.plan_digest)
        elif work_plan_digests[-1] != work_item.plan_digest:
            raise ValueError("consolidated answer plan identity differs")
        validated_bindings: list[SourceScopeSourceBinding] = []
        for source in item.sources:
            try:
                source = SourceScopeCompiledSource.model_validate(
                    source.model_dump(mode="python") | {"text": source.text}
                )
            except ValidationError as exc:
                raise ValueError("consolidated answer source validation failed") from exc
            if source.evidence_alias in source_by_alias:
                raise ValueError("consolidated answer repeats a source alias")
            binding = SourceScopeSourceBinding.model_validate(
                source.model_dump(mode="python", exclude={"text"})
            )
            validated_bindings.append(binding)
            source_by_alias[source.evidence_alias] = (work_item.document_id, source)
        if tuple(validated_bindings) != work_item.source_bindings:
            raise ValueError("consolidated answer source closure differs from work")
    if (
        tuple(work_plan_ids) != body.plan_ids
        or tuple(work_plan_digests) != body.plan_digests
        or {item.work_item.request_id for item in compiled_work} != {body.request_id}
        or {item.work_item.corpus_generation_id for item in compiled_work} != {body.generation_id}
        or {item.work_item.access_scope_digest for item in compiled_work}
        != {body.access_scope_digest}
        or {item.work_item.question_digest for item in compiled_work} != {text_digest(question)}
    ):
        raise ValueError("consolidated answer body differs from admitted work")
    requirement_aliases = tuple(item.requirement_alias for item in requirements)
    requirement_contract_digest = canonical_digest(
        {item.requirement_alias: item.description for item in requirements}
    )
    if (
        not requirements
        or len(requirement_aliases) != len(set(requirement_aliases))
        or {item.work_item.requirement_aliases for item in compiled_work} != {requirement_aliases}
        or {item.work_item.requirement_contract_digest for item in compiled_work}
        != {requirement_contract_digest}
    ):
        raise ValueError("consolidated answer requirements differ from admitted work")
    for finding in body.findings:
        for span in finding.source_spans:
            source_entry = source_by_alias.get(span.evidence_alias)
            if source_entry is None:
                raise ValueError("consolidated answer names a foreign source alias")
            document_id, source = source_entry
            if (
                document_id != finding.document_id
                or source.non_evidence
                or span.evidence_id != source.evidence_id
                or span.source_leaf_id != source.source_leaf_id
                or span.source_content_digest != source.content_digest
                or span.source_order != source.source_order
                or source.text[span.quote_start : span.quote_end] != span.quotation
            ):
                raise ValueError("consolidated answer source span differs from source truth")
        if set(finding.evidence_aliases) != {
            span.evidence_alias for span in finding.source_spans
        } or set(finding.source_leaf_ids) != {span.source_leaf_id for span in finding.source_spans}:
            raise ValueError("consolidated answer finding source closure differs")
    used_aliases = _unique(
        tuple(alias for finding in body.findings for alias in finding.evidence_aliases)
    )
    if len(used_aliases) > 64:
        raise ValueError("consolidated answer evidence exceeds the existing claim pipeline")
    evidence = tuple(
        SemanticAnswerSliceEvidence(
            evidence_alias=alias,
            source_text=source_by_alias[alias][1].text,
            citation_label=(
                citation_label_by_source_leaf_id.get(
                    source_by_alias[alias][1].source_leaf_id,
                    source_by_alias[alias][0],
                )
                if citation_label_by_source_leaf_id is not None
                else source_by_alias[alias][0]
            ),
            source_digest=source_by_alias[alias][1].content_digest,
            document_id=source_by_alias[alias][0],
            source_artifact_id=source_by_alias[alias][1].source_leaf_id,
        )
        for alias in used_aliases
    )
    known_requirements = set(requirement_aliases)
    if (
        set(body.covered_requirement_aliases) | set(body.uncovered_requirement_aliases)
    ) - known_requirements:
        raise ValueError("consolidated body names an unknown answer requirement")
    coverage: list[SemanticAnswerRequirementCoverage] = []
    for requirement in requirements:
        aliases = _unique(
            tuple(
                alias
                for finding in body.findings
                if requirement.requirement_alias in finding.requirement_aliases
                for alias in finding.evidence_aliases
            )
        )
        conflicting = any(
            requirement.requirement_alias in finding.requirement_aliases
            and any(role != SourceScopeConflictRole.none for role in finding.conflict_roles)
            for finding in body.findings
        )
        if conflicting:
            state = "conflicting"
        elif requirement.requirement_alias in body.covered_requirement_aliases:
            state = "qualified"
        else:
            state = "missing_unrecoverable"
        coverage.append(
            SemanticAnswerRequirementCoverage(
                requirement_alias=requirement.requirement_alias,
                state=state,
                evidence_aliases=aliases,
                support_summary=(
                    "Reader-proposed navigation; support requires claim and factual review."
                    if aliases
                    else ""
                ),
                gap_description=(
                    "No validated source-bound finding covered this requirement."
                    if not aliases
                    else ""
                ),
            )
        )
    unresolved = tuple(
        item.requirement_alias
        for item in requirements
        if item.requirement_alias in body.uncovered_requirement_aliases
    )
    qualified = bool(partial_scope or unresolved or body.conflict_finding_ids or body.limitations)
    contract = answer_contract or HierarchicalAnswerContract(
        answer_brief="Give a direct, source-grounded answer.",
        user_goal="Answer the user's question.",
        scope_and_depth="Use a proportionate level of source-grounded detail.",
        organization_guidance="Use the clearest organization for the answer.",
        maximum_output_characters=50_000,
        answer_detail_label="standard",
    )
    return answer_slice.answer(
        request_id=body.request_id,
        question=question,
        evidence=evidence,
        requirements=requirements,
        answer_brief=contract.answer_brief,
        user_goal=contract.user_goal,
        scope_and_depth=contract.scope_and_depth,
        organization_guidance=contract.organization_guidance,
        long_form_architecture=contract.long_form_architecture,
        answer_contract_digest=contract.answer_contract_digest,
        answer_contract_review_digest=contract.answer_contract_review_digest,
        requirement_coverage=tuple(coverage),
        retrieval_scope=DocumentRetrievalScope.document_complete,
        answer_disposition=(
            AnswerDisposition.qualified_answer if qualified else AnswerDisposition.answer
        ),
        unresolved_requirement_aliases=unresolved,
        maximum_output_characters=contract.maximum_output_characters,
        answer_detail_label=contract.answer_detail_label,
        inherited_evidence_limitations=body.limitations,
        derived_finding_body=body.rendered_body,
        semantic_task_namespace="hierarchical-document-reading",
    )


__all__ = [
    "ConsolidatedFinding",
    "ConsolidatedFindingBody",
    "ConsolidatedSourceSpan",
    "FindingConsolidationDisposition",
    "FindingConsolidationResult",
    "HierarchicalAnswerContract",
    "consolidate_source_scope_findings",
    "synthesize_consolidated_answer",
]
