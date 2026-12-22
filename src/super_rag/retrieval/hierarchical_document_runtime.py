"""Fail-closed coordinator for the guarded v0.1 hierarchical-reading route."""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.library.application_profiles import (
    hierarchical_document_candidate_application_profile,
)
from super_rag.library.contracts import CorpusSnapshot
from super_rag.ragi.contracts import DocumentRoutingHardeningReadinessView
from super_rag.retrieval.adaptive_reading_strategy import (
    AdaptiveReadingStrategyDecision,
    AdaptiveReadingStrategyDisposition,
    OrdinaryHybridRouteAdmission,
    ReadingStrategyProposal,
    select_adaptive_reading_strategy,
)
from super_rag.retrieval.context_inventory import (
    ContextInventoryManifest,
    InventoryAccountingDisposition,
)
from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.contracts.base import SHA256_PATTERN
from super_rag.retrieval.document_routing_shadow import DocumentRoutingShadowAllowlist
from super_rag.retrieval.finding_consolidation import (
    FindingConsolidationDisposition,
    FindingConsolidationResult,
    HierarchicalAnswerContract,
    consolidate_source_scope_findings,
    synthesize_consolidated_answer,
)
from super_rag.retrieval.semantic_answer_slice import (
    CheckpointRecoveryFailureCategory,
    CheckpointRecoveryStage,
    SemanticAnswerRequirement,
    SemanticUsefulnessActionError,
)
from super_rag.retrieval.source_scope_dossiers import (
    CompiledSourceScopeWork,
    SourceScopeCheckpointStore,
    SourceScopeDossierCheckpoint,
    SourceScopeFailureRecord,
    compile_adaptive_source_scope_work,
    execute_serial_source_scope_reading,
)
from super_rag.runner import RetrievalObservation
from super_rag.runtime.progress import (
    QuestionProgressCallback,
    QuestionProgressStage,
    QuestionProgressStatus,
    report_question_progress,
)
from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticDisclosureClass,
    SemanticProviderKind,
    SemanticTaskKind,
)
from super_rag.semantic.runtime import SemanticRuntime

LOGGER = logging.getLogger(__name__)

V01_MAXIMUM_SOURCE_UNITS_PER_SCOPE = 512
V01_MAXIMUM_SOURCE_CHARACTERS_PER_SCOPE = 100_000


def authorized_service_identity_matches(
    observed: ModelExecutionIdentity,
    expected: ModelExecutionIdentity,
) -> bool:
    """Match the pinned model contract after the provider admitted a compatible client."""

    return (
        observed.model_copy(
            update={
                "client_revision": expected.client_revision,
                "client_digest": expected.client_digest,
            }
        )
        == expected
    )


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HierarchicalDocumentExecutionIdentity(_FrozenModel):
    """Application and scope-profile identity expected by one execution path."""

    application_profile_id: str = Field(min_length=1, max_length=300)
    application_profile_digest: str = Field(pattern=SHA256_PATTERN)
    semantic_profile_id: str = Field(min_length=1, max_length=300)
    semantic_profile_digest: str = Field(pattern=SHA256_PATTERN)


class HierarchicalDocumentExecutionPolicy(_FrozenModel):
    """Opt-in identity for provider-free synthetic execution; this grants no disclosure."""

    schema_version: Literal["ragi-hierarchical-document-execution-policy.v1"] = (
        "ragi-hierarchical-document-execution-policy.v1"
    )
    purpose: Literal["provider_free_synthetic_test"] = "provider_free_synthetic_test"
    identity: HierarchicalDocumentExecutionIdentity


class HierarchicalDocumentExecutionDisposition(StrEnum):
    answer_complete = "answer_complete"
    answer_partial = "answer_partial"
    provider_free_scope_reading_only = "provider_free_scope_reading_only"
    focused_fallback = "focused_fallback"
    cancelled = "cancelled"
    scope_reading_failed = "scope_reading_failed"
    consolidation_blocked = "consolidation_blocked"
    synthesis_failed = "synthesis_failed"


class HierarchicalDocumentExecutionTrace(_FrozenModel):
    schema_version: Literal[
        "ragi-hierarchical-document-execution-trace.v2",
        "ragi-hierarchical-document-execution-trace.v3",
    ] = "ragi-hierarchical-document-execution-trace.v3"
    trace_id: str = Field(min_length=1, max_length=500)
    trace_digest: str = Field(pattern=SHA256_PATTERN)
    request_id: str = Field(min_length=1, max_length=300)
    question_digest: str = Field(pattern=SHA256_PATTERN)
    disposition: HierarchicalDocumentExecutionDisposition
    reason_code: str = Field(min_length=1, max_length=200)
    strategy_decision_id: str = Field(min_length=1, max_length=500)
    strategy_observation_digest: str = Field(pattern=SHA256_PATTERN)
    inventory_manifest_digest: str = Field(pattern=SHA256_PATTERN)
    accounting_profile_digest: str = Field(pattern=SHA256_PATTERN)
    accounting_disposition: InventoryAccountingDisposition
    document_count: int = Field(ge=0, le=4)
    scope_count: int = Field(ge=0, le=8)
    expected_scope_count: int = Field(ge=0, le=8)
    successful_scope_count: int = Field(ge=0, le=8)
    failed_scope_count: int = Field(ge=0, le=8)
    successful_scope_ordinals: tuple[int, ...] = Field(default_factory=tuple, max_length=8)
    failed_scope_ordinals: tuple[int, ...] = Field(default_factory=tuple, max_length=8)
    failed_scope_record_digests: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    failed_scope_codes: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    source_unit_count: int = Field(ge=0, le=4_096)
    admitted_input_tokens: int = Field(ge=0, le=600_000)
    disclosed_source_characters: int = Field(ge=0, le=720_000)
    input_scope_complete: bool
    checkpoint_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    checkpoint_digests: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    finding_count: int = Field(ge=0, le=128)
    validated_finding_count: int = Field(ge=0, le=256)
    rejected_finding_count: int = Field(ge=0, le=256)
    reduced_confidence_finding_count: int = Field(ge=0, le=256)
    consolidated_body_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    answer_authority_invoked: bool
    source_content_recorded: Literal[False] = False

    @model_validator(mode="after")
    def _identity_and_state_are_closed(self) -> HierarchicalDocumentExecutionTrace:
        if (
            self.schema_version == "ragi-hierarchical-document-execution-trace.v2"
            and self.disposition == HierarchicalDocumentExecutionDisposition.answer_partial
        ):
            raise ValueError("version-2 hierarchical trace cannot claim partial answer")
        if len(self.checkpoint_ids) != len(self.checkpoint_digests):
            raise ValueError("hierarchical trace checkpoint bindings differ")
        if len(self.checkpoint_ids) != len(set(self.checkpoint_ids)):
            raise ValueError("hierarchical trace repeats a checkpoint")
        if self.scope_count != self.expected_scope_count:
            raise ValueError("hierarchical trace expected scope count differs")
        if self.successful_scope_count != len(self.checkpoint_ids) or (
            self.successful_scope_count != len(self.successful_scope_ordinals)
        ):
            raise ValueError("hierarchical trace successful scope count differs")
        failure_lengths = {
            self.failed_scope_count,
            len(self.failed_scope_ordinals),
            len(self.failed_scope_record_digests),
            len(self.failed_scope_codes),
        }
        if len(failure_lengths) != 1:
            raise ValueError("hierarchical trace failed scope bindings differ")
        if any(
            len(values) != len(set(values))
            for values in (
                self.successful_scope_ordinals,
                self.failed_scope_ordinals,
                self.failed_scope_record_digests,
            )
        ):
            raise ValueError("hierarchical trace repeats scope recovery identity")
        if set(self.successful_scope_ordinals) & set(self.failed_scope_ordinals):
            raise ValueError("hierarchical trace marks a scope successful and failed")
        settled_ordinals = tuple(
            sorted((*self.successful_scope_ordinals, *self.failed_scope_ordinals))
        )
        if settled_ordinals and settled_ordinals != tuple(range(1, max(settled_ordinals) + 1)):
            raise ValueError("hierarchical trace settled scopes are not a prefix")
        if settled_ordinals and settled_ordinals[-1] > self.expected_scope_count:
            raise ValueError("hierarchical trace settled scope exceeds admission")
        complete_scope = (
            self.expected_scope_count > 0
            and self.successful_scope_count == self.expected_scope_count
            and self.failed_scope_count == 0
        )
        if self.input_scope_complete != complete_scope:
            raise ValueError("hierarchical trace input-scope completion differs")
        if self.reduced_confidence_finding_count > self.validated_finding_count:
            raise ValueError("hierarchical trace reduced findings exceed validated findings")
        attempted = self.disposition in {
            HierarchicalDocumentExecutionDisposition.answer_complete,
            HierarchicalDocumentExecutionDisposition.answer_partial,
            HierarchicalDocumentExecutionDisposition.synthesis_failed,
        }
        if attempted != self.answer_authority_invoked:
            raise ValueError("hierarchical trace answer invocation differs from disposition")
        expected = canonical_digest(
            self.model_dump(mode="json", exclude={"trace_id", "trace_digest"})
        )
        if self.trace_digest != expected:
            raise ValueError("hierarchical execution trace digest differs")
        if self.trace_id != "hierarchical-execution:" + expected.removeprefix("sha256:")[:48]:
            raise ValueError("hierarchical execution trace identity differs")
        return self


@dataclass(frozen=True, slots=True)
class HierarchicalDocumentExecution:
    baseline_observation: RetrievalObservation
    strategy_decision: AdaptiveReadingStrategyDecision
    compiled_work: tuple[CompiledSourceScopeWork, ...]
    checkpoints: tuple[SourceScopeDossierCheckpoint, ...]
    consolidation: FindingConsolidationResult | None
    answer: Any | None
    trace: HierarchicalDocumentExecutionTrace
    scope_failures: tuple[SourceScopeFailureRecord, ...] = ()

    def __post_init__(self) -> None:
        checkpoint_findings = tuple(
            finding for checkpoint in self.checkpoints for finding in checkpoint.dossier.findings
        )
        if self.trace.expected_scope_count != len(self.compiled_work):
            raise ValueError("hierarchical execution compiled scope count differs")
        if self.trace.checkpoint_ids != tuple(
            item.checkpoint_id for item in self.checkpoints
        ) or self.trace.checkpoint_digests != tuple(
            item.checkpoint_digest for item in self.checkpoints
        ):
            raise ValueError("hierarchical execution checkpoint bindings differ")
        if self.trace.failed_scope_record_digests != tuple(
            item.failure_digest for item in self.scope_failures
        ) or self.trace.failed_scope_codes != tuple(
            item.failure_code for item in self.scope_failures
        ):
            raise ValueError("hierarchical execution failure bindings differ")
        if self.trace.validated_finding_count != len(checkpoint_findings):
            raise ValueError("hierarchical execution validated finding count differs")
        if self.trace.rejected_finding_count != sum(
            len(item.dossier.rejected_findings) for item in self.checkpoints
        ):
            raise ValueError("hierarchical execution rejected finding count differs")
        if self.trace.reduced_confidence_finding_count != sum(
            item.confidence == "reduced" for item in checkpoint_findings
        ):
            raise ValueError("hierarchical execution reduced finding count differs")
        body = self.consolidation.body if self.consolidation is not None else None
        if self.trace.consolidated_body_digest != (body.body_digest if body is not None else None):
            raise ValueError("hierarchical execution consolidation binding differs")
        if body is not None:
            if body.schema_version == "ragi-consolidated-finding-body.v3":
                if body.failed_scope_record_digests != tuple(
                    item.failure_digest for item in self.scope_failures
                ) or body.failed_scope_codes != tuple(
                    item.failure_code for item in self.scope_failures
                ):
                    raise ValueError("hierarchical execution body failure bindings differ")
                if body.missing_work_item_ids != tuple(
                    item.work_item_id for item in self.scope_failures
                ):
                    raise ValueError("hierarchical execution body missing work differs")
                if body.rejected_finding_count != self.trace.rejected_finding_count:
                    raise ValueError("hierarchical execution body rejection count differs")
            elif self.scope_failures:
                raise ValueError("historical body cannot bind scope failures")


def _trace(
    *,
    proposal: ReadingStrategyProposal,
    question: str,
    decision: AdaptiveReadingStrategyDecision,
    inventory: ContextInventoryManifest,
    disposition: HierarchicalDocumentExecutionDisposition,
    reason_code: str,
    compiled_work: tuple[CompiledSourceScopeWork, ...] = (),
    checkpoints: tuple[SourceScopeDossierCheckpoint, ...] = (),
    failures: tuple[SourceScopeFailureRecord, ...] = (),
    consolidation: FindingConsolidationResult | None = None,
    answer_authority_invoked: bool = False,
) -> HierarchicalDocumentExecutionTrace:
    body = consolidation.body if consolidation is not None else None
    validated_findings = tuple(
        finding for checkpoint in checkpoints for finding in checkpoint.dossier.findings
    )
    seed = {
        "schema_version": "ragi-hierarchical-document-execution-trace.v3",
        "request_id": proposal.request_id,
        "question_digest": text_digest(question),
        "disposition": disposition.value,
        "reason_code": reason_code,
        "strategy_decision_id": decision.decision_id,
        "strategy_observation_digest": decision.strategy_observation_digest,
        "inventory_manifest_digest": inventory.manifest_digest,
        "accounting_profile_digest": inventory.profile_digest,
        "accounting_disposition": inventory.accounting_disposition.value,
        "document_count": len(decision.reading_plans),
        "scope_count": len(compiled_work),
        "expected_scope_count": len(compiled_work),
        "successful_scope_count": len(checkpoints),
        "failed_scope_count": len(failures),
        "successful_scope_ordinals": [item.stable_ordinal for item in checkpoints],
        "failed_scope_ordinals": [item.stable_ordinal for item in failures],
        "failed_scope_record_digests": [item.failure_digest for item in failures],
        "failed_scope_codes": [item.failure_code for item in failures],
        "source_unit_count": sum(len(item.sources) for item in compiled_work),
        "admitted_input_tokens": sum(
            item.work_item.rendered_input_tokens for item in compiled_work
        ),
        "disclosed_source_characters": sum(
            item.work_item.disclosed_source_characters for item in compiled_work
        ),
        "input_scope_complete": bool(compiled_work)
        and not failures
        and len(checkpoints) == len(compiled_work),
        "checkpoint_ids": [item.checkpoint_id for item in checkpoints],
        "checkpoint_digests": [item.checkpoint_digest for item in checkpoints],
        "finding_count": len(body.findings) if body is not None else 0,
        "validated_finding_count": len(validated_findings),
        "rejected_finding_count": sum(len(item.dossier.rejected_findings) for item in checkpoints),
        "reduced_confidence_finding_count": sum(
            item.confidence == "reduced" for item in validated_findings
        ),
        "consolidated_body_digest": body.body_digest if body is not None else None,
        "answer_authority_invoked": answer_authority_invoked,
        "source_content_recorded": False,
    }
    digest = canonical_digest(seed)
    return HierarchicalDocumentExecutionTrace.model_validate(
        seed
        | {
            "trace_id": "hierarchical-execution:" + digest.removeprefix("sha256:")[:48],
            "trace_digest": digest,
        }
    )


def execute_hierarchical_document_candidate(
    *,
    baseline_observation: RetrievalObservation,
    proposal: ReadingStrategyProposal,
    route_allowlist: DocumentRoutingShadowAllowlist | OrdinaryHybridRouteAdmission,
    routing_readiness: DocumentRoutingHardeningReadinessView | None,
    snapshot: CorpusSnapshot,
    inventory: ContextInventoryManifest,
    question: str,
    requirements: tuple[SemanticAnswerRequirement, ...],
    application_profile_id: str,
    application_profile_digest: str,
    semantic_profile_digest: str,
    disclosure_policy_digest: str,
    scope_runtime: SemanticRuntime,
    checkpoint_store: SourceScopeCheckpointStore,
    answer_slice: Any,
    answer_contract: HierarchicalAnswerContract | None = None,
    citation_label_by_source_leaf_id: Mapping[str, str] | None = None,
    cancellation: threading.Event,
    progress: QuestionProgressCallback | None = None,
    disclosure_allowed: bool = False,
    execution_mode: Literal[
        "provider_free_test", "authorized_service", "authorized_service_evaluation"
    ] = "provider_free_test",
    execution_policy: HierarchicalDocumentExecutionPolicy | None = None,
) -> HierarchicalDocumentExecution:
    """Execute a guarded route while preserving focused fallback.

    The default policy checks the reader identity and provider.
    An explicit policy accepts only provider-free synthetic test execution. Its identity is
    descriptive and cannot authorize source disclosure.
    """

    report_question_progress(
        progress,
        stage=QuestionProgressStage.choosing_reading_strategy,
        status=QuestionProgressStatus.started,
        safe_message="Checking whether bounded document reading is available.",
    )
    strategy = select_adaptive_reading_strategy(
        baseline_observation=baseline_observation,
        proposal=proposal,
        route_allowlist=route_allowlist,
        routing_readiness=routing_readiness,
        snapshot=snapshot,
        inventory=inventory,
        question=question,
        maximum_input_tokens=180_000,
        maximum_scope_count=8,
        maximum_aggregate_input_tokens=600_000,
        maximum_source_units_per_scope=V01_MAXIMUM_SOURCE_UNITS_PER_SCOPE,
        maximum_source_characters_per_scope=V01_MAXIMUM_SOURCE_CHARACTERS_PER_SCOPE,
        disclosure_allowed=disclosure_allowed,
        cancelled=cancellation.is_set(),
    )
    decision = strategy.decision
    if decision.disposition != AdaptiveReadingStrategyDisposition.admitted:
        cancelled = decision.reason_code == "reading_strategy_cancelled"
        disposition = (
            HierarchicalDocumentExecutionDisposition.cancelled
            if cancelled
            else HierarchicalDocumentExecutionDisposition.focused_fallback
        )
        report_question_progress(
            progress,
            stage=QuestionProgressStage.choosing_reading_strategy,
            status=(
                QuestionProgressStatus.cancelled if cancelled else QuestionProgressStatus.skipped
            ),
            safe_message="Using the protected focused retrieval result.",
        )
        return HierarchicalDocumentExecution(
            baseline_observation,
            decision,
            (),
            (),
            None,
            None,
            _trace(
                proposal=proposal,
                question=question,
                decision=decision,
                inventory=inventory,
                disposition=disposition,
                reason_code=decision.reason_code,
            ),
        )
    report_question_progress(
        progress,
        stage=QuestionProgressStage.choosing_reading_strategy,
        status=QuestionProgressStatus.completed,
        safe_message="A bounded document reading plan is ready.",
    )
    candidate_profile = hierarchical_document_candidate_application_profile()
    scope_provider_identity = scope_runtime.provider.identity
    candidate_identity = HierarchicalDocumentExecutionIdentity(
        application_profile_id=candidate_profile.profile_id,
        application_profile_digest=candidate_profile.profile_digest,
        semantic_profile_id=candidate_profile.scope_semantic_profile_id,
        semantic_profile_digest=candidate_profile.scope_semantic_profile_digest,
    )
    expected_identity = (
        execution_policy.identity if execution_policy is not None else candidate_identity
    )
    legacy_synthetic_runtime = (
        execution_mode == "provider_free_test"
        and scope_provider_identity.provider == SemanticProviderKind.test_stub
        and all(
            registration.binding.disclosure_class == SemanticDisclosureClass.synthetic_test
            for registration in scope_runtime.registrations.values()
        )
    )
    synthetic_policy_runtime = (
        legacy_synthetic_runtime
        and SemanticTaskKind.source_scope_reading in scope_runtime.registrations
        and scope_runtime.registrations[
            SemanticTaskKind.source_scope_reading
        ].binding.disclosure_class
        == SemanticDisclosureClass.synthetic_test
    )
    if execution_policy is not None:
        provider_identity_valid = synthetic_policy_runtime
    else:
        provider_identity_valid = (
            execution_mode in {"authorized_service", "authorized_service_evaluation"}
            and disclosure_allowed
            and authorized_service_identity_matches(
                scope_provider_identity,
                candidate_profile.scope_semantic_provider_identity,
            )
        ) or legacy_synthetic_runtime
    if (
        application_profile_id != expected_identity.application_profile_id
        or application_profile_digest != expected_identity.application_profile_digest
        or scope_runtime.semantic_profile_id != expected_identity.semantic_profile_id
        or semantic_profile_digest != expected_identity.semantic_profile_digest
        or not provider_identity_valid
    ):
        report_question_progress(
            progress,
            stage=QuestionProgressStage.reading_document_scopes,
            status=QuestionProgressStatus.failed,
            safe_message=(
                "The document reading profile does not match active v0.1."
                if execution_policy is None
                else "The requested synthetic execution policy does not match this run."
            ),
        )
        return HierarchicalDocumentExecution(
            baseline_observation,
            decision,
            (),
            (),
            None,
            None,
            _trace(
                proposal=proposal,
                question=question,
                decision=decision,
                inventory=inventory,
                disposition=HierarchicalDocumentExecutionDisposition.scope_reading_failed,
                reason_code=(
                    "candidate_profile_identity_mismatch"
                    if execution_policy is None
                    else "execution_policy_identity_mismatch"
                ),
            ),
        )
    try:
        compiled_work = compile_adaptive_source_scope_work(
            plans=decision.reading_plans,
            snapshot=snapshot,
            inventory=inventory,
            question=question,
            requirements=tuple((item.requirement_alias, item.description) for item in requirements),
            application_profile_id=application_profile_id,
            application_profile_digest=application_profile_digest,
            semantic_profile_id=scope_runtime.semantic_profile_id,
            semantic_profile_digest=semantic_profile_digest,
            disclosure_policy_digest=disclosure_policy_digest,
        )
    except (TypeError, ValueError):
        return HierarchicalDocumentExecution(
            baseline_observation,
            decision,
            (),
            (),
            None,
            None,
            _trace(
                proposal=proposal,
                question=question,
                decision=decision,
                inventory=inventory,
                disposition=HierarchicalDocumentExecutionDisposition.scope_reading_failed,
                reason_code="scope_work_compilation_failed",
            ),
        )
    report_question_progress(
        progress,
        stage=QuestionProgressStage.reading_document_scopes,
        status=QuestionProgressStatus.started,
        safe_message="Reading the admitted document scopes in order.",
    )
    reading = execute_serial_source_scope_reading(
        compiled_work=compiled_work,
        runtime=scope_runtime,
        checkpoint_store=checkpoint_store,
        cancellation=cancellation,
    )
    reading_degraded = not reading.complete
    if reading_degraded:
        cancelled = reading.failure_code == "source_scope_reading_cancelled"
        if not cancelled:
            report_question_progress(
                progress,
                stage=QuestionProgressStage.reading_document_scopes,
                status=QuestionProgressStatus.completed,
                safe_message=("Document reading retained supported scopes and recorded failures."),
            )
        else:
            report_question_progress(
                progress,
                stage=QuestionProgressStage.reading_document_scopes,
                status=QuestionProgressStatus.cancelled,
                safe_message=("Document reading completed with one or more unresolved scopes."),
            )
            return HierarchicalDocumentExecution(
                baseline_observation,
                decision,
                compiled_work,
                reading.checkpoints,
                None,
                None,
                _trace(
                    proposal=proposal,
                    question=question,
                    decision=decision,
                    inventory=inventory,
                    disposition=HierarchicalDocumentExecutionDisposition.cancelled,
                    reason_code=(reading.failure_code or "source_scope_reading_cancelled"),
                    compiled_work=compiled_work,
                    checkpoints=reading.checkpoints,
                    failures=reading.failures,
                ),
                scope_failures=reading.failures,
            )
    if cancellation.is_set():
        report_question_progress(
            progress,
            stage=QuestionProgressStage.reading_document_scopes,
            status=QuestionProgressStatus.cancelled,
            safe_message="Document reading stopped after the final safe checkpoint.",
        )
        return HierarchicalDocumentExecution(
            baseline_observation,
            decision,
            compiled_work,
            reading.checkpoints,
            None,
            None,
            _trace(
                proposal=proposal,
                question=question,
                decision=decision,
                inventory=inventory,
                disposition=HierarchicalDocumentExecutionDisposition.cancelled,
                reason_code="hierarchical_execution_cancelled_after_scope_reading",
                compiled_work=compiled_work,
                checkpoints=reading.checkpoints,
            ),
        )
    if not reading_degraded:
        report_question_progress(
            progress,
            stage=QuestionProgressStage.reading_document_scopes,
            status=QuestionProgressStatus.completed,
            safe_message="Every admitted document scope has a validated checkpoint.",
        )
    if execution_policy is not None:
        return HierarchicalDocumentExecution(
            baseline_observation,
            decision,
            compiled_work,
            reading.checkpoints,
            None,
            None,
            _trace(
                proposal=proposal,
                question=question,
                decision=decision,
                inventory=inventory,
                disposition=(
                    HierarchicalDocumentExecutionDisposition.provider_free_scope_reading_only
                ),
                reason_code=(
                    "provider_free_scope_reading_completed_without_answer"
                    if not reading_degraded
                    else "provider_free_scope_reading_incomplete_without_answer"
                ),
                compiled_work=compiled_work,
                checkpoints=reading.checkpoints,
                failures=reading.failures,
            ),
            scope_failures=reading.failures,
        )
    report_question_progress(
        progress,
        stage=QuestionProgressStage.consolidating_findings,
        status=QuestionProgressStatus.started,
        safe_message="Joining source-bound findings for one answer.",
    )
    try:
        consolidation = consolidate_source_scope_findings(
            plans=decision.reading_plans,
            compiled_work=compiled_work,
            checkpoints=reading.checkpoints,
            scope_failures=reading.failures,
        )
    except (TypeError, ValueError):
        return HierarchicalDocumentExecution(
            baseline_observation,
            decision,
            compiled_work,
            reading.checkpoints,
            None,
            None,
            _trace(
                proposal=proposal,
                question=question,
                decision=decision,
                inventory=inventory,
                disposition=HierarchicalDocumentExecutionDisposition.consolidation_blocked,
                reason_code="finding_consolidation_validation_failed",
                compiled_work=compiled_work,
                checkpoints=reading.checkpoints,
                failures=reading.failures,
            ),
            scope_failures=reading.failures,
        )
    if consolidation.disposition not in {
        FindingConsolidationDisposition.ready,
        FindingConsolidationDisposition.partial_ready,
    }:
        report_question_progress(
            progress,
            stage=QuestionProgressStage.consolidating_findings,
            status=QuestionProgressStatus.failed,
            safe_message="The validated finding set does not fit the final answer boundary.",
        )
        no_supported_partial = reading_degraded and (
            consolidation.reason_code == "guarded_partial_has_no_supported_finding"
        )
        return HierarchicalDocumentExecution(
            baseline_observation,
            decision,
            compiled_work,
            reading.checkpoints,
            consolidation,
            None,
            _trace(
                proposal=proposal,
                question=question,
                decision=decision,
                inventory=inventory,
                disposition=(
                    HierarchicalDocumentExecutionDisposition.focused_fallback
                    if no_supported_partial
                    else HierarchicalDocumentExecutionDisposition.consolidation_blocked
                ),
                reason_code=consolidation.reason_code,
                compiled_work=compiled_work,
                checkpoints=reading.checkpoints,
                consolidation=consolidation,
                failures=reading.failures,
            ),
            scope_failures=reading.failures,
        )
    if cancellation.is_set():
        report_question_progress(
            progress,
            stage=QuestionProgressStage.consolidating_findings,
            status=QuestionProgressStatus.cancelled,
            safe_message="Answer production was cancelled after findings were joined.",
        )
        return HierarchicalDocumentExecution(
            baseline_observation,
            decision,
            compiled_work,
            reading.checkpoints,
            consolidation,
            None,
            _trace(
                proposal=proposal,
                question=question,
                decision=decision,
                inventory=inventory,
                disposition=HierarchicalDocumentExecutionDisposition.cancelled,
                reason_code="hierarchical_execution_cancelled_before_synthesis",
                compiled_work=compiled_work,
                checkpoints=reading.checkpoints,
                consolidation=consolidation,
                failures=reading.failures,
            ),
            scope_failures=reading.failures,
        )
    report_question_progress(
        progress,
        stage=QuestionProgressStage.consolidating_findings,
        status=QuestionProgressStatus.completed,
        safe_message="The source-bound finding body is ready for final review.",
    )
    report_question_progress(
        progress,
        stage=QuestionProgressStage.producing_answer,
        status=QuestionProgressStatus.started,
        safe_message="Producing one answer from the admitted source evidence.",
    )

    def synthesis_failed_execution() -> HierarchicalDocumentExecution:
        LOGGER.exception("hierarchical final answer synthesis failed")
        report_question_progress(
            progress,
            stage=QuestionProgressStage.producing_answer,
            status=QuestionProgressStatus.failed,
            safe_message="The final answer authority did not complete.",
        )
        return HierarchicalDocumentExecution(
            baseline_observation,
            decision,
            compiled_work,
            reading.checkpoints,
            consolidation,
            None,
            _trace(
                proposal=proposal,
                question=question,
                decision=decision,
                inventory=inventory,
                disposition=HierarchicalDocumentExecutionDisposition.synthesis_failed,
                reason_code="answer_authority_failed",
                compiled_work=compiled_work,
                checkpoints=reading.checkpoints,
                consolidation=consolidation,
                failures=reading.failures,
                answer_authority_invoked=True,
            ),
            scope_failures=reading.failures,
        )

    recovered_release_checkpoint = False
    try:
        answer = synthesize_consolidated_answer(
            consolidation=consolidation,
            compiled_work=compiled_work,
            question=question,
            requirements=requirements,
            answer_slice=answer_slice,
            answer_contract=answer_contract,
            citation_label_by_source_leaf_id=citation_label_by_source_leaf_id,
        )
    except SemanticUsefulnessActionError as exc:
        if exc.action != "retrieve_named_gap" or exc.release_checkpoint is None:
            return synthesis_failed_execution()
        try:
            answer = answer_slice.partial_from_release_checkpoint(
                exc.release_checkpoint,
                processing_note=(
                    "The final usefulness review requested a named evidence gap, so "
                    "RAGI returned the latest factually supported hierarchical answer."
                ),
                failure_category=CheckpointRecoveryFailureCategory.semantic_closure,
                failing_stage=CheckpointRecoveryStage.usefulness_review,
                missing_requirement_aliases=exc.missing_requirement_aliases,
            )
        except Exception:
            return synthesis_failed_execution()
        recovered_release_checkpoint = True
    except Exception:
        return synthesis_failed_execution()
    answer_authority_returned_partial = (
        getattr(answer, "terminal_outcome", None) == "partial_answer"
    )
    answer_is_partial = (
        reading_degraded
        or recovered_release_checkpoint
        or answer_authority_returned_partial
    )
    report_question_progress(
        progress,
        stage=QuestionProgressStage.producing_answer,
        status=QuestionProgressStatus.completed,
        safe_message=(
            "The source-grounded partial answer is complete."
            if answer_is_partial
            else "The source-grounded answer is complete."
        ),
    )
    return HierarchicalDocumentExecution(
        baseline_observation,
        decision,
        compiled_work,
        reading.checkpoints,
        consolidation,
        answer,
        _trace(
            proposal=proposal,
            question=question,
            decision=decision,
            inventory=inventory,
            disposition=(
                HierarchicalDocumentExecutionDisposition.answer_partial
                if answer_is_partial
                else HierarchicalDocumentExecutionDisposition.answer_complete
            ),
            reason_code=(
                "hierarchical_release_checkpoint_preserved"
                if recovered_release_checkpoint or answer_authority_returned_partial
                else "source_grounded_hierarchical_answer_partial"
                if reading_degraded
                else "source_grounded_hierarchical_answer_complete"
            ),
            compiled_work=compiled_work,
            checkpoints=reading.checkpoints,
            consolidation=consolidation,
            failures=reading.failures,
            answer_authority_invoked=True,
        ),
        scope_failures=reading.failures,
    )


__all__ = [
    "V01_MAXIMUM_SOURCE_CHARACTERS_PER_SCOPE",
    "V01_MAXIMUM_SOURCE_UNITS_PER_SCOPE",
    "HierarchicalDocumentExecution",
    "HierarchicalDocumentExecutionDisposition",
    "HierarchicalDocumentExecutionIdentity",
    "HierarchicalDocumentExecutionPolicy",
    "HierarchicalDocumentExecutionTrace",
    "execute_hierarchical_document_candidate",
]
