"""Production bridge from ordinary v0.1 questions to serial document reading."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

from pydantic import BaseModel

from super_rag.library.application_profiles import (
    ApplicationRuntimeProfile,
    application_runtime_profile_by_id,
    hierarchical_document_candidate_application_profile,
    resolve_application_runtime_profile,
)
from super_rag.library.citation_projection import CitationProjection
from super_rag.library.provider import (
    library_retrieval_profile_by_id,
    reconstruct_retrieval_evidence,
)
from super_rag.library.store import DocumentLibraryStore
from super_rag.library.workflow import (
    OrdinaryHierarchicalAnswerBridge,
    OrdinaryHierarchicalQuestionContext,
)
from super_rag.ragi.hierarchical_document_readiness import (
    project_hierarchical_document_technical_details,
)
from super_rag.retrieval.adaptive_reading_strategy import (
    OrdinaryHybridRouteAdmission,
    ReadingStrategyProposal,
    build_reading_strategy_inventory_metadata,
)
from super_rag.retrieval.context_inventory import (
    CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2,
    ContextInventoryArtifactStore,
)
from super_rag.retrieval.contracts import canonical_digest
from super_rag.retrieval.finding_consolidation import HierarchicalAnswerContract
from super_rag.retrieval.hierarchical_document_runtime import (
    HierarchicalDocumentExecution,
    HierarchicalDocumentExecutionDisposition,
    HierarchicalDocumentExecutionIdentity,
    HierarchicalDocumentExecutionPolicy,
    authorized_service_identity_matches,
    execute_hierarchical_document_candidate,
)
from super_rag.retrieval.local_index import IndexedLeaf
from super_rag.retrieval.semantic_answer_slice import (
    SemanticAnswerRequirement,
    SemanticVerticalAnswer,
)
from super_rag.retrieval.source_scope_dossiers import (
    PersistentSourceScopeCheckpointStore,
    SourceScopeReaderProposal,
    source_scope_reader_prompt_profile,
)
from super_rag.runtime.progress import (
    QuestionProgressStage,
    QuestionProgressStatus,
    report_question_progress,
)
from super_rag.semantic.contracts import (
    SemanticDisclosureClass,
    SemanticProviderKind,
    SemanticTaskKind,
)
from super_rag.semantic.profiles import semantic_pipeline_profile_by_id
from super_rag.semantic.runtime import (
    SemanticRuntime,
    SemanticRuntimeBudget,
    SemanticTaskRegistration,
)

LOGGER = logging.getLogger(__name__)


def ordinary_inventory_access_digest(access_scope: frozenset[str]) -> str:
    return canonical_digest({"access_scope": sorted(access_scope)})


def _baseline_observation_digest(context: OrdinaryHierarchicalQuestionContext) -> str:
    observation = context.baseline_observation
    return canonical_digest(
        {
            "provider_name": observation.provider_name,
            "generation_id": context.snapshot.generation.generation_id,
            "evidence": [
                {
                    "evidence_id": item.evidence_id,
                    "document_id": item.document_id,
                    "source_leaf_id": item.leaf_id,
                    "content_digest": item.content_digest,
                }
                for item in observation.source_leaves
            ],
        }
    )


def _citation_evidence_by_source_leaf_id(
    *,
    source_leaves: tuple[IndexedLeaf, ...],
    citation_projection: CitationProjection,
) -> dict[str, str]:
    """Resolve raw leaves only through an unambiguous authenticated citation unit."""

    evidence_ids_by_projected_leaf: dict[str, set[str]] = {}
    for entry in citation_projection.expanded_entries():
        evidence_ids_by_projected_leaf.setdefault(entry.source_leaf_id, set()).add(
            entry.evidence_id
        )
    citation_by_leaf_id = {
        leaf_id: next(iter(evidence_ids))
        for leaf_id, evidence_ids in evidence_ids_by_projected_leaf.items()
        if len(evidence_ids) == 1
    }

    evidence_ids_by_element: dict[str, set[str]] = {}
    for reconstructed in reconstruct_retrieval_evidence(source_leaves):
        evidence_id = citation_by_leaf_id.get(reconstructed.leaf_id)
        if evidence_id is None:
            continue
        for element_id in reconstructed.element_ids:
            evidence_ids_by_element.setdefault(element_id, set()).add(evidence_id)

    resolved = dict(citation_by_leaf_id)
    for source_leaf in source_leaves:
        if source_leaf.leaf_id in resolved:
            continue
        candidates = {
            evidence_id
            for element_id in source_leaf.element_ids
            for evidence_id in evidence_ids_by_element.get(element_id, ())
        }
        if len(candidates) == 1:
            resolved[source_leaf.leaf_id] = next(iter(candidates))
    return resolved


def _citation_label_by_source_leaf_id(
    *,
    source_leaves: tuple[IndexedLeaf, ...],
    document_name_by_id: Mapping[str, str],
) -> dict[str, str]:
    """Project raw source leaves to friendly authenticated citation labels."""

    return {
        source_leaf.leaf_id: (
            f"[{document_name_by_id[source_leaf.document_id]}, "
            f"page {source_leaf.page_index + 1}, "
            f"{source_leaf.modality.replace('_', ' ')}]"
        )
        for source_leaf in source_leaves
    }


def _resolve_citation_evidence_ids(
    evidence_by_alias: Mapping[str, str],
    evidence_aliases: tuple[str, ...],
) -> tuple[str, ...]:
    unresolved = tuple(alias for alias in evidence_aliases if alias not in evidence_by_alias)
    if unresolved:
        raise ValueError("hierarchical answer contains unresolved citation aliases")
    evidence_ids = tuple(dict.fromkeys(evidence_by_alias[alias] for alias in evidence_aliases))
    if not evidence_ids:
        raise ValueError("hierarchical answer lacks resolvable citation evidence")
    return evidence_ids


def _report_focused_fallback(
    context: OrdinaryHierarchicalQuestionContext,
    *,
    safe_message: str,
) -> None:
    report_question_progress(
        context.progress,
        stage=QuestionProgressStage.choosing_reading_strategy,
        status=QuestionProgressStatus.failed,
        safe_message=safe_message,
    )


def _requirements(
    context: OrdinaryHierarchicalQuestionContext,
) -> tuple[SemanticAnswerRequirement, ...]:
    requirements: list[SemanticAnswerRequirement] = []
    for index, item in enumerate(
        sorted(context.question_plan.requirements, key=lambda value: value.slot)[:8],
        start=1,
    ):
        planning = item.planning
        description = f"{item.query_anchor}: {item.requested_value}"
        requirements.append(
            SemanticAnswerRequirement(
                requirement_alias=f"R{index}",
                description=description,
                materiality_reason=(planning.materiality_reason or "") if planning else "",
                evidence_needed=(planning.evidence_needed or "") if planning else "",
                expected_contribution=(planning.expected_contribution if planning else ""),
                completion_criterion=(
                    planning.completion_criterion
                    if planning is not None
                    else f"Answer {description} from admitted source evidence."
                ),
                material=item.material,
            )
        )
    return tuple(requirements)


def _hierarchical_answer_contract(
    context: OrdinaryHierarchicalQuestionContext,
) -> HierarchicalAnswerContract:
    plan = context.question_plan
    detail = plan.effective_answer_detail or context.question.answer_detail_preference
    return HierarchicalAnswerContract(
        answer_brief=(
            plan.answer_shape
            + "\nCoverage requirement: represent every material supplied source because "
            "the reviewed plan selected complete-document reading."
        ),
        user_goal=plan.user_goal or "Answer the user's question.",
        scope_and_depth=(
            plan.scope_and_depth or "Use a proportionate level of source-grounded detail."
        ),
        organization_guidance=(
            plan.organization_guidance or "Use the clearest organization for the answer."
        ),
        long_form_architecture=plan.long_form_architecture,
        answer_contract_digest=plan.answer_contract_digest,
        answer_contract_review_digest=plan.answer_contract_review_digest,
        maximum_output_characters=plan.max_output_characters,
        answer_detail_label=detail.value,
    )


def _scope_runtime(
    base_runtime: SemanticRuntime,
    *,
    semantic_profile_digest: str,
    selected_semantic_profile_id: str | None = None,
    scope_binding: OrdinaryScopeRuntimeBinding | None = None,
) -> SemanticRuntime:
    semantic_profile_id = "ragi-semantic-pipeline-v0.1"
    if scope_binding is None:
        disclosure_class = (
            SemanticDisclosureClass.service_source_text
            if base_runtime.provider.identity.provider == SemanticProviderKind.codex_cli
            else SemanticDisclosureClass.local_source_text
        )
        registration = cast(
            SemanticTaskRegistration[BaseModel],
            SourceScopeReaderProposal.registration(disclosure_class),
        )
    else:
        if base_runtime.provider.identity.provider != SemanticProviderKind.test_stub:
            raise ValueError("synthetic source-scope binding requires a test-stub provider")
        if base_runtime.durable_attempt_runner is not None:
            raise ValueError("synthetic source-scope binding cannot use a durable attempt runner")
        if selected_semantic_profile_id is None:
            raise ValueError("synthetic source-scope binding requires a selected semantic identity")
        scope_binding.assert_current(
            semantic_profile_id=selected_semantic_profile_id,
            semantic_profile_digest=semantic_profile_digest,
        )
        semantic_profile_id = selected_semantic_profile_id
        registration = scope_binding.registration
    durable_attempt_runner = base_runtime.durable_attempt_runner
    if durable_attempt_runner is not None:
        bind_profile = getattr(durable_attempt_runner, "for_semantic_profile", None)
        if not callable(bind_profile):
            raise TypeError("durable semantic runner cannot bind the source-scope profile")
        durable_attempt_runner = bind_profile(
            semantic_profile_id=semantic_profile_id,
            semantic_profile_digest=semantic_profile_digest,
        )
    return SemanticRuntime(
        semantic_profile_id=semantic_profile_id,
        provider=base_runtime.provider,
        registrations=(registration,),
        budget=SemanticRuntimeBudget(
            maximum_attempts=16,
            maximum_completed_calls=8,
            maximum_failed_attempts=4,
            maximum_wall_seconds=3_600,
            maximum_input_tokens=600_000,
            maximum_output_tokens=32_000,
        ),
        call_record_sink=(None if scope_binding is not None else base_runtime.call_record_sink),
        provider_governor=(None if scope_binding is not None else base_runtime.provider_governor),
        disclosure_authority=(None if scope_binding is not None else base_runtime.disclosure_authority),
        durable_attempt_runner=durable_attempt_runner,
    )


@dataclass(frozen=True, slots=True)
class OrdinaryScopeRuntimeBinding:
    """Typed synthetic-test binding for the ordinary source-scope reader runtime."""

    semantic_profile_id: str
    semantic_profile_digest: str
    prompt_profile_id: str
    prompt_profile_digest: str
    registration: SemanticTaskRegistration[BaseModel]

    @classmethod
    def for_provider_free_synthetic_test(
        cls,
        *,
        semantic_profile_id: str,
        semantic_profile_digest: str,
    ) -> OrdinaryScopeRuntimeBinding:
        """Bind a general semantic identity to the current source-scope prompt."""

        profile = source_scope_reader_prompt_profile()
        profile.assert_current()
        return cls(
            semantic_profile_id=semantic_profile_id,
            semantic_profile_digest=semantic_profile_digest,
            prompt_profile_id=profile.profile_id,
            prompt_profile_digest=profile.profile_digest,
            registration=cast(
                SemanticTaskRegistration[BaseModel],
                SourceScopeReaderProposal.registration(
                    SemanticDisclosureClass.synthetic_test
                ),
            ),
        )

    def assert_current(
        self,
        *,
        semantic_profile_id: str,
        semantic_profile_digest: str,
    ) -> None:
        """Check the declared identity against the live prompt and registration."""

        profile = source_scope_reader_prompt_profile()
        profile.assert_current()
        if (
            not isinstance(self.semantic_profile_id, str)
            or not self.semantic_profile_id.strip()
            or self.semantic_profile_id != semantic_profile_id
            or not isinstance(self.semantic_profile_digest, str)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", self.semantic_profile_digest)
            or self.semantic_profile_digest != semantic_profile_digest
        ):
            raise ValueError("source-scope semantic binding differs from the selected identity")
        if (
            self.prompt_profile_id != profile.profile_id
            or self.prompt_profile_digest != profile.profile_digest
        ):
            raise ValueError("source-scope prompt binding differs from the current prompt")
        expected_registration = SourceScopeReaderProposal.registration(
            SemanticDisclosureClass.synthetic_test
        )
        if self.registration != expected_registration:
            raise ValueError("source-scope registration differs from the current synthetic contract")
        binding = self.registration.binding
        if (
            binding.task_kind != profile.task_kind
            or binding.task_contract_version != profile.task_contract_version
            or binding.prompt_version != profile.prompt_version
            or binding.output_schema_version != profile.output_schema_version
            or self.registration.output_model is not SourceScopeReaderProposal
        ):
            raise ValueError("source-scope registration is not bound to the current prompt profile")


@dataclass(frozen=True, slots=True)
class OrdinaryScopeExecutionBinding:
    """Rechecked application and test-only feature identity for scope evidence."""

    application_profile: ApplicationRuntimeProfile
    application_profile_id: str
    application_profile_digest: str
    semantic_profile_id: str
    semantic_profile_digest: str
    retrieval_profile_id: str
    retrieval_profile_digest: str
    feature_profile_id: str
    feature_profile_digest: str
    scope_semantic_profile_id: str
    scope_semantic_profile_digest: str
    prompt_profile_id: str
    prompt_profile_digest: str
    scope_runtime_binding: OrdinaryScopeRuntimeBinding

    @classmethod
    def for_provider_free_synthetic_test(
        cls,
        *,
        application_profile: ApplicationRuntimeProfile,
    ) -> OrdinaryScopeExecutionBinding:
        """Bind the current scope-only test seam to an authentic selected app."""

        selected = ApplicationRuntimeProfile.model_validate(
            application_profile.model_dump(mode="python")
        )
        try:
            canonical_application = application_runtime_profile_by_id(selected.profile_id)
        except ValueError:
            base = application_runtime_profile_by_id(selected.base_profile_id)
            canonical_application = resolve_application_runtime_profile(
                base.profile_id,
                semantic_profile_id=selected.semantic_pipeline_profile_id,
                retrieval_profile_id=selected.retrieval_profile_id,
                evidence_lane_profile_id=selected.evidence_lane_profile_id,
                efficiency_profile_id=selected.efficiency_profile_id,
                request_budget=selected.request_budget,
            )
        if canonical_application != selected:
            raise ValueError("selected application profile does not re-resolve identically")

        semantic = semantic_pipeline_profile_by_id(selected.semantic_pipeline_profile_id)
        retrieval = library_retrieval_profile_by_id(selected.retrieval_profile_id)
        semantic_digest = semantic.profile_digest
        retrieval_digest = canonical_digest(retrieval.model_dump(mode="json"))
        if (
            semantic_digest != selected.semantic_pipeline_profile_digest
            or retrieval_digest != selected.retrieval_profile_digest
        ):
            raise ValueError("selected application semantic or retrieval identity is stale")

        prompt_profile = source_scope_reader_prompt_profile()
        prompt_profile.assert_current()
        registration = SourceScopeReaderProposal.registration(
            SemanticDisclosureClass.synthetic_test
        )
        feature_profile_id = "ragi-provider-free-ordinary-scope-test-feature.v1"
        feature_profile_digest = canonical_digest(
            {
                "schema_version": feature_profile_id,
                "purpose": "provider_free_synthetic_scope_reading_only",
                "executor": "OrdinaryHierarchicalQuestionExecutor.execute_provider_free_scope_test.v1",
                "coordinator": "execute_hierarchical_document_candidate",
                "task_kind": SemanticTaskKind.source_scope_reading.value,
                "prompt_profile_id": prompt_profile.profile_id,
                "prompt_profile_digest": prompt_profile.profile_digest,
                "registration": registration.binding.model_dump(mode="json"),
                "answer_authority": False,
                "serving_registration": False,
            }
        )
        scope_semantic_profile_id = "ragi-ordinary-scope-test-semantic.v1"
        scope_semantic_payload = {
            "schema_version": "ragi-ordinary-scope-test-semantic-profile.v1",
            "application_profile_id": selected.profile_id,
            "application_profile_digest": selected.profile_digest,
            "semantic_profile_id": selected.semantic_pipeline_profile_id,
            "semantic_profile_digest": semantic_digest,
            "retrieval_profile_id": selected.retrieval_profile_id,
            "retrieval_profile_digest": retrieval_digest,
            "feature_profile_id": feature_profile_id,
            "feature_profile_digest": feature_profile_digest,
            "scope_semantic_profile_id": scope_semantic_profile_id,
            "source_scope_prompt_profile_id": prompt_profile.profile_id,
            "source_scope_prompt_profile_digest": prompt_profile.profile_digest,
            "source_scope_registration": registration.binding.model_dump(mode="json"),
            "selected_application_provider_identity": selected.semantic_provider_identity.model_dump(
                mode="json"
            ),
        }
        scope_semantic_profile_digest = canonical_digest(scope_semantic_payload)
        runtime_binding = OrdinaryScopeRuntimeBinding.for_provider_free_synthetic_test(
            semantic_profile_id=scope_semantic_profile_id,
            semantic_profile_digest=scope_semantic_profile_digest,
        )
        return cls(
            application_profile=selected,
            application_profile_id=selected.profile_id,
            application_profile_digest=selected.profile_digest,
            semantic_profile_id=selected.semantic_pipeline_profile_id,
            semantic_profile_digest=semantic_digest,
            retrieval_profile_id=selected.retrieval_profile_id,
            retrieval_profile_digest=retrieval_digest,
            feature_profile_id=feature_profile_id,
            feature_profile_digest=feature_profile_digest,
            scope_semantic_profile_id=scope_semantic_profile_id,
            scope_semantic_profile_digest=scope_semantic_profile_digest,
            prompt_profile_id=prompt_profile.profile_id,
            prompt_profile_digest=prompt_profile.profile_digest,
            scope_runtime_binding=runtime_binding,
        )

    def assert_current(self) -> None:
        """Re-resolve all selected identities and the current prompt contract."""

        current = type(self).for_provider_free_synthetic_test(
            application_profile=self.application_profile
        )
        if self != current:
            raise ValueError("ordinary scope-test application or feature binding is stale")
        self.scope_runtime_binding.assert_current(
            semantic_profile_id=self.scope_semantic_profile_id,
            semantic_profile_digest=self.scope_semantic_profile_digest,
        )


@dataclass(frozen=True, slots=True)
class OrdinaryHierarchicalQuestionExecutor:
    store: DocumentLibraryStore
    inventory_store: ContextInventoryArtifactStore
    checkpoint_store: PersistentSourceScopeCheckpointStore
    retrieval_profile_id: str
    retrieval_profile_digest: str

    def execute_provider_free_scope_test(
        self,
        context: OrdinaryHierarchicalQuestionContext,
        *,
        binding: OrdinaryScopeExecutionBinding,
    ) -> HierarchicalDocumentExecution:
        """Run the ordinary bounded route through scope reading with no answer authority."""

        binding.assert_current()
        if (
            self.retrieval_profile_id != binding.retrieval_profile_id
            or self.retrieval_profile_digest != binding.retrieval_profile_digest
        ):
            raise ValueError("executor retrieval identity differs from the selected application")
        base_runtime = context.semantic_runtime
        if not isinstance(base_runtime, SemanticRuntime):
            raise ValueError("provider-free scope test requires a semantic runtime")
        if base_runtime.semantic_profile_id != binding.semantic_profile_id:
            raise ValueError("provider-free runtime semantic identity differs from the selected app")
        if base_runtime.provider.identity.provider != SemanticProviderKind.test_stub:
            raise ValueError("provider-free scope test requires a test-stub provider")
        if base_runtime.durable_attempt_runner is not None:
            raise ValueError("provider-free scope test cannot use a durable attempt runner")

        access_digest = ordinary_inventory_access_digest(context.allowed_access_scope)
        try:
            inventory = self.inventory_store.open_for_snapshot(
                snapshot=context.snapshot,
                profile=CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2,
                access_partition_digest=access_digest,
            ).manifest
        except (FileNotFoundError, OSError, ValueError) as exc:
            raise ValueError(
                "provider-free scope test requires a current inventory for this generation and access scope"
            ) from exc
        if (
            inventory.generation_id != context.snapshot.generation.generation_id
            or inventory.access_partition_digest != access_digest
            or inventory.profile_id
            != CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2.profile_id
            or inventory.profile_digest
            != CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2.digest
        ):
            raise ValueError("provider-free scope inventory identity differs from the selected context")

        baseline_document_ids = tuple(
            dict.fromkeys(item.document_id for item in context.baseline_observation.source_leaves)
        )
        requested_document_ids = context.question_plan.adaptive_context_document_ids
        candidate_document_ids = tuple(
            document_id
            for document_id in baseline_document_ids
            if not requested_document_ids or document_id in requested_document_ids
        )[:4]
        if not candidate_document_ids:
            raise ValueError("provider-free scope test has no ordinary-route candidate document")

        route = OrdinaryHybridRouteAdmission.create(
            generation_id=context.snapshot.generation.generation_id,
            access_scope_digest=access_digest,
            retrieval_profile_id=binding.retrieval_profile_id,
            retrieval_profile_digest=binding.retrieval_profile_digest,
            baseline_observation_digest=_baseline_observation_digest(context),
            allowed_document_ids=candidate_document_ids,
        )
        metadata = build_reading_strategy_inventory_metadata(
            route_allowlist=route,
            inventory=inventory,
        )
        proposal = ReadingStrategyProposal.create(
            request_id=context.request_id,
            route_allowlist_digest=route.admission_digest,
            inventory_metadata_digest=metadata.metadata_digest,
            candidate_document_ids=candidate_document_ids,
            strategy="adaptive_complete_or_hierarchical",
            rationale_code="provider_free_synthetic_scope_test",
        )
        scope_runtime = _scope_runtime(
            base_runtime,
            selected_semantic_profile_id=binding.scope_semantic_profile_id,
            semantic_profile_digest=binding.scope_semantic_profile_digest,
            scope_binding=binding.scope_runtime_binding,
        )
        policy = HierarchicalDocumentExecutionPolicy(
            identity=HierarchicalDocumentExecutionIdentity(
                application_profile_id=binding.application_profile_id,
                application_profile_digest=binding.application_profile_digest,
                semantic_profile_id=binding.scope_semantic_profile_id,
                semantic_profile_digest=binding.scope_semantic_profile_digest,
            )
        )
        return execute_hierarchical_document_candidate(
            baseline_observation=context.baseline_observation,
            proposal=proposal,
            route_allowlist=route,
            routing_readiness=None,
            snapshot=context.snapshot,
            inventory=inventory,
            question=context.question.question,
            requirements=_requirements(context),
            application_profile_id=binding.application_profile_id,
            application_profile_digest=binding.application_profile_digest,
            semantic_profile_digest=binding.scope_semantic_profile_digest,
            disclosure_policy_digest=canonical_digest(
                {
                    "purpose": "provider_free_synthetic_scope_reading_only",
                    "provider": base_runtime.provider.identity.provider.value,
                    "application_profile_digest": binding.application_profile_digest,
                }
            ),
            scope_runtime=scope_runtime,
            checkpoint_store=self.checkpoint_store,
            answer_slice=context.answer_slice,
            answer_contract=None,
            cancellation=context.cancellation.event,
            progress=context.progress,
            disclosure_allowed=True,
            execution_mode="provider_free_test",
            execution_policy=policy,
        )

    def __call__(
        self,
        context: OrdinaryHierarchicalQuestionContext,
    ) -> OrdinaryHierarchicalAnswerBridge | None:
        base_runtime = context.semantic_runtime
        if not isinstance(base_runtime, SemanticRuntime):
            _report_focused_fallback(
                context,
                safe_message=(
                    "Bounded document reading is unavailable for this request, so the "
                    "protected focused answer path is continuing."
                ),
            )
            return None
        candidate = hierarchical_document_candidate_application_profile()
        if (
            self.retrieval_profile_id != candidate.base_retrieval_profile_id
            or self.retrieval_profile_digest != candidate.base_retrieval_profile_digest
            or not authorized_service_identity_matches(
                base_runtime.provider.identity,
                candidate.scope_semantic_provider_identity,
            )
        ):
            _report_focused_fallback(
                context,
                safe_message=(
                    "The active model boundary does not match the bounded document "
                    "reader, so the protected focused answer path is continuing."
                ),
            )
            return None
        access_digest = ordinary_inventory_access_digest(context.allowed_access_scope)
        try:
            inventory = self.inventory_store.open_for_snapshot(
                snapshot=context.snapshot,
                profile=CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2,
                access_partition_digest=access_digest,
            ).manifest
        except (FileNotFoundError, OSError, ValueError):
            _report_focused_fallback(
                context,
                safe_message=(
                    "The document-reading inventory is not ready for this request, so "
                    "the protected focused answer path is continuing."
                ),
            )
            return None

        baseline_document_ids = tuple(
            dict.fromkeys(item.document_id for item in context.baseline_observation.source_leaves)
        )
        requested_document_ids = context.question_plan.adaptive_context_document_ids
        candidate_document_ids = tuple(
            document_id
            for document_id in baseline_document_ids
            if not requested_document_ids or document_id in requested_document_ids
        )[:4]
        if not candidate_document_ids:
            _report_focused_fallback(
                context,
                safe_message=(
                    "No document passed the bounded document-selection checks, so the "
                    "protected focused answer path is continuing."
                ),
            )
            return None
        route = OrdinaryHybridRouteAdmission.create(
            generation_id=context.snapshot.generation.generation_id,
            access_scope_digest=access_digest,
            retrieval_profile_id=self.retrieval_profile_id,
            retrieval_profile_digest=self.retrieval_profile_digest,
            baseline_observation_digest=_baseline_observation_digest(context),
            allowed_document_ids=candidate_document_ids,
        )
        metadata = build_reading_strategy_inventory_metadata(
            route_allowlist=route,
            inventory=inventory,
        )
        proposal = ReadingStrategyProposal.create(
            request_id=context.request_id,
            route_allowlist_digest=route.admission_digest,
            inventory_metadata_digest=metadata.metadata_digest,
            candidate_document_ids=candidate_document_ids,
            strategy="adaptive_complete_or_hierarchical",
            rationale_code="ordinary_hybrid_route_selected_document",
        )
        requirements = _requirements(context)
        disclosure_policy_digest = canonical_digest(
            {
                "policy": "ordinary-provider-data-use.v1",
                "provider": base_runtime.provider.identity.provider.value,
                "allowed": True,
            }
        )
        execution = execute_hierarchical_document_candidate(
            baseline_observation=context.baseline_observation,
            proposal=proposal,
            route_allowlist=route,
            routing_readiness=None,
            snapshot=context.snapshot,
            inventory=inventory,
            question=context.question.question,
            requirements=requirements,
            application_profile_id=candidate.profile_id,
            application_profile_digest=candidate.profile_digest,
            semantic_profile_digest=candidate.scope_semantic_profile_digest,
            disclosure_policy_digest=disclosure_policy_digest,
            scope_runtime=_scope_runtime(
                base_runtime,
                semantic_profile_digest=candidate.scope_semantic_profile_digest,
            ),
            checkpoint_store=self.checkpoint_store,
            answer_slice=context.answer_slice,
            answer_contract=_hierarchical_answer_contract(context),
            citation_label_by_source_leaf_id=_citation_label_by_source_leaf_id(
                source_leaves=context.snapshot.leaves,
                document_name_by_id={
                    item.document_id: item.original_name
                    for item in context.snapshot.documents
                },
            ),
            cancellation=context.cancellation.event,
            progress=context.progress,
            disclosure_allowed=True,
            execution_mode="authorized_service",
        )
        if execution.trace.disposition not in {
            HierarchicalDocumentExecutionDisposition.answer_complete,
            HierarchicalDocumentExecutionDisposition.answer_partial,
        }:
            return None
        if not isinstance(execution.answer, SemanticVerticalAnswer):
            raise ValueError("hierarchical answer authority returned another contract")
        try:
            return self._answer_bridge(context, execution.answer, execution)
        except Exception:
            LOGGER.exception("hierarchical answer projection failed")
            raise

    def _answer_bridge(
        self,
        context: OrdinaryHierarchicalQuestionContext,
        answer: SemanticVerticalAnswer,
        execution: HierarchicalDocumentExecution,
    ) -> OrdinaryHierarchicalAnswerBridge:
        citation_projection = self.store.load_citation_projection(
            context.snapshot.generation.generation_id
        )
        citation_by_leaf_id = _citation_evidence_by_source_leaf_id(
            source_leaves=context.snapshot.leaves,
            citation_projection=citation_projection,
        )
        evidence_by_alias = {
            source.evidence_alias: citation_by_leaf_id[source.source_leaf_id]
            for work in execution.compiled_work
            for source in work.sources
            if not source.non_evidence and source.source_leaf_id in citation_by_leaf_id
        }
        _resolve_citation_evidence_ids(
            evidence_by_alias,
            answer.evidence_pack.evidence_aliases,
        )
        exact_evidence_by_alias = {
            alias: evidence_by_alias[alias] for alias in answer.evidence_pack.evidence_aliases
        }
        details = project_hierarchical_document_technical_details(
            trace=execution.trace,
            consolidation=execution.consolidation,
        )
        return OrdinaryHierarchicalAnswerBridge(
            semantic_answer=answer,
            execution=execution,
            semantic_evidence_id_by_alias=exact_evidence_by_alias,
            technical_details=details.model_dump(mode="python"),
        )


def build_ordinary_hierarchical_question_executor(
    *,
    store: DocumentLibraryStore,
    retrieval_profile_id: str,
    retrieval_profile_digest: str,
) -> OrdinaryHierarchicalQuestionExecutor:
    artifact_root = store.root / "derived" / "hierarchical-document-reading"
    return OrdinaryHierarchicalQuestionExecutor(
        store=store,
        inventory_store=ContextInventoryArtifactStore(artifact_root),
        checkpoint_store=PersistentSourceScopeCheckpointStore(artifact_root),
        retrieval_profile_id=retrieval_profile_id,
        retrieval_profile_digest=retrieval_profile_digest,
    )


__all__ = [
    "OrdinaryHierarchicalQuestionExecutor",
    "build_ordinary_hierarchical_question_executor",
    "ordinary_inventory_access_digest",
]
