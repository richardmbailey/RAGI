"""Content-safe capability and rollback projection for hierarchical reading."""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from super_rag.library.application_profiles import (
    ApplicationRuntimeProfile,
    application_runtime_profile_by_id,
    hierarchical_document_candidate_application_profile,
    resolve_application_runtime_profile,
)
from super_rag.library.store import DocumentLibraryStore
from super_rag.ragi.contracts import (
    SHA256_PATTERN,
    HierarchicalDocumentReadingCapabilityV4,
    HierarchicalDocumentReadingCapabilityView,
    HierarchicalDocumentReadingLimitsV4,
    HierarchicalDocumentReadingRollbackV4,
    HierarchicalDocumentRollbackView,
    HierarchicalDocumentTechnicalDetailsView,
)
from super_rag.retrieval.context_inventory import (
    CODEPOINT_CONTEXT_INVENTORY_PROFILE_V1,
    CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2,
    CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V1,
    CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2,
    ContextInventoryManifest,
    ContextInventoryProfile,
    ContextInventoryReadiness,
    ContextInventoryState,
)
from super_rag.retrieval.contracts import GenerationRef, canonical_digest
from super_rag.retrieval.finding_consolidation import FindingConsolidationResult
from super_rag.retrieval.hierarchical_document_runtime import (
    HierarchicalDocumentExecutionTrace,
)
from super_rag.semantic.profiles import semantic_pipeline_profile_by_id


class HierarchicalDocumentFeatureRegistrationV4(BaseModel):
    """Code-registered, reviewed identities for a general hierarchy feature."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi-hierarchical-document-feature-registration.v4"] = (
        "ragi-hierarchical-document-feature-registration.v4"
    )
    profile_id: str = Field(min_length=1, max_length=500)
    application_profile_id: str = Field(min_length=1, max_length=500)
    application_profile_digest: str = Field(pattern=SHA256_PATTERN)
    semantic_profile_id: str = Field(min_length=1, max_length=300)
    semantic_profile_digest: str = Field(pattern=SHA256_PATTERN)
    retrieval_profile_id: str = Field(min_length=1, max_length=300)
    retrieval_profile_digest: str = Field(pattern=SHA256_PATTERN)
    scope_semantic_profile_id: str = Field(min_length=1, max_length=300)
    scope_semantic_profile_digest: str = Field(pattern=SHA256_PATTERN)
    prompt_profile_id: str = Field(min_length=1, max_length=300)
    prompt_profile_digest: str = Field(pattern=SHA256_PATTERN)
    accounting_profile_id: str = Field(min_length=1, max_length=300)
    accounting_profile_digest: str = Field(pattern=SHA256_PATTERN)
    executor_id: str = Field(min_length=1, max_length=500)
    source_class: str = Field(min_length=1, max_length=200)
    disclosure_purpose: str = Field(min_length=1, max_length=500)
    limits: HierarchicalDocumentReadingLimitsV4 = Field(
        default_factory=HierarchicalDocumentReadingLimitsV4
    )

    @property
    def profile_digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class HierarchicalDocumentExecutorFeatureBindingV4(BaseModel):
    """Feature and prompt scope an executor implementation declares that it runs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi-hierarchical-document-executor-feature-binding.v4"] = (
        "ragi-hierarchical-document-executor-feature-binding.v4"
    )
    executor_id: str = Field(min_length=1, max_length=500)
    application_profile_id: str = Field(min_length=1, max_length=500)
    application_profile_digest: str = Field(pattern=SHA256_PATTERN)
    feature_profile_id: str = Field(min_length=1, max_length=500)
    feature_profile_digest: str = Field(pattern=SHA256_PATTERN)
    semantic_profile_id: str = Field(min_length=1, max_length=300)
    semantic_profile_digest: str = Field(pattern=SHA256_PATTERN)
    retrieval_profile_id: str = Field(min_length=1, max_length=300)
    retrieval_profile_digest: str = Field(pattern=SHA256_PATTERN)
    prompt_profile_id: str = Field(min_length=1, max_length=300)
    prompt_profile_digest: str = Field(pattern=SHA256_PATTERN)

    @property
    def binding_digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


# Production must add a reviewed, general profile here before v4 can report ready.
# Keeping the registry empty is intentional: a request-supplied identity cannot register itself.
_REVIEWED_HIERARCHICAL_FEATURES_V4: Mapping[
    str, HierarchicalDocumentFeatureRegistrationV4
] = MappingProxyType({})


def _resolve_reviewed_hierarchical_feature_v4(
    profile_id: str,
) -> HierarchicalDocumentFeatureRegistrationV4 | None:
    return _REVIEWED_HIERARCHICAL_FEATURES_V4.get(profile_id)

CANDIDATE_APPLICATION_PROFILE_ID: Literal["ragi-application-v0.1"] = "ragi-application-v0.1"
CURRENT_BASE_SEMANTIC_PROFILE_ID: Literal["ragi-codex-semantic-pipeline.v46"] = (
    "ragi-codex-semantic-pipeline.v46"
)
CURRENT_HYBRID_RETRIEVAL_PROFILE_ID: Literal["ragi-learned-hybrid-qwen3-4b-protected-rrf.v1"] = (
    "ragi-learned-hybrid-qwen3-4b-protected-rrf.v1"
)


def _rollback(
    *,
    baseline_application_profile_id: Literal["ragi-application-codex-semantic-v47"],
    baseline_application_profile_digest: str,
    ordinary_profile_unchanged: bool,
) -> HierarchicalDocumentRollbackView:
    seed = {
        "schema_version": "ragi-api.v1",
        "rollback_version": "ragi-hierarchical-document-rollback.v1",
        "action": "deactivate_hierarchical_document_candidate",
        "retained_inventories": True,
        "retained_checkpoints": True,
        "retained_observations": True,
        "ordinary_profile_unchanged": ordinary_profile_unchanged,
        "baseline_application_profile_id": baseline_application_profile_id,
        "baseline_application_profile_digest": baseline_application_profile_digest,
        "candidate_application_profile_id": CANDIDATE_APPLICATION_PROFILE_ID,
    }
    digest = canonical_digest(seed)
    return HierarchicalDocumentRollbackView.model_validate(
        seed
        | {
            "rollback_record_id": "hierarchical-rollback:" + digest.removeprefix("sha256:")[:48],
            "rollback_record_digest": digest,
        }
    )


def build_hierarchical_document_reading_capability(
    *,
    inventory: ContextInventoryReadiness,
    accounting_profile: ContextInventoryProfile,
    baseline_application_profile_id: Literal["ragi-application-codex-semantic-v47"],
    baseline_application_profile_digest: str,
    explicit_development_enabled: bool = False,
    selected_for_ordinary_questions: bool = False,
    ordinary_executor_connected: bool = False,
    remote_disclosure_authorized: bool = False,
    deactivated: bool = False,
) -> HierarchicalDocumentReadingCapabilityView:
    """Project authenticated v0.1 readiness and its protected fallback state."""

    inventory = ContextInventoryReadiness.model_validate(inventory.model_dump(mode="python"))
    accounting_profile = ContextInventoryProfile.model_validate(
        accounting_profile.model_dump(mode="python")
    )
    baseline = application_runtime_profile_by_id(baseline_application_profile_id)
    candidate = hierarchical_document_candidate_application_profile()
    if (
        baseline_application_profile_id != baseline.profile_id
        or baseline_application_profile_digest != baseline.profile_digest
    ):
        raise ValueError("hierarchical capability baseline application identity differs")
    if inventory.profile_digest != accounting_profile.digest:
        raise ValueError("hierarchical capability inventory profile differs")
    if (
        baseline.semantic_pipeline_profile_id != CURRENT_BASE_SEMANTIC_PROFILE_ID
        or baseline.retrieval_profile_id != CURRENT_HYBRID_RETRIEVAL_PROFILE_ID
    ):
        raise ValueError("hierarchical capability base no longer matches selected hybrid")
    effective_ordinary_selection = (
        selected_for_ordinary_questions and ordinary_executor_connected
    )
    if deactivated:
        state: Literal["inactive", "ready", "not_ready", "deactivated"] = "deactivated"
        limitation = "hierarchical_document_candidate_deactivated"
    elif selected_for_ordinary_questions and not ordinary_executor_connected:
        state = "not_ready"
        limitation = "hierarchical_document_executor_not_connected"
    elif not (explicit_development_enabled or effective_ordinary_selection):
        state = "inactive"
        limitation = "hierarchical_document_candidate_not_selected"
    elif (
        inventory.state == ContextInventoryState.ready
        and accounting_profile.accounting_disposition.value != "unavailable"
    ):
        state = "ready"
        limitation = None
    else:
        state = "not_ready"
        limitation = inventory.closed_reason or "context_inventory_not_ready"
    inventory_state: Literal["unavailable", "ready", "deactivated"] = (
        "deactivated"
        if inventory.state == ContextInventoryState.deactivated
        else "ready"
        if inventory.state == ContextInventoryState.ready
        else "unavailable"
    )
    return HierarchicalDocumentReadingCapabilityView(
        activation=(
            "ordinary_guarded" if selected_for_ordinary_questions else "explicit_development_only"
        ),
        selected_for_ordinary_questions=effective_ordinary_selection,
        candidate_application_profile_digest=candidate.profile_digest,
        candidate_semantic_profile_digest=candidate.scope_semantic_profile_digest,
        candidate_release_status=candidate.release_status,
        base_application_profile_id=baseline.profile_id,
        base_semantic_profile_id=CURRENT_BASE_SEMANTIC_PROFILE_ID,
        base_retrieval_profile_id=CURRENT_HYBRID_RETRIEVAL_PROFILE_ID,
        base_retrieval_profile_digest=baseline.retrieval_profile_digest,
        hybrid_retrieval_inherited=True,
        state=state,
        inventory_state=inventory_state,
        inventory_manifest_digest=inventory.manifest_digest,
        accounting_profile_id=accounting_profile.profile_id,
        accounting_profile_digest=accounting_profile.digest,
        accounting_disposition=accounting_profile.accounting_disposition.value,
        remote_disclosure_authorized=remote_disclosure_authorized,
        limitation_code=limitation,
        rollback=_rollback(
            baseline_application_profile_id=baseline_application_profile_id,
            baseline_application_profile_digest=baseline_application_profile_digest,
            ordinary_profile_unchanged=not effective_ordinary_selection,
        ),
    )


def _rollback_v4(application: ApplicationRuntimeProfile, *, selected: bool):
    if application.base_profile_id == application.profile_id:
        return None
    try:
        predecessor = application_runtime_profile_by_id(application.base_profile_id)
    except ValueError:
        return None
    seed = {
        "schema_version": "ragi-api.v1",
        "rollback_version": "ragi-hierarchical-document-rollback.v2",
        "action": "deactivate_hierarchical_document_candidate",
        "retained_inventories": True,
        "retained_checkpoints": True,
        "retained_observations": True,
        "ordinary_profile_unchanged": not selected,
        "predecessor_application_profile_id": predecessor.profile_id,
        "predecessor_application_profile_digest": predecessor.profile_digest,
        "candidate_application_profile_id": application.profile_id,
        "candidate_application_profile_digest": application.profile_digest,
    }
    digest = canonical_digest(seed)
    return HierarchicalDocumentReadingRollbackV4.model_validate(
        seed
        | {
            "rollback_record_id": "hierarchical-rollback:" + digest.removeprefix("sha256:")[:48],
            "rollback_record_digest": digest,
        }
    )


def _inventory_profiles_by_digest() -> dict[str, ContextInventoryProfile]:
    profiles = (
        CODEPOINT_CONTEXT_INVENTORY_PROFILE_V1,
        CODEPOINT_CONTEXT_INVENTORY_PROFILE_V2,
        CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V1,
        CODEX_LUNA_BYTE_BOUND_CONTEXT_INVENTORY_PROFILE_V2,
    )
    return {profile.digest: profile for profile in profiles}


def _executor_identity(executor: object) -> str:
    cls = type(executor)
    return f"{cls.__module__}.{cls.__qualname__}"


def _is_sha256_digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(SHA256_PATTERN, value) is not None


def _resolve_authenticated_application_profile_v4(
    *,
    profile_id: str,
    profile_digest: str,
    supplied_profile: ApplicationRuntimeProfile | None,
) -> ApplicationRuntimeProfile:
    """Re-resolve named or composed application profiles from registered components."""

    if supplied_profile is None:
        profile = application_runtime_profile_by_id(profile_id)
    else:
        profile = ApplicationRuntimeProfile.model_validate(
            supplied_profile.model_dump(mode="python")
        )
        if profile.profile_id != profile_id or profile.profile_digest != profile_digest:
            raise ValueError("supplied application profile identity differs")
        try:
            named = application_runtime_profile_by_id(profile.profile_id)
        except ValueError:
            named = None
        if named is not None:
            if named.profile_digest != profile.profile_digest:
                raise ValueError("named application profile digest differs")
            profile = named
        else:
            profile = resolve_application_runtime_profile(
                profile.base_profile_id,
                semantic_profile_id=profile.semantic_pipeline_profile_id,
                retrieval_profile_id=profile.retrieval_profile_id,
                evidence_lane_profile_id=profile.evidence_lane_profile_id,
                efficiency_profile_id=profile.efficiency_profile_id,
                request_budget=profile.request_budget,
            )
    if profile.profile_id != profile_id or profile.profile_digest != profile_digest:
        raise ValueError("application profile does not resolve to the supplied identity")
    return profile


def _executor_binding_digest(
    *,
    application: ApplicationRuntimeProfile,
    feature: HierarchicalDocumentFeatureRegistrationV4,
    body_digest: str,
    generation: GenerationRef,
    executor_id: str,
) -> str:
    return canonical_digest(
        {
            "schema_version": "ragi-hierarchical-document-executor-binding.v1",
            "application_profile_id": application.profile_id,
            "application_profile_digest": application.profile_digest,
            "feature_profile_id": feature.profile_id,
            "feature_profile_digest": feature.profile_digest,
            "semantic_profile_id": application.semantic_pipeline_profile_id,
            "semantic_profile_digest": application.semantic_pipeline_profile_digest,
            "retrieval_profile_id": application.retrieval_profile_id,
            "retrieval_profile_digest": application.retrieval_profile_digest,
            "active_body_digest": body_digest,
            "active_generation_id": generation.generation_id,
            "active_generation_digest": generation.manifest_digest,
            "executor_id": executor_id,
        }
    )


def _executor_declares_feature_binding_v4(
    *,
    executor: object,
    application: ApplicationRuntimeProfile,
    feature: HierarchicalDocumentFeatureRegistrationV4,
    executor_id: str,
) -> HierarchicalDocumentExecutorFeatureBindingV4 | None:
    declared = getattr(executor, "hierarchical_document_feature_binding_v4", None)
    if not isinstance(declared, HierarchicalDocumentExecutorFeatureBindingV4):
        return None
    try:
        binding = HierarchicalDocumentExecutorFeatureBindingV4.model_validate(
            declared.model_dump(mode="python")
        )
    except (AttributeError, TypeError, ValueError):
        return None
    expected = HierarchicalDocumentExecutorFeatureBindingV4(
        executor_id=executor_id,
        application_profile_id=application.profile_id,
        application_profile_digest=application.profile_digest,
        feature_profile_id=feature.profile_id,
        feature_profile_digest=feature.profile_digest,
        semantic_profile_id=feature.scope_semantic_profile_id,
        semantic_profile_digest=feature.scope_semantic_profile_digest,
        retrieval_profile_id=application.retrieval_profile_id,
        retrieval_profile_digest=application.retrieval_profile_digest,
        prompt_profile_id=feature.prompt_profile_id,
        prompt_profile_digest=feature.prompt_profile_digest,
    )
    return binding if binding == expected else None


def build_hierarchical_document_reading_capability_v4(
    *,
    application_profile_id: str,
    application_profile_digest: str,
    feature_profile_id: str,
    feature_profile_digest: str,
    application_profile: ApplicationRuntimeProfile | None = None,
    active_body_digest: str | None = None,
    active_access_partition_digest: str | None = None,
    active_session_id: str | None = None,
    active_session_nonce_digest: str | None = None,
    inventory: ContextInventoryReadiness | None = None,
    inventory_manifest: ContextInventoryManifest | None = None,
    accounting_profile: ContextInventoryProfile | None = None,
    active_library_store: DocumentLibraryStore | None = None,
    ordinary_executor: object | None = None,
    disclosure_grant: object | None = None,
    disclosure_verifier: object | None = None,
    selected_for_ordinary_questions: bool = False,
    deactivated: bool = False,
) -> HierarchicalDocumentReadingCapabilityV4:
    """Build v4 readiness from registered profiles and the live assembled runtime.

    The v4 feature registry is code-owned and starts empty. A profile identifier
    supplied by a caller cannot add itself to that registry or make the feature
    ready. The current store and executor are supplied by the active API assembly.
    The API must derive readiness from trusted runtime state. Caller-supplied
    reports cannot establish readiness.
    """

    application: ApplicationRuntimeProfile | None = None
    feature: HierarchicalDocumentFeatureRegistrationV4 | None = None
    rollback = None
    limitation = "application_profile_not_authenticated"
    inventory_state: Literal["unavailable", "ready", "deactivated"] = "unavailable"
    executor_state: Literal["unavailable", "disconnected", "connected"] = "unavailable"
    disclosure_state: Literal["unavailable", "denied", "verified_authorized"] = "unavailable"
    executor_id: str | None = None
    executor_digest: str | None = None
    executor_feature_binding_state: Literal["unavailable", "verified"] = "unavailable"
    executor_feature_binding_digest: str | None = None
    grant_digest: str | None = None
    disclosure_binding_digest: str | None = None
    disclosure_decision_digest: str | None = None
    generation: GenerationRef | None = None
    snapshot = None
    manifest: ContextInventoryManifest | None = None
    profile: ContextInventoryProfile | None = None
    scope_semantic = None
    inventory_matches_active = False

    try:
        candidate_application = _resolve_authenticated_application_profile_v4(
            profile_id=application_profile_id,
            profile_digest=application_profile_digest,
            supplied_profile=application_profile,
        )
        application = candidate_application
    except (TypeError, ValueError):
        limitation = "application_profile_not_authenticated"

    if application is not None:
        rollback = _rollback_v4(application, selected=selected_for_ordinary_questions)
        registered = _resolve_reviewed_hierarchical_feature_v4(feature_profile_id)
        if registered is None:
            limitation = "hierarchical_feature_profile_not_registered"
        elif registered.profile_digest != feature_profile_digest:
            limitation = "hierarchical_feature_profile_digest_differs"
        elif (
            registered.application_profile_id != application.profile_id
            or registered.application_profile_digest != application.profile_digest
            or registered.semantic_profile_id != application.semantic_pipeline_profile_id
            or registered.semantic_profile_digest != application.semantic_pipeline_profile_digest
            or registered.retrieval_profile_id != application.retrieval_profile_id
            or registered.retrieval_profile_digest != application.retrieval_profile_digest
        ):
            limitation = "hierarchical_feature_application_binding_differs"
        else:
            try:
                resolved_scope = semantic_pipeline_profile_by_id(
                    registered.scope_semantic_profile_id
                )
            except ValueError:
                limitation = "hierarchical_scope_semantic_profile_not_authenticated"
            else:
                if resolved_scope.profile_digest != registered.scope_semantic_profile_digest:
                    limitation = "hierarchical_scope_semantic_profile_digest_differs"
                else:
                    feature = registered
                    scope_semantic = resolved_scope
                    limitation = "hierarchical_capability_not_selected"

    if deactivated:
        limitation = "hierarchical_document_candidate_deactivated"
        inventory_state = "deactivated"
    elif not selected_for_ordinary_questions:
        limitation = "hierarchical_capability_not_selected"

    if (
        not deactivated
        and selected_for_ordinary_questions
        and application is not None
        and feature is not None
        and scope_semantic is not None
    ):
        if application.base_profile_id == application.profile_id or rollback is None:
            limitation = "hierarchical_application_has_no_authenticated_predecessor"
        elif not _is_sha256_digest(active_body_digest):
            limitation = "active_body_identity_unavailable"
        elif (
            not _is_sha256_digest(active_access_partition_digest)
        ):
            limitation = "active_access_partition_unavailable"
        elif (
            not isinstance(active_session_id, str)
            or not active_session_id
            or not _is_sha256_digest(active_session_nonce_digest)
        ):
            limitation = "active_disclosure_session_unavailable"
        elif inventory is None or inventory_manifest is None or accounting_profile is None:
            limitation = "context_inventory_not_available"
        else:
            try:
                inventory = ContextInventoryReadiness.model_validate(
                    inventory.model_dump(mode="python")
                )
                manifest = ContextInventoryManifest.model_validate(
                    inventory_manifest.model_dump(mode="python")
                )
                profile = ContextInventoryProfile.model_validate(
                    accounting_profile.model_dump(mode="python")
                )
            except (AttributeError, TypeError, ValueError):
                limitation = "context_inventory_artifact_invalid"
            else:
                trusted_profiles = _inventory_profiles_by_digest()
                trusted_profile = trusted_profiles.get(profile.digest)
                if trusted_profile != profile:
                    limitation = "context_inventory_profile_not_registered"
                elif (
                    feature.accounting_profile_id != profile.profile_id
                    or feature.accounting_profile_digest != profile.digest
                ):
                    limitation = "context_inventory_profile_differs_from_feature"
                elif inventory.state != ContextInventoryState.ready:
                    limitation = inventory.closed_reason or "context_inventory_not_ready"
                    if inventory.state == ContextInventoryState.deactivated:
                        inventory_state = "deactivated"
                elif not isinstance(active_library_store, DocumentLibraryStore):
                    limitation = "active_library_store_unavailable"
                else:
                    try:
                        snapshot = active_library_store.active_snapshot()
                    except (AttributeError, OSError, TypeError, ValueError):
                        snapshot = None
                    if snapshot is None:
                        limitation = "active_corpus_unavailable"
                    else:
                        generation = GenerationRef.model_validate(
                            snapshot.generation.model_dump(mode="python")
                        )
                        paragraph_digest = canonical_digest(
                            [
                                item.model_dump(mode="json")
                                for item in snapshot.paragraph_artifacts
                            ]
                        )
                        inventory_matches_active = (
                            inventory.generation_id == generation.generation_id
                            and inventory.profile_digest == profile.digest
                            and inventory.access_partition_digest
                            == active_access_partition_digest
                            and inventory.manifest_digest == manifest.manifest_digest
                            and manifest.generation_id == generation.generation_id
                            and manifest.corpus_manifest_digest == generation.manifest_digest
                            and manifest.corpus_root_digest == generation.corpus_root_digest
                            and manifest.paragraph_artifacts_digest == paragraph_digest
                            and manifest.access_partition_digest
                            == active_access_partition_digest
                            and manifest.profile_digest == profile.digest
                            and manifest.accounting_profile_id == profile.accounting_profile_id
                            and manifest.accounting_disposition == profile.accounting_disposition
                        )
                        if not inventory_matches_active:
                            limitation = "context_inventory_active_scope_binding_differs"
                        else:
                            inventory_state = "ready"
                            limitation = "hierarchical_executor_not_connected"

    if (
        not deactivated
        and selected_for_ordinary_questions
        and application is not None
        and feature is not None
        and scope_semantic is not None
        and inventory_matches_active
        and snapshot is not None
        and generation is not None
        and manifest is not None
        and profile is not None
    ):
        from super_rag.library.ordinary_hierarchical import (
            OrdinaryHierarchicalQuestionExecutor,
        )

        executor_context_matches = (
            isinstance(ordinary_executor, OrdinaryHierarchicalQuestionExecutor)
            and type(ordinary_executor) is OrdinaryHierarchicalQuestionExecutor
            and ordinary_executor.store is active_library_store
            and ordinary_executor.retrieval_profile_id == application.retrieval_profile_id
            and ordinary_executor.retrieval_profile_digest
            == application.retrieval_profile_digest
            and _executor_identity(ordinary_executor) == feature.executor_id
        )
        declared_feature_binding = getattr(
            ordinary_executor,
            "hierarchical_document_feature_binding_v4",
            None,
        )
        executor_feature_binding = _executor_declares_feature_binding_v4(
            executor=ordinary_executor,
            application=application,
            feature=feature,
            executor_id=feature.executor_id,
        )
        connected_executor = executor_context_matches and executor_feature_binding is not None
        if executor_context_matches:
            executor_id = _executor_identity(ordinary_executor)
            executor_digest = _executor_binding_digest(
                application=application,
                feature=feature,
                body_digest=active_body_digest or "",
                generation=generation,
                executor_id=executor_id,
            )
            executor_state = "connected"
            if executor_feature_binding is not None:
                executor_feature_binding_state = "verified"
                executor_feature_binding_digest = executor_feature_binding.binding_digest
                limitation = "serving_disclosure_authority_unavailable"
            elif declared_feature_binding is None:
                limitation = "hierarchical_executor_feature_binding_unavailable"
            else:
                limitation = "hierarchical_executor_feature_binding_differs"
        else:
            executor_state = "disconnected"
            limitation = "hierarchical_executor_not_connected"

        if executor_context_matches and active_body_digest and active_access_partition_digest:
            try:
                from super_rag.semantic.serving_disclosure_authority import (
                    ServingDisclosureBinding,
                    ServingDisclosureGrant,
                    ServingDisclosureVerifier,
                    is_verified_serving_disclosure_decision,
                )

                if isinstance(disclosure_grant, ServingDisclosureGrant) and isinstance(
                    disclosure_verifier, ServingDisclosureVerifier
                ):
                    limits = {
                        name: value
                        for name, value in feature.limits.model_dump(mode="python").items()
                        if name != "schema_version"
                    }
                    identity = scope_semantic.execution_identity
                    expected_binding = ServingDisclosureBinding.with_limits(
                        session_id=active_session_id,
                        session_nonce_digest=active_session_nonce_digest,
                        active_generation_id=generation.generation_id,
                        active_generation_digest=generation.manifest_digest,
                        application_id=application.profile_id,
                        application_digest=application.profile_digest,
                        application_body_digest=active_body_digest,
                        feature_id=feature.profile_id,
                        feature_digest=feature.profile_digest,
                        semantic_profile_id=feature.scope_semantic_profile_id,
                        semantic_profile_digest=feature.scope_semantic_profile_digest,
                        retrieval_profile_id=application.retrieval_profile_id,
                        retrieval_profile_digest=application.retrieval_profile_digest,
                        provider_id=identity.provider.value,
                        model_id=identity.requested_model_id,
                        source_class=feature.source_class,
                        corpus_digest=generation.manifest_digest,
                        access_scope_digest=active_access_partition_digest,
                        purpose=feature.disclosure_purpose,
                        limits=limits,
                    )
                    decision = disclosure_verifier.verify(
                        disclosure_grant,
                        expected_binding=expected_binding,
                    )
                    if (
                        is_verified_serving_disclosure_decision(decision)
                        and decision.binding == expected_binding
                        and decision.binding_digest == expected_binding.binding_digest
                    ):
                        if connected_executor:
                            disclosure_state = "verified_authorized"
                            grant_digest = decision.grant_digest
                            disclosure_binding_digest = decision.binding_digest
                            disclosure_decision_digest = decision.decision_digest
                            limitation = ""
                        else:
                            limitation = (
                                "hierarchical_executor_feature_binding_unavailable"
                                if declared_feature_binding is None
                                else "hierarchical_executor_feature_binding_differs"
                            )
                    else:
                        disclosure_state = "denied"
                        limitation = "serving_disclosure_decision_not_verified"
                else:
                    limitation = "serving_disclosure_authority_unavailable"
            except (ImportError, TypeError, ValueError):
                disclosure_state = "denied"
                limitation = "serving_disclosure_authority_not_valid"

    ready = (
        not deactivated
        and selected_for_ordinary_questions
        and application is not None
        and feature is not None
        and scope_semantic is not None
        and inventory_state == "ready"
        and executor_state == "connected"
        and executor_feature_binding_state == "verified"
        and executor_feature_binding_digest is not None
        and disclosure_state == "verified_authorized"
        and bool(
            executor_id
            and executor_digest
            and grant_digest
            and disclosure_binding_digest
            and disclosure_decision_digest
        )
        and bool(rollback)
    )
    state: Literal["inactive", "ready", "not_ready", "deactivated"] = (
        "deactivated"
        if deactivated
        else "ready"
        if ready
        else "inactive"
        if not selected_for_ordinary_questions
        else "not_ready"
    )
    if ready:
        limitation = ""
    elif not limitation:
        limitation = "v4_capability_evidence_incomplete"

    return HierarchicalDocumentReadingCapabilityV4(
        activation=(
            "ordinary_guarded"
            if selected_for_ordinary_questions
            else "explicit_development_only"
        ),
        selected_for_ordinary_questions=selected_for_ordinary_questions,
        state=state,
        application_profile_id=application.profile_id if application is not None else None,
        application_profile_digest=(application.profile_digest if application is not None else None),
        feature_profile_id=feature.profile_id if feature is not None else None,
        feature_profile_digest=feature.profile_digest if feature is not None else None,
        semantic_profile_id=(application.semantic_pipeline_profile_id if application else None),
        semantic_profile_digest=(
            application.semantic_pipeline_profile_digest if application else None
        ),
        retrieval_profile_id=application.retrieval_profile_id if application else None,
        retrieval_profile_digest=application.retrieval_profile_digest if application else None,
        scope_semantic_profile_id=(feature.scope_semantic_profile_id if feature else None),
        scope_semantic_profile_digest=(
            feature.scope_semantic_profile_digest if feature else None
        ),
        prompt_profile_id=feature.prompt_profile_id if feature else None,
        prompt_profile_digest=feature.prompt_profile_digest if feature else None,
        active_body_digest=active_body_digest if application is not None else None,
        active_generation_id=(generation.generation_id if generation is not None else None),
        active_generation_digest=(generation.manifest_digest if generation is not None else None),
        inventory_state=inventory_state,
        inventory_manifest_id=(manifest.inventory_id if inventory_matches_active and manifest else None),
        inventory_manifest_digest=(
            manifest.manifest_digest if inventory_matches_active and manifest else None
        ),
        corpus_manifest_digest=(
            manifest.corpus_manifest_digest if inventory_matches_active and manifest else None
        ),
        paragraph_artifacts_digest=(
            manifest.paragraph_artifacts_digest if inventory_matches_active and manifest else None
        ),
        access_partition_digest=(
            active_access_partition_digest if inventory_matches_active else None
        ),
        accounting_profile_id=profile.profile_id if profile and inventory_matches_active else None,
        accounting_profile_digest=profile.digest if profile and inventory_matches_active else None,
        accounting_disposition=(
            profile.accounting_disposition.value
            if profile and inventory_matches_active
            else "unavailable"
        ),
        executor_state=executor_state,
        executor_id=executor_id,
        executor_binding_digest=executor_digest,
        executor_feature_binding_state=executor_feature_binding_state,
        executor_feature_binding_digest=executor_feature_binding_digest,
        disclosure_state=disclosure_state,
        disclosure_grant_digest=grant_digest,
        disclosure_binding_digest=disclosure_binding_digest,
        disclosure_decision_digest=disclosure_decision_digest,
        limits=feature.limits if feature is not None else HierarchicalDocumentReadingLimitsV4(),
        limitation_code=None if ready else limitation,
        rollback=rollback,
    )


def project_hierarchical_document_technical_details(
    *,
    trace: HierarchicalDocumentExecutionTrace,
    consolidation: FindingConsolidationResult | None,
) -> HierarchicalDocumentTechnicalDetailsView:
    """Project content-free execution facts for a completed message or report."""

    trace = HierarchicalDocumentExecutionTrace.model_validate(trace.model_dump(mode="python"))
    if consolidation is not None:
        consolidation = FindingConsolidationResult.model_validate(
            consolidation.model_dump(mode="python")
        )
    body = consolidation.body if consolidation is not None else None
    return HierarchicalDocumentTechnicalDetailsView(
        details_version="ragi-hierarchical-document-technical-details.v3",
        execution_trace_digest=trace.trace_digest,
        disposition=cast(
            Literal[
                "answer_complete",
                "answer_partial",
                "focused_fallback",
                "cancelled",
                "scope_reading_failed",
                "consolidation_blocked",
                "synthesis_failed",
            ],
            trace.disposition.value,
        ),
        reason_code=trace.reason_code,
        accounting_disposition=trace.accounting_disposition.value,
        input_scope_complete=trace.input_scope_complete,
        document_count=trace.document_count,
        scope_count=trace.scope_count,
        source_unit_count=trace.source_unit_count,
        admitted_input_tokens=trace.admitted_input_tokens,
        disclosed_source_characters=trace.disclosed_source_characters,
        checkpoint_count=len(trace.checkpoint_ids),
        finding_count=trace.finding_count,
        expected_scope_count=trace.expected_scope_count,
        successful_scope_count=trace.successful_scope_count,
        failed_scope_count=trace.failed_scope_count,
        failed_scope_ordinals=trace.failed_scope_ordinals,
        failed_scope_codes=trace.failed_scope_codes,
        validated_finding_count=trace.validated_finding_count,
        rejected_finding_count=trace.rejected_finding_count,
        reduced_confidence_finding_count=trace.reduced_confidence_finding_count,
        reduction_level=body.reduction_level if body is not None else None,
        source_content_recorded=False,
    )


__all__ = [
    "CANDIDATE_APPLICATION_PROFILE_ID",
    "CURRENT_BASE_SEMANTIC_PROFILE_ID",
    "CURRENT_HYBRID_RETRIEVAL_PROFILE_ID",
    "HierarchicalDocumentFeatureRegistrationV4",
    "build_hierarchical_document_reading_capability",
    "build_hierarchical_document_reading_capability_v4",
    "project_hierarchical_document_technical_details",
]
