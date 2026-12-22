"""Wiki search, current-source rehydration, conservative reuse, and invalidation."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from super_rag.retrieval.admission import SourcePolicyRecord
from super_rag.retrieval.contracts import SourceLeafRef, canonical_digest, text_digest
from super_rag.retrieval.contracts.requirements import QuestionRequirementPlan
from super_rag.retrieval.learned_dense import DenseQueryLane
from super_rag.retrieval.learned_retrieval_contracts import (
    EmbeddingBatchItem,
    EmbeddingBatchRequest,
    EmbeddingModelProfile,
    EmbeddingProjectionInput,
    EmbeddingProjectionProfile,
    EmbeddingProvider,
    EmbeddingRepresentationKind,
    project_embedding_passage,
    project_embedding_query,
)
from super_rag.retrieval.local_index import IndexedLeaf, LocalDenseIndex, LocalSearchHit
from super_rag.wiki.admission import WikiAdmissionBundle, normalize_query
from super_rag.wiki.contracts import (
    EXACT_MEMORY_AUDIT_VERSION,
    AnswerSemanticsCompatibilityIdentity,
    AnswerSemanticsCompatibilityReason,
    ExactAnswerCandidateDecision,
    ExactAnswerCandidateOutcome,
    ExactAnswerCandidateReason,
    ExactMemoryAudit,
    WikiAdmissionDecision,
    WikiAdmissionStatus,
    WikiCandidate,
    WikiFreshnessStatus,
    WikiReuseDecision,
    WikiReuseOutcome,
    WikiRevision,
    WikiRevisionStatus,
    current_answer_semantics_compatibility,
    wiki_revision_id_for_payload,
)
from super_rag.wiki.store import WikiStore

WIKI_REUSE_POLICY_VERSION = "wiki-reuse.v2"


class CurrentSourceState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_leaf: SourceLeafRef
    source_text: str = Field(min_length=1, max_length=1_000_000)
    source_policy: SourcePolicyRecord
    tenant_scope: str = Field(min_length=1, max_length=300)
    access_scope: tuple[str, ...] = Field(min_length=1, max_length=100)
    withdrawn: bool = False
    licence_expired: bool = False
    legal_deletion: bool = False
    superseded: bool = False
    conflicting: bool = False
    quarantined: bool = False

    def model_post_init(self, __context: object) -> None:
        if self.source_policy.evidence_id != self.source_leaf.evidence_id:
            raise ValueError("current source policy and leaf identities differ")
        if self.source_policy.generation_id != self.source_leaf.generation_id:
            raise ValueError("current source policy and leaf generations differ")
        if self.source_policy.content_digest != self.source_leaf.content_digest:
            raise ValueError("current source policy and leaf hashes differ")
        if text_digest(self.source_text) != self.source_leaf.content_digest:
            raise ValueError("current source text does not match the source leaf hash")


class WikiSearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    wiki_generation_id: str = Field(min_length=1, max_length=300)
    candidates: tuple[WikiCandidate, ...]
    full_corpus_search_avoided: bool = False
    semantic_scores: dict[str, float] = Field(default_factory=dict)
    semantic_status: Literal[
        "disabled", "skipped_exact", "available", "empty", "failed"
    ] = "disabled"


class WikiSemanticCandidateSelector(Protocol):
    def search(
        self,
        *,
        store: WikiStore,
        wiki_generation_id: str,
        query: str,
        limit: int,
    ) -> dict[str, float]: ...


def find_source_identity_matches(
    source_states: Mapping[str, CurrentSourceState],
    *,
    document_id: str,
    content_digest: str,
    citation_label: str,
) -> tuple[CurrentSourceState, ...]:
    """Find equivalent current sources without forcing lazy maps into memory."""

    finder = getattr(source_states, "find_by_source_identity", None)
    if callable(finder):
        return tuple(
            finder(
                document_id=document_id,
                content_digest=content_digest,
                citation_label=citation_label,
            )
        )
    return tuple(
        candidate
        for candidate in source_states.values()
        if candidate.source_leaf.document_id == document_id
        and candidate.source_leaf.content_digest == content_digest
        and candidate.source_policy.document_id == document_id
        and candidate.source_policy.content_digest == content_digest
        and candidate.source_leaf.citation_label == citation_label
    )


class _WikiLearnedDenseIndex(Protocol):
    @property
    def model_profile(self) -> EmbeddingModelProfile: ...

    @property
    def projection_profile(self) -> EmbeddingProjectionProfile: ...


class _WikiLearnedDenseRuntime(Protocol):
    @property
    def index(self) -> _WikiLearnedDenseIndex: ...

    @property
    def provider(self) -> EmbeddingProvider: ...

    @property
    def cancellation(self) -> threading.Event: ...


class WikiEmbeddingCandidateSelector:
    """Rank active Wiki questions with the configured local embedding model."""

    def __init__(self, learned_dense_runtime: _WikiLearnedDenseRuntime) -> None:
        self.runtime = learned_dense_runtime

    def search(
        self,
        *,
        store: WikiStore,
        wiki_generation_id: str,
        query: str,
        limit: int,
    ) -> dict[str, float]:
        manifest = store.load_manifest(wiki_generation_id)
        index = self.runtime.index
        passages = []
        revisions: list[WikiRevision] = []
        for order, revision_id in enumerate(manifest.entry_revision_ids.values()):
            revision = store.load_revision(revision_id)
            source_leaf_ids = tuple(
                dict.fromkeys(binding.source_leaf_id for binding in revision.citation_bindings)
            )
            if not source_leaf_ids:
                continue
            source = EmbeddingProjectionInput(
                input_id=revision.revision_id,
                generation_id=wiki_generation_id,
                document_id=revision.revision_id,
                representation_id=revision.revision_id,
                representation_kind=EmbeddingRepresentationKind.paragraph_child,
                document_title=revision.title,
                heading_path=(revision.title,),
                content=revision.normalized_query,
                content_digest=text_digest(revision.normalized_query),
                source_leaf_ids=source_leaf_ids,
                access_scope=tuple(revision.access_scope),
                source_order=order,
            )
            passages.append(
                project_embedding_passage(
                    source=source,
                    projection_profile=index.projection_profile,
                    model_profile=index.model_profile,
                )
            )
            revisions.append(revision)
        if not passages:
            return {}
        lane = DenseQueryLane(lane_id="wiki-query", query=query)
        projected_query = project_embedding_query(
            query=query,
            lane_id=lane.lane_id,
            model_profile=index.model_profile,
        )
        passage_items = tuple(
            EmbeddingBatchItem(
                input_id=item.input_id,
                text=item.text,
                text_digest=item.text_digest,
                source_document_ids=(revision.revision_id,),
                source_artifact_ids=item.source_leaf_ids,
            )
            for item, revision in zip(passages, revisions, strict=True)
        )
        query_request = EmbeddingBatchRequest(
            request_id=f"wiki-query:{text_digest(query).removeprefix('sha256:')}",
            purpose="query",
            model_profile_digest=index.model_profile.digest,
            items=(
                EmbeddingBatchItem(
                    input_id=projected_query.input_id,
                    text=projected_query.text,
                    text_digest=projected_query.text_digest,
                ),
            ),
        )
        cancellation = self.runtime.cancellation
        passage_vectors: dict[str, tuple[float, ...]] = {}
        batch_size = index.model_profile.batch_size
        for batch_start in range(0, len(passage_items), batch_size):
            passage_request = EmbeddingBatchRequest(
                request_id=(
                    f"wiki-passages:{wiki_generation_id}:"
                    f"{batch_start // batch_size + 1}"
                ),
                purpose="passage",
                model_profile_digest=index.model_profile.digest,
                items=passage_items[batch_start : batch_start + batch_size],
            )
            passage_result = self.runtime.provider.embed(
                passage_request,
                profile=index.model_profile,
                cancellation=cancellation,
            )
            passage_vectors.update(
                {item.input_id: item.values for item in passage_result.vectors}
            )
        query_result = self.runtime.provider.embed(
            query_request,
            profile=index.model_profile,
            cancellation=cancellation,
        )
        query_vector = query_result.vectors[0].values
        scored = sorted(
            (
                (
                    revision.revision_id,
                    sum(
                        left * right
                        for left, right in zip(
                            passage_vectors[revision.revision_id],
                            query_vector,
                            strict=True,
                        )
                    ),
                )
                for revision in revisions
            ),
            key=lambda item: (-item[1], item[0]),
        )
        return dict(scored[:limit])


def audit_exact_memory_revision(
    *,
    revision: WikiRevision,
    query: str,
    requested_answer_shape: str,
    generation_id: str,
    manifest_digest: str,
    source_states: dict[str, CurrentSourceState],
    current_answer_semantics: AnswerSemanticsCompatibilityIdentity,
    tenant_scope: str,
    allowed_access_scope: frozenset[str],
    now: str,
    disclosure_passed: bool,
    independently_validated_equivalence: bool = False,
    allow_content_addressed_rebind: bool = False,
) -> ExactMemoryAudit:
    """Revalidate the admitted proof closure without making a new semantic call.

    Exact reuse is not a new answer-generation attempt. The original answer was
    already admitted only after complete claim, answer, and disclosure audits. This
    audit therefore authenticates that immutable record, reconstructs its extractive
    rendering, and proves that every bound raw source is still byte-identical and in
    the same access-safe corpus generation.
    """

    reasons: list[str] = []
    if (
        normalize_query(query) != revision.normalized_query
        and not independently_validated_equivalence
    ):
        reasons.append("query_not_exact")
    stored_answer_semantics = revision.answer_semantics_compatibility
    if stored_answer_semantics is None:
        reasons.append(AnswerSemanticsCompatibilityReason.identity_missing.value)
    else:
        reasons.extend(
            reason.value
            for reason in stored_answer_semantics.compare(current_answer_semantics)
            if reason != AnswerSemanticsCompatibilityReason.compatible
        )
    if requested_answer_shape != revision.answer_shape:
        reasons.append(AnswerSemanticsCompatibilityReason.answer_shape_changed.value)
    rebound_states = _current_binding_states(
        revision=revision,
        source_states=source_states,
        tenant_scope=tenant_scope,
        allowed_access_scope=allowed_access_scope,
        current_corpus_generation_id=generation_id,
        allow_content_addressed_rebind=allow_content_addressed_rebind,
    )
    content_addressed_rebind = (
        allow_content_addressed_rebind
        and len(rebound_states) == len(revision.citation_bindings)
        and len(
            {state.source_leaf.evidence_id for state in rebound_states.values()}
        )
        == len(revision.citation_bindings)
    )
    if generation_id != revision.corpus_generation_id and not content_addressed_rebind:
        reasons.append("corpus_generation_changed")
    if manifest_digest != revision.corpus_manifest_digest and not content_addressed_rebind:
        reasons.append("corpus_manifest_changed")
    freshness = assess_freshness(
        revision=revision,
        source_states=source_states,
        tenant_scope=tenant_scope,
        allowed_access_scope=allowed_access_scope,
        now=now,
        current_corpus_generation_id=generation_id,
        allow_content_addressed_rebind=allow_content_addressed_rebind,
    )
    if freshness != WikiFreshnessStatus.current:
        reasons.append(f"freshness:{freshness.value}")
    if not disclosure_passed:
        reasons.append("current_disclosure_blocked")
    try:
        revision_content_identity_valid = (
            revision.revision_id
            == wiki_revision_id_for_payload(revision.model_dump(mode="json"))
        )
    except ValueError:
        revision_content_identity_valid = False
    if not revision_content_identity_valid:
        reasons.append("revision_content_identity_invalid")

    citation_by_id = {item.evidence_id: item for item in revision.citation_bindings}
    used_evidence_ids = {
        evidence_id
        for claim in revision.claim_bindings
        for evidence_id in claim.evidence_ids
    }
    if used_evidence_ids != set(citation_by_id):
        reasons.append("claim_citation_closure_invalid")

    for evidence_id, citation in citation_by_id.items():
        if citation.source_leaf_id != evidence_id:
            reasons.append(f"citation_leaf_identity_mismatch:{evidence_id}")
            continue
        state = rebound_states.get(evidence_id)
        if state is None:
            reasons.append(f"current_source_missing:{evidence_id}")
            continue
        if state.source_leaf.generation_id != generation_id:
            reasons.append(f"source_generation_changed:{evidence_id}")
        if state.source_leaf.document_id != citation.document_id:
            reasons.append(f"source_document_changed:{evidence_id}")
        if state.source_policy.document_id != citation.document_id:
            reasons.append(f"source_policy_document_changed:{evidence_id}")
        if state.source_leaf.content_digest != citation.source_content_digest:
            reasons.append(f"source_content_changed:{evidence_id}")
        if state.source_leaf.citation_label != citation.citation_label:
            reasons.append(f"citation_label_changed:{evidence_id}")
        if state.source_policy.document_status.value != "active":
            reasons.append(f"source_policy_inactive:{evidence_id}")
        if any(
            (
                state.withdrawn,
                state.licence_expired,
                state.legal_deletion,
                state.superseded,
                state.conflicting,
                state.quarantined,
            )
        ):
            reasons.append(f"source_state_not_reusable:{evidence_id}")

    # Deterministic answers are extractive renderings and can be reconstructed from
    # their claims. Semantic answers are audited compositions whose immutable answer,
    # claim, review, and profile identities are already covered by the revision ID;
    # their paraphrased claims are therefore revalidated by source hashes rather than
    # by pretending that each paraphrase must occur verbatim in the source.
    semantic_revision = revision.semantic_pipeline_profile_id is not None
    rendered_sentences: list[str] = []
    for claim in revision.claim_bindings:
        if set(claim.source_leaf_ids) != set(claim.evidence_ids):
            reasons.append(f"claim_source_closure_invalid:{claim.claim_id}")
        for source_leaf_id, expected_digest in claim.source_content_digests.items():
            state = rebound_states.get(source_leaf_id)
            claim_citation = citation_by_id.get(source_leaf_id)
            if (
                state is None
                or claim_citation is None
                or state.source_leaf.content_digest != expected_digest
                or claim_citation.source_content_digest != expected_digest
            ):
                reasons.append(f"claim_source_digest_changed:{claim.claim_id}")
        bound_citations = [
            citation_by_id[evidence_id].citation_label
            for evidence_id in claim.evidence_ids
            if evidence_id in citation_by_id
        ]
        if len(bound_citations) != len(claim.evidence_ids):
            reasons.append(f"claim_citation_missing:{claim.claim_id}")
            continue
        source_texts = [
            rebound_states[evidence_id].source_text
            for evidence_id in claim.evidence_ids
            if evidence_id in rebound_states
        ]
        if not semantic_revision:
            normalized_claim = _normalized_text(claim.claim_text)
            if not source_texts or not any(
                normalized_claim in _normalized_text(source_text)
                for source_text in source_texts
            ):
                reasons.append(f"claim_text_not_in_current_source:{claim.claim_id}")
        rendered_sentences.append(
            f"{claim.claim_text.rstrip()} {' '.join(bound_citations)}".strip()
        )
    if not semantic_revision and "\n\n".join(rendered_sentences) != revision.answer_text:
        reasons.append("answer_rendering_changed")

    return ExactMemoryAudit(
        passed=not reasons,
        revision_id=revision.revision_id,
        evidence_ids=tuple(
            rebound_states[citation.evidence_id].source_leaf.evidence_id
            for citation in revision.citation_bindings
            if citation.evidence_id in rebound_states
        ),
        reasons=tuple(dict.fromkeys(reasons)),
        stored_answer_semantics_digest=(
            stored_answer_semantics.identity_digest
            if stored_answer_semantics is not None
            else None
        ),
        current_answer_semantics_digest=current_answer_semantics.identity_digest,
    )


def load_compatible_exact_answer_contract(
    *,
    store: WikiStore,
    query: str,
    requested_answer_shape: str,
    generation_id: str,
    manifest_digest: str,
    source_states: dict[str, CurrentSourceState],
    tenant_scope: str,
    allowed_access_scope: frozenset[str],
    now: str,
    logical_body_id: str,
    requested_answer_detail: str,
    requested_answer_detail_policy_id: str | None = None,
    linked_answer_review: bool = False,
    graph_compatibility: Callable[[WikiRevision], bool] | None = None,
) -> QuestionRequirementPlan | None:
    """Load a reviewed contract only when the full exact-reuse closure still holds."""

    result = search_wiki(
        store=store,
        query=query,
        source_states=source_states,
        tenant_scope=tenant_scope,
        allowed_access_scope=allowed_access_scope,
        now=now,
        include_noncurrent=True,
    )
    if result is None:
        return None
    for candidate in result.candidates:
        revision = store.load_revision(candidate.revision_id)
        plan = revision.question_requirement_plan
        if plan is None or plan.query_digest != text_digest(query):
            continue
        stored_identity = revision.answer_semantics_compatibility
        if stored_identity is None:
            continue
        stored_requested_detail = (
            plan.requested_answer_detail.value
            if plan.requested_answer_detail is not None
            else "standard"
        )
        if stored_requested_detail != requested_answer_detail:
            continue
        current_identity = current_answer_semantics_compatibility(
            logical_body_id=logical_body_id,
            effective_answer_shape=requested_answer_shape,
            effective_answer_detail=stored_identity.effective_answer_detail,
            answer_detail_policy_id=requested_answer_detail_policy_id,
            linked_answer_review=linked_answer_review,
        )
        decision = decide_reuse(
            candidate=candidate,
            revision=revision,
            query=query,
            requested_answer_shape=requested_answer_shape,
            source_states=source_states,
            tenant_scope=tenant_scope,
            allowed_access_scope=allowed_access_scope,
            now=now,
            disclosure_passed=True,
            current_corpus_generation_id=generation_id,
            graph_generation_compatible=(
                graph_compatibility(revision)
                if graph_compatibility is not None
                else True
            ),
        )
        if decision.outcome != WikiReuseOutcome.direct_reuse:
            continue
        audit = audit_exact_memory_revision(
            revision=revision,
            query=query,
            requested_answer_shape=requested_answer_shape,
            generation_id=generation_id,
            manifest_digest=manifest_digest,
            source_states=source_states,
            current_answer_semantics=current_identity,
            tenant_scope=tenant_scope,
            allowed_access_scope=allowed_access_scope,
            now=now,
            disclosure_passed=True,
        )
        if audit.passed:
            return plan
    return None


def has_exact_answer_contract_candidate(
    *,
    store: WikiStore,
    query: str,
    requested_answer_detail: Literal["brief", "standard", "expanded"],
    linked_answer_review: bool = False,
) -> bool:
    """Check exact query and detail identity before hydrating current source state."""

    return (
        decide_exact_answer_contract_candidate(
            store=store,
            query=query,
            requested_answer_shape="source-grounded answer",
            logical_body_id="knowledge-body:legacy-development",
            requested_answer_detail=requested_answer_detail,
            linked_answer_review=linked_answer_review,
        ).outcome
        == ExactAnswerCandidateOutcome.candidate_found
    )


def decide_exact_answer_contract_candidate(
    *,
    store: WikiStore,
    query: str,
    requested_answer_shape: str,
    logical_body_id: str,
    requested_answer_detail: Literal["brief", "standard", "expanded"],
    requested_answer_detail_policy_id: str | None = None,
    linked_answer_review: bool = False,
    cancellation: threading.Event | None = None,
) -> ExactAnswerCandidateDecision:
    """Return a bounded candidate decision without authorizing answer reuse."""

    normalized_query = normalize_query(query)
    normalized_query_digest = text_digest(normalized_query)
    query_digest = text_digest(query)
    current_identity = current_answer_semantics_compatibility(
        logical_body_id=logical_body_id,
        effective_answer_shape=requested_answer_shape,
        effective_answer_detail=requested_answer_detail,
        answer_detail_policy_id=requested_answer_detail_policy_id,
        linked_answer_review=linked_answer_review,
    )

    def decision(
        *,
        outcome: ExactAnswerCandidateOutcome,
        reason_code: ExactAnswerCandidateReason,
        inspected_revision_count: int,
        candidate_revision_id: str | None = None,
        compatibility_identity_digest: str | None = None,
    ) -> ExactAnswerCandidateDecision:
        return ExactAnswerCandidateDecision.create(
            outcome=outcome,
            reason_code=reason_code,
            normalized_query_digest=normalized_query_digest,
            requested_answer_detail=requested_answer_detail,
            logical_body_id=logical_body_id,
            compatibility_identity_digest=(
                compatibility_identity_digest or current_identity.identity_digest
            ),
            candidate_revision_id=candidate_revision_id,
            inspected_revision_count=inspected_revision_count,
        )

    generation_id = store.active_generation_id()
    if generation_id is None:
        return decision(
            outcome=ExactAnswerCandidateOutcome.not_eligible,
            reason_code=ExactAnswerCandidateReason.no_active_wiki,
            inspected_revision_count=0,
        )
    store.validate_generation(generation_id)
    manifest = store.load_manifest(generation_id)
    inspected_revision_count = 0
    rejection_reasons: list[ExactAnswerCandidateReason] = []
    for revision_id in manifest.entry_revision_ids.values():
        if cancellation is not None and cancellation.is_set():
            return decision(
                outcome=ExactAnswerCandidateOutcome.cancelled,
                reason_code=ExactAnswerCandidateReason.cancelled,
                inspected_revision_count=inspected_revision_count,
            )
        revision = store.load_revision(revision_id)
        inspected_revision_count += 1
        plan = revision.question_requirement_plan
        if (
            revision.normalized_query != normalized_query
            or revision.query_digest != normalized_query_digest
            or (plan is not None and plan.query_digest != query_digest)
        ):
            continue
        stored_identity = revision.answer_semantics_compatibility
        if stored_identity is None:
            rejection_reasons.append(ExactAnswerCandidateReason.identity_missing)
            continue
        stored_requested_detail = (
            plan.requested_answer_detail.value
            if plan is not None and plan.requested_answer_detail is not None
            else stored_identity.effective_answer_detail
        )
        if stored_requested_detail != requested_answer_detail:
            rejection_reasons.append(ExactAnswerCandidateReason.answer_detail_changed)
            continue
        candidate_current_identity = current_answer_semantics_compatibility(
            logical_body_id=logical_body_id,
            effective_answer_shape=requested_answer_shape,
            effective_answer_detail=stored_identity.effective_answer_detail,
            answer_detail_policy_id=requested_answer_detail_policy_id,
            linked_answer_review=linked_answer_review,
        )
        compatibility_reasons = stored_identity.compare(candidate_current_identity)
        if compatibility_reasons == (AnswerSemanticsCompatibilityReason.compatible,):
            return decision(
                outcome=ExactAnswerCandidateOutcome.candidate_found,
                reason_code=ExactAnswerCandidateReason.candidate_found,
                candidate_revision_id=revision.revision_id,
                inspected_revision_count=inspected_revision_count,
                compatibility_identity_digest=candidate_current_identity.identity_digest,
            )
        rejection_reasons.extend(
            ExactAnswerCandidateReason(reason.value)
            for reason in compatibility_reasons
            if reason.value in ExactAnswerCandidateReason._value2member_map_
        )
    reason_priority = (
        ExactAnswerCandidateReason.answer_detail_changed,
        ExactAnswerCandidateReason.logical_body_changed,
        ExactAnswerCandidateReason.answer_detail_policy_changed,
        ExactAnswerCandidateReason.answer_shape_changed,
        ExactAnswerCandidateReason.answer_contract_policy_changed,
        ExactAnswerCandidateReason.factual_support_policy_changed,
        ExactAnswerCandidateReason.release_policy_changed,
        ExactAnswerCandidateReason.citation_assurance_policy_changed,
        ExactAnswerCandidateReason.semantic_standard_changed,
        ExactAnswerCandidateReason.identity_missing,
    )
    reason_code = next(
        (reason for reason in reason_priority if reason in rejection_reasons),
        ExactAnswerCandidateReason.no_candidate,
    )
    return decision(
        outcome=ExactAnswerCandidateOutcome.not_eligible,
        reason_code=reason_code,
        inspected_revision_count=inspected_revision_count,
    )


class WikiDenseIndex:
    """Optional no-fee local dense cache over active wiki revisions."""

    def __init__(self, *, store: WikiStore, wiki_generation_id: str) -> None:
        manifest = store.load_manifest(wiki_generation_id)
        leaves = []
        for order, (entry_id, revision_id) in enumerate(sorted(manifest.entry_revision_ids.items())):
            revision = store.load_revision(revision_id)
            text = f"{revision.title}\n{revision.answer_text}"
            leaves.append(
                IndexedLeaf(
                    leaf_id=entry_id,
                    generation_id=wiki_generation_id,
                    document_id=revision_id,
                    text=text,
                    content_digest=text_digest(text),
                    heading_path=(revision.title,),
                    page_index=0,
                    element_ids=(revision_id,),
                    source_order=order,
                    modality="verified_wiki_text",
                )
            )
        if not leaves:
            raise ValueError("wiki dense index requires at least one active revision")
        self.index = LocalDenseIndex(leaves)
        self.wiki_generation_id = wiki_generation_id
        self.receipt = self.index.receipt

    def search(self, query: str, *, top_k: int = 5) -> tuple[LocalSearchHit, ...]:
        return self.index.search(query, top_k=top_k)


def search_wiki(
    *,
    store: WikiStore,
    query: str,
    source_states: dict[str, CurrentSourceState],
    tenant_scope: str,
    allowed_access_scope: frozenset[str],
    now: str,
    limit: int = 10,
    include_noncurrent: bool = False,
    semantic_selector: WikiSemanticCandidateSelector | None = None,
) -> WikiSearchResult | None:
    generation_id = store.active_generation_id()
    if generation_id is None:
        return None
    # Search indexes and derived pages are generation-authenticated artifacts. Validate
    # the complete active generation before trusting a lexical hit as a reuse candidate.
    normalized_query = normalize_query(query)
    verified = store.read_verified_generation(generation_id, normalized_query=normalized_query)
    manifest = verified.manifest
    # Every longer question containing all the same words can tie for first
    # place. Break that tie before truncation, only for a current exact match.
    preferred = None
    for entry_id, match in verified.entries.items():
        if assess_freshness(
            revision=match, source_states=source_states, tenant_scope=tenant_scope,
            allowed_access_scope=allowed_access_scope, now=now,
        ) == WikiFreshnessStatus.current:
            preferred = entry_id
            break
    lexical = verified.search(query, limit=limit, preferred_entry=preferred)
    exact_entry_ids = [
        entry_id
        for entry_id, _score in lexical
        if entry_id in verified.entries
    ]
    semantic_status: Literal[
        "disabled", "skipped_exact", "available", "empty", "failed"
    ]
    if preferred in exact_entry_ids:
        # An authenticated exact lexical identity is already the strongest candidate
        # signal. Semantic expansion cannot improve that identity, and invoking it here
        # needlessly embeds every Wiki question before the full source audit can run.
        semantic_scores = {}
        semantic_status = "skipped_exact"
    else:
        try:
            semantic_scores = (
                semantic_selector.search(
                    store=store,
                    wiki_generation_id=generation_id,
                    query=query,
                    limit=limit,
                )
                if semantic_selector is not None
                else {}
            )
            semantic_status = (
                "disabled"
                if semantic_selector is None
                else ("available" if semantic_scores else "empty")
            )
        except (OSError, RuntimeError, ValueError):
            semantic_scores = {}
            semantic_status = "failed"
    entry_by_revision = {
        revision_id: entry_id for entry_id, revision_id in manifest.entry_revision_ids.items()
    }
    semantic_entry_ids = [
        entry_by_revision[revision_id]
        for revision_id in semantic_scores
        if revision_id in entry_by_revision
    ]
    ordered_entry_ids = list(exact_entry_ids)
    ordered_entry_ids.extend(
        entry_id for entry_id in semantic_entry_ids if entry_id not in ordered_entry_ids
    )
    ordered_entry_ids.extend(
        entry_id for entry_id, _score in lexical if entry_id not in ordered_entry_ids
    )
    lexical_scores = dict(lexical)
    candidates: list[WikiCandidate] = []
    for rank, entry_id in enumerate(ordered_entry_ids[:limit], start=1):
        score = max(
            lexical_scores.get(entry_id, 0.0),
            semantic_scores.get(manifest.entry_revision_ids[entry_id], 0.0),
        )
        revision_id = manifest.entry_revision_ids[entry_id]
        revision = verified.entries.get(entry_id) or store.load_revision(revision_id)
        freshness = assess_freshness(
            revision=revision,
            source_states=source_states,
            tenant_scope=tenant_scope,
            allowed_access_scope=allowed_access_scope,
            now=now,
        )
        if freshness != WikiFreshnessStatus.current and not include_noncurrent:
            continue
        source_hashes = {
            leaf_id: digest
            for binding in revision.claim_bindings
            for leaf_id, digest in binding.source_content_digests.items()
        }
        identity = canonical_digest(
            {
                "wiki_generation_id": generation_id,
                "revision_id": revision_id,
                "query_digest": text_digest(normalize_query(query)),
                "rank": rank,
            }
        ).removeprefix("sha256:")[:32]
        candidates.append(
            WikiCandidate(
                candidate_id=f"wiki-candidate:{identity}",
                wiki_generation_id=generation_id,
                entry_id=entry_id,
                revision_id=revision_id,
                title=revision.title,
                rank=rank,
                score=score,
                originating_claim_ids=[binding.claim_id for binding in revision.claim_bindings],
                source_leaf_ids=sorted(source_hashes),
                source_content_digests=source_hashes,
                corpus_generation_id=revision.corpus_generation_id,
                freshness=freshness,
                tenant_scope=revision.tenant_scope,
                access_scope=revision.access_scope,
            )
        )
        if entry_id in exact_entry_ids and freshness == WikiFreshnessStatus.current:
            # A current exact identity dominates every weaker lexical or semantic
            # candidate. Stop before materialising those candidates because their
            # freshness checks can require content-addressed scans of stale source
            # bindings. A stale exact candidate still falls through to the normal
            # lower-ranked candidate and fresh-retrieval paths.
            break
    return WikiSearchResult(
        wiki_generation_id=generation_id,
        candidates=tuple(candidates),
        semantic_scores=semantic_scores,
        semantic_status=semantic_status,
    )


def assess_freshness(
    *,
    revision: WikiRevision,
    source_states: dict[str, CurrentSourceState],
    tenant_scope: str,
    allowed_access_scope: frozenset[str],
    now: str,
    current_corpus_generation_id: str | None = None,
    allow_content_addressed_rebind: bool = False,
) -> WikiFreshnessStatus:
    if revision.status == WikiRevisionStatus.superseded:
        return WikiFreshnessStatus.superseded
    if revision.status in {WikiRevisionStatus.withdrawn, WikiRevisionStatus.quarantined}:
        return WikiFreshnessStatus.withdrawn
    if revision.conflicts:
        return WikiFreshnessStatus.conflicting
    if _parse_time(now) >= _parse_time(revision.expires_at):
        return WikiFreshnessStatus.expired
    if revision.tenant_scope != tenant_scope or not set(revision.access_scope).issubset(
        allowed_access_scope
    ):
        return WikiFreshnessStatus.access_incompatible
    current = _current_binding_states(
        revision=revision,
        source_states=source_states,
        tenant_scope=tenant_scope,
        allowed_access_scope=allowed_access_scope,
        current_corpus_generation_id=current_corpus_generation_id,
        allow_content_addressed_rebind=allow_content_addressed_rebind,
        require_reusable=False,
    )
    expected = {binding.evidence_id: binding for binding in revision.citation_bindings}
    if set(expected) - set(current):
        return WikiFreshnessStatus.source_changed
    for leaf_id, binding in expected.items():
        state = current[leaf_id]
        if state.quarantined or state.withdrawn or state.licence_expired or state.legal_deletion:
            return WikiFreshnessStatus.withdrawn
        if state.superseded:
            return WikiFreshnessStatus.superseded
        if state.conflicting:
            return WikiFreshnessStatus.conflicting
        if state.tenant_scope != tenant_scope or not set(state.access_scope).issubset(
            allowed_access_scope
        ):
            return WikiFreshnessStatus.access_incompatible
        if state.source_leaf.content_digest != binding.source_content_digest:
            return WikiFreshnessStatus.source_changed
        if (
            not allow_content_addressed_rebind
            and state.source_leaf.generation_id != revision.corpus_generation_id
        ):
            return WikiFreshnessStatus.source_changed
    return WikiFreshnessStatus.current


def decide_reuse(
    *,
    candidate: WikiCandidate,
    revision: WikiRevision,
    query: str,
    requested_answer_shape: str,
    source_states: dict[str, CurrentSourceState],
    tenant_scope: str,
    allowed_access_scope: frozenset[str],
    now: str,
    disclosure_passed: bool,
    independently_validated_equivalence: bool = False,
    independently_validated_relatedness: bool = False,
    newer_conflict: bool = False,
    current_corpus_generation_id: str | None = None,
    graph_generation_compatible: bool | Callable[[WikiRevision], bool] = True,
) -> WikiReuseDecision:
    allow_content_addressed_rebind = (
        current_corpus_generation_id is None
        or revision.corpus_generation_id != current_corpus_generation_id
    )
    freshness = assess_freshness(
        revision=revision,
        source_states=source_states,
        tenant_scope=tenant_scope,
        allowed_access_scope=allowed_access_scope,
        now=now,
        current_corpus_generation_id=current_corpus_generation_id,
        allow_content_addressed_rebind=allow_content_addressed_rebind,
    )
    exact = normalize_query(query) == revision.normalized_query
    equivalent = exact or independently_validated_equivalence
    # Historical graph compatibility can only grant or veto verbatim reuse.
    # Do not walk predecessor generations for a different question. Each new
    # decision for a possible match must still authenticate the chain afresh.
    graph_matches: bool | None
    if callable(graph_generation_compatible):
        graph_matches = graph_generation_compatible(revision) is True if equivalent else None
    else:
        graph_matches = graph_generation_compatible
    shape_compatible = requested_answer_shape == revision.answer_shape
    similarity = _query_similarity(query, revision.normalized_query)
    rebound_states = _current_binding_states(
        revision=revision,
        source_states=source_states,
        tenant_scope=tenant_scope,
        allowed_access_scope=allowed_access_scope,
        current_corpus_generation_id=current_corpus_generation_id,
        allow_content_addressed_rebind=allow_content_addressed_rebind,
    )
    current_ids = sorted(
        state.source_leaf.evidence_id for state in rebound_states.values()
    )
    rehydrated = (
        freshness == WikiFreshnessStatus.current
        and len(rebound_states) == len(revision.citation_bindings)
        and len(
            {state.source_leaf.evidence_id for state in rebound_states.values()}
        )
        == len(revision.citation_bindings)
    )
    corpus_generation_compatible = (
        current_corpus_generation_id is None
        or revision.corpus_generation_id == current_corpus_generation_id
        or rehydrated
    )
    reasons = [
        f"freshness:{freshness.value}",
        f"query_similarity:{similarity:.6f}",
        f"answer_shape_compatible:{str(shape_compatible).lower()}",
        f"corpus_generation_compatible:{str(corpus_generation_compatible).lower()}",
        (
            "graph_generation_compatible:not_applicable"
            if graph_matches is None
            else f"graph_generation_compatible:{str(graph_matches).lower()}"
        ),
        f"current_binding_count:{len(current_ids)}",
    ]
    if independently_validated_equivalence and not exact:
        reasons.append("semantic_equivalence_validated")
    elif independently_validated_relatedness and not exact:
        reasons.append("semantic_relatedness_validated")
    if revision.corpus_generation_id != current_corpus_generation_id and rehydrated:
        reasons.append("content_addressed_source_rebind")
    if newer_conflict:
        freshness = WikiFreshnessStatus.conflicting
        reasons.append("newer_conflict_exists")
    if freshness in {
        WikiFreshnessStatus.withdrawn,
        WikiFreshnessStatus.access_incompatible,
        WikiFreshnessStatus.superseded,
        WikiFreshnessStatus.conflicting,
    }:
        outcome = WikiReuseOutcome.ignore
    elif (
        equivalent
        and shape_compatible
        and rehydrated
        and disclosure_passed
        and corpus_generation_compatible
        and graph_matches is True
    ):
        outcome = WikiReuseOutcome.direct_reuse
    elif (
        freshness in {WikiFreshnessStatus.current, WikiFreshnessStatus.source_changed}
        and (
            similarity >= 0.5
            or (
                (
                    independently_validated_equivalence
                    or independently_validated_relatedness
                )
                and shape_compatible
            )
        )
        and bool(current_ids)
        and corpus_generation_compatible
    ):
        outcome = WikiReuseOutcome.augment_rag
    elif (
        freshness in {WikiFreshnessStatus.source_changed, WikiFreshnessStatus.expired}
        or similarity > 0
    ):
        outcome = WikiReuseOutcome.hint_only
    else:
        outcome = WikiReuseOutcome.ignore
    identity = canonical_digest(
        {
            "candidate_id": candidate.candidate_id,
            "query_digest": text_digest(normalize_query(query)),
            "outcome": outcome.value,
            "freshness": freshness.value,
            "policy": WIKI_REUSE_POLICY_VERSION,
        }
    ).removeprefix("sha256:")[:32]
    return WikiReuseDecision(
        decision_id=f"wiki-reuse:{identity}",
        candidate_id=candidate.candidate_id,
        outcome=outcome,
        query_equivalent=equivalent,
        source_rehydrated=rehydrated,
        disclosure_passed=disclosure_passed,
        reasons=reasons,
        current_source_leaf_ids=current_ids,
        policy_version=WIKI_REUSE_POLICY_VERSION,
    )


def _independently_current_binding_ids(
    *,
    revision: WikiRevision,
    source_states: dict[str, CurrentSourceState],
    tenant_scope: str,
    allowed_access_scope: frozenset[str],
    current_corpus_generation_id: str | None,
) -> tuple[str, ...]:
    return tuple(
        sorted(
            state.source_leaf.evidence_id
            for state in _current_binding_states(
                revision=revision,
                source_states=source_states,
                tenant_scope=tenant_scope,
                allowed_access_scope=allowed_access_scope,
                current_corpus_generation_id=current_corpus_generation_id,
            ).values()
        )
    )


def _current_binding_states(
    *,
    revision: WikiRevision,
    source_states: dict[str, CurrentSourceState],
    tenant_scope: str,
    allowed_access_scope: frozenset[str],
    current_corpus_generation_id: str | None,
    allow_content_addressed_rebind: bool = True,
    require_reusable: bool = True,
) -> dict[str, CurrentSourceState]:
    current: dict[str, CurrentSourceState] = {}
    for binding in revision.citation_bindings:
        state = source_states.get(binding.source_leaf_id)
        if state is None and allow_content_addressed_rebind:
            matches = find_source_identity_matches(
                source_states,
                document_id=binding.document_id,
                content_digest=binding.source_content_digest,
                citation_label=binding.citation_label,
            )
            if len(matches) == 1:
                state = matches[0]
        if state is None:
            continue
        leaf = state.source_leaf
        policy = state.source_policy
        identity_invalid = any(
            (
                binding.evidence_id != binding.source_leaf_id,
                leaf.document_id != binding.document_id,
                policy.document_id != binding.document_id,
                leaf.content_digest != binding.source_content_digest,
                policy.content_digest != binding.source_content_digest,
                leaf.citation_label != binding.citation_label,
                current_corpus_generation_id is not None
                and leaf.generation_id != current_corpus_generation_id,
                state.tenant_scope != tenant_scope,
                not set(state.access_scope).issubset(allowed_access_scope),
            )
        )
        state_ineligible = any(
            (
                policy.document_status.value != "active",
                state.withdrawn,
                state.licence_expired,
                state.legal_deletion,
                state.superseded,
                state.conflicting,
                state.quarantined,
            )
        )
        if identity_invalid or (require_reusable and state_ineligible):
            continue
        current[binding.evidence_id] = state
    return current


def rehydrate_source_leaves(
    decision: WikiReuseDecision,
    *,
    source_states: dict[str, CurrentSourceState],
) -> tuple[CurrentSourceState, ...]:
    if decision.outcome not in {WikiReuseOutcome.direct_reuse, WikiReuseOutcome.augment_rag}:
        raise ValueError("only direct or augment reuse may rehydrate source evidence")
    states = tuple(source_states[leaf_id] for leaf_id in decision.current_source_leaf_ids)
    if len(states) != len(decision.current_source_leaf_ids):
        raise ValueError("wiki reuse source rehydration is incomplete")
    return states


def invalidation_successor(
    *,
    revision: WikiRevision,
    status: WikiRevisionStatus,
    changed_at: str,
    reason: str,
) -> WikiAdmissionBundle:
    if status == WikiRevisionStatus.active:
        raise ValueError("invalidation must create a non-active successor")
    payload = revision.model_dump(mode="json", exclude={"revision_id"})
    payload.update(
        {
            "status": status.value,
            "verified_at": changed_at,
            "expires_at": changed_at,
            "supersedes_revision_id": revision.revision_id,
            "limitations": [*revision.limitations, f"Invalidated: {reason}"],
        }
    )
    revision_id = wiki_revision_id_for_payload(payload)
    successor = WikiRevision(revision_id=revision_id, **payload)
    decision = WikiAdmissionDecision(
        decision_id=(
            "wiki-invalidation:"
            + canonical_digest(
                {
                    "predecessor": revision.revision_id,
                    "successor": revision_id,
                    "reason": reason,
                }
            ).removeprefix("sha256:")[:40]
        ),
        status=WikiAdmissionStatus.accepted,
        originating_request_id=revision.originating_request_id,
        revision_id=revision_id,
        reasons=[f"invalidation:{reason}"],
        policy_version="wiki-invalidation.v1",
        decided_at=changed_at,
    )
    return WikiAdmissionBundle(decision=decision, revision=successor)


def legal_deletion_successor(
    *,
    revision: WikiRevision,
    changed_at: str,
    reason: str,
) -> WikiAdmissionBundle:
    payload = revision.model_dump(mode="json", exclude={"revision_id"})
    normalized_query = "content removed under legal deletion policy"
    payload.update(
        {
            "title": "Removed wiki entry",
            "aliases": [],
            "answer_text": "Content removed under legal deletion policy.",
            "normalized_query": normalized_query,
            "query_digest": text_digest(normalized_query),
            "claim_bindings": [],
            "citation_bindings": [],
            "answer_unit_bindings": [],
            "limitations": [f"Legally deleted: {reason}"],
            "conflicts": [],
            "status": WikiRevisionStatus.withdrawn.value,
            "legal_deletion": True,
            "verified_at": changed_at,
            "expires_at": changed_at,
            "supersedes_revision_id": revision.revision_id,
        }
    )
    revision_id = wiki_revision_id_for_payload(payload)
    successor = WikiRevision.model_validate({"revision_id": revision_id, **payload})
    decision = WikiAdmissionDecision(
        decision_id=(
            "wiki-legal-deletion:"
            + canonical_digest(
                {
                    "predecessor": revision.revision_id,
                    "successor": revision_id,
                    "reason": reason,
                }
            ).removeprefix("sha256:")[:40]
        ),
        status=WikiAdmissionStatus.accepted,
        originating_request_id=revision.originating_request_id,
        revision_id=revision_id,
        reasons=[f"legal_deletion:{reason}"],
        policy_version="wiki-legal-deletion.v1",
        decided_at=changed_at,
    )
    return WikiAdmissionBundle(decision=decision, revision=successor)


def _query_similarity(left: str, right: str) -> float:
    left_terms = set(normalize_query(left).split())
    right_terms = set(normalize_query(right).split())
    union = left_terms | right_terms
    return len(left_terms & right_terms) / len(union) if union else 1.0


def _normalized_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("wiki timestamps require an explicit timezone")
    return parsed.astimezone(UTC)


__all__ = [
    "EXACT_MEMORY_AUDIT_VERSION",
    "WIKI_REUSE_POLICY_VERSION",
    "CurrentSourceState",
    "ExactMemoryAudit",
    "WikiDenseIndex",
    "WikiEmbeddingCandidateSelector",
    "WikiSearchResult",
    "WikiSemanticCandidateSelector",
    "assess_freshness",
    "audit_exact_memory_revision",
    "decide_exact_answer_contract_candidate",
    "decide_reuse",
    "has_exact_answer_contract_candidate",
    "invalidation_successor",
    "legal_deletion_successor",
    "load_compatible_exact_answer_contract",
    "rehydrate_source_leaves",
    "search_wiki",
]
