"""Typed contracts for bounded document-internal reference resolution and traversal."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.contracts.base import SHA256_PATTERN
from super_rag.retrieval.graphs import CorpusEdgeType, CorpusGraphEdge


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


ReferenceRecoveryStage = Literal[
    "provider_selection",
    "reference_preparation",
    "semantic_resolution",
    "reference_recovery",
    "record_validation",
    "target_budget",
    "context_budget",
    "observation_adaptation",
    "combined_context_budget",
    "complete",
]
ReferenceRecoveryReason = Literal[
    "provider_selection_failed",
    "provider_unavailable",
    "multiple_providers",
    "preparation_failed",
    "resolution_failed",
    "resolver_unavailable",
    "resolver_decisions_mismatch",
    "provider_recovery_failed",
    "invalid_traversal_record",
    "target_limit_exceeded",
    "context_limit_exceeded",
    "combined_context_limit_exceeded",
    "observation_adaptation_failed",
    "cancelled",
    "timeout",
]


class ReferenceRecoveryDiagnostic(_FrozenModel):
    """Safe wave progress; processed results are not necessarily admitted evidence."""

    status: Literal["completed", "failed"]
    stage: ReferenceRecoveryStage
    reason_code: ReferenceRecoveryReason | None = None
    exception_type: str | None = Field(default=None, max_length=200)
    request_count: int = Field(ge=0)
    provider_selected: bool
    prepared_count: int = Field(ge=0)
    processed_request_count: int = Field(ge=0)
    observed_target_count: int = Field(ge=0)
    observed_context_characters: int = Field(ge=0)

    @model_validator(mode="after")
    def _state_is_consistent(self) -> ReferenceRecoveryDiagnostic:
        if (
            self.prepared_count > self.request_count
            or self.processed_request_count > self.request_count
        ):
            raise ValueError("reference recovery progress exceeds its request count")
        if self.status == "completed":
            if (
                self.stage != "complete"
                or self.reason_code is not None
                or self.exception_type is not None
            ):
                raise ValueError("completed reference recovery cannot carry a failure")
        elif self.stage == "complete" or self.reason_code is None or self.exception_type is None:
            raise ValueError("failed reference recovery requires a stage and safe reason")
        return self


class ReferenceTargetKind(StrEnum):
    section = "section"
    appendix = "appendix"
    figure = "figure"
    table = "table"
    formula = "formula"
    footnote = "footnote"
    bibliography_entry = "bibliography_entry"
    bookmark = "bookmark"
    annotation = "annotation"
    parser_target = "parser_target"


class ReferenceDirection(StrEnum):
    forward = "forward"
    backward = "backward"
    same_position = "same_position"
    unknown = "unknown"


class ReferenceCandidateMethod(StrEnum):
    native_exact = "native_exact"
    exact_alias = "exact_alias"
    lexical = "lexical"
    learned_dense = "learned_dense"


class ReferenceResolutionStatus(StrEnum):
    resolved = "resolved"
    ambiguous = "ambiguous"
    unresolved = "unresolved"
    rejected = "rejected"
    inaccessible = "inaccessible"
    out_of_scope = "out_of_scope"
    cyclic = "cyclic"
    bounded = "bounded"


class ReferenceUnresolvedReason(StrEnum):
    caption_only = "caption_only"
    no_candidate = "no_candidate"
    ambiguous = "ambiguous"
    provider_unavailable = "provider_unavailable"
    invalid_provider_output = "invalid_provider_output"
    inaccessible = "inaccessible"
    cross_document = "cross_document"
    external_target = "external_target"
    cycle = "cycle"
    target_limit = "target_limit"
    context_limit = "context_limit"
    scoped_retrieval_empty = "scoped_retrieval_empty"
    not_material = "not_material"


class ReferenceTraversalMode(StrEnum):
    outgoing_only = "outgoing_only"
    incoming_backlinks_only = "incoming_backlinks_only"


class ReferenceArtifactState(StrEnum):
    staged = "staged"
    ready = "ready"
    failed = "failed"
    deactivated = "deactivated"


class ReferenceArtifactFailureCode(StrEnum):
    source_mismatch = "source_mismatch"
    profile_mismatch = "profile_mismatch"
    access_mismatch = "access_mismatch"
    artifact_corrupt = "artifact_corrupt"
    build_failed = "build_failed"
    cancelled = "cancelled"


class ReferenceTargetAnchor(_FrozenModel):
    anchor_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    target_kind: ReferenceTargetKind
    canonical_label: str = Field(min_length=1, max_length=2_000)
    exact_aliases: tuple[str, ...] = Field(min_length=1, max_length=100)
    target_element_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    target_representation_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    heading_path: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    source_order_start: int = Field(ge=0)
    source_order_end: int = Field(ge=0)

    @model_validator(mode="after")
    def _anchor_is_closed_and_ordered(self) -> ReferenceTargetAnchor:
        if self.source_order_end < self.source_order_start:
            raise ValueError("reference target source order is reversed")
        for label, values in (
            ("alias", self.exact_aliases),
            ("element", self.target_element_ids),
            ("representation", self.target_representation_ids),
            ("source leaf", self.source_leaf_ids),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"reference target repeats a {label}")
        return self


class ReferenceMentionSpan(_FrozenModel):
    mention_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    source_element_id: str = Field(min_length=1, max_length=500)
    source_representation_id: str = Field(min_length=1, max_length=500)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    mention_text: str = Field(min_length=1, max_length=4_000)
    mention_text_digest: str = Field(pattern=SHA256_PATTERN)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=1)
    source_text_digest: str = Field(pattern=SHA256_PATTERN)
    source_order: int = Field(ge=0)

    @model_validator(mode="after")
    def _mention_is_exact(self) -> ReferenceMentionSpan:
        if self.end_char <= self.start_char:
            raise ValueError("reference mention span is empty or reversed")
        if self.end_char - self.start_char != len(self.mention_text):
            raise ValueError("reference mention offsets differ from its quoted text")
        if text_digest(self.mention_text) != self.mention_text_digest:
            raise ValueError("reference mention text digest differs")
        if len(self.source_leaf_ids) != len(set(self.source_leaf_ids)):
            raise ValueError("reference mention repeats a source leaf")
        return self


class DocumentInternalReferenceObservation(_FrozenModel):
    """One parser-native link, separate from ingestion reading-order truth."""

    observation_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    mention: ReferenceMentionSpan
    target_kind: ReferenceTargetKind
    native_target_identifier: str = Field(min_length=1, max_length=2_000)
    selected_anchor_id: str = Field(min_length=1, max_length=500)
    direction: ReferenceDirection
    parser_component_id: str = Field(min_length=1, max_length=500)
    parser_artifact_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _observation_matches_mention(self) -> DocumentInternalReferenceObservation:
        if self.mention.generation_id != self.generation_id:
            raise ValueError("native reference observation generation differs from its mention")
        if self.mention.document_id != self.document_id:
            raise ValueError("native reference observation document differs from its mention")
        return self


class SemanticReferenceProposal(_FrozenModel):
    """Semantic materiality proposal that cannot invent or select a target identity."""

    proposal_id: str = Field(min_length=1, max_length=500)
    requirement_id: str = Field(min_length=1, max_length=500)
    evidence_id: str = Field(min_length=1, max_length=500)
    mention_id: str = Field(min_length=1, max_length=500)
    quoted_mention: str = Field(min_length=1, max_length=4_000)
    quoted_mention_digest: str = Field(pattern=SHA256_PATTERN)
    target_description: str = Field(min_length=1, max_length=4_000)
    expected_target_kind: ReferenceTargetKind | None = None
    expected_direction: ReferenceDirection = ReferenceDirection.unknown
    material: bool
    reason: str = Field(min_length=1, max_length=4_000)

    @model_validator(mode="after")
    def _quoted_span_is_exact(self) -> SemanticReferenceProposal:
        if text_digest(self.quoted_mention) != self.quoted_mention_digest:
            raise ValueError("semantic proposal quoted mention digest differs")
        return self


class ReferenceCandidateProfile(_FrozenModel):
    profile_id: str = Field(min_length=1, max_length=300)
    methods: tuple[ReferenceCandidateMethod, ...] = Field(min_length=1, max_length=4)
    maximum_candidates_per_mention: int = Field(ge=1, le=100)
    require_same_document: Literal[True] = True
    allow_learned_search: bool
    lexical_depth: int = Field(ge=0, le=100)
    learned_depth: int = Field(ge=0, le=100)

    @model_validator(mode="after")
    def _candidate_methods_match_depths(self) -> ReferenceCandidateProfile:
        if len(self.methods) != len(set(self.methods)):
            raise ValueError("reference candidate profile repeats a method")
        methods = set(self.methods)
        learned = ReferenceCandidateMethod.learned_dense in methods
        lexical = ReferenceCandidateMethod.lexical in methods
        if learned != self.allow_learned_search:
            raise ValueError("reference learned-search flag differs from its methods")
        if learned != (self.learned_depth > 0):
            raise ValueError("reference learned-search depth differs from its methods")
        if lexical != (self.lexical_depth > 0):
            raise ValueError("reference lexical depth differs from its methods")
        if methods == {ReferenceCandidateMethod.native_exact} and (
            self.maximum_candidates_per_mention != 1
        ):
            raise ValueError("native-exact reference profile admits only one target")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class ReferenceTargetCandidate(_FrozenModel):
    candidate_alias: str = Field(min_length=1, max_length=100)
    mention_id: str = Field(min_length=1, max_length=500)
    anchor_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    target_kind: ReferenceTargetKind
    label: str = Field(min_length=1, max_length=2_000)
    method: ReferenceCandidateMethod
    native_rank: int = Field(ge=1, le=100)
    native_score: float = Field(allow_inf_nan=False)
    direction: ReferenceDirection
    source_order_start: int = Field(ge=0)


class ReferenceResolutionDecision(_FrozenModel):
    decision_id: str = Field(min_length=1, max_length=500)
    mention_id: str = Field(min_length=1, max_length=500)
    candidate_set_digest: str = Field(pattern=SHA256_PATTERN)
    status: ReferenceResolutionStatus
    candidate_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    selected_candidate_alias: str | None = Field(default=None, max_length=100)
    unresolved_reason: ReferenceUnresolvedReason | None = None
    explanation: str = Field(min_length=1, max_length=4_000)
    resolver_profile_id: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _selection_is_runner_owned_and_status_bound(self) -> ReferenceResolutionDecision:
        if len(self.candidate_aliases) != len(set(self.candidate_aliases)):
            raise ValueError("reference resolution repeats a candidate alias")
        if self.status == ReferenceResolutionStatus.resolved:
            if self.selected_candidate_alias not in self.candidate_aliases:
                raise ValueError("resolved reference must select one runner-supplied alias")
            if self.unresolved_reason is not None:
                raise ValueError("resolved reference cannot carry an unresolved reason")
        else:
            if self.selected_candidate_alias is not None:
                raise ValueError("unresolved reference cannot select a candidate alias")
            if self.unresolved_reason is None:
                raise ValueError("unresolved reference requires an unresolved reason")
            if (
                self.status == ReferenceResolutionStatus.ambiguous
                and len(self.candidate_aliases) < 2
            ):
                raise ValueError("ambiguous reference requires at least two candidates")
        return self


class ReferenceResolutionRequest(_FrozenModel):
    """One runner-owned non-exact mention and its fixed target aliases."""

    request_id: str = Field(min_length=1, max_length=500)
    proposal: SemanticReferenceProposal
    candidates: tuple[ReferenceTargetCandidate, ...] = Field(min_length=1, max_length=8)
    candidate_set_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _candidate_set_is_fixed(self) -> ReferenceResolutionRequest:
        if any(candidate.mention_id != self.proposal.mention_id for candidate in self.candidates):
            raise ValueError("reference resolution candidate belongs to another mention")
        aliases = tuple(candidate.candidate_alias for candidate in self.candidates)
        if len(aliases) != len(set(aliases)):
            raise ValueError("reference resolution request repeats a candidate alias")
        expected = canonical_digest(
            [candidate.model_dump(mode="json") for candidate in self.candidates]
        )
        if self.candidate_set_digest != expected:
            raise ValueError("reference resolution request candidate digest differs")
        return self


class ReferenceTraversalPolicy(_FrozenModel):
    policy_id: str = Field(min_length=1, max_length=300)
    mode: ReferenceTraversalMode
    maximum_waves: int = Field(ge=1, le=2)
    maximum_mentions: int = Field(ge=1, le=20)
    maximum_targets: int = Field(ge=1, le=20)
    maximum_targets_per_mention: int = Field(ge=1, le=1)
    maximum_context_characters: int = Field(ge=1, le=100_000)
    maximum_scoped_target_hits: int = Field(ge=1, le=20)
    detect_cycles: Literal[True] = True
    require_same_document: Literal[True] = True

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class ReferenceTraversalStep(_FrozenModel):
    step_id: str = Field(min_length=1, max_length=500)
    mention_id: str = Field(min_length=1, max_length=500)
    source_anchor_id: str = Field(min_length=1, max_length=500)
    target_anchor_id: str = Field(min_length=1, max_length=500)
    edge_id: str = Field(min_length=1, max_length=500)
    direction: ReferenceDirection
    wave: int = Field(ge=1, le=2)
    disposition: Literal["selected", "duplicate", "cyclic", "bounded", "inaccessible"]
    source_order_from: int = Field(ge=0)
    source_order_to: int = Field(ge=0)

    @model_validator(mode="after")
    def _direction_matches_source_order(self) -> ReferenceTraversalStep:
        if self.source_anchor_id == self.target_anchor_id:
            raise ValueError("reference traversal cannot self-link")
        expected = (
            ReferenceDirection.forward
            if self.source_order_to > self.source_order_from
            else ReferenceDirection.backward
            if self.source_order_to < self.source_order_from
            else ReferenceDirection.same_position
        )
        if self.direction != expected:
            raise ValueError("reference traversal direction differs from source order")
        return self


class ReferenceTraversalRecord(_FrozenModel):
    record_id: str = Field(min_length=1, max_length=500)
    request_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    policy: ReferenceTraversalPolicy
    policy_digest: str = Field(pattern=SHA256_PATTERN)
    steps: tuple[ReferenceTraversalStep, ...] = Field(default_factory=tuple, max_length=20)
    context_character_count: int = Field(ge=0, le=100_000)

    @model_validator(mode="after")
    def _traversal_is_bounded_and_acyclic(self) -> ReferenceTraversalRecord:
        if self.policy_digest != self.policy.digest:
            raise ValueError("reference traversal policy digest differs")
        if len(self.steps) > self.policy.maximum_targets:
            raise ValueError("reference traversal exceeds its target bound")
        if self.context_character_count > self.policy.maximum_context_characters:
            raise ValueError("reference traversal exceeds its context bound")
        step_ids = tuple(step.step_id for step in self.steps)
        edge_ids = tuple(step.edge_id for step in self.steps)
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("reference traversal repeats a step identity")
        if len(edge_ids) != len(set(edge_ids)):
            raise ValueError("reference traversal repeats an edge")
        selected_targets = tuple(
            step.target_anchor_id for step in self.steps if step.disposition == "selected"
        )
        if len(selected_targets) != len(set(selected_targets)):
            raise ValueError("reference traversal cycle repeats a selected target")
        mention_ids = tuple(step.mention_id for step in self.steps)
        if len(set(mention_ids)) > self.policy.maximum_mentions:
            raise ValueError("reference traversal exceeds its mention bound")
        if any(step.wave > self.policy.maximum_waves for step in self.steps):
            raise ValueError("reference traversal exceeds its wave bound")
        selected_per_mention = {
            mention_id: sum(
                step.disposition == "selected"
                for step in self.steps
                if step.mention_id == mention_id
            )
            for mention_id in set(mention_ids)
        }
        if any(
            count > self.policy.maximum_targets_per_mention
            for count in selected_per_mention.values()
        ):
            raise ValueError("reference traversal exceeds its per-mention target bound")
        return self


class RelatedContextEnvelope(_FrozenModel):
    envelope_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    requirement_id: str = Field(min_length=1, max_length=500)
    origin_evidence_id: str = Field(min_length=1, max_length=500)
    mention_id: str = Field(min_length=1, max_length=500)
    target_anchor_id: str = Field(min_length=1, max_length=500)
    relation_label: str = Field(min_length=1, max_length=1_000)
    origin_source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    target_source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    target_representation_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    target_context_character_count: int = Field(ge=1, le=100_000)
    access_scope: tuple[str, ...] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _envelope_is_deduplicated(self) -> RelatedContextEnvelope:
        for label, values in (
            ("origin source leaf", self.origin_source_leaf_ids),
            ("target source leaf", self.target_source_leaf_ids),
            ("target representation", self.target_representation_ids),
            ("access scope", self.access_scope),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"related context repeats a {label}")
        return self


class ReferenceAttachmentRecord(_FrozenModel):
    attachment_id: str = Field(min_length=1, max_length=500)
    request_id: str = Field(min_length=1, max_length=500)
    envelope: RelatedContextEnvelope
    traversal_step_ids: tuple[str, ...] = Field(min_length=1, max_length=20)
    selected_evidence_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    omitted_target_count: int = Field(ge=0, le=100)
    context_character_count: int = Field(ge=1, le=100_000)
    policy_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _attachment_matches_envelope(self) -> ReferenceAttachmentRecord:
        if self.context_character_count != self.envelope.target_context_character_count:
            raise ValueError("reference attachment context character count differs")
        if len(self.traversal_step_ids) != len(set(self.traversal_step_ids)):
            raise ValueError("reference attachment repeats a traversal step")
        if len(self.selected_evidence_ids) != len(set(self.selected_evidence_ids)):
            raise ValueError("reference attachment repeats selected evidence")
        return self


class ReferenceLimitation(_FrozenModel):
    mention_id: str = Field(min_length=1, max_length=500)
    reason: ReferenceUnresolvedReason
    public_message: str = Field(min_length=1, max_length=1_000)
    candidate_count: int = Field(ge=0, le=100)


class InternalReferenceArtifactManifest(_FrozenModel):
    schema_version: Literal["ragi-internal-reference-artifact-manifest.v1"] = (
        "ragi-internal-reference-artifact-manifest.v1"
    )
    artifact_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    corpus_manifest_digest: str = Field(pattern=SHA256_PATTERN)
    structure_artifact_digest: str = Field(pattern=SHA256_PATTERN)
    profile_digest: str = Field(pattern=SHA256_PATTERN)
    access_domain_digest: str = Field(pattern=SHA256_PATTERN)
    anchor_count: int = Field(ge=0, le=10_000_000)
    native_observation_count: int = Field(ge=0, le=10_000_000)
    cross_reference_edge_count: int = Field(ge=0, le=10_000_000)
    anchor_catalog_digest: str = Field(pattern=SHA256_PATTERN)
    native_observations_digest: str = Field(pattern=SHA256_PATTERN)
    graph_edges_digest: str = Field(pattern=SHA256_PATTERN)
    resolution_cache_identity_digest: str = Field(pattern=SHA256_PATTERN)
    state: ReferenceArtifactState
    failure_reason: ReferenceArtifactFailureCode | None = None
    manifest_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _manifest_is_exact(self) -> InternalReferenceArtifactManifest:
        if self.state == ReferenceArtifactState.failed:
            if self.failure_reason is None:
                raise ValueError("failed internal reference artifact requires a reason")
        elif self.failure_reason is not None:
            raise ValueError("non-failed internal reference artifact cannot carry a failure")
        expected = canonical_digest(self.model_dump(mode="json", exclude={"manifest_digest"}))
        if self.manifest_digest != expected:
            raise ValueError("internal reference manifest digest differs")
        return self


def build_cross_reference_edge(
    *,
    mention: ReferenceMentionSpan,
    target: ReferenceTargetAnchor,
    source_node_id: str,
    target_node_id: str,
    generator: str,
    confidence: float,
) -> CorpusGraphEdge:
    """Create one authenticated source-to-target graph edge without implying a backlink."""

    if mention.generation_id != target.generation_id:
        raise ValueError("cross reference target belongs to another generation")
    if mention.document_id != target.document_id:
        raise ValueError("cross reference target must remain in the same document")
    edge_seed = {
        "generation_id": mention.generation_id,
        "mention_id": mention.mention_id,
        "target_anchor_id": target.anchor_id,
        "source_node_id": source_node_id,
        "target_node_id": target_node_id,
        "generator": generator,
    }
    return CorpusGraphEdge(
        edge_id=f"cross-reference:{canonical_digest(edge_seed)}",
        generation_id=mention.generation_id,
        edge_type=CorpusEdgeType.cross_reference,
        source_node_id=source_node_id,
        target_node_id=target_node_id,
        generator=generator,
        confidence=confidence,
        evidence_leaf_ids=mention.source_leaf_ids,
        reversible=True,
    )


__all__ = [
    "DocumentInternalReferenceObservation",
    "InternalReferenceArtifactManifest",
    "ReferenceArtifactFailureCode",
    "ReferenceArtifactState",
    "ReferenceAttachmentRecord",
    "ReferenceCandidateMethod",
    "ReferenceCandidateProfile",
    "ReferenceDirection",
    "ReferenceLimitation",
    "ReferenceMentionSpan",
    "ReferenceRecoveryDiagnostic",
    "ReferenceRecoveryReason",
    "ReferenceRecoveryStage",
    "ReferenceResolutionDecision",
    "ReferenceResolutionRequest",
    "ReferenceResolutionStatus",
    "ReferenceTargetAnchor",
    "ReferenceTargetCandidate",
    "ReferenceTargetKind",
    "ReferenceTraversalMode",
    "ReferenceTraversalPolicy",
    "ReferenceTraversalRecord",
    "ReferenceTraversalStep",
    "ReferenceUnresolvedReason",
    "RelatedContextEnvelope",
    "SemanticReferenceProposal",
    "build_cross_reference_edge",
]
