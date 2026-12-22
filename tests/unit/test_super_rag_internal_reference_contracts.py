from __future__ import annotations

import pytest
from pydantic import ValidationError

from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.graphs import CorpusEdgeType
from super_rag.retrieval.internal_reference_contracts import (
    DocumentInternalReferenceObservation,
    InternalReferenceArtifactManifest,
    ReferenceArtifactFailureCode,
    ReferenceArtifactState,
    ReferenceAttachmentRecord,
    ReferenceCandidateMethod,
    ReferenceCandidateProfile,
    ReferenceDirection,
    ReferenceLimitation,
    ReferenceMentionSpan,
    ReferenceRecoveryDiagnostic,
    ReferenceResolutionDecision,
    ReferenceResolutionStatus,
    ReferenceTargetAnchor,
    ReferenceTargetCandidate,
    ReferenceTargetKind,
    ReferenceTraversalMode,
    ReferenceTraversalPolicy,
    ReferenceTraversalRecord,
    ReferenceTraversalStep,
    ReferenceUnresolvedReason,
    RelatedContextEnvelope,
    SemanticReferenceProposal,
    build_cross_reference_edge,
)


def _digest(label: str) -> str:
    return canonical_digest({"label": label})


def _mention() -> ReferenceMentionSpan:
    text = "as shown in Appendix A"
    return ReferenceMentionSpan(
        mention_id="reference-mention:1",
        generation_id="corpus-generation:test",
        document_id="document:test",
        source_element_id="element:paragraph:1",
        source_representation_id="representation:paragraph:1",
        source_leaf_ids=("leaf:paragraph:1",),
        mention_text=text,
        mention_text_digest=text_digest(text),
        start_char=41,
        end_char=41 + len(text),
        source_text_digest=_digest("source-paragraph"),
        source_order=10,
    )


def _anchor() -> ReferenceTargetAnchor:
    return ReferenceTargetAnchor(
        anchor_id="reference-anchor:appendix-a",
        generation_id="corpus-generation:test",
        document_id="document:test",
        target_kind=ReferenceTargetKind.appendix,
        canonical_label="Appendix A",
        exact_aliases=("Appendix A", "APPENDIX A"),
        target_element_ids=("element:appendix-a-heading",),
        target_representation_ids=("representation:appendix-a:parent",),
        source_leaf_ids=("leaf:appendix-a:heading", "leaf:appendix-a:body"),
        heading_path=("Appendix A",),
        source_order_start=120,
        source_order_end=145,
    )


def test_target_anchor_and_mention_are_exact_generation_bound_source_records() -> None:
    mention = _mention()
    anchor = _anchor()

    assert mention.end_char - mention.start_char == len(mention.mention_text)
    assert anchor.target_kind == ReferenceTargetKind.appendix
    assert anchor.source_order_start < anchor.source_order_end

    with pytest.raises(ValidationError, match="mention text digest"):
        ReferenceMentionSpan.model_validate(
            {**mention.model_dump(mode="json"), "mention_text_digest": _digest("wrong")}
        )
    with pytest.raises(ValidationError, match="source order"):
        ReferenceTargetAnchor.model_validate(
            {
                **anchor.model_dump(mode="json"),
                "source_order_start": 200,
                "source_order_end": 100,
            }
        )


def test_native_observation_is_separate_from_reading_order_and_closes_over_target() -> None:
    mention = _mention()
    anchor = _anchor()
    observation = DocumentInternalReferenceObservation(
        observation_id="native-reference:1",
        generation_id=mention.generation_id,
        document_id=mention.document_id,
        mention=mention,
        target_kind=anchor.target_kind,
        native_target_identifier="pdf-destination:appendix-a",
        selected_anchor_id=anchor.anchor_id,
        direction=ReferenceDirection.forward,
        parser_component_id="super-rag-pdf-native-link-parser.v1",
        parser_artifact_digest=_digest("parser-artifact"),
    )

    assert observation.selected_anchor_id == anchor.anchor_id
    with pytest.raises(ValidationError, match="generation"):
        DocumentInternalReferenceObservation.model_validate(
            {**observation.model_dump(mode="json"), "generation_id": "other"}
        )


def test_semantic_proposal_quotes_exact_admitted_mention_but_does_not_select_target() -> None:
    mention = _mention()
    proposal = SemanticReferenceProposal(
        proposal_id="semantic-reference-proposal:1",
        requirement_id="requirement:1",
        evidence_id="evidence:paragraph:1",
        mention_id=mention.mention_id,
        quoted_mention=mention.mention_text,
        quoted_mention_digest=mention.mention_text_digest,
        target_description="the appendix defining the method assumptions",
        expected_target_kind=ReferenceTargetKind.appendix,
        expected_direction=ReferenceDirection.forward,
        material=True,
        reason="The referenced assumptions are needed to explain the method limits.",
    )

    assert "selected_anchor_id" not in proposal.model_fields
    with pytest.raises(ValidationError, match="quoted mention digest"):
        SemanticReferenceProposal.model_validate(
            {**proposal.model_dump(mode="json"), "quoted_mention": "Appendix B"}
        )


def test_candidate_profiles_keep_reference_search_separate_from_passage_fusion() -> None:
    exact = ReferenceCandidateProfile(
        profile_id="ragi-reference-candidates-native-exact.v1",
        methods=(ReferenceCandidateMethod.native_exact,),
        maximum_candidates_per_mention=1,
        require_same_document=True,
        allow_learned_search=False,
        lexical_depth=0,
        learned_depth=0,
    )
    combined = ReferenceCandidateProfile(
        profile_id="ragi-reference-candidates-lexical-learned.v1",
        methods=(
            ReferenceCandidateMethod.native_exact,
            ReferenceCandidateMethod.lexical,
            ReferenceCandidateMethod.learned_dense,
        ),
        maximum_candidates_per_mention=8,
        require_same_document=True,
        allow_learned_search=True,
        lexical_depth=8,
        learned_depth=8,
    )

    assert exact.maximum_candidates_per_mention == 1
    assert combined.allow_learned_search is True
    assert exact.digest == "sha256:2a349be8ae5a919d9c0165fa8a617ceb3cd35f29e8f37c8be952fa31e63009da"
    with pytest.raises(ValidationError, match="learned"):
        ReferenceCandidateProfile.model_validate(
            {**exact.model_dump(mode="json"), "allow_learned_search": True}
        )


def test_resolution_can_select_only_one_runner_supplied_alias() -> None:
    mention = _mention()
    anchor = _anchor()
    candidate = ReferenceTargetCandidate(
        candidate_alias="target-1",
        mention_id=mention.mention_id,
        anchor_id=anchor.anchor_id,
        document_id=anchor.document_id,
        target_kind=anchor.target_kind,
        label=anchor.canonical_label,
        method=ReferenceCandidateMethod.lexical,
        native_rank=1,
        native_score=4.2,
        direction=ReferenceDirection.forward,
        source_order_start=anchor.source_order_start,
    )
    decision = ReferenceResolutionDecision(
        decision_id="reference-resolution:1",
        mention_id=mention.mention_id,
        candidate_set_digest=canonical_digest([candidate.model_dump(mode="json")]),
        status=ReferenceResolutionStatus.resolved,
        candidate_aliases=(candidate.candidate_alias,),
        selected_candidate_alias=candidate.candidate_alias,
        unresolved_reason=None,
        explanation="The exact appendix label and direction match the mention.",
        resolver_profile_id="fixture-reference-resolver.v1",
    )

    assert decision.selected_candidate_alias == "target-1"
    with pytest.raises(ValidationError, match="runner-supplied"):
        ReferenceResolutionDecision.model_validate(
            {**decision.model_dump(mode="json"), "selected_candidate_alias": "foreign"}
        )
    with pytest.raises(ValidationError, match="unresolved reason"):
        ReferenceResolutionDecision.model_validate(
            {
                **decision.model_dump(mode="json"),
                "status": "unresolved",
                "selected_candidate_alias": None,
            }
        )
    with pytest.raises(ValidationError, match="at least two"):
        ReferenceResolutionDecision.model_validate(
            {
                **decision.model_dump(mode="json"),
                "status": "ambiguous",
                "selected_candidate_alias": None,
                "unresolved_reason": "ambiguous",
            }
        )


def test_traversal_policy_is_outgoing_bounded_and_does_not_imply_backlinks() -> None:
    policy = ReferenceTraversalPolicy(
        policy_id="ragi-reference-traversal-outgoing.v1",
        mode=ReferenceTraversalMode.outgoing_only,
        maximum_waves=1,
        maximum_mentions=4,
        maximum_targets=4,
        maximum_targets_per_mention=1,
        maximum_context_characters=8_000,
        maximum_scoped_target_hits=4,
        detect_cycles=True,
        require_same_document=True,
    )
    step = ReferenceTraversalStep(
        step_id="reference-step:1",
        mention_id=_mention().mention_id,
        source_anchor_id="reference-anchor:source",
        target_anchor_id=_anchor().anchor_id,
        edge_id="cross-reference-edge:1",
        direction=ReferenceDirection.forward,
        wave=1,
        disposition="selected",
        source_order_from=10,
        source_order_to=120,
    )

    assert policy.mode == ReferenceTraversalMode.outgoing_only
    assert policy.digest == (
        "sha256:eab2d0258da6d288297098d9443a8a4294d521d4d0323228203a573827a762df"
    )
    assert step.direction == ReferenceDirection.forward
    with pytest.raises(ValidationError, match="maximum_waves"):
        ReferenceTraversalPolicy.model_validate(
            {**policy.model_dump(mode="json"), "maximum_waves": 3}
        )
    assert (
        ReferenceTraversalPolicy.model_validate(
            {**policy.model_dump(mode="json"), "maximum_waves": 2}
        ).maximum_waves
        == 2
    )
    with pytest.raises(ValidationError, match="direction"):
        ReferenceTraversalStep.model_validate(
            {**step.model_dump(mode="json"), "direction": "backward"}
        )


def test_traversal_record_rejects_repeated_edges_cycles_and_context_excess() -> None:
    policy = ReferenceTraversalPolicy(
        policy_id="ragi-reference-traversal-outgoing.v1",
        mode=ReferenceTraversalMode.outgoing_only,
        maximum_waves=1,
        maximum_mentions=4,
        maximum_targets=4,
        maximum_targets_per_mention=1,
        maximum_context_characters=8_000,
        maximum_scoped_target_hits=4,
        detect_cycles=True,
        require_same_document=True,
    )
    step = ReferenceTraversalStep(
        step_id="reference-step:1",
        mention_id=_mention().mention_id,
        source_anchor_id="reference-anchor:source",
        target_anchor_id=_anchor().anchor_id,
        edge_id="cross-reference-edge:1",
        direction=ReferenceDirection.forward,
        wave=1,
        disposition="selected",
        source_order_from=10,
        source_order_to=120,
    )
    record = ReferenceTraversalRecord(
        record_id="reference-traversal-record:1",
        request_id="reference-request:1",
        generation_id="corpus-generation:test",
        policy=policy,
        policy_digest=policy.digest,
        steps=(step,),
        context_character_count=1_200,
    )
    assert record.steps == (step,)

    with pytest.raises(ValidationError, match="repeats an edge"):
        ReferenceTraversalRecord.model_validate(
            {
                **record.model_dump(mode="json"),
                "steps": [
                    step.model_dump(mode="json"),
                    step.model_copy(
                        update={
                            "step_id": "reference-step:2",
                            "target_anchor_id": "reference-anchor:appendix-b",
                        }
                    ).model_dump(mode="json"),
                ],
            }
        )
    with pytest.raises(ValidationError, match="cycle repeats"):
        ReferenceTraversalRecord.model_validate(
            {
                **record.model_dump(mode="json"),
                "steps": [
                    step.model_dump(mode="json"),
                    step.model_copy(
                        update={
                            "step_id": "reference-step:2",
                            "edge_id": "cross-reference-edge:2",
                            "source_anchor_id": "reference-anchor:middle",
                        }
                    ).model_dump(mode="json"),
                ],
            }
        )
    with pytest.raises(ValidationError, match="context bound"):
        ReferenceTraversalRecord.model_validate(
            {**record.model_dump(mode="json"), "context_character_count": 8_001}
        )

    second_target = step.model_copy(
        update={
            "step_id": "reference-step:2",
            "edge_id": "cross-reference-edge:2",
            "target_anchor_id": "reference-anchor:appendix-b",
            "source_order_to": 140,
        }
    )
    with pytest.raises(ValidationError, match="per-mention target bound"):
        ReferenceTraversalRecord(
            record_id="reference-traversal-record:per-mention-bound",
            request_id=record.request_id,
            generation_id=record.generation_id,
            policy=policy,
            policy_digest=policy.digest,
            steps=(step, second_target),
            context_character_count=2_400,
        )

    one_mention_policy = policy.model_copy(update={"maximum_mentions": 1})
    second_mention = second_target.model_copy(update={"mention_id": "reference-mention:2"})
    with pytest.raises(ValidationError, match="mention bound"):
        ReferenceTraversalRecord(
            record_id="reference-traversal-record:mention-bound",
            request_id=record.request_id,
            generation_id=record.generation_id,
            policy=one_mention_policy,
            policy_digest=one_mention_policy.digest,
            steps=(step, second_mention),
            context_character_count=2_400,
        )


def test_cross_reference_edge_is_directional_reversible_and_source_bound() -> None:
    mention = _mention()
    anchor = _anchor()
    edge = build_cross_reference_edge(
        mention=mention,
        target=anchor,
        source_node_id="corpus-node:source",
        target_node_id="corpus-node:appendix-a",
        generator="ragi-native-reference-projector.v1",
        confidence=1.0,
    )

    assert edge.edge_type == CorpusEdgeType.cross_reference
    assert edge.source_node_id == "corpus-node:source"
    assert edge.target_node_id == "corpus-node:appendix-a"
    assert edge.reversible is True
    assert edge.evidence_leaf_ids == mention.source_leaf_ids

    with pytest.raises(ValueError, match="same document"):
        build_cross_reference_edge(
            mention=mention,
            target=anchor.model_copy(update={"document_id": "document:other"}),
            source_node_id="corpus-node:source",
            target_node_id="corpus-node:other",
            generator="fixture",
            confidence=1.0,
        )


def test_related_context_envelope_and_attachment_preserve_origin_and_bounds() -> None:
    mention = _mention()
    anchor = _anchor()
    envelope = RelatedContextEnvelope(
        envelope_id="reference-envelope:1",
        generation_id=mention.generation_id,
        document_id=mention.document_id,
        requirement_id="requirement:1",
        origin_evidence_id="evidence:source",
        mention_id=mention.mention_id,
        target_anchor_id=anchor.anchor_id,
        relation_label="Referenced Appendix A",
        origin_source_leaf_ids=mention.source_leaf_ids,
        target_source_leaf_ids=anchor.source_leaf_ids,
        target_representation_ids=anchor.target_representation_ids,
        target_context_character_count=1_200,
        access_scope=("tenant:test", "library:test"),
    )
    attachment = ReferenceAttachmentRecord(
        attachment_id="reference-attachment:1",
        request_id="reference-request:1",
        envelope=envelope,
        traversal_step_ids=("reference-step:1",),
        selected_evidence_ids=("evidence:appendix-a",),
        omitted_target_count=0,
        context_character_count=envelope.target_context_character_count,
        policy_digest=_digest("policy"),
    )

    assert attachment.envelope.origin_evidence_id == "evidence:source"
    with pytest.raises(ValidationError, match="context character"):
        ReferenceAttachmentRecord.model_validate(
            {**attachment.model_dump(mode="json"), "context_character_count": 999}
        )


def test_unresolved_limitations_and_manifest_are_typed_and_self_authenticating() -> None:
    limitation = ReferenceLimitation(
        mention_id=_mention().mention_id,
        reason=ReferenceUnresolvedReason.ambiguous,
        public_message="The source points to more than one possible appendix target.",
        candidate_count=2,
    )
    anchor = _anchor()
    body = {
        "schema_version": "ragi-internal-reference-artifact-manifest.v1",
        "artifact_id": "internal-reference-artifact:test",
        "generation_id": anchor.generation_id,
        "corpus_manifest_digest": _digest("corpus"),
        "structure_artifact_digest": _digest("structure"),
        "profile_digest": _digest("reference-profile"),
        "access_domain_digest": _digest("access"),
        "anchor_count": 1,
        "native_observation_count": 0,
        "cross_reference_edge_count": 0,
        "anchor_catalog_digest": canonical_digest([anchor.model_dump(mode="json")]),
        "native_observations_digest": canonical_digest([]),
        "graph_edges_digest": canonical_digest([]),
        "resolution_cache_identity_digest": _digest("resolution-cache"),
        "state": ReferenceArtifactState.ready,
        "failure_reason": None,
    }
    manifest = InternalReferenceArtifactManifest.model_validate(
        {**body, "manifest_digest": canonical_digest(body)}
    )

    assert limitation.reason == ReferenceUnresolvedReason.ambiguous
    assert manifest.state == ReferenceArtifactState.ready
    with pytest.raises(ValidationError, match="manifest digest"):
        InternalReferenceArtifactManifest.model_validate(
            {**manifest.model_dump(mode="json"), "anchor_count": 2}
        )
    failed_body = {
        **body,
        "state": ReferenceArtifactState.failed,
        "failure_reason": ReferenceArtifactFailureCode.artifact_corrupt,
    }
    failed = InternalReferenceArtifactManifest.model_validate(
        {**failed_body, "manifest_digest": canonical_digest(failed_body)}
    )
    assert failed.failure_reason == ReferenceArtifactFailureCode.artifact_corrupt
    with pytest.raises(ValidationError, match="requires a reason"):
        no_reason = {**body, "state": ReferenceArtifactState.failed}
        InternalReferenceArtifactManifest.model_validate(
            {**no_reason, "manifest_digest": canonical_digest(no_reason)}
        )


@pytest.mark.parametrize(
    "target_kind",
    [
        ReferenceTargetKind.section,
        ReferenceTargetKind.appendix,
        ReferenceTargetKind.figure,
        ReferenceTargetKind.table,
        ReferenceTargetKind.formula,
        ReferenceTargetKind.footnote,
        ReferenceTargetKind.bibliography_entry,
        ReferenceTargetKind.bookmark,
        ReferenceTargetKind.annotation,
        ReferenceTargetKind.parser_target,
    ],
)
def test_all_required_target_kinds_are_explicit(target_kind: ReferenceTargetKind) -> None:
    assert target_kind.value


@pytest.mark.parametrize(
    "invalid",
    [
        {"prepared_count": 2},
        {"processed_request_count": 2},
        {"observed_target_count": -1},
        {"reason_code": None},
        {"exception_type": None},
        {"stage": "complete"},
        {"status": "completed"},
        {"source_text": "must never be included"},
    ],
)
def test_reference_diagnostic_rejects_inconsistent_progress_or_source_payload(invalid) -> None:
    payload = dict(
        status="failed",
        stage="provider_selection",
        reason_code="provider_unavailable",
        exception_type="ProviderExecutionError",
        request_count=1,
        provider_selected=False,
        prepared_count=0,
        processed_request_count=0,
        observed_target_count=0,
        observed_context_characters=0,
    )
    with pytest.raises(ValidationError):
        ReferenceRecoveryDiagnostic.model_validate({**payload, **invalid})
