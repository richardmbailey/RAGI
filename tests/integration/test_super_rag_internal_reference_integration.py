from __future__ import annotations

from pathlib import Path

import pytest

from super_rag.library import provider as provider_module
from super_rag.library.provider import (
    RAGI_INTERNAL_REFERENCE_TRAVERSAL_POLICY,
    RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE,
    InternalReferenceRuntime,
    LocalLibraryProvider,
)
from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.file_backed_representations import FileBackedRepresentationCatalogue
from super_rag.retrieval.internal_reference_contracts import (
    DocumentInternalReferenceObservation,
    ReferenceDirection,
    ReferenceMentionSpan,
    ReferenceTargetAnchor,
    ReferenceTargetKind,
    ReferenceUnresolvedReason,
    SemanticReferenceProposal,
)
from super_rag.retrieval.internal_reference_store import InternalReferenceArtifactStore
from tests.unit.test_super_rag_document_library import SOURCE, _application, _FixtureReconstructor
from tests.unit.test_super_rag_ragi_runtime import _runtime


def _unique_phrase(text: str) -> str:
    words = text.split()
    for width in (3, 2, 1):
        for start in range(max(0, len(words) - width + 1)):
            phrase = " ".join(words[start : start + width]).strip(".,;:()[]")
            if phrase and text.count(phrase) == 1:
                return phrase
    raise AssertionError("fixture has no unique reference phrase")


def test_local_provider_follows_exact_reference_and_returns_normal_source_evidence(
    tmp_path: Path,
) -> None:
    runtime, _manager, _services = _runtime(tmp_path)
    snapshot = runtime.store.active_snapshot()
    assert snapshot is not None
    bundles = runtime.store.load_paragraph_bundles(snapshot)
    representations = tuple(
        artifact
        for bundle in bundles
        for artifact in (*bundle.children, *bundle.parents)
        if artifact.retrieval_text
    )
    assert len(representations) >= 2
    origin = representations[0]
    target = representations[-1]
    source_text = origin.retrieval_text or ""
    phrase = _unique_phrase(source_text)
    structure_digest = canonical_digest({"fixture": "reference-structure"})
    anchor = ReferenceTargetAnchor(
        anchor_id="reference-anchor:fixture-target",
        generation_id=snapshot.generation.generation_id,
        document_id=snapshot.documents[0].document_id,
        target_kind=ReferenceTargetKind.section,
        canonical_label=phrase,
        exact_aliases=(phrase,),
        target_element_ids=tuple(target.source_element_ids),
        target_representation_ids=(target.reference.representation_id,),
        source_leaf_ids=tuple(target.reference.source_leaf_ids),
        heading_path=(phrase,),
        source_order_start=10_000,
        source_order_end=10_000,
    )
    reference_store = InternalReferenceArtifactStore(runtime.store.root)
    manifest = reference_store.build(
        generation_id=snapshot.generation.generation_id,
        corpus_manifest_digest=snapshot.generation.manifest_digest,
        structure_artifact_digest=structure_digest,
        profile_digest=canonical_digest({"profile": "fixture-reference"}),
        access_domain_digest=canonical_digest({"access": "fixture-public"}),
        anchors=(anchor,),
        native_observations=(),
        graph_edges=(),
    )
    opened = reference_store.open(
        generation_id=snapshot.generation.generation_id,
        profile_digest=manifest.profile_digest,
        corpus_manifest_digest=snapshot.generation.manifest_digest,
        structure_artifact_digest=structure_digest,
        access_domain_digest=manifest.access_domain_digest,
    )
    retrieval_profile = RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE.model_copy(
        update={
            "profile_id": "fixture-reference-retrieval.v1",
            "reference_traversal_policy": RAGI_INTERNAL_REFERENCE_TRAVERSAL_POLICY,
        }
    )
    factory_calls: list[str] = []

    def open_reference_runtime() -> InternalReferenceRuntime:
        factory_calls.append("opened")
        return InternalReferenceRuntime(
            artifact=opened,
            policy=RAGI_INTERNAL_REFERENCE_TRAVERSAL_POLICY,
        )

    provider = LocalLibraryProvider(
        snapshot,
        profile=retrieval_profile,
        paragraph_bundles=bundles,
        internal_reference_runtime_factory=open_reference_runtime,
    )
    assert factory_calls == []
    ordinary_observation = provider.retrieve(
        "What does this fixture explain?",
        generation=snapshot.generation,
    )
    assert ordinary_observation.source_leaves
    assert factory_calls == []
    origin_leaf = provider._paragraph_evidence_by_representation_id[
        origin.reference.representation_id
    ]
    origin_source = provider._source_leaf(origin_leaf)
    start = origin_leaf.text.index(phrase)
    mention = ReferenceMentionSpan(
        mention_id="reference-mention:fixture",
        generation_id=snapshot.generation.generation_id,
        document_id=origin_source.document_id,
        source_element_id=origin_source.element_ids[0],
        source_representation_id=origin.reference.representation_id,
        source_leaf_ids=(origin_leaf.leaf_id,),
        mention_text=phrase,
        mention_text_digest=text_digest(phrase),
        start_char=start,
        end_char=start + len(phrase),
        source_text_digest=text_digest(origin_leaf.text),
        source_order=0,
    )
    proposal = SemanticReferenceProposal(
        proposal_id="semantic-reference:fixture",
        requirement_id="requirement:fixture",
        evidence_id=origin_source.evidence_id,
        mention_id=mention.mention_id,
        quoted_mention=phrase,
        quoted_mention_digest=text_digest(phrase),
        target_description=phrase,
        expected_target_kind=ReferenceTargetKind.section,
        expected_direction=ReferenceDirection.unknown,
        material=True,
        reason="The exact internal target is required by the source-safe fixture.",
    )

    observation, result = provider.recover_reference_context(
        request_id="request:fixture-reference",
        query="What does the referenced source-safe fixture explain?",
        proposal=proposal,
        mention=mention,
        allowed_access_scope=frozenset(target.reference.taint_access_scope),
    )

    assert factory_calls == ["opened"]
    assert observation.source_leaves
    assert observation.retrieval_context[0].reference.representation_id == (
        target.reference.representation_id
    )
    assert result.attachments[0].envelope.origin_evidence_id == origin_source.evidence_id
    assert result.attachments[0].envelope.target_anchor_id == anchor.anchor_id
    assert result.traversal.steps[0].direction in {
        ReferenceDirection.forward,
        ReferenceDirection.backward,
    }
    assert result.limitations == ()


@pytest.mark.parametrize("case", ("exact", "no_candidate", "native_second_hop", "inaccessible"))
def test_local_provider_hydrates_only_reachable_reference_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    store, application = _application(tmp_path, _FixtureReconstructor())
    (store.inbox / "reference-source.pdf").write_bytes(SOURCE.read_bytes())
    # Ingest both documents together, as in the existing multi-document fixture.
    (store.inbox / "unrelated-reference-source.pdf").write_bytes(
        SOURCE.read_bytes() + b"\n% second harmless fixture revision\n"
    )
    application.process_inbox(run_id="reference-fixture:two-documents")
    snapshot = store.active_snapshot()
    assert snapshot is not None
    bundles = store.load_paragraph_bundles(snapshot)
    assert len(snapshot.documents) == 2
    representations = tuple(
        artifact
        for bundle in bundles
        for artifact in bundle.children
        if artifact.retrieval_text
        and artifact.reference.source_leaf_ids[0]
        in {
            leaf.leaf_id
            for leaf in snapshot.leaves
            if leaf.document_id == snapshot.documents[0].document_id
        }
    )
    assert len(representations) >= 3
    origin = representations[0]
    target = representations[1]
    second_target = representations[2]
    source_text = origin.retrieval_text or ""
    phrase = _unique_phrase(source_text)
    structure_digest = canonical_digest({"fixture": "reference-structure"})
    anchor = ReferenceTargetAnchor(
        anchor_id="reference-anchor:fixture-target",
        generation_id=snapshot.generation.generation_id,
        document_id=snapshot.documents[0].document_id,
        target_kind=ReferenceTargetKind.section,
        canonical_label=phrase,
        exact_aliases=(phrase,),
        target_element_ids=tuple(target.source_element_ids),
        target_representation_ids=(target.reference.representation_id,),
        source_leaf_ids=tuple(target.reference.source_leaf_ids),
        heading_path=(phrase,),
        source_order_start=10_000,
        source_order_end=10_000,
    )
    second_anchor = anchor.model_copy(
        update={
            "anchor_id": "reference-anchor:second-target",
            "target_kind": ReferenceTargetKind.table,
            "canonical_label": "Table 3",
            "exact_aliases": ("Table 3",),
            "target_element_ids": tuple(second_target.source_element_ids),
            "target_representation_ids": (second_target.reference.representation_id,),
            "source_leaf_ids": tuple(second_target.reference.source_leaf_ids),
            "source_order_start": 20_000,
            "source_order_end": 20_000,
        }
    )
    unrelated = next(
        bundle.children[0]
        for bundle in bundles
        if bundle.children[0].reference.source_leaf_ids[0]
        in {
            leaf.leaf_id
            for leaf in snapshot.leaves
            if leaf.document_id == snapshot.documents[1].document_id
        }
    )
    unrelated_anchor = anchor.model_copy(
        update={
            "anchor_id": "reference-anchor:unrelated-document",
            "document_id": snapshot.documents[1].document_id,
            "canonical_label": "Unrelated reference",
            "exact_aliases": ("Unrelated reference",),
            "target_element_ids": tuple(unrelated.source_element_ids),
            "target_representation_ids": (unrelated.reference.representation_id,),
            "source_leaf_ids": tuple(unrelated.reference.source_leaf_ids),
        }
    )
    target_text = target.retrieval_text or ""
    second_mention = ReferenceMentionSpan(
        mention_id="reference-mention:second-hop",
        generation_id=snapshot.generation.generation_id,
        document_id=anchor.document_id,
        source_element_id=target.source_element_ids[0],
        source_representation_id=target.reference.representation_id,
        source_leaf_ids=tuple(target.reference.source_leaf_ids),
        mention_text=target_text,
        mention_text_digest=text_digest(target_text),
        start_char=0,
        end_char=len(target_text),
        source_text_digest=text_digest(target_text),
        source_order=10_001,
    )
    native = DocumentInternalReferenceObservation(
        observation_id="native-reference:second-hop",
        generation_id=anchor.generation_id,
        document_id=anchor.document_id,
        mention=second_mention,
        target_kind=second_anchor.target_kind,
        native_target_identifier="fixture-destination:table-3",
        selected_anchor_id=second_anchor.anchor_id,
        direction=ReferenceDirection.forward,
        parser_component_id="fixture-parser.v1",
        parser_artifact_digest=canonical_digest({"parser": "fixture"}),
    )
    reference_store = InternalReferenceArtifactStore(store.root)
    manifest = reference_store.build(
        generation_id=snapshot.generation.generation_id,
        corpus_manifest_digest=snapshot.generation.manifest_digest,
        structure_artifact_digest=structure_digest,
        profile_digest=canonical_digest({"profile": "fixture-reference"}),
        access_domain_digest=canonical_digest({"access": "fixture-public"}),
        anchors=(anchor, second_anchor, unrelated_anchor),
        native_observations=(native,) if case == "native_second_hop" else (),
        graph_edges=(),
    )
    opened = reference_store.open(
        generation_id=snapshot.generation.generation_id,
        profile_digest=manifest.profile_digest,
        corpus_manifest_digest=snapshot.generation.manifest_digest,
        structure_artifact_digest=structure_digest,
        access_domain_digest=manifest.access_domain_digest,
    )
    retrieval_profile = RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE.model_copy(
        update={
            "profile_id": "fixture-reference-retrieval.v1",
            "reference_traversal_policy": RAGI_INTERNAL_REFERENCE_TRAVERSAL_POLICY,
        }
    )
    factory_calls: list[str] = []

    def open_reference_runtime() -> InternalReferenceRuntime:
        factory_calls.append("opened")
        return InternalReferenceRuntime(
            artifact=opened,
            policy=RAGI_INTERNAL_REFERENCE_TRAVERSAL_POLICY,
        )

    expected_provider = LocalLibraryProvider(
        snapshot,
        profile=retrieval_profile,
        paragraph_bundles=bundles,
        internal_reference_runtime_factory=open_reference_runtime,
    )
    catalogue = FileBackedRepresentationCatalogue(
        root=store.root,
        references=snapshot.paragraph_artifacts,
        bundles=bundles,
        source_order_by_leaf_id={leaf.leaf_id: leaf.source_order for leaf in snapshot.leaves},
        document_id_by_leaf_id={leaf.leaf_id: leaf.document_id for leaf in snapshot.leaves},
        maximum_cached_artifacts=2,
    )
    provider = LocalLibraryProvider(
        snapshot,
        profile=retrieval_profile,
        paragraph_bundles=bundles,
        representation_catalogue=catalogue,
        internal_reference_runtime_factory=open_reference_runtime,
    )
    assert factory_calls == []
    origin_leaf = provider._paragraph_evidence_by_representation_id[
        origin.reference.representation_id
    ]
    origin_source = provider._source_leaf(origin_leaf)
    start = origin_leaf.text.index(phrase)
    mention = ReferenceMentionSpan(
        mention_id="reference-mention:fixture",
        generation_id=snapshot.generation.generation_id,
        document_id=origin_source.document_id,
        source_element_id=origin_source.element_ids[0],
        source_representation_id=origin.reference.representation_id,
        source_leaf_ids=(origin_leaf.leaf_id,),
        mention_text=phrase,
        mention_text_digest=text_digest(phrase),
        start_char=start,
        end_char=start + len(phrase),
        source_text_digest=text_digest(origin_leaf.text),
        source_order=0,
    )
    proposal = SemanticReferenceProposal(
        proposal_id="semantic-reference:fixture",
        requirement_id="requirement:fixture",
        evidence_id=origin_source.evidence_id,
        mention_id=mention.mention_id,
        quoted_mention=phrase,
        quoted_mention_digest=text_digest(phrase),
        target_description=phrase,
        expected_target_kind=(
            ReferenceTargetKind.formula if case == "no_candidate" else ReferenceTargetKind.section
        ),
        expected_direction=ReferenceDirection.unknown,
        material=True,
        reason="The exact internal target is required by the source-safe fixture.",
    )

    arguments = dict(
        request_id="request:fixture-reference",
        query="What does the referenced source-safe fixture explain?",
        proposal=proposal,
        mention=mention,
        allowed_access_scope=(
            frozenset()
            if case == "inaccessible"
            else frozenset(target.reference.taint_access_scope)
        ),
    )
    expected_observation, expected_result = expected_provider.recover_reference_context(**arguments)
    candidate_lookups: list[str] = []
    original_candidates = provider_module._reference_target_candidates

    def counted_candidates(**kwargs):  # type: ignore[no-untyped-def]
        candidate_lookups.append(kwargs["mention"].mention_id)
        return original_candidates(**kwargs)

    monkeypatch.setattr(provider_module, "_reference_target_candidates", counted_candidates)
    # Normal runner prepares before recovery, even for exact and missing targets.
    assert provider.prepare_reference_resolution(
        request_id=arguments["request_id"], proposal=proposal, mention=mention,
    ) is None
    hydrated: list[str] = []
    permitted = {origin.reference.representation_id}
    if case != "no_candidate":
        permitted.add(target.reference.representation_id)
    if case == "native_second_hop":
        permitted.add(second_target.reference.representation_id)
    original_getitem = FileBackedRepresentationCatalogue.__getitem__

    def bounded_getitem(self: FileBackedRepresentationCatalogue, key: str):
        assert key in permitted, f"unrelated representation hydrated: {key}"
        hydrated.append(key)
        return original_getitem(self, key)

    monkeypatch.setattr(FileBackedRepresentationCatalogue, "__getitem__", bounded_getitem)
    observation, result = provider.recover_reference_context(**arguments)

    assert factory_calls == ["opened", "opened"]
    assert result == expected_result
    assert observation == expected_observation
    assert len(candidate_lookups) == 1
    # A different request must not reuse this request's completed lookup.
    provider.prepare_reference_resolution(
        request_id="request:other-reference", proposal=proposal, mention=mention,
    )
    before_other_request = len(candidate_lookups)
    repeated_observation, repeated_result = provider.recover_reference_context(**arguments)
    assert repeated_result == expected_result
    assert repeated_observation == expected_observation
    assert len(candidate_lookups) == before_other_request + 1
    if case == "no_candidate":
        provider.prepare_reference_resolution(
            request_id=arguments["request_id"], proposal=proposal, mention=mention,
        )
        for index in range(RAGI_INTERNAL_REFERENCE_TRAVERSAL_POLICY.maximum_mentions):
            provider.prepare_reference_resolution(
                request_id=f"request:eviction:{index}", proposal=proposal, mention=mention,
            )
        assert len(provider._prepared_reference_candidates) == (
            RAGI_INTERNAL_REFERENCE_TRAVERSAL_POLICY.maximum_mentions
        )
        before_eviction = len(candidate_lookups)
        assert provider.recover_reference_context(**arguments) == (
            expected_observation, expected_result,
        )
        assert len(candidate_lookups) == before_eviction + 1
        assert not hydrated
        assert not observation.source_leaves
        assert not result.traversal.steps
        assert result.limitations[0].reason == ReferenceUnresolvedReason.no_candidate
    elif case == "inaccessible":
        assert not observation.source_leaves
        assert result.limitations[0].reason == ReferenceUnresolvedReason.inaccessible
    else:
        expected_targets = (anchor, second_anchor) if case == "native_second_hop" else (anchor,)
        assert tuple(step.target_anchor_id for step in result.traversal.steps) == tuple(
            item.anchor_id for item in expected_targets
        )
        assert tuple(step.wave for step in result.traversal.steps) == tuple(
            range(1, len(expected_targets) + 1)
        )
        assert tuple(
            item.reference.representation_id for item in observation.retrieval_context
        ) == (
            (target.reference.representation_id, second_target.reference.representation_id)
            if case == "native_second_hop"
            else (target.reference.representation_id,)
        )
        assert result.attachments[0].envelope.origin_evidence_id == origin_source.evidence_id
        assert result.attachments[0].envelope.target_anchor_id == anchor.anchor_id
        assert result.limitations == ()
