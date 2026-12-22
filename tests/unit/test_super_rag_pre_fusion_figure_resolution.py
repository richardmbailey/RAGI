"""Resolve the bounded raw figure roster through active Marker source assets."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import super_rag.library.provider as provider_module
import super_rag.library.store as store_module
from super_rag.answer_trace import AnswerTrace
from super_rag.ingestion.marker_reconstructor import adapt_marker_result
from super_rag.library.provider import (
    RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
    CaptionDiscoveryOrigin,
    CaptionDiscoveryRejectionReason,
    CaptionDiscoveryResolutionTraceEvent,
    LocalLibraryIndexCache,
    LocalLibraryProvider,
    RawFigureReferenceMention,
    RawFigureReferenceOrigin,
    RawFigureReferenceRejectionReason,
    RawFigureResolutionTraceEvent,
)
from super_rag.library.store import DocumentLibraryStore
from super_rag.retrieval.admission import AccessClass
from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.learned_retrieval_contracts import RetrievalMethod
from super_rag.retrieval.local_index import IndexedLeaf
from tests.unit.test_super_rag_marker_reconstructor import (
    _contained_result,
    _native_document,
    _png_bytes,
)
from tests.unit.test_super_rag_paragraph_migration import SOURCE, _FixtureReconstructor


def _provider_with_real_marker_figure(
    tmp_path: Path,
    *,
    paragraph_text: str = "Regional methane emissions are reported in Figure 2.6.",
    caption_text: str = "Figure 2.6: Regional methane emissions by sector",
    seed_explicit_mention: bool = True,
    caption_discovery_enabled: bool = False,
    split_reference: bool = False,
    append_list_item: bool = False,
    append_unrelated_document: bool = False,
) -> tuple[DocumentLibraryStore, LocalLibraryProvider, frozenset[str]]:
    image = _png_bytes()
    native = json.loads(_native_document(image))
    page = native["children"][0]
    if split_reference:
        page["children"][0]["html"] = (
            "<p>Regional methane emissions are reported in Figure</p>"
        )
        page["children"].insert(
            1,
            {
                "id": "/page/0/Text/6",
                "block_type": "Text",
                "bbox": [5, 20, 95, 25],
                "html": "<p>2.6 and sector detail.</p>",
                "children": [],
                "images": {},
            },
        )
    else:
        page["children"][0]["html"] = f"<p>{paragraph_text}</p>"
    if append_list_item:
        page["children"].insert(
            1,
            {
                "id": "/page/0/ListItem/6",
                "block_type": "ListItem",
                "bbox": [5, 20, 95, 24],
                "html": "<li>Public context for the same regional estimate.</li>",
                "children": [],
                "images": {},
            },
        )
    figure_group = next(
        item for item in page["children"] if item["block_type"] == "FigureGroup"
    )
    caption = next(
        item for item in figure_group["children"] if item["block_type"] == "Caption"
    )
    caption["html"] = f"<p>{caption_text}</p>"
    source_path = tmp_path / "source.pdf"
    output = adapt_marker_result(
        _contained_result(json.dumps(native, separators=(",", ":")).encode(), source_path=source_path),
        source_path=source_path,
        document_id="document:p1-3-marker-test",
        document_version="v1",
        run_id="run:marker-adapter-test",
    )
    store = DocumentLibraryStore(tmp_path / "library")
    store.initialize()
    snapshot = store.publish_document(
        document_ir=output.document_ir,
        projection=output.projection,
        reconstruction=output.reconstruction,
        artifact_payloads=output.artifact_payloads,
        original_name="p1-3-marker-test.pdf",
        ingested_at="2026-09-27T12:00:00Z",
    )
    if append_unrelated_document:
        second_source = tmp_path / "unrelated.pdf"
        second_source.write_bytes(SOURCE.read_bytes() + b"\n% retained figure successor\n")
        second = _FixtureReconstructor().reconstruct(
            second_source,
            run_id="run:retained-figure-successor",
            document_id="document:retained-figure-successor",
            document_version="v1",
        )
        store.publish_document(
            document_ir=second.document_ir,
            projection=second.projection,
            reconstruction=second.reconstruction,
            artifact_payloads=second.artifact_payloads,
            original_name=second_source.name,
            ingested_at="2026-09-27T12:01:00Z",
        )
        active_snapshot = store.active_snapshot()
        assert active_snapshot is not None
        snapshot = active_snapshot
    provider = LocalLibraryProvider(
        snapshot,
        top_k=1,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
        caption_discovery_enabled=caption_discovery_enabled,
        index_cache=(
            LocalLibraryIndexCache(persistent_root=tmp_path / "indexes")
            if append_unrelated_document
            else None
        ),
    )
    bundle = provider._ensure_index_bundle()
    provider._paragraph_documents = bundle.paragraph_documents
    indexed = next(
        item
        for item in bundle.paragraph_documents.values()
        if item.document_id == output.document_ir.document_id
        if item.parent_representation_id is not None
        if not seed_explicit_mention
        or "Figure 2.6"
        in (provider._representations[item.parent_representation_id].retrieval_text or "")
    )
    parent_id = indexed.parent_representation_id
    assert parent_id is not None
    parent = provider._representations[parent_id]
    if seed_explicit_mention:
        assert "Figure 2.6" in (parent.retrieval_text or "")
        mention = RawFigureReferenceMention(
            generation_id=snapshot.generation.generation_id,
            document_id=output.document_ir.document_id,
            printed_label="2.6",
            normalized_label="2.6",
            origins=(
                RawFigureReferenceOrigin(
                    retrieval_wave=1,
                    lane_id="retrieval-lane:original",
                    method=RetrievalMethod.bm25,
                    native_rank=22,
                    native_score=0.01,
                    index_document_id=indexed.index_document_id,
                    representation_id=indexed.representation_id,
                    parent_representation_id=parent_id,
                    source_leaf_ids=tuple(parent.reference.source_leaf_ids),
                    citing_excerpt="Regional methane emissions are reported in Figure 2.6.",
                ),
            ),
        )
        provider._raw_figure_reference_roster = (mention,)
    document = snapshot.documents[0]
    return store, provider, frozenset({document.raw_digest})


def _resolve(
    store: DocumentLibraryStore,
    provider: LocalLibraryProvider,
    allowed_digests: frozenset[str],
    *,
    allowed_access_classes: frozenset[AccessClass] = frozenset({AccessClass.public}),
    allowed_access_scope: frozenset[str] = frozenset({"public"}),
    target_resolver=None,
    resolver=None,
):
    return provider.resolve_raw_figure_reference_roster(
        authorized_document_raw_digests=allowed_digests,
        allowed_access_classes=allowed_access_classes,
        allowed_access_scope=allowed_access_scope,
        figure_target_resolver=target_resolver or store.resolve_marker_figure_target,
        figure_asset_resolver=resolver or store.resolve_marker_figure_asset,
    )


def _resolve_caption_discovery(
    store: DocumentLibraryStore,
    provider: LocalLibraryProvider,
    allowed_digests: frozenset[str],
    *,
    allowed_access_classes: frozenset[AccessClass] = frozenset({AccessClass.public}),
    allowed_access_scope: frozenset[str] = frozenset({"public"}),
    target_resolver=None,
    resolver=None,
):
    return provider.resolve_caption_discovery_roster(
        authorized_document_raw_digests=allowed_digests,
        allowed_access_classes=allowed_access_classes,
        allowed_access_scope=allowed_access_scope,
        figure_target_resolver=target_resolver or store.resolve_marker_figure_target,
        figure_asset_resolver=resolver or store.resolve_marker_figure_asset,
    )


@pytest.mark.parametrize("caption_discovery", [False, True])
def test_zero_budget_resolution_trace_counts_candidates_without_asset_attempts(
    tmp_path: Path, caption_discovery: bool,
) -> None:
    if caption_discovery:
        _store, provider, _allowed_digests, _observation = _discover_q02_caption(tmp_path)
    else:
        _store, provider, _allowed_digests = _provider_with_real_marker_figure(tmp_path)
    trace = AnswerTrace.create(tmp_path / "answer-traces", "zero image budget")
    provider.qa_trace = trace
    provider.record_zero_budget_figure_asset_resolution()
    trace.close()

    stage_text = (trace.directory / "6_returned_chunks.txt").read_text(encoding="utf-8")
    raw_payload = stage_text.split("Raw referenced-figure asset resolution", 1)[1]
    caption_payload = stage_text.split("Caption-discovery asset resolution", 1)[1]
    raw_data, _ = json.JSONDecoder().raw_decode(raw_payload[raw_payload.index("{") :])
    caption_data, _ = json.JSONDecoder().raw_decode(
        caption_payload[caption_payload.index("{") :]
    )
    raw = RawFigureResolutionTraceEvent.model_validate(raw_data)
    caption = CaptionDiscoveryResolutionTraceEvent.model_validate(caption_data)
    assert raw.candidate_identity_count == (0 if caption_discovery else 1)
    assert caption.candidate_identity_count == (1 if caption_discovery else 0)
    for event in (raw, caption):
        assert event.status == "completed"
        assert event.attempted_identity_count == 0
        assert event.resolved_count == 0
        assert event.rejected_count == 0


def _discover_q02_caption(
    tmp_path: Path,
    *,
    append_unrelated_document: bool = False,
    trace: AnswerTrace | None = None,
):
    store, provider, allowed_digests = _provider_with_real_marker_figure(
        tmp_path,
        paragraph_text="Regional methane outcomes are summarized by sector.",
        caption_text="Figure 2.7: Regional methane emissions by sector",
        seed_explicit_mention=False,
        caption_discovery_enabled=True,
        append_unrelated_document=append_unrelated_document,
    )
    if trace is not None:
        provider.qa_trace = trace
    observation = provider.retrieve(
        "regional methane emissions by sector",
        generation=provider.snapshot.generation,
    )
    return store, provider, allowed_digests, observation


def test_q02_caption_discovery_resolves_without_an_explicit_parent_citation(
    tmp_path: Path,
) -> None:
    trace = AnswerTrace.create(tmp_path / "answer-traces", "q02 caption discovery")
    store, provider, allowed_digests, observation = _discover_q02_caption(
        tmp_path,
        trace=trace,
    )

    assert provider.raw_figure_reference_roster == ()
    mention, = provider.caption_discovery_roster
    origin, = mention.origins
    assert isinstance(origin, CaptionDiscoveryOrigin)
    assert mention.printed_label == "2.7"
    assert mention.normalized_label == "2.7"
    assert mention.document_raw_digest in allowed_digests
    assert origin.generation_id == mention.generation_id
    assert origin.document_id == mention.document_id
    assert origin.document_raw_digest == mention.document_raw_digest
    assert origin.caption_leaf_id == mention.caption_leaf_id
    assert origin.caption_content_digest == mention.caption_content_digest
    assert origin.caption_element_id == mention.caption_element_id
    assert origin.query_digest == text_digest("regional methane emissions by sector")
    assert all(source.source_modality != "caption" for source in observation.source_leaves)

    result, = _resolve_caption_discovery(store, provider, allowed_digests)

    assert result.resolved
    assert result.rejection_reason is None
    assert result.authenticated_origin == origin
    assert result.caption is not None
    assert result.caption.source_text == "Figure 2.7: Regional methane emissions by sector"
    assert result.asset is not None
    assert result.asset.document_id == mention.document_id
    assert result.asset.document_raw_digest in allowed_digests
    assert result.asset.caption_element_id == mention.caption_element_id
    trace_contents = (trace.directory / "6_returned_chunks.txt").read_text(encoding="utf-8")
    discovery_event = trace_contents.index("Pre-fusion caption-discovery roster")
    paragraph_candidates = trace_contents.index(
        "Lexical and dense search candidates before fusion"
    )
    assert discovery_event < paragraph_candidates
    assert "Figure 2.7: Regional methane emissions by sector" not in trace_contents
    trace.close()


def test_caption_discovery_default_is_off(tmp_path: Path) -> None:
    _store, provider, _allowed_digests = _provider_with_real_marker_figure(
        tmp_path,
        paragraph_text="Regional methane outcomes are summarized by sector.",
        caption_text="Figure 2.7: Regional methane emissions by sector",
        seed_explicit_mention=False,
    )

    provider.retrieve(
        "regional methane emissions by sector",
        generation=provider.snapshot.generation,
    )

    assert not provider.caption_discovery_enabled
    assert provider.caption_discovery_roster == ()


def test_matching_caption_in_non_hit_public_document_is_not_discovered(
    tmp_path: Path,
) -> None:
    store, original_provider, _allowed_digests = _provider_with_real_marker_figure(
        tmp_path,
        paragraph_text="Regional methane outcomes are summarized by sector.",
        caption_text="Figure 2.7: Regional methane emissions by sector",
        seed_explicit_mention=False,
        append_unrelated_document=True,
    )
    snapshot = original_provider.snapshot
    target_document_id = "document:p1-3-marker-test"
    other_document_id = next(
        document.document_id
        for document in snapshot.documents
        if document.document_id != target_document_id
    )
    target_caption = next(
        leaf
        for leaf in snapshot.leaves
        if leaf.document_id == target_document_id and leaf.modality == "caption"
    )
    matching_other_caption = target_caption.model_copy(
        update={
            "leaf_id": "leaf:other-public-matching-caption",
            "document_id": other_document_id,
            "source_order": max(leaf.source_order for leaf in snapshot.leaves) + 1,
        }
    )
    scoped_snapshot = snapshot.model_copy(
        update={"leaves": (*snapshot.leaves, matching_other_caption)}
    )
    provider = LocalLibraryProvider(
        scoped_snapshot,
        top_k=1,
        profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
        index_cache=LocalLibraryIndexCache(persistent_root=tmp_path / "scope-indexes"),
        caption_discovery_enabled=True,
    )

    provider.retrieve_scoped(
        "regional methane emissions by sector",
        generation=scoped_snapshot.generation,
        allowed_document_ids=frozenset({target_document_id}),
    )

    assert {mention.document_id for mention in provider.caption_discovery_roster} == {
        target_document_id
    }
    assert provider.raw_figure_reference_roster == ()


def test_discovered_caption_stays_out_of_fused_paragraph_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, provider, _allowed_digests = _provider_with_real_marker_figure(
        tmp_path,
        paragraph_text="Regional methane outcomes are summarized by sector.",
        caption_text="Figure 2.7: Regional methane emissions by sector",
        seed_explicit_mention=False,
        caption_discovery_enabled=True,
    )
    fusion_profile = provider_module.FusionProfile(
        profile_id="caption-discovery-isolation-test.v1",
        kind=provider_module.FusionKind.protected_rrf,
        rrf_constant=60,
        method_weights=(
            provider_module.FusionMethodWeight(method=RetrievalMethod.bm25, weight=1.0),
            provider_module.FusionMethodWeight(
                method=RetrievalMethod.learned_dense,
                weight=1.0,
            ),
        ),
        protected_lexical_depth=8,
        candidate_depth=64,
        result_depth=32,
    )
    provider.learned_dense_runtime = SimpleNamespace(
        index=SimpleNamespace(
            row_map=SimpleNamespace(rows=tuple(provider._paragraph_documents.values()))
        ),
        fusion_profile=fusion_profile,
        diagnostic_collector=None,
    )

    def empty_dense_lanes(*, queries, **_kwargs):
        observations = tuple(
            provider_module.DenseLaneObservation(
                observation_id=f"observation:{lane.lane_id}",
                lane_id=lane.lane_id,
                query_digest=text_digest(lane.query),
                index_id="index:caption-discovery-isolation-fixture",
                model_profile_digest=provider_module.canonical_digest({"model": "fixture"}),
                eligibility_digest=provider_module.canonical_digest(
                    {"eligibility": lane.lane_id}
                ),
                search_cache_key=provider_module.canonical_digest(
                    {"lane_id": lane.lane_id, "query": lane.query}
                ),
                requested_depth=1,
                eligible_row_count=0,
                hits=(),
                duration_ms=0.0,
            )
            for lane in queries
        )
        return observations, None

    monkeypatch.setattr(provider_module, "_search_paragraph_dense_wave", empty_dense_lanes)
    original_fusion = provider_module.fuse_learned_retrieval_wave
    fused_candidate_texts: list[str] = []

    def inspect_fusion_inputs(**kwargs):
        fused_candidate_texts.extend(
            kwargs["documents_by_index_id"][hit.index_document_id].text
            for hits in kwargs["lexical_hits_by_lane"].values()
            for hit in hits
        )
        return original_fusion(**kwargs)

    monkeypatch.setattr(provider_module, "fuse_learned_retrieval_wave", inspect_fusion_inputs)

    provider.retrieve(
        "regional methane emissions by sector",
        generation=provider.snapshot.generation,
    )

    assert provider.caption_discovery_roster
    assert fused_candidate_texts
    assert all(
        "Figure 2.7: Regional methane emissions by sector" not in text
        for text in fused_candidate_texts
    )


def test_stale_discovered_caption_never_reaches_asset_resolution(tmp_path: Path) -> None:
    store, provider, allowed_digests, _observation = _discover_q02_caption(tmp_path)
    mention = provider.caption_discovery_roster[0]
    stale_origin = replace(mention.origins[0], caption_leaf_id="leaf:stale-caption")
    provider._caption_discovery_roster = (
        replace(mention, caption_leaf_id="leaf:stale-caption", origins=(stale_origin,)),
    )
    target_calls: list[dict[str, object]] = []
    asset_calls: list[dict[str, object]] = []

    result, = _resolve_caption_discovery(
        store,
        provider,
        allowed_digests,
        target_resolver=lambda **kwargs: target_calls.append(kwargs),
        resolver=lambda **kwargs: asset_calls.append(kwargs),
    )

    assert result.rejection_reason == CaptionDiscoveryRejectionReason.stale_caption
    assert target_calls == []
    assert asset_calls == []


def test_private_discovered_caption_never_reaches_asset_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, provider, allowed_digests, _observation = _discover_q02_caption(tmp_path)
    original_policy = provider_module._policy

    def private_caption_policy(source, document):
        policy = original_policy(source, document)
        if source.source_modality == "caption":
            return policy.model_copy(update={"access_class": AccessClass.private})
        return policy

    monkeypatch.setattr(provider_module, "_policy", private_caption_policy)
    target_calls: list[dict[str, object]] = []
    asset_calls: list[dict[str, object]] = []

    result, = _resolve_caption_discovery(
        store,
        provider,
        allowed_digests,
        target_resolver=lambda **kwargs: target_calls.append(kwargs),
        resolver=lambda **kwargs: asset_calls.append(kwargs),
    )

    assert result.rejection_reason == CaptionDiscoveryRejectionReason.caption_policy_not_public
    assert target_calls == []
    assert asset_calls == []


def test_cross_document_marker_target_is_rejected_before_asset_open(tmp_path: Path) -> None:
    store, provider, allowed_digests, _observation = _discover_q02_caption(
        tmp_path,
        append_unrelated_document=True,
    )
    mention, = provider.caption_discovery_roster
    unrelated_document = next(
        document
        for document in provider.snapshot.documents
        if document.document_id != mention.document_id
    )
    cross_document_origin = replace(
        mention.origins[0],
        document_id=unrelated_document.document_id,
        document_raw_digest=unrelated_document.raw_digest,
    )
    provider._caption_discovery_roster = (
        replace(
            mention,
            document_id=unrelated_document.document_id,
            document_raw_digest=unrelated_document.raw_digest,
            origins=(cross_document_origin,),
        ),
    )
    target_calls: list[dict[str, object]] = []
    asset_calls: list[dict[str, object]] = []

    result, = _resolve_caption_discovery(
        store,
        provider,
        frozenset({*allowed_digests, unrelated_document.raw_digest}),
        target_resolver=lambda **kwargs: target_calls.append(kwargs),
        resolver=lambda **kwargs: asset_calls.append(kwargs),
    )

    assert result.rejection_reason == CaptionDiscoveryRejectionReason.missing_caption
    assert target_calls == []
    assert asset_calls == []


def test_discovered_asset_document_digest_mismatch_is_rejected(tmp_path: Path) -> None:
    store, provider, allowed_digests, _observation = _discover_q02_caption(tmp_path)

    def mismatched_asset(**kwargs):
        asset = store.resolve_marker_figure_asset(**kwargs)
        assert asset is not None
        return replace(asset, document_raw_digest="sha256:" + "0" * 64)

    result, = _resolve_caption_discovery(
        store,
        provider,
        allowed_digests,
        resolver=mismatched_asset,
    )

    assert result.rejection_reason == CaptionDiscoveryRejectionReason.marker_asset_binding_mismatch


def test_caption_discovery_wave_and_question_rosters_are_bounded(tmp_path: Path) -> None:
    _store, provider, _allowed_digests, _observation = _discover_q02_caption(tmp_path)
    generation_id = provider.snapshot.generation.generation_id
    document_id = provider.caption_discovery_roster[0].document_id
    for index in range(40):
        text = f"Figure 3.{index + 1}: Regional methane emissions by sector"
        leaf = IndexedLeaf(
            leaf_id=f"leaf:synthetic-caption:{index + 1}",
            generation_id=generation_id,
            document_id=document_id,
            text=text,
            content_digest=text_digest(text),
            page_index=0,
            element_ids=(f"element:synthetic-caption:{index + 1}",),
            source_order=index + 10,
            modality="caption",
        )
        provider._atomic_leaves[leaf.leaf_id] = leaf
    indexed = next(
        item
        for item in provider._paragraph_documents.values()
        if item.document_id == document_id
    )
    lane = provider_module._ParagraphQueryLaneSpec(
        lane_id="retrieval-lane:original",
        query="regional methane emissions sector",
        requirement_ids=(),
    )
    wave, event = provider._discover_caption_discovery_wave(
        retrieval_wave=2,
        paragraph_lane_specs=(lane,),
        lexical_hits_by_lane={
            lane.lane_id: (
                provider_module.LocalIndexDocumentSearchHit(
                    index_document_id=indexed.index_document_id,
                    score=1.0,
                    rank=1,
                    index_kind=provider_module.LocalIndexKind.lexical_bm25,
                ),
            )
        },
        dense_observations=(),
        allowed_document_ids=frozenset(),
    )

    assert len(wave) == 32
    assert event.caption_lane_depth_limit_reached
    assert event.unique_identity_count_in_wave == 33
    assert event.omitted_identity_count_at_wave_cap == 1

    sample = provider.caption_discovery_roster[0]
    candidates = []
    for index in range(140):
        label = f"9.{index + 1}"
        origin = replace(
            sample.origins[0],
            printed_label=label,
            normalized_label=label,
            caption_leaf_id=f"leaf:bounded:{index + 1}",
            caption_element_id=f"element:bounded:{index + 1}",
        )
        candidates.append(
            replace(
                sample,
                printed_label=label,
                normalized_label=label,
                caption_leaf_id=origin.caption_leaf_id,
                caption_element_id=origin.caption_element_id,
                origins=(origin,),
            )
        )
    roster, omitted = provider_module._merge_caption_discovery_mentions(
        (),
        tuple(candidates),
        existing_omitted_identity_count=0,
    )
    traced_event = provider_module._caption_discovery_trace_event(
        event,
        roster=roster,
        omitted_identity_occurrence_count_after_roster_cap=omitted,
    )

    assert len(roster) == 128
    assert omitted == 12
    assert len(traced_event.identities) == 128
    assert traced_event.omitted_trace_identity_count == 0


def test_raw_figure_roster_resolves_real_marker_caption_and_image(tmp_path: Path) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(tmp_path)
    trace = AnswerTrace.create(tmp_path / "answer-traces", "resolve figure")
    provider.qa_trace = trace

    result, = _resolve(store, provider, allowed_digests)

    assert result.resolved
    assert result.rejection_reason is None
    assert result.caption is not None
    assert result.caption.source_text == "Figure 2.6: Regional methane emissions by sector"
    assert result.asset is not None
    assert result.asset.generation_id == provider.snapshot.generation.generation_id
    assert result.asset.document_raw_digest in allowed_digests
    assert result.asset.image_path.is_file()
    assert not result.asset.image_path.is_symlink()
    assert result.asset.image_sha256 == "sha256:" + hashlib.sha256(
        result.asset.image_path.read_bytes()
    ).hexdigest()
    trace_text = (trace.directory / "6_returned_chunks.txt").read_text(encoding="utf-8")
    assert '"event_type": "raw_figure_asset_resolution"' in trace_text
    assert '"status": "completed"' in trace_text
    assert '"resolved_count": 1' in trace_text
    assert '"rejected_count": 0' in trace_text
    trace.close()


def test_resolution_authenticates_only_active_public_origins(tmp_path: Path) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(tmp_path)
    mention = provider.raw_figure_reference_roster[0]
    valid_origin = mention.origins[0]
    stale_origin = replace(valid_origin, source_leaf_ids=("leaf:stale-source",))
    mixed_mention = replace(mention, origins=(valid_origin, stale_origin))
    provider._raw_figure_reference_roster = (mixed_mention,)

    result, = _resolve(store, provider, allowed_digests)

    assert result.resolved
    assert result.mention == mixed_mention
    assert result.mention.origins == (valid_origin, stale_origin)
    assert result.authenticated_origins == (valid_origin,)
    with pytest.raises(ValueError, match="require authenticated public origins"):
        replace(result, authenticated_origins=())


def test_retained_figure_origin_resolves_in_successor_generation(tmp_path: Path) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(
        tmp_path,
        append_unrelated_document=True,
    )
    mention = provider.raw_figure_reference_roster[0]
    indexed = provider._paragraph_documents[mention.origins[0].index_document_id]

    assert indexed.generation_id != provider.snapshot.generation.generation_id
    result, = _resolve(store, provider, allowed_digests)

    assert result.resolved
    assert result.asset is not None
    assert result.asset.generation_id == provider.snapshot.generation.generation_id


def test_reference_split_across_active_source_leaves_still_resolves(tmp_path: Path) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(
        tmp_path,
        split_reference=True,
    )
    mention = provider.raw_figure_reference_roster[0]
    source_texts = tuple(
        next(leaf.text for leaf in provider.snapshot.leaves if leaf.leaf_id == leaf_id)
        for leaf_id in mention.origins[0].source_leaf_ids
    )
    assert len(source_texts) > 1
    assert not any("Figure 2.6" in source_text for source_text in source_texts)

    result, = _resolve(store, provider, allowed_digests)

    assert result.resolved
    assert result.asset is not None
    assert result.asset.caption_text == "Figure 2.6: Regional methane emissions by sector"


def test_public_list_item_in_authenticated_parent_closure_resolves(
    tmp_path: Path,
) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(
        tmp_path,
        append_list_item=True,
    )
    origin = provider.raw_figure_reference_roster[0].origins[0]
    modalities = {
        leaf.modality
        for leaf in provider.snapshot.leaves
        if leaf.leaf_id in origin.source_leaf_ids
    }
    assert "paragraph" in modalities
    assert "list_item" in modalities

    result, = _resolve(store, provider, allowed_digests)

    assert result.resolved
    assert result.authenticated_origins == (origin,)
    assert result.asset is not None


def test_private_list_item_in_parent_closure_never_reaches_asset_resolver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(
        tmp_path,
        append_list_item=True,
    )
    original_policy = provider_module._policy

    def private_list_item_policy(source, document):
        policy = original_policy(source, document)
        if source.source_modality == "list_item":
            return policy.model_copy(update={"access_class": AccessClass.private})
        return policy

    monkeypatch.setattr(provider_module, "_policy", private_list_item_policy)
    target_calls: list[dict[str, object]] = []
    asset_calls: list[dict[str, object]] = []

    def target_resolver(**kwargs):
        target_calls.append(kwargs)
        return store.resolve_marker_figure_target(**kwargs)

    def asset_resolver(**kwargs):
        asset_calls.append(kwargs)
        return store.resolve_marker_figure_asset(**kwargs)

    result, = _resolve(
        store,
        provider,
        allowed_digests,
        target_resolver=target_resolver,
        resolver=asset_resolver,
    )

    assert result.rejection_reason == RawFigureReferenceRejectionReason.origin_policy_not_public
    assert target_calls == []
    assert asset_calls == []


@pytest.mark.parametrize(
    ("caption_text", "expected"),
    [
        ("Regional methane emissions by sector", RawFigureReferenceRejectionReason.missing_caption),
        (
            "Figure 2.6a: Regional methane emissions by sector",
            RawFigureReferenceRejectionReason.missing_caption,
        ),
    ],
)
def test_missing_caption_rejects_before_asset_resolution(
    tmp_path: Path,
    caption_text: str,
    expected: RawFigureReferenceRejectionReason,
) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(
        tmp_path, caption_text=caption_text
    )
    trace = AnswerTrace.create(tmp_path / "answer-traces", "reject figure")
    provider.qa_trace = trace
    calls: list[dict[str, object]] = []
    target_calls: list[dict[str, object]] = []

    def target_resolver(**kwargs):
        target_calls.append(kwargs)
        return store.resolve_marker_figure_target(**kwargs)

    def resolver(**kwargs):
        calls.append(kwargs)
        return store.resolve_marker_figure_asset(**kwargs)

    result, = _resolve(
        store,
        provider,
        allowed_digests,
        target_resolver=target_resolver,
        resolver=resolver,
    )

    assert result.rejection_reason == expected
    assert target_calls == []
    assert calls == []
    trace_text = (trace.directory / "6_returned_chunks.txt").read_text(encoding="utf-8")
    assert '"status": "completed"' in trace_text
    assert '"resolved_count": 0' in trace_text
    assert '"rejected_count": 1' in trace_text
    trace.close()


def test_unexpected_asset_resolution_error_is_traced_as_incomplete(
    tmp_path: Path,
) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(tmp_path)
    trace = AnswerTrace.create(tmp_path / "answer-traces", "incomplete figure resolution")
    provider.qa_trace = trace

    def fail_unexpectedly(**_kwargs):
        raise RuntimeError("unexpected local asset resolver failure")

    with pytest.raises(RuntimeError, match="unexpected local asset resolver failure"):
        _resolve(store, provider, allowed_digests, target_resolver=fail_unexpectedly)

    trace_text = (trace.directory / "6_returned_chunks.txt").read_text(encoding="utf-8")
    assert '"event_type": "raw_figure_asset_resolution"' in trace_text
    assert '"status": "incomplete"' in trace_text
    assert '"attempted_identity_count": null' in trace_text
    assert '"resolved_count": null' in trace_text
    assert '"rejected_count": null' in trace_text
    trace.close()


def test_asset_resolution_trace_uses_the_roster_snapshot_it_resolves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, provider, _allowed_digests = _provider_with_real_marker_figure(tmp_path)
    trace = AnswerTrace.create(tmp_path / "answer-traces", "consistent roster snapshot")
    provider.qa_trace = trace

    def append_during_resolution(*, raw_figure_roster, **_kwargs):
        assert len(raw_figure_roster) == 1
        provider._raw_figure_reference_roster = (
            *raw_figure_roster,
            replace(
                raw_figure_roster[0],
                printed_label="2.7",
                normalized_label="2.7",
            ),
        )
        return tuple(SimpleNamespace(resolved=False) for _ in raw_figure_roster)

    monkeypatch.setattr(
        provider,
        "_resolve_raw_figure_reference_roster",
        append_during_resolution,
    )

    results = provider.resolve_raw_figure_reference_roster(
        authorized_document_raw_digests=frozenset(),
        allowed_access_classes=frozenset({AccessClass.public}),
        allowed_access_scope=frozenset({"public"}),
        figure_target_resolver=lambda **_kwargs: None,
        figure_asset_resolver=lambda **_kwargs: None,
    )

    assert len(results) == 1
    trace_text = (trace.directory / "6_returned_chunks.txt").read_text(encoding="utf-8")
    assert '"candidate_identity_count": 1' in trace_text
    assert '"attempted_identity_count": 1' in trace_text
    assert '"rejected_count": 1' in trace_text
    assert len(provider.raw_figure_reference_roster) == 2
    trace.close()


def test_ambiguous_caption_rejects_before_asset_resolution(tmp_path: Path) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(tmp_path)
    caption = next(item for item in provider.snapshot.leaves if item.modality == "caption")
    duplicate = caption.model_copy(
        update={
            "leaf_id": "leaf:ambiguous-figure-caption",
            "element_ids": ("marker:0:/page/0/Caption/ambiguous",),
        }
    )
    provider.snapshot = provider.snapshot.model_copy(
        update={"leaves": (*provider.snapshot.leaves, duplicate)}
    )
    provider._leaves = tuple(provider.snapshot.leaves)
    calls: list[dict[str, object]] = []
    target_calls: list[dict[str, object]] = []

    def target_resolver(**kwargs):
        target_calls.append(kwargs)
        return store.resolve_marker_figure_target(**kwargs)

    def resolver(**kwargs):
        calls.append(kwargs)
        return store.resolve_marker_figure_asset(**kwargs)

    result, = _resolve(
        store,
        provider,
        allowed_digests,
        target_resolver=target_resolver,
        resolver=resolver,
    )

    assert result.rejection_reason == RawFigureReferenceRejectionReason.ambiguous_caption
    assert target_calls == []
    assert calls == []


def test_out_of_roster_document_never_reaches_asset_resolver(
    tmp_path: Path,
) -> None:
    store, provider, _ = _provider_with_real_marker_figure(tmp_path)
    calls: list[dict[str, object]] = []
    target_calls: list[dict[str, object]] = []

    def target_resolver(**kwargs):
        target_calls.append(kwargs)
        return store.resolve_marker_figure_target(**kwargs)

    def resolver(**kwargs):
        calls.append(kwargs)
        return store.resolve_marker_figure_asset(**kwargs)

    result, = _resolve(
        store,
        provider,
        frozenset(),
        target_resolver=target_resolver,
        resolver=resolver,
    )

    assert result.rejection_reason == RawFigureReferenceRejectionReason.document_digest_not_authorized
    assert target_calls == []
    assert calls == []


def test_nonpublic_request_scope_never_reaches_asset_resolver(tmp_path: Path) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(tmp_path)
    calls: list[dict[str, object]] = []
    target_calls: list[dict[str, object]] = []

    def target_resolver(**kwargs):
        target_calls.append(kwargs)
        return store.resolve_marker_figure_target(**kwargs)

    def resolver(**kwargs):
        calls.append(kwargs)
        return store.resolve_marker_figure_asset(**kwargs)

    result, = _resolve(
        store,
        provider,
        allowed_digests,
        allowed_access_scope=frozenset({"private"}),
        target_resolver=target_resolver,
        resolver=resolver,
    )

    assert result.rejection_reason == RawFigureReferenceRejectionReason.request_scope_not_public
    assert target_calls == []
    assert calls == []


def test_stale_origin_leaf_never_reaches_asset_resolver(tmp_path: Path) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(tmp_path)
    mention = provider.raw_figure_reference_roster[0]
    stale_origin = replace(mention.origins[0], source_leaf_ids=("leaf:stale-source",))
    provider._raw_figure_reference_roster = (replace(mention, origins=(stale_origin,)),)
    calls: list[dict[str, object]] = []
    target_calls: list[dict[str, object]] = []

    def target_resolver(**kwargs):
        target_calls.append(kwargs)
        return store.resolve_marker_figure_target(**kwargs)

    def resolver(**kwargs):
        calls.append(kwargs)
        return store.resolve_marker_figure_asset(**kwargs)

    result, = _resolve(
        store,
        provider,
        allowed_digests,
        target_resolver=target_resolver,
        resolver=resolver,
    )

    assert result.rejection_reason == RawFigureReferenceRejectionReason.stale_origin
    assert target_calls == []
    assert calls == []


def test_private_source_policy_never_reaches_asset_resolver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(tmp_path)
    original_policy = provider_module._policy

    def private_origin_policy(source, document):
        policy = original_policy(source, document)
        if source.source_modality == "paragraph":
            return policy.model_copy(update={"access_class": AccessClass.private})
        return policy

    monkeypatch.setattr(provider_module, "_policy", private_origin_policy)
    calls: list[dict[str, object]] = []
    target_calls: list[dict[str, object]] = []

    def target_resolver(**kwargs):
        target_calls.append(kwargs)
        return store.resolve_marker_figure_target(**kwargs)

    def resolver(**kwargs):
        calls.append(kwargs)
        return store.resolve_marker_figure_asset(**kwargs)

    result, = _resolve(
        store,
        provider,
        allowed_digests,
        target_resolver=target_resolver,
        resolver=resolver,
    )

    assert result.rejection_reason == RawFigureReferenceRejectionReason.origin_policy_not_public
    assert target_calls == []
    assert calls == []


def test_private_target_figure_never_reaches_asset_resolver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(tmp_path)
    original_policy = provider_module._policy

    def private_figure_policy(source, document):
        policy = original_policy(source, document)
        if source.source_modality == "figure":
            return policy.model_copy(update={"access_class": AccessClass.private})
        return policy

    monkeypatch.setattr(provider_module, "_policy", private_figure_policy)
    calls: list[dict[str, object]] = []
    target_calls: list[dict[str, object]] = []

    def target_resolver(**kwargs):
        target_calls.append(kwargs)
        return store.resolve_marker_figure_target(**kwargs)

    def resolver(**kwargs):
        calls.append(kwargs)
        return store.resolve_marker_figure_asset(**kwargs)

    result, = _resolve(
        store,
        provider,
        allowed_digests,
        target_resolver=target_resolver,
        resolver=resolver,
    )

    assert result.rejection_reason == RawFigureReferenceRejectionReason.figure_policy_not_public
    assert len(target_calls) == 1
    assert calls == []


def test_public_target_resolves_when_an_unrelated_figure_is_private(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(tmp_path)
    existing_figure = next(
        item for item in provider.snapshot.leaves if item.modality == "figure"
    )
    unrelated_text = "Unrelated private figure source."
    unrelated_figure = existing_figure.model_copy(
        update={
            "leaf_id": "leaf:unrelated-private-figure",
            "text": unrelated_text,
            "content_digest": text_digest(unrelated_text),
            "element_ids": ("figure:unrelated-private",),
            "source_order": existing_figure.source_order + 1,
        }
    )
    provider.snapshot = provider.snapshot.model_copy(
        update={"leaves": (*provider.snapshot.leaves, unrelated_figure)}
    )
    original_policy = provider_module._policy

    def private_unrelated_figure_policy(source, document):
        policy = original_policy(source, document)
        if source.leaf_id == "leaf:unrelated-private-figure":
            return policy.model_copy(update={"access_class": AccessClass.private})
        return policy

    monkeypatch.setattr(provider_module, "_policy", private_unrelated_figure_policy)

    result, = _resolve(store, provider, allowed_digests)

    assert result.resolved
    assert result.asset is not None
    assert result.asset.figure_element_id == existing_figure.element_ids[0]


def test_marker_image_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(tmp_path)
    caption = next(item for item in provider.snapshot.leaves if item.modality == "caption")
    caption_element_id = caption.element_ids[0]
    generation_id = provider.snapshot.generation.generation_id
    document_id = provider.snapshot.documents[0].document_id
    figure_element_id = store.resolve_marker_figure_target(
        generation_id=generation_id,
        document_id=document_id,
        caption_element_id=caption_element_id,
        authorized_document_raw_digests=allowed_digests,
    )
    assert figure_element_id is not None
    asset = store.resolve_marker_figure_asset(
        generation_id=generation_id,
        document_id=document_id,
        figure_element_id=figure_element_id,
        authorized_document_raw_digests=allowed_digests,
    )
    assert asset is not None
    payload = bytearray(asset.image_path.read_bytes())
    payload[20] ^= 1
    asset.image_path.write_bytes(payload)

    result, = _resolve(store, provider, allowed_digests)

    assert result.rejection_reason == RawFigureReferenceRejectionReason.marker_asset_rejected


def test_marker_target_resolution_does_not_open_image_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(tmp_path)
    caption = next(item for item in provider.snapshot.leaves if item.modality == "caption")
    opened_images: list[Path] = []
    original_payload_reader = store_module._safe_file_payload_and_signature

    def track_payload_reader(path, **kwargs):
        if Path(path).suffix in {".png", ".jpg", ".jpeg"}:
            opened_images.append(Path(path))
        return original_payload_reader(path, **kwargs)

    monkeypatch.setattr(store_module, "_safe_file_payload_and_signature", track_payload_reader)

    target = store.resolve_marker_figure_target(
        generation_id=provider.snapshot.generation.generation_id,
        document_id=provider.snapshot.documents[0].document_id,
        caption_element_id=caption.element_ids[0],
        authorized_document_raw_digests=allowed_digests,
    )

    assert target is not None
    assert opened_images == []


def test_store_checks_allowlisted_digest_before_opening_document_or_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, provider, _ = _provider_with_real_marker_figure(tmp_path)
    figure = next(item for item in provider.snapshot.leaves if item.modality == "figure")
    figure_element_id = figure.element_ids[0]
    opened_paths: list[Path] = []
    original_payload_reader = store_module._safe_file_payload_and_signature

    def track_payload_reader(path, **kwargs):
        if Path(path).name in {"reconstruction.json", "document-ir.json", "marker-figure-manifest.json"}:
            opened_paths.append(Path(path))
        return original_payload_reader(path, **kwargs)

    monkeypatch.setattr(store_module, "_safe_file_payload_and_signature", track_payload_reader)

    with pytest.raises(ValueError, match="outside the authorized roster"):
        store.resolve_marker_figure_asset(
            generation_id=provider.snapshot.generation.generation_id,
            document_id=provider.snapshot.documents[0].document_id,
            figure_element_id=figure_element_id,
            authorized_document_raw_digests=frozenset(),
        )

    assert opened_paths == []


def test_store_rechecks_active_generation_after_reading_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, provider, allowed_digests = _provider_with_real_marker_figure(tmp_path)
    figure = next(item for item in provider.snapshot.leaves if item.modality == "figure")
    original_metadata = store.active_generation_metadata
    metadata_calls = 0

    def switch_generation_after_image_read():
        nonlocal metadata_calls
        metadata_calls += 1
        metadata = original_metadata()
        if metadata_calls == 2:
            assert metadata is not None
            switched_generation = metadata.generation.model_copy(
                update={"generation_id": "generation:changed-during-figure-read"}
            )
            return replace(metadata, generation=switched_generation)
        return metadata

    monkeypatch.setattr(
        store,
        "active_generation_metadata",
        switch_generation_after_image_read,
    )

    with pytest.raises(ValueError, match="active figure corpus changed during image resolution"):
        store.resolve_marker_figure_asset(
            generation_id=provider.snapshot.generation.generation_id,
            document_id=provider.snapshot.documents[0].document_id,
            figure_element_id=figure.element_ids[0],
            authorized_document_raw_digests=allowed_digests,
        )

    assert metadata_calls == 2
