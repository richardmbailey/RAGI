from __future__ import annotations

import json
from pathlib import Path

import pytest

from super_rag.corpus.canonical import HashDomain, hash_content
from super_rag.ingestion.contracts import (
    AffineTransform,
    BoundingBox,
    CoordinateUnit,
    DocumentElement,
    DocumentIR,
    DocumentPage,
    ElementType,
    ExtractionAssurance,
    GeometryStatus,
    PageGeometry,
    ReadingOrderEdge,
)
from super_rag.ragi.knowledge_body import KnowledgeBodyStore, build_active_body_closure
from super_rag.ragi.knowledge_body_lifecycle import (
    KnowledgeBodyLifecycleCommand,
    KnowledgeBodyLifecycleService,
    KnowledgeBodyStartupState,
)
from super_rag.ragi.recycle_bin import FakeRecycleBinAdapter
from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.graphs import CorpusNodeType
from super_rag.retrieval.internal_reference_contracts import (
    DocumentInternalReferenceObservation,
    ReferenceDirection,
    ReferenceMentionSpan,
    ReferenceResolutionDecision,
    ReferenceResolutionStatus,
    ReferenceTargetAnchor,
    ReferenceTargetKind,
)
from super_rag.retrieval.internal_reference_store import (
    InternalReferenceArtifactStore,
    internal_reference_corpus_graph,
    project_internal_reference_base,
)


def _digest(label: str) -> str:
    return canonical_digest({"label": label})


def _records() -> tuple[ReferenceTargetAnchor, DocumentInternalReferenceObservation]:
    anchor = ReferenceTargetAnchor(
        anchor_id="anchor:appendix-a",
        generation_id="generation:one",
        document_id="document:one",
        target_kind=ReferenceTargetKind.appendix,
        canonical_label="Appendix A",
        exact_aliases=("Appendix A",),
        target_element_ids=("element:appendix-a",),
        target_representation_ids=("representation:appendix-a",),
        source_leaf_ids=("leaf:appendix-a",),
        heading_path=("Appendix A",),
        source_order_start=20,
        source_order_end=25,
    )
    source = "See Appendix A."
    mention = ReferenceMentionSpan(
        mention_id="mention:appendix-a",
        generation_id=anchor.generation_id,
        document_id=anchor.document_id,
        source_element_id="element:body",
        source_representation_id="representation:body",
        source_leaf_ids=("leaf:body",),
        mention_text="Appendix A",
        mention_text_digest=text_digest("Appendix A"),
        start_char=4,
        end_char=14,
        source_text_digest=text_digest(source),
        source_order=5,
    )
    observation = DocumentInternalReferenceObservation(
        observation_id="native:appendix-a",
        generation_id=anchor.generation_id,
        document_id=anchor.document_id,
        mention=mention,
        target_kind=ReferenceTargetKind.appendix,
        native_target_identifier="destination:appendix-a",
        selected_anchor_id=anchor.anchor_id,
        direction=ReferenceDirection.forward,
        parser_component_id="fixture-parser.v1",
        parser_artifact_digest=_digest("parser"),
    )
    return anchor, observation


def test_reference_store_is_manifest_last_restart_safe_and_keeps_resolution_separate(
    tmp_path: Path,
) -> None:
    anchor, observation = _records()
    store = InternalReferenceArtifactStore(tmp_path / "library")
    manifest = store.build(
        generation_id=anchor.generation_id,
        corpus_manifest_digest=_digest("corpus"),
        structure_artifact_digest=_digest("structure"),
        profile_digest=_digest("profile"),
        access_domain_digest=_digest("access"),
        anchors=(anchor,),
        native_observations=(observation,),
        graph_edges=(),
    )
    assert manifest.state.value == "ready"
    loaded = InternalReferenceArtifactStore(tmp_path / "library").open(
        generation_id=anchor.generation_id,
        profile_digest=_digest("profile"),
        corpus_manifest_digest=_digest("corpus"),
        structure_artifact_digest=_digest("structure"),
        access_domain_digest=_digest("access"),
    )
    assert loaded.anchors == (anchor,)
    assert loaded.native_observations == (observation,)
    store.deactivate(anchor.generation_id, _digest("profile"))
    with pytest.raises(ValueError, match="deactivated"):
        store.open(
            generation_id=anchor.generation_id,
            profile_digest=_digest("profile"),
            corpus_manifest_digest=_digest("corpus"),
            structure_artifact_digest=_digest("structure"),
            access_domain_digest=_digest("access"),
        )
    store.activate(
        generation_id=anchor.generation_id,
        profile_digest=_digest("profile"),
        corpus_manifest_digest=_digest("corpus"),
        structure_artifact_digest=_digest("structure"),
        access_domain_digest=_digest("access"),
    )

    decision = ReferenceResolutionDecision(
        decision_id="decision:1",
        mention_id=observation.mention.mention_id,
        candidate_set_digest=_digest("candidates"),
        status=ReferenceResolutionStatus.resolved,
        candidate_aliases=(anchor.anchor_id,),
        selected_candidate_alias=anchor.anchor_id,
        explanation="The exact candidate matches.",
        resolver_profile_id="resolver:v1",
    )
    cached = store.put_resolution(
        base_manifest=manifest,
        source_mention=observation.mention,
        resolver_profile_digest=_digest("resolver"),
        candidate_set_digest=_digest("candidates"),
        decision=decision,
    )
    assert store.get_resolution(cached.cache_key) == decision
    adopted = store.put_resolution(
        base_manifest=manifest,
        source_mention=observation.mention,
        resolver_profile_digest=_digest("resolver"),
        candidate_set_digest=_digest("candidates"),
        decision=decision,
    )
    assert adopted == cached
    conflicting = decision.model_copy(
        update={
            "decision_id": "decision:conflicting",
            "candidate_aliases": (anchor.anchor_id, "anchor:other"),
            "selected_candidate_alias": "anchor:other",
        }
    )
    with pytest.raises(ValueError, match="winner differs"):
        store.put_resolution(
            base_manifest=manifest,
            source_mention=observation.mention,
            resolver_profile_digest=_digest("resolver"),
            candidate_set_digest=_digest("candidates"),
            decision=conflicting,
        )
    cache_payload = cached.model_dump(mode="json")
    cache_payload["source_text_digest"] = _digest("coordinated-tamper")
    cache_payload["entry_digest"] = canonical_digest(
        {key: value for key, value in cache_payload.items() if key != "entry_digest"}
    )
    cache_path = next(store.resolutions.glob("*.json"))
    cache_path.write_text(
        json.dumps(cache_payload, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="key material"):
        store.get_resolution(cached.cache_key)
    assert store.garbage_collect_resolutions(retained_cache_keys=frozenset()) == 1
    assert store.get_resolution(cached.cache_key) is None
    store.deactivate(anchor.generation_id, _digest("profile"))
    store.remove(anchor.generation_id, _digest("profile"))
    assert not store.manifest_path(anchor.generation_id, _digest("profile")).exists()


def test_reference_build_republishes_active_body_roots_and_keeps_startup_valid(
    tmp_path: Path,
) -> None:
    application = tmp_path / "application"
    body_store = KnowledgeBodyStore(application)
    lifecycle = KnowledgeBodyLifecycleService(
        body_store,
        FakeRecycleBinAdapter(application / "fake-trash"),
    )
    lifecycle.initialize_clean(
        KnowledgeBodyLifecycleCommand(idempotency_key="initialize"),
        updated_at="2026-08-17T16:00:00Z",
    )
    before = body_store.read_active_pointer()
    assert before is not None
    anchor, observation = _records()

    InternalReferenceArtifactStore(body_store.active_body_root).build(
        generation_id=anchor.generation_id,
        corpus_manifest_digest=_digest("corpus"),
        structure_artifact_digest=_digest("structure"),
        profile_digest=_digest("profile"),
        access_domain_digest=_digest("access"),
        anchors=(anchor,),
        native_observations=(observation,),
        graph_edges=(),
    )

    after = body_store.read_active_pointer()
    assert after is not None
    closure = build_active_body_closure(body_store.active_body_root)
    assert after.mutation_sequence == before.mutation_sequence + 1
    assert after.component_roots == closure.component_roots
    assert after.body_root_digest == closure.root_digest
    startup = lifecycle.classify_startup()
    assert startup.state == KnowledgeBodyStartupState.current
    assert startup.workers_admitted is True


def test_reference_store_rejects_stale_and_coordinated_tampering(tmp_path: Path) -> None:
    anchor, observation = _records()
    store = InternalReferenceArtifactStore(tmp_path / "library")
    manifest = store.build(
        generation_id=anchor.generation_id,
        corpus_manifest_digest=_digest("corpus"),
        structure_artifact_digest=_digest("structure"),
        profile_digest=_digest("profile"),
        access_domain_digest=_digest("access"),
        anchors=(anchor,),
        native_observations=(observation,),
        graph_edges=(),
    )
    with pytest.raises(ValueError, match="structure"):
        store.open(
            generation_id=anchor.generation_id,
            profile_digest=_digest("profile"),
            corpus_manifest_digest=_digest("corpus"),
            structure_artifact_digest=_digest("changed"),
            access_domain_digest=_digest("access"),
        )
    directory = store.root / store.artifact_relative_path(manifest)
    anchors_path = directory / "anchors.json"
    anchors_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="anchor"):
        store.open(
            generation_id=anchor.generation_id,
            profile_digest=_digest("profile"),
            corpus_manifest_digest=_digest("corpus"),
            structure_artifact_digest=_digest("structure"),
            access_domain_digest=_digest("access"),
        )


def test_resolution_cache_identity_changes_with_every_semantic_input(tmp_path: Path) -> None:
    anchor, observation = _records()
    store = InternalReferenceArtifactStore(tmp_path / "library")
    manifest = store.build(
        generation_id=anchor.generation_id,
        corpus_manifest_digest=_digest("corpus"),
        structure_artifact_digest=_digest("structure"),
        profile_digest=_digest("profile"),
        access_domain_digest=_digest("access"),
        anchors=(anchor,),
        native_observations=(observation,),
        graph_edges=(),
    )
    base_key = store.resolution_cache_key(
        base_manifest=manifest,
        source_mention=observation.mention,
        resolver_profile_digest=_digest("resolver"),
        candidate_set_digest=_digest("candidates"),
    )
    changed_text_mention = observation.mention.model_copy(
        update={"source_text_digest": _digest("changed-source-text")}
    )
    keys = {
        base_key,
        store.resolution_cache_key(
            base_manifest=manifest,
            source_mention=changed_text_mention,
            resolver_profile_digest=_digest("resolver"),
            candidate_set_digest=_digest("candidates"),
        ),
        store.resolution_cache_key(
            base_manifest=manifest,
            source_mention=observation.mention,
            resolver_profile_digest=_digest("changed-resolver"),
            candidate_set_digest=_digest("candidates"),
        ),
        store.resolution_cache_key(
            base_manifest=manifest,
            source_mention=observation.mention,
            resolver_profile_digest=_digest("resolver"),
            candidate_set_digest=_digest("changed-candidates"),
        ),
    }
    assert len(keys) == 4


def test_reference_projection_uses_structural_targets_and_native_relations_only() -> None:
    def element(name: str, order: int, kind: ElementType, text: str | None) -> DocumentElement:
        return DocumentElement(
            element_id=f"element:{name}",
            document_id="document:one",
            document_version="v1",
            page_index=0,
            element_type=kind,
            bounding_box=BoundingBox(x0=10, y0=10 + order * 20, x1=500, y1=20 + order * 20),
            coordinate_space_id="page:0",
            geometry_status=GeometryStatus.available,
            reading_order_index=order,
            selected_observation_id=f"observation:{name}",
            text=text,
            extraction_assurance=ExtractionAssurance.single_route,
            section_path=["Methods"],
        )

    caption = element("caption", 0, ElementType.caption, "Figure 2. System overview")
    figure = element("figure", 1, ElementType.figure, None)
    appendix = element("appendix", 2, ElementType.heading, "Appendix A")
    appendix_body = element(
        "appendix-body",
        3,
        ElementType.paragraph,
        "The bounded appendix explains the source-safe result.",
    ).model_copy(update={"section_path": ["Methods", "Appendix A"]})
    document = DocumentIR(
        document_id="document:one",
        document_version="v1",
        raw_file_hash=hash_content(
            b"source-safe",
            domain=HashDomain.raw_bytes,
            canonicalization_version="raw-bytes.v1",
        ),
        preflight_id="preflight:one",
        pages=[
            DocumentPage(
                page_index=0,
                geometry=PageGeometry(
                    page_index=0,
                    width=600,
                    height=800,
                    unit=CoordinateUnit.pdf_point,
                    rotation_degrees=0,
                    source_to_canonical_transform=AffineTransform(values=(1, 0, 0, 1, 0, 0)),
                    coordinate_space_id="page:0",
                    numeric_precision=3,
                ),
                classification_id="classification:0",
                element_ids=[
                    caption.element_id,
                    figure.element_id,
                    appendix.element_id,
                    appendix_body.element_id,
                ],
            )
        ],
        elements=[caption, figure, appendix, appendix_body],
        reading_order=[
            ReadingOrderEdge(
                from_element_id=caption.element_id,
                to_element_id=figure.element_id,
                relation="caption_of",
            ),
            ReadingOrderEdge(
                from_element_id=figure.element_id,
                to_element_id=appendix.element_id,
                relation="next",
            ),
            ReadingOrderEdge(
                from_element_id=appendix.element_id,
                to_element_id=appendix_body.element_id,
                relation="next",
            ),
        ],
    )
    closure = {
        item.element_id: (f"leaf:{item.element_id}",)
        for item in (caption, figure, appendix, appendix_body)
    }
    representations = {
        item.element_id: (f"representation:{item.element_id}",)
        for item in (caption, figure, appendix, appendix_body)
    }

    projected = project_internal_reference_base(
        document_ir=document,
        generation_id="generation:one",
        source_leaf_ids_by_element=closure,
        representation_ids_by_element=representations,
        parser_component_id="fixture-parser.v1",
        parser_artifact_digest=_digest("parser"),
    )

    assert {anchor.target_kind for anchor in projected.anchors} == {
        ReferenceTargetKind.figure,
        ReferenceTargetKind.appendix,
        ReferenceTargetKind.parser_target,
    }
    assert len(projected.native_observations) == 1
    assert len(projected.graph_edges) == 1
    assert projected.native_observations[0].native_target_identifier == figure.element_id
    appendix_anchor = next(
        anchor for anchor in projected.anchors if anchor.target_kind == ReferenceTargetKind.appendix
    )
    assert appendix_anchor.target_element_ids == (
        appendix.element_id,
        appendix_body.element_id,
    )
    assert appendix_anchor.target_representation_ids[-1] == (
        f"representation:{appendix_body.element_id}"
    )
    assert appendix_anchor.source_order_end == appendix_body.reading_order_index
    page_anchor = next(anchor for anchor in projected.anchors if anchor.canonical_label == "Page 1")
    assert page_anchor.exact_aliases == ("Page 1", "p. 1")
    assert page_anchor.target_element_ids == tuple(document.pages[0].element_ids)
    graph = internal_reference_corpus_graph(
        generation_id="generation:one",
        anchors=projected.anchors,
        native_observations=projected.native_observations,
        graph_edges=projected.graph_edges,
    )
    assert {node.node_type for node in graph.nodes} == {
        CorpusNodeType.document_anchor,
        CorpusNodeType.representation,
    }
    assert graph.edges[0].source_node_id.startswith("reference-representation:")
    assert graph.edges[0].target_node_id.startswith("reference-anchor:")
    assert projected.unsupported_native_kinds == ("bookmarks", "annotations")


def test_reference_projection_bounds_pathologically_long_target_labels() -> None:
    long_label = "Table 12. Glossary alternatives | " + ("measurement value | " * 150)
    table = DocumentElement(
        element_id="element:long-table",
        document_id="document:long-label",
        document_version="v1",
        page_index=0,
        element_type=ElementType.table,
        bounding_box=BoundingBox(x0=10, y0=10, x1=500, y1=700),
        coordinate_space_id="page:0",
        geometry_status=GeometryStatus.available,
        reading_order_index=0,
        selected_observation_id="observation:long-table",
        text=long_label,
        extraction_assurance=ExtractionAssurance.single_route,
        section_path=["Glossary"],
    )
    document = DocumentIR(
        document_id="document:long-label",
        document_version="v1",
        raw_file_hash=hash_content(
            b"long-target-label",
            domain=HashDomain.raw_bytes,
            canonicalization_version="raw-bytes.v1",
        ),
        preflight_id="preflight:long-label",
        pages=[
            DocumentPage(
                page_index=0,
                geometry=PageGeometry(
                    page_index=0,
                    width=600,
                    height=800,
                    unit=CoordinateUnit.pdf_point,
                    rotation_degrees=0,
                    source_to_canonical_transform=AffineTransform(values=(1, 0, 0, 1, 0, 0)),
                    coordinate_space_id="page:0",
                    numeric_precision=3,
                ),
                classification_id="classification:0",
                element_ids=[table.element_id],
            )
        ],
        elements=[table],
        reading_order=[],
    )

    projected = project_internal_reference_base(
        document_ir=document,
        generation_id="generation:long-label",
        source_leaf_ids_by_element={table.element_id: ("leaf:long-table",)},
        representation_ids_by_element={table.element_id: ("representation:long-table",)},
        parser_component_id="fixture-parser.v1",
        parser_artifact_digest=_digest("parser"),
    )

    anchor = next(
        item for item in projected.anchors if item.target_kind == ReferenceTargetKind.table
    )
    assert len(anchor.canonical_label) <= 2_000
    assert anchor.canonical_label.startswith("Table 12. Glossary alternatives")
    assert anchor.canonical_label.endswith(f"… [{text_digest(' '.join(long_label.split()))[7:23]}]")
    assert "Table 12" in anchor.exact_aliases


@pytest.fixture
def reviewed_table_fixture(tmp_path, request):
    import hashlib
    from dataclasses import replace

    from super_rag.ingestion.marker_reconstructor import adapt_marker_result
    from super_rag.ingestion.serialization import reconstruction_json_bytes
    from super_rag.library.marker_associations import ReviewedTableAssociation
    from super_rag.library.store import DocumentLibraryStore
    from tests.unit.test_super_rag_marker_reconstructor import (
        _contained_result,
        _native_table_group,
    )

    native = json.loads(_native_table_group())
    page = json.dumps(native["children"][0])
    native["children"].append(json.loads(page.replace("/page/0/", "/page/1/")))
    if getattr(request, "param", None) == "unrelated":
        native["children"].append(json.loads(page.replace("/page/0/", "/page/2/")))
    if getattr(request, "param", None) == "sourceproof":
        native["children"].append(
            {
                "id": "/page/2/Page/0",
                "block_type": "Page",
                "bbox": [0, 0, 100, 100],
                "html": "",
                "children": [],
                "images": None,
            }
        )
    source = tmp_path / "association.pdf"
    result = _contained_result(json.dumps(native).encode(), source_path=source)
    preflight = result.preflight.model_copy(update={"page_count": len(native["children"])})
    result = replace(
        result, preflight=preflight, preflight_payload=reconstruction_json_bytes(preflight)
    )
    if getattr(request, "param", None) == "sourceproof":
        from super_rag.corpus.canonical import canonical_json_bytes

        policy = canonical_json_bytes(
            {
                "schema_version": "ragi-marker-local-ocr.v3",
                "table_recognition": "local_ocr",
                "cache_pdftext_pages": False,
                "page_batch_size": 8,
                "pdftext_workers": 1,
                "files": {},
            }
        )
        meta = {
            "page_stats": [],
            "ragi_page_observations": [
                {
                    "page_index": 2,
                    "render_scale": 2,
                    "width": 200,
                    "height": 200,
                    "rgb_sha256": hashlib.sha256(b"\xff" * (200 * 200 * 3)).hexdigest(),
                    "all_white": True,
                    "recovery": "source_blank",
                }
            ],
        }
        result = replace(
            result,
            marker_meta_json=json.dumps(meta).encode(),
            ocr_policy_payload=policy,
            ocr_policy_sha256=hashlib.sha256(policy).hexdigest(),
            table_recognition="local_ocr",
            cache_pdftext_pages=False,
            page_batch_size=8,
            pdftext_workers=1,
            driver_sha256="e" * 64,
        )
    output = adapt_marker_result(
        result,
        source_path=source,
        document_id="document:reviewed",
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
        original_name="association.pdf",
        ingested_at="2026-10-16T12:00:00Z",
    )
    store.archive_original(
        source,
        raw_digest=output.document_ir.raw_file_hash.digest,
        receipt_id="fixture:association",
        duplicate=False,
    )
    from super_rag.library.migration import _load_retained_document_ir

    retained_ir = _load_retained_document_ir(store, snapshot.documents[0])
    fragments = []
    for page in native["children"][:2]:
        group = next(item for item in page["children"] if item["block_type"] == "TableGroup")
        fragments.append(
            dict(
                page_index=len(fragments),
                table_group_id=group["id"],
                table_block_id=next(
                    item["id"] for item in group["children"] if item["block_type"] == "Table"
                ),
                caption_block_id=next(
                    item["id"] for item in group["children"] if item["block_type"] == "Caption"
                ),
            )
        )
    association = ReviewedTableAssociation(
        document_id=output.document_ir.document_id,
        source_sha256=result.source_sha256,
        native_artifact_sha256=hashlib.sha256(
            output.artifact_payloads["marker-native-json"]
        ).hexdigest(),
        document_ir_digest=canonical_digest(retained_ir.model_dump(mode="json")),
        review_basis="Synthetic fixture review",
        source_observation="Two fragments of the same fixture table",
        fragments=fragments,
    )
    return store, output, association


def _open_reference_manifest(store, manifest):
    return InternalReferenceArtifactStore(store.root).open(
        generation_id=manifest.generation_id,
        profile_digest=manifest.profile_digest,
        corpus_manifest_digest=manifest.corpus_manifest_digest,
        structure_artifact_digest=manifest.structure_artifact_digest,
        access_domain_digest=manifest.access_domain_digest,
    )


@pytest.mark.parametrize("reviewed_table_fixture", ["legacy", "sourceproof"], indirect=True)
def test_reviewed_table_registration_unions_exact_members_and_preserves_history(
    reviewed_table_fixture,
):
    from super_rag.library.learned_runtime import (
        build_internal_reference_base_for_active_snapshot,
        effective_internal_reference_profile_digest,
    )
    from super_rag.library.marker_associations import (
        load_reviewed_table_associations,
        register_reviewed_table_association,
    )
    from super_rag.library.store import DocumentLibraryStore

    store, output, association = reviewed_table_fixture
    baseline = build_internal_reference_base_for_active_snapshot(store)
    assert (
        len(
            [
                a
                for a in _open_reference_manifest(store, baseline).anchors
                if "Table 7.1" in a.exact_aliases
            ]
        )
        == 2
    )
    manifest = register_reviewed_table_association(store, association)
    assert manifest.profile_digest != baseline.profile_digest
    opened = _open_reference_manifest(store, manifest)
    tables = [a for a in opened.anchors if "Table 7.1" in a.exact_aliases]
    assert len(tables) == 1
    assert set(tables[0].target_element_ids) == set(association.element_ids)
    assert {
        e.page_index
        for e in output.document_ir.elements
        if e.element_id in tables[0].target_element_ids
    } == {0, 1}
    assert (
        len([o for o in opened.native_observations if o.selected_anchor_id == tables[0].anchor_id])
        == 2
    )
    assert (
        len(
            [
                a
                for a in _open_reference_manifest(store, baseline).anchors
                if "Table 7.1" in a.exact_aliases
            ]
        )
        == 2
    )
    reopened = DocumentLibraryStore(store.root)
    assert effective_internal_reference_profile_digest(reopened) == manifest.profile_digest
    assert load_reviewed_table_associations(reopened) == (association,)
    assert (
        register_reviewed_table_association(reopened, association).manifest_digest
        == manifest.manifest_digest
    )
    closure = build_active_body_closure(store.root)
    assert any(
        item.relative_path.endswith(association.digest.removeprefix("sha256:") + ".json")
        for item in closure.files
    )


def test_reviewed_table_failed_build_preserves_ordinary_profile(
    reviewed_table_fixture, monkeypatch
):
    import super_rag.library.learned_runtime as runtime
    from super_rag.library.marker_associations import (
        load_reviewed_table_associations,
        register_reviewed_table_association,
    )

    store, _, association = reviewed_table_fixture
    baseline = runtime.build_internal_reference_base_for_active_snapshot(store)

    def fail(*args, **kwargs):
        raise RuntimeError("injected index build failure")

    monkeypatch.setattr(runtime, "_build_internal_reference_base", fail)
    with pytest.raises(RuntimeError, match="injected"):
        register_reviewed_table_association(store, association)
    assert load_reviewed_table_associations(store) == ()
    assert runtime.effective_internal_reference_profile_digest(store) == baseline.profile_digest
    assert _open_reference_manifest(store, baseline).manifest == baseline


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("source_sha256", "b" * 64, "source digest"),
        ("native_artifact_sha256", "b" * 64, "native artifact digest"),
        ("document_ir_digest", "sha256:" + "b" * 64, "DocumentIR digest"),
        ("document_id", "unknown", "document is missing"),
    ],
)
def test_reviewed_table_rejects_stale_bindings(reviewed_table_fixture, field, value, match):
    from super_rag.library.marker_associations import register_reviewed_table_association

    store, _, association = reviewed_table_fixture
    with pytest.raises(ValueError, match=match):
        register_reviewed_table_association(store, association.model_copy(update={field: value}))


def test_reviewed_table_rejects_wrong_membership_overlap_and_tampering(reviewed_table_fixture):
    from super_rag.library.marker_associations import (
        association_input_paths,
        load_reviewed_table_associations,
        register_reviewed_table_association,
    )

    store, _, association = reviewed_table_fixture
    wrong = association.fragments[0].model_copy(update={"table_block_id": "/page/0/Text/999"})
    with pytest.raises(ValueError, match="membership"):
        register_reviewed_table_association(
            store, association.model_copy(update={"fragments": (wrong, association.fragments[1])})
        )
    register_reviewed_table_association(store, association)
    with pytest.raises(ValueError, match="overlap"):
        register_reviewed_table_association(
            store, association.model_copy(update={"review_basis": "Different review"})
        )
    path = next(
        path
        for path in association_input_paths(store)
        if path.name == association.digest.removeprefix("sha256:") + ".json"
    )
    path.write_text(path.read_text().replace("Synthetic fixture review", "Changed fixture review"))
    with pytest.raises(ValueError, match="filename"):
        load_reviewed_table_associations(store)


def test_reviewed_table_rejects_boolean_pages(reviewed_table_fixture):
    from super_rag.library.marker_associations import ReviewedTableAssociation

    _, _, association = reviewed_table_fixture
    payload = association.model_dump(mode="json")
    payload["fragments"][0]["page_index"] = False
    with pytest.raises(ValueError):
        ReviewedTableAssociation.model_validate(payload)


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "directory_missing",
        "extra",
        "symlink",
        "oversize",
        "receipt_missing",
        "receipt_tamper",
    ],
)
def test_reviewed_table_committed_inputs_fail_closed(reviewed_table_fixture, damage):
    from super_rag.library.marker_associations import (
        MAX_ASSOCIATION_BYTES,
        association_input_paths,
        load_reviewed_table_associations,
        register_reviewed_table_association,
    )

    store, _, association = reviewed_table_fixture
    register_reviewed_table_association(store, association)
    receipt, path = association_input_paths(store)
    if damage == "missing":
        path.unlink()
    elif damage == "directory_missing":
        import shutil

        shutil.rmtree(path.parents[2])
    elif damage == "extra":
        (path.parent / "unexpected.json").write_bytes(path.read_bytes())
    elif damage == "symlink":
        payload = path.read_bytes()
        path.unlink()
        other = store.root / "other.json"
        other.write_bytes(payload)
        path.symlink_to(other)
    elif damage == "oversize":
        path.write_bytes(b" " * (MAX_ASSOCIATION_BYTES + 1))
    elif damage == "receipt_missing":
        receipt.unlink()
    else:
        data = json.loads(receipt.read_bytes())
        data["association_digests"] = []
        receipt.write_text(json.dumps(data))
    with pytest.raises((ValueError, OSError)):
        load_reviewed_table_associations(store)


def test_reviewed_table_saved_closure_copies_exact_effective_inputs(
    reviewed_table_fixture, tmp_path
):
    import shutil

    from super_rag.library.learned_runtime import effective_internal_reference_profile_digest
    from super_rag.library.marker_associations import register_reviewed_table_association
    from super_rag.library.store import DocumentLibraryStore

    store, _, association = reviewed_table_fixture
    manifest = register_reviewed_table_association(store, association)
    closure = build_active_body_closure(store.root)
    destination = tmp_path / "restored"
    for item in closure.files:
        target = destination / item.relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(store.root / item.relative_path, target)
    reopened = DocumentLibraryStore(destination)
    assert effective_internal_reference_profile_digest(reopened) == manifest.profile_digest
    assert _open_reference_manifest(reopened, manifest).manifest == manifest


def test_reviewed_table_incomplete_mapping_is_refused(reviewed_table_fixture):
    store, _, association = reviewed_table_fixture
    from super_rag.library.migration import _load_retained_document_ir

    snapshot = store.active_snapshot()
    ir = _load_retained_document_ir(store, snapshot.documents[0])
    leaves = {element.element_id: ("leaf:" + element.element_id,) for element in ir.elements}
    representations = {
        element.element_id: ("representation:" + element.element_id,) for element in ir.elements
    }
    representations[association.element_ids[-1]] = ()
    with pytest.raises(ValueError, match="incomplete"):
        project_internal_reference_base(
            document_ir=ir,
            generation_id=snapshot.generation.generation_id,
            source_leaf_ids_by_element=leaves,
            representation_ids_by_element=representations,
            parser_component_id="fixture.v1",
            parser_artifact_digest=association.document_ir_digest,
            reviewed_table_groups=((association.digest, association.element_ids),),
        )


def test_reviewed_table_receipt_failure_keeps_previous_effective_profile(
    reviewed_table_fixture, monkeypatch
):
    from super_rag.library import marker_associations as associations
    from super_rag.library.learned_runtime import (
        build_internal_reference_base_for_active_snapshot,
        effective_internal_reference_profile_digest,
    )

    store, _, association = reviewed_table_fixture
    baseline = build_internal_reference_base_for_active_snapshot(store)
    real_replace = associations.os.replace

    def fail_receipt(source, destination):
        if Path(destination).name == "ASSOCIATIONS_COMMITTED.json" and Path(source).name.startswith(
            ".association-receipt-"
        ):
            raise OSError("injected receipt activation failure")
        return real_replace(source, destination)

    monkeypatch.setattr(associations.os, "replace", fail_receipt)
    with pytest.raises(OSError, match="injected"):
        associations.register_reviewed_table_association(store, association)
    assert effective_internal_reference_profile_digest(store) == baseline.profile_digest
    assert _open_reference_manifest(store, baseline).manifest == baseline
    assert associations.load_reviewed_table_associations(store) == ()


@pytest.mark.parametrize("reviewed_table_fixture", ["unrelated"], indirect=True)
def test_reviewed_table_keeps_unrelated_same_alias_ambiguous(reviewed_table_fixture):
    from super_rag.library.marker_associations import register_reviewed_table_association

    store, _, association = reviewed_table_fixture
    manifest = register_reviewed_table_association(store, association)
    anchors = [
        anchor
        for anchor in _open_reference_manifest(store, manifest).anchors
        if "Table 7.1" in anchor.exact_aliases
    ]
    assert len(anchors) == 2
    assert sorted(len(anchor.target_element_ids) for anchor in anchors) == [2, 4]
    assert not set(anchors[0].target_element_ids).intersection(anchors[1].target_element_ids)


def test_reviewed_table_failed_activation_preserves_active_body_startup(
    reviewed_table_fixture, tmp_path, monkeypatch
):
    import shutil

    from super_rag.library import marker_associations as associations
    from super_rag.library.learned_runtime import (
        build_internal_reference_base_for_active_snapshot,
        effective_internal_reference_profile_digest,
    )
    from super_rag.library.store import DocumentLibraryStore

    source_store, _, association = reviewed_table_fixture
    application = tmp_path / "active-application"
    body = KnowledgeBodyStore(application)
    lifecycle = KnowledgeBodyLifecycleService(
        body, FakeRecycleBinAdapter(application / "fake-trash")
    )
    lifecycle.initialize_clean(
        KnowledgeBodyLifecycleCommand(idempotency_key="initialize"),
        updated_at="2026-10-16T12:00:00Z",
    )
    shutil.copytree(source_store.root, body.active_body_root, dirs_exist_ok=True)
    store = DocumentLibraryStore(body.active_body_root)
    pointer = body.read_active_pointer()
    body.record_active_mutation(
        expected_binding=pointer.binding, updated_at="2026-10-16T12:00:01Z", document_store=store
    )
    baseline = build_internal_reference_base_for_active_snapshot(store)
    real_replace = associations.os.replace

    def fail_activation(source, destination):
        if Path(destination).name == "ASSOCIATIONS_COMMITTED.json" and Path(source).name.startswith(
            ".association-receipt-"
        ):
            raise OSError("injected active-body activation failure")
        return real_replace(source, destination)

    monkeypatch.setattr(associations.os, "replace", fail_activation)
    with pytest.raises(OSError, match="injected"):
        associations.register_reviewed_table_association(store, association)
    assert effective_internal_reference_profile_digest(store) == baseline.profile_digest
    assert _open_reference_manifest(store, baseline).manifest == baseline
    startup = lifecycle.classify_startup()
    assert startup.state == KnowledgeBodyStartupState.current
    assert startup.workers_admitted is True


@pytest.mark.parametrize("review_required", [False, True])
def test_reference_projection_excludes_review_content_from_every_target_route(review_required):
    def element(name, order, kind, text, *, review=False, scope=()):
        return DocumentElement(
            element_id=f"element:{name}",
            document_id="document:one",
            document_version="v1",
            page_index=0,
            element_type=kind,
            geometry_status=GeometryStatus.unavailable,
            geometry_reason="Source geometry is unavailable.",
            reading_order_index=order,
            selected_observation_id=f"observation:{name}",
            text=text,
            extraction_assurance=ExtractionAssurance.single_route,
            section_path=list(scope),
            requires_review=review and review_required,
        )

    heading = element("heading", 0, ElementType.heading, "Appendix A")
    unlocated = element(
        "unlocated", None, ElementType.paragraph, "A", review=True, scope=("Appendix A",)
    )
    suspect_heading = element("suspect-heading", 1, ElementType.heading, "Appendix B", review=True)
    healthy_body = element(
        "healthy-body", 2, ElementType.paragraph, "Usable source prose.", scope=("Appendix B",)
    )
    suspect_caption = element(
        "suspect-caption", 3, ElementType.caption, "Table 2. Source label", review=True
    )
    healthy_table = element("healthy-table", 4, ElementType.table, "Retained usable cells")
    healthy_caption = element("healthy-caption", 5, ElementType.caption, "Table 3. Source label")
    suspect_table = element("suspect-table", 6, ElementType.table, "Unverified cells", review=True)
    suspect_figure_caption = element(
        "suspect-figure-caption", 7, ElementType.caption, "Figure 4. Source label", review=True
    )
    figure = element("figure", None, ElementType.figure, "Retained image")
    items = [
        heading,
        unlocated,
        suspect_heading,
        healthy_body,
        suspect_caption,
        healthy_table,
        healthy_caption,
        suspect_table,
        suspect_figure_caption,
        figure,
    ]
    document = DocumentIR(
        document_id="document:one",
        document_version="v1",
        raw_file_hash=hash_content(
            b"source", domain=HashDomain.raw_bytes, canonicalization_version="raw-bytes.v1"
        ),
        preflight_id="preflight:one",
        pages=[
            DocumentPage(
                page_index=0,
                geometry=PageGeometry(
                    page_index=0,
                    width=600,
                    height=800,
                    unit=CoordinateUnit.pdf_point,
                    rotation_degrees=0,
                    source_to_canonical_transform=AffineTransform(values=(1, 0, 0, 1, 0, 0)),
                    coordinate_space_id="page:0",
                    numeric_precision=3,
                ),
                classification_id="classification:0",
                element_ids=[e.element_id for e in items],
            )
        ],
        elements=items,
        reading_order=[
            ReadingOrderEdge(
                from_element_id=c.element_id, to_element_id=t.element_id, relation="caption_of"
            )
            for c, t in [
                (suspect_caption, healthy_table),
                (healthy_caption, suspect_table),
                (suspect_figure_caption, figure),
            ]
        ],
    )
    # Supply every mapping deliberately: review flags must remain authoritative.
    mappings = {e.element_id: ("leaf:" + e.element_id,) for e in items}
    representations = {e.element_id: ("representation:" + e.element_id,) for e in items}
    arguments = dict(
        document_ir=document,
        generation_id="generation:one",
        source_leaf_ids_by_element=mappings,
        representation_ids_by_element=representations,
        parser_component_id="fixture-parser.v1",
        parser_artifact_digest=_digest("parser"),
    )
    projected = project_internal_reference_base(**arguments)
    appendix = next(a for a in projected.anchors if a.canonical_label == "Appendix A")
    page = next(a for a in projected.anchors if a.canonical_label == "Page 1")
    reviewed_ids = {e.element_id for e in items if e.requires_review}
    if review_required:
        assert appendix.target_element_ids == (heading.element_id,)
        assert not any(
            a.canonical_label in {"Appendix B", "Table 2. Source label", "Table 3. Source label"}
            for a in projected.anchors
        )
        assert not any(reviewed_ids.intersection(a.target_element_ids) for a in projected.anchors)
        assert not any(
            "leaf:" + i in a.source_leaf_ids or "representation:" + i in a.target_representation_ids
            for a in projected.anchors
            for i in reviewed_ids
        )
        assert not reviewed_ids.intersection(page.target_element_ids)
        assert projected.native_observations == () and projected.graph_edges == ()
        # Excluded records must not influence the retained figure's fallback order.
        cleaned = document.model_copy(
            update={
                "elements": [e for e in items if not e.requires_review],
                "pages": [
                    document.pages[0].model_copy(
                        update={
                            "element_ids": [e.element_id for e in items if not e.requires_review],
                        }
                    )
                ],
                "reading_order": [
                    edge
                    for edge in document.reading_order
                    if edge.from_element_id not in reviewed_ids
                    and edge.to_element_id not in reviewed_ids
                ],
            }
        )
        clean_projection = project_internal_reference_base(
            **{
                **arguments,
                "document_ir": DocumentIR.model_validate(cleaned.model_dump()),
            }
        )
        assert next(
            a for a in projected.anchors if a.target_element_ids == (figure.element_id,)
        ) == next(
            a for a in clean_projection.anchors if a.target_element_ids == (figure.element_id,)
        )
        with pytest.raises(ValueError, match="review-required"):
            project_internal_reference_base(
                **arguments,
                reviewed_table_groups=(
                    (
                        _digest("reviewed-table"),
                        (
                            suspect_caption.element_id,
                            healthy_table.element_id,
                            healthy_caption.element_id,
                            suspect_table.element_id,
                        ),
                    ),
                ),
            )
    else:
        assert unlocated.element_id in appendix.target_element_ids
        assert len(projected.native_observations) == 3
        assert len(projected.graph_edges) == 3
        assert page.target_element_ids == tuple(e.element_id for e in items)
        assert any(a.canonical_label == "Appendix B" for a in projected.anchors)


def test_opening_reference_store_does_not_initialize_cache_or_touch_directories(tmp_path):
    body = tmp_path / "saved-index"
    artifacts = body / "indexes" / "internal-references"
    artifacts.mkdir(parents=True)
    stamp = artifacts.stat().st_ctime_ns
    store = InternalReferenceArtifactStore(body, initialize=False)
    assert artifacts.stat().st_ctime_ns == stamp
    assert not store.staging.exists()
    assert not store.resolutions.exists()


def test_numbered_table_mention_cannot_be_resolved_to_nearby_table_with_another_number():
    from super_rag.library.provider import _reference_target_candidates
    from super_rag.retrieval.internal_reference_contracts import SemanticReferenceProposal

    template, observed = _records()
    mention = observed.mention.model_copy(update={"mention_text": "Table 3.1", "mention_text_digest": text_digest("Table 3.1")})
    proposal = SemanticReferenceProposal(
        proposal_id="proposal", requirement_id="requirement", evidence_id="evidence",
        mention_id=mention.mention_id, quoted_mention=mention.mention_text,
        quoted_mention_digest=mention.mention_text_digest, target_description="regional output",
        expected_target_kind=ReferenceTargetKind.table, material=True, reason="Compare output",
    )
    wrong = template.model_copy(update={"target_kind": ReferenceTargetKind.table,
        "canonical_label": "Table 3.2 Regional output", "exact_aliases": ("Table 3.2",)})
    assert _reference_target_candidates(mention=mention, proposal=proposal, anchors=(wrong,), maximum_candidates=4) == ()


def test_quoted_table_list_follows_the_requested_number_and_preserves_uncertainty():
    from super_rag.library.provider import _reference_target_candidates
    from super_rag.retrieval.internal_reference_contracts import SemanticReferenceProposal

    template, captured = _records()
    quote = "Table 1 and Table 2"
    mention = captured.mention.model_copy(update={"mention_text": quote, "mention_text_digest": text_digest(quote)})
    proposal = SemanticReferenceProposal(
        proposal_id="p", requirement_id="r", evidence_id="e", mention_id=mention.mention_id,
        quoted_mention=quote, quoted_mention_digest=text_digest(quote),
        target_description="data from Table 2", expected_target_kind=ReferenceTargetKind.table,
        material=True, reason="Identify the requested table",
    )
    anchors = tuple(
        template.model_copy(update={"anchor_id": f"table:{n}", "target_kind": ReferenceTargetKind.table,
                                    "canonical_label": f"Table {n}", "exact_aliases": (f"Table {n}",)})
        for n in (1, 2)
    )
    def candidates(description, available):
        return _reference_target_candidates(
            mention=mention, proposal=proposal.model_copy(update={"target_description": description}),
            anchors=available, maximum_candidates=4,
        )
    assert [c.anchor_id for c in candidates("data from Table 2", anchors)] == ["table:2"]
    assert candidates("Table 3", anchors) == ()
    assert all(c.method.value != "exact_alias" for c in candidates("table data", anchors[:1]))


@pytest.mark.parametrize(("quote", "requested", "expected"), [
    ("See Tables 17a and 18", "Table 18", ("18",)),
    ("See Table 17 and 18", "from Table 18", ("18",)),
    ("See Table 17 and 18.", "from Table 17", ("17",)),
    ("See Table 17 and 18", "from Table 19", ()),
    ("See Table 17 and 18", "the survey results", ("17", "18")),
    ("See Table 17 and 18 samples.", "from Table 18", ()),
    ("See Table 17, 18 specimens.", "from Table 18", ()),

    ("See Tables 17a and 18", "Table 17", ()),
    ("See Tables 17a and 18", "Tables 17a and 18", ("17a", "18")),
    ("See Tableau A.17", "Table A.17", ("A.17",)),
    ("See Table XVII", "the survey results", ("XVII",)),
    ("See Table 17a", "the survey results", ("17a",)),
])
def test_shared_table_identifiers_close_candidates_and_open_supplemental_lookup(quote, requested, expected):
    from types import SimpleNamespace

    from super_rag.library.provider import InternalReferenceRuntime, _reference_target_candidates
    from super_rag.retrieval.internal_reference_contracts import SemanticReferenceProposal

    template, captured = _records()
    mention = captured.mention.model_copy(update={"mention_text": quote, "mention_text_digest": text_digest(quote)})
    proposal = SemanticReferenceProposal(
        proposal_id="p", requirement_id="r", evidence_id="e", mention_id=mention.mention_id,
        quoted_mention=quote, quoted_mention_digest=text_digest(quote), target_description=requested,
        expected_target_kind=None, material=True, reason="Follow the named label",
    )
    anchors = tuple(template.model_copy(update={
        "anchor_id": number, "target_kind": ReferenceTargetKind.table,
        "canonical_label": f"Table {number}. Survey results", "exact_aliases": (f"Table {number}",),
    }) for number in ("17", "17a", "18", "A.17", "XVII"))
    runtime = InternalReferenceRuntime(artifact=SimpleNamespace(anchors=()), policy=None,
                                       supplemental_table_anchors=lambda _: anchors)
    found = _reference_target_candidates(
        mention=mention, proposal=proposal, anchors=runtime.anchors_for_mention(mention, proposal),
        maximum_candidates=10,
    )
    assert {item.anchor_id for item in found} == set(expected)
    assert all(item.method.value != "exact_alias" for item in found if len(expected) > 1)
