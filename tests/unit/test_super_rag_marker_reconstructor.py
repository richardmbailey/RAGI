from __future__ import annotations

import base64
import hashlib
import json
import struct
import zlib
from dataclasses import replace
from pathlib import Path

import pytest

from super_rag.corpus.canonical import (
    HashDomain,
    canonical_json_bytes,
    hash_content,
)
from super_rag.ingestion.contracts import (
    DetectedFormat,
    DocumentPreflightRecord,
    PreflightStatus,
    ReconstructionLimits,
)
from super_rag.ingestion.marker_reconstructor import adapt_marker_result
from super_rag.ingestion.marker_runtime import ContainedMarkerResult
from super_rag.ingestion.serialization import reconstruction_json_bytes
from super_rag.library.store import DocumentLibraryStore


def _native_table_group() -> bytes:
    payload = json.loads(_native_document(_png_bytes()))
    blocks = payload["children"][0]["children"]
    table = next(block for block in blocks if block["block_type"] == "Table")
    blocks[blocks.index(table)] = {
        "id": "/page/0/TableGroup/7",
        "block_type": "TableGroup",
        "bbox": [5, 55, 95, 82],
        "html": "",
        "images": None,
        "children": [
            {
                "id": "/page/0/Caption/6",
                "block_type": "Caption",
                "bbox": [5, 55, 95, 60],
                "html": "<p>Table 7.1 Example policies</p>",
                "children": [],
                "images": {},
            },
            table,
        ],
    }
    return json.dumps(payload).encode()


@pytest.mark.parametrize("empty_tail", [False, True])
def test_named_marker_table_reaches_existing_publication_reference_index_and_provider(
    tmp_path: Path, empty_tail: bool,
) -> None:
    from super_rag.library.learned_runtime import build_internal_reference_base_for_active_snapshot
    from super_rag.library.provider import (
        RAGI_INTERNAL_REFERENCE_TRAVERSAL_POLICY,
        RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE,
        InternalReferenceRuntime,
        LocalLibraryProvider,
    )
    from super_rag.retrieval.contracts import text_digest
    from super_rag.retrieval.internal_reference_contracts import (
        ReferenceDirection,
        ReferenceTargetKind,
        SemanticReferenceProposal,
    )
    from super_rag.retrieval.internal_reference_store import InternalReferenceArtifactStore

    native = _native_table_group()
    source = tmp_path / "source.pdf"
    if empty_tail:
        payload = json.loads(native)
        table_block = payload["children"][0]["children"][2]["children"][1]
        table_block["html"] = table_block["html"].replace(
            "</table>", "<tr><td> </td></tr></table>"
        ).replace("</tr>", '</tr><tr><td colspan="2">Local services</td></tr>', 1)
        native = json.dumps(payload).encode()
    result = _contained_result(native, source_path=source)
    if empty_tail:
        policy = canonical_json_bytes({
            "schema_version": "ragi-marker-local-ocr.v2", "table_recognition": "local_ocr",
            "cache_pdftext_pages": False, "files": {},
        })
        result = replace(result, ocr_policy_payload=policy,
                         ocr_policy_sha256=hashlib.sha256(policy).hexdigest(),
                         table_recognition="local_ocr", cache_pdftext_pages=False)
    output = adapt_marker_result(
        result,
        source_path=source,
        document_id="document:marker-table",
        document_version="v1",
        run_id="run:marker-adapter-test",
    )
    caption = next(e for e in output.document_ir.elements if e.text == "Table 7.1 Example policies")
    table = next(e for e in output.document_ir.elements if e.element_type.value == "table")
    assert caption.element_type.value == "caption"
    assert any(
        e.from_element_id == caption.element_id
        and e.to_element_id == table.element_id
        and e.relation == "caption_of"
        for e in output.document_ir.reading_order
    )
    archive = json.loads(output.artifact_payloads["marker-native-json"])
    retained_group = archive["native_document"]["children"][0]["children"][2]
    assert (
        retained_group["children"][1]["html"]
        == json.loads(native)["children"][0]["children"][2]["children"][1]["html"]
    )
    assert (
        base64.b64encode(_png_bytes()).decode()
        not in output.artifact_payloads["marker-native-json"].decode()
    )
    store = DocumentLibraryStore(tmp_path / "library")
    store.initialize()
    snapshot = store.publish_document(
        document_ir=output.document_ir,
        projection=output.projection,
        reconstruction=output.reconstruction,
        artifact_payloads=output.artifact_payloads,
        original_name="table.pdf",
        ingested_at="2026-10-16T12:00:00Z",
    )
    retained = store.root / snapshot.documents[0].artifact_directory / "marker-native-json.json"
    assert retained.read_bytes() == output.artifact_payloads["marker-native-json"]
    store.archive_original(
        source,
        raw_digest=output.document_ir.raw_file_hash.digest,
        receipt_id="fixture:marker-table",
        duplicate=False,
    )
    store = DocumentLibraryStore(store.root)
    manifest = build_internal_reference_base_for_active_snapshot(store)
    opened = InternalReferenceArtifactStore(store.root).open(
        generation_id=manifest.generation_id,
        profile_digest=manifest.profile_digest,
        corpus_manifest_digest=manifest.corpus_manifest_digest,
        structure_artifact_digest=manifest.structure_artifact_digest,
        access_domain_digest=manifest.access_domain_digest,
    )
    anchors = [a for a in opened.anchors if "Table 7.1" in a.exact_aliases]
    assert len(anchors) == 1
    anchor = anchors[0]
    assert set(anchor.target_element_ids) == {caption.element_id, table.element_id}
    assert all(
        next(leaf for leaf in snapshot.leaves if leaf.leaf_id == lid).element_ids[0]
        in anchor.target_element_ids
        for lid in anchor.source_leaf_ids
    )
    native_reference = next(
        o for o in opened.native_observations if o.selected_anchor_id == anchor.anchor_id
    )
    profile = RAGI_PARAGRAPH_STRUCTURAL_RECOVERY_PROFILE.model_copy(
        update={"reference_traversal_policy": RAGI_INTERNAL_REFERENCE_TRAVERSAL_POLICY}
    )
    provider = LocalLibraryProvider(
        snapshot,
        profile=profile,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
        internal_reference_runtime=InternalReferenceRuntime(
            artifact=opened, policy=RAGI_INTERNAL_REFERENCE_TRAVERSAL_POLICY
        ),
    )
    mention = native_reference.mention
    proposal = SemanticReferenceProposal(
        proposal_id="proposal:table-fixture",
        requirement_id="requirement:table-fixture",
        evidence_id="evidence:table-fixture",
        mention_id=mention.mention_id,
        quoted_mention=mention.mention_text,
        quoted_mention_digest=text_digest(mention.mention_text),
        target_description=mention.mention_text,
        expected_target_kind=ReferenceTargetKind.table,
        expected_direction=ReferenceDirection.unknown,
        material=True,
        reason="Source-bound table fixture",
    )
    observation, followed = provider.recover_reference_context(
        request_id="fixture:table",
        query="North Waste",
        proposal=proposal,
        mention=mention,
        allowed_access_scope=frozenset({"public"}),
    )
    assert any(
        "North | Waste" in text for text in observation.returned_text_by_evidence_id.values()
    )
    assert any(leaf.source_modality == "table" for leaf in observation.source_leaves)
    assert followed.attachments[0].envelope.target_anchor_id == anchor.anchor_id
    denied, refused = provider.recover_reference_context(
        request_id="fixture:denied",
        query="North Waste",
        proposal=proposal,
        mention=mention,
        allowed_access_scope=frozenset(),
    )
    assert not denied.source_leaves
    assert not refused.attachments

    wrong, unfollowed = provider.recover_reference_context(
        request_id="fixture:wrong-kind",
        query="North Waste",
        proposal=proposal.model_copy(update={"expected_target_kind": ReferenceTargetKind.figure}),
        mention=mention,
        allowed_access_scope=frozenset({"public"}),
    )
    assert not wrong.source_leaves
    assert not unfollowed.attachments
    for changed in ({"document_id": "document:another"}, {"generation_id": "generation:another"}):
        with pytest.raises(ValueError):
            provider.recover_reference_context(
                request_id="fixture:wrong-source",
                query="North Waste",
                proposal=proposal,
                mention=mention.model_copy(update=changed),
                allowed_access_scope=frozenset({"public"}),
            )


@pytest.mark.parametrize("attribute", ["rowspan", "colspan"])
def test_merged_marker_table_keeps_html_but_cannot_become_named_supported_table(
    tmp_path: Path, attribute: str
) -> None:
    from super_rag.retrieval.internal_reference_store import project_internal_reference_base

    payload = json.loads(_native_table_group())
    table = payload["children"][0]["children"][2]["children"][1]
    table["html"] = table["html"].replace("<td>North", f'<td {attribute}="2">North')
    source = tmp_path / "source.pdf"
    output = adapt_marker_result(
        _contained_result(json.dumps(payload).encode(), source_path=source),
        source_path=source,
        document_id="document:merged",
        document_version="v1",
        run_id="run:marker-adapter-test",
    )
    assert any(e.requires_review and "North" in (e.text or "") for e in output.document_ir.elements)
    assert not any(e.element_type.value == "table" for e in output.document_ir.elements)
    projection = project_internal_reference_base(
        document_ir=output.document_ir,
        generation_id="generation:fixture",
        source_leaf_ids_by_element={
            e.element_id: (f"leaf:{i}",)
            for i, e in enumerate(output.document_ir.elements)
            if not e.requires_review
        },
        representation_ids_by_element={
            e.element_id: (f"representation:{i}",)
            for i, e in enumerate(output.document_ir.elements)
            if not e.requires_review
        },
        parser_component_id="fixture",
        parser_artifact_digest="sha256:" + "a" * 64,
    )
    assert not any("Table 7.1" in a.exact_aliases for a in projection.anchors)
    assert f'{attribute}="2"' in output.artifact_payloads["marker-native-json"].decode().replace(
        '\\"', '"'
    )


@pytest.mark.parametrize("missing", ["caption", "table"])
def test_table_alias_requires_both_bound_elements_to_be_reachable(
    tmp_path: Path, missing: str
) -> None:
    from super_rag.retrieval.internal_reference_store import project_internal_reference_base

    source = tmp_path / "source.pdf"
    output = adapt_marker_result(
        _contained_result(_native_table_group(), source_path=source),
        source_path=source,
        document_id="document:bound",
        document_version="v1",
        run_id="run:marker-adapter-test",
    )
    caption = next(e for e in output.document_ir.elements if e.text == "Table 7.1 Example policies")
    table = next(e for e in output.document_ir.elements if e.element_type.value == "table")
    omitted = caption.element_id if missing == "caption" else table.element_id
    projected = project_internal_reference_base(
        document_ir=output.document_ir,
        generation_id="generation:fixture",
        source_leaf_ids_by_element={
            e.element_id: (f"leaf:{i}",) for i, e in enumerate(output.document_ir.elements)
        },
        representation_ids_by_element={
            e.element_id: (f"representation:{i}",)
            for i, e in enumerate(output.document_ir.elements)
            if e.element_id != omitted
        },
        parser_component_id="fixture",
        parser_artifact_digest="sha256:" + "a" * 64,
    )
    assert not any("Table 7.1" in a.exact_aliases for a in projected.anchors)


def test_caption_table_contract_refuses_ambiguous_or_wrong_target_binding(tmp_path: Path) -> None:
    from super_rag.ingestion.contracts import DocumentIR

    source = tmp_path / "source.pdf"
    output = adapt_marker_result(
        _contained_result(_native_table_group(), source_path=source),
        source_path=source,
        document_id="document:bound",
        document_version="v1",
        run_id="run:marker-adapter-test",
    )
    base = output.document_ir.model_dump(mode="json")
    edge = next(
        e
        for e in base["reading_order"]
        if e["relation"] == "caption_of" and e["to_element_id"].endswith("Table/4")
    )
    duplicated = dict(base, reading_order=base["reading_order"] + [edge])
    with pytest.raises(ValueError, match="one-to-one"):
        DocumentIR.model_validate(duplicated)
    paragraph = next(e for e in output.document_ir.elements if e.element_type.value == "paragraph")
    wrong = dict(edge, to_element_id=paragraph.element_id)
    with pytest.raises(ValueError, match="figure or table"):
        DocumentIR.model_validate(dict(base, reading_order=[wrong]))


@pytest.mark.parametrize("change", ["missing", "missing-both", "downgrade", "source", "html"])
def test_marker_native_artifact_tampering_is_refused_before_publication(
    tmp_path: Path, change: str
) -> None:
    source = tmp_path / "source.pdf"
    output = adapt_marker_result(
        _contained_result(_native_table_group(), source_path=source),
        source_path=source,
        document_id="document:bound-native",
        document_version="v1",
        run_id="run:marker-adapter-test",
    )
    payloads = dict(output.artifact_payloads)
    archive = json.loads(payloads["marker-native-json"])
    if change in {"missing", "missing-both", "downgrade"}:
        del payloads["marker-native-json"]
        if change == "missing-both":
            del payloads["component-registry"]
        if change == "downgrade":
            registry = json.loads(payloads["component-registry"])
            registry["schema_version"] = "super-rag-marker-component-registry.v1"
            payloads["component-registry"] = canonical_json_bytes(registry)
    else:
        if change == "source":
            archive["document_id"] = "document:another"
        else:
            archive["native_document"]["children"][0]["children"][2]["children"][1]["html"] = (
                "<p>wrong source rows</p>"
            )
        payloads["marker-native-json"] = json.dumps(archive).encode()
    store = DocumentLibraryStore(tmp_path / "library")
    store.initialize()
    with pytest.raises(ValueError, match="native"):
        store.publish_document(
            document_ir=output.document_ir,
            projection=output.projection,
            reconstruction=output.reconstruction,
            artifact_payloads=payloads,
            original_name="fixture.pdf",
            ingested_at="2026-10-16T12:00:00Z",
        )
    assert store.active_snapshot() is None


def _png_bytes() -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(data, zlib.crc32(kind)) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00\x10\x20\x30\x40\x50\x60"))
        + chunk(b"IEND", b"")
    )


def _native_document(image: bytes) -> bytes:
    encoded = base64.b64encode(image).decode("ascii")
    document = {
        "block_type": "Document",
        "children": [
            {
                "id": "/page/0/Page/0",
                "block_type": "Page",
                "bbox": [0, 0, 100, 100],
                "html": "",
                "children": [
                    {
                        "id": "/page/0/Text/0",
                        "block_type": "Text",
                        "bbox": [5, 5, 95, 20],
                        "html": "<p>Annual methane estimate</p>",
                        "children": [],
                        "images": {},
                    },
                    {
                        "id": "/page/0/FigureGroup/1",
                        "block_type": "FigureGroup",
                        "bbox": [10, 25, 91, 55],
                        "html": (
                            "<content-ref src='/page/0/Figure/2'></content-ref>"
                            "<content-ref src='/page/0/Caption/3'></content-ref>"
                        ),
                        "children": [
                            {
                                "id": "/page/0/Figure/2",
                                "block_type": "Figure",
                                "bbox": [10.123456789, 25.123456789, 90.987654321, 47.765432198],
                                "html": "",
                                "children": [],
                                "images": {"/page/0/Figure/2": encoded},
                            },
                            {
                                "id": "/page/0/Caption/3",
                                "block_type": "Caption",
                                "bbox": [10, 47, 90, 55],
                                "html": "<p>Regional methane emissions</p>",
                                "children": [],
                                "images": {},
                            },
                        ],
                        "images": None,
                    },
                    {
                        "id": "/page/0/Table/4",
                        "block_type": "Table",
                        "bbox": [5, 60, 95, 82],
                        "html": (
                            "<table><tr><th>Region</th><th>Sector</th></tr>"
                            "<tr><td>North</td><td>Waste</td></tr></table>"
                        ),
                        "children": [],
                        "images": {},
                    },
                    {
                        "id": "/page/0/Footnote/5",
                        "block_type": "Footnote",
                        "bbox": [5, 85, 95, 95],
                        "html": "<p>Data notes follow the source</p>",
                        "children": [],
                        "images": {},
                    },
                ],
                "images": None,
            }
        ],
    }
    return json.dumps(document, separators=(",", ":")).encode()


def _contained_result(native_json: bytes, *, source_path: Path) -> ContainedMarkerResult:
    raw_pdf = b"%PDF-1.7\nsynthetic adapter test\n%%EOF"
    source_path.write_bytes(raw_pdf)
    raw_hash = hash_content(
        raw_pdf,
        domain=HashDomain.raw_bytes,
        canonicalization_version="raw-bytes.v1",
    )
    run_id = "run:marker-adapter-test"
    preflight = DocumentPreflightRecord(
        preflight_id="preflight:marker-adapter-test",
        run_id=run_id,
        raw_file_hash=raw_hash,
        detected_format=DetectedFormat.pdf,
        byte_size=len(raw_pdf),
        limits=ReconstructionLimits(),
        page_count=1,
        object_count=1,
        maximum_page_width=100,
        maximum_page_height=100,
        estimated_decompression_ratio=1.0,
        encrypted=False,
        embedded_file_count=0,
        active_content_count=0,
        external_reference_count=0,
        malformed=False,
        status=PreflightStatus.passed,
    )
    return ContainedMarkerResult(
        native_json=native_json,
        marker_meta_json=b"{}",
        preflight=preflight,
        preflight_payload=reconstruction_json_bytes(preflight),
        component_registry_payload=canonical_json_bytes([]),
        source_sha256=hashlib.sha256(raw_pdf).hexdigest(),
        source_preflight_hash=raw_hash,
        executable_sha256="a" * 64,
        layout_model="hf://datalab-to/surya_layout2",
        layout_port=49152,
        elapsed_seconds=1.0,
    )


def test_marker_adapter_preserves_figure_caption_table_rows_and_unlinked_footnote(
    tmp_path: Path,
) -> None:
    image = _png_bytes()
    native = _native_document(image)
    source_path = tmp_path / "source.pdf"
    output = adapt_marker_result(
        _contained_result(native, source_path=source_path),
        source_path=source_path,
        document_id="document:marker-adapter-test",
        document_version="v1",
        run_id="run:marker-adapter-test",
    )

    figure = next(
        item for item in output.document_ir.elements if item.element_type.value == "figure"
    )
    caption = next(
        item for item in output.document_ir.elements if item.element_type.value == "caption"
    )
    table = next(item for item in output.document_ir.elements if item.element_type.value == "table")
    footnote = next(
        item
        for item in output.document_ir.elements
        if item.text and item.text.startswith("Footnote:")
    )
    assert (
        figure.text
        == f"Figure: Regional methane emissions\nSource image: sha256:{hashlib.sha256(image).hexdigest()}"
    )
    assert caption.element_id == "marker:0:/page/0/Caption/3"
    assert any(
        edge.from_element_id == caption.element_id
        and edge.to_element_id == figure.element_id
        and edge.relation == "caption_of"
        for edge in output.document_ir.reading_order
    )
    assert table.text == "Region | Sector\nNorth | Waste"
    assert footnote.text == "Footnote: Data notes follow the source"
    assert not any(edge.relation == "footnote_of" for edge in output.document_ir.reading_order)
    assert output.reconstruction.publication_eligible
    assert output.reconstruction.minimum_extraction_assurance.value == "single_route"
    registry = json.loads(output.artifact_payloads["component-registry"])
    assert registry["marker"]["layout_weights_sha256"] is None
    assert "marker-figure-manifest" in output.artifact_payloads


def test_marker_reconstruction_publishes_and_resolves_figure_image(tmp_path: Path) -> None:
    image = _png_bytes()
    source_path = tmp_path / "source.pdf"
    output = adapt_marker_result(
        _contained_result(_native_document(image), source_path=source_path),
        source_path=source_path,
        document_id="document:marker-publish-test",
        document_version="v1",
        run_id="run:marker-adapter-test",
    )
    figure = next(
        item for item in output.document_ir.elements if item.element_type.value == "figure"
    )
    caption = next(
        item for item in output.document_ir.elements if item.element_type.value == "caption"
    )
    store = DocumentLibraryStore(tmp_path / "library")
    store.initialize()
    snapshot = store.publish_document(
        document_ir=output.document_ir,
        projection=output.projection,
        reconstruction=output.reconstruction,
        artifact_payloads=output.artifact_payloads,
        original_name="marker-test.pdf",
        ingested_at="2026-09-27T12:00:00Z",
    )

    resolved = store.resolve_marker_figure_asset(
        generation_id=snapshot.generation.generation_id,
        document_id=output.document_ir.document_id,
        figure_element_id=figure.element_id,
    )
    assert resolved is not None
    assert resolved.image_path.read_bytes() == image
    assert resolved.image_sha256 == "sha256:" + hashlib.sha256(image).hexdigest()
    assert resolved.caption_element_id == caption.element_id
    assert resolved.caption_text == "Regional methane emissions"
    assert resolved.image_sha256 in figure.text
    manifest = json.loads(output.artifact_payloads["marker-figure-manifest"])
    assert manifest["figures"][figure.element_id]["bbox"] == {
        key: str(value) for key, value in figure.bounding_box.model_dump().items()
    }


def test_marker_adapter_rejects_result_for_another_preflighted_source(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "source.pdf"
    result = _contained_result(_native_document(_png_bytes()), source_path=source_path)
    changed = replace(result, source_sha256="b" * 64)
    with pytest.raises(ValueError, match="source hash differs"):
        adapt_marker_result(
            changed,
            source_path=source_path,
            document_id="document:marker-adapter-test",
            document_version="v1",
            run_id="run:marker-adapter-test",
        )


def test_marker_adapter_keeps_malformed_table_text_reviewable_and_other_content_publishable(
    tmp_path: Path,
) -> None:
    payload = json.loads(_native_document(_png_bytes()))
    table = next(
        block for block in payload["children"][0]["children"] if block["block_type"] == "Table"
    )
    table["html"] = "<table><tr><th>Region</th><th>Sector</th></tr><tr><td>North</td></tr></table>"
    source_path = tmp_path / "source.pdf"
    output = adapt_marker_result(
        _contained_result(
            json.dumps(payload, separators=(",", ":")).encode(),
            source_path=source_path,
        ),
        source_path=source_path,
        document_id="document:marker-review-table-test",
        document_version="v1",
        run_id="run:marker-adapter-test",
    )

    review_table = next(item for item in output.document_ir.elements if item.requires_review)
    figure = next(
        item for item in output.document_ir.elements if item.element_type.value == "figure"
    )

    assert review_table.element_type.value == "paragraph"
    assert review_table.text.startswith("Table (row/column boundaries not verified):")
    assert "North" in review_table.text
    assert output.reconstruction.quality_metrics.unresolved_disagreement_count == 1
    assert output.reconstruction.coverage_status.value == "approved_partial"
    assert output.reconstruction.quality_metrics.table_topology_passed
    assert output.reconstruction.publication_eligible
    assert "claims sourced only from review-required elements" in (
        output.reconstruction.prohibited_claim_scopes
    )
    assert figure.text and not figure.requires_review


def test_marker_adapter_rejects_changed_or_symlinked_source_path(tmp_path: Path) -> None:
    source_path = tmp_path / "source.pdf"
    result = _contained_result(_native_document(_png_bytes()), source_path=source_path)
    source_path.write_bytes(source_path.read_bytes() + b" changed")
    with pytest.raises(ValueError, match="source hash differs"):
        adapt_marker_result(
            result,
            source_path=source_path,
            document_id="document:marker-adapter-test",
            document_version="v1",
            run_id="run:marker-adapter-test",
        )

    alias_path = tmp_path / "source-link.pdf"
    alias_path.symlink_to(source_path)
    with pytest.raises(ValueError, match="non-empty regular file"):
        adapt_marker_result(
            result,
            source_path=alias_path,
            document_id="document:marker-adapter-test",
            document_version="v1",
            run_id="run:marker-adapter-test",
        )


def test_marker_adapter_publishes_out_of_page_figure_as_unlocated_inert_asset(
    tmp_path: Path,
) -> None:
    image = _png_bytes()
    payload = json.loads(_native_document(image))
    page = payload["children"][0]
    group = page["children"][1]
    group["bbox"][2] = 110
    group["children"][0]["bbox"][2] = 110
    source_path = tmp_path / "source.pdf"
    output = adapt_marker_result(
        _contained_result(
            json.dumps(payload, separators=(",", ":")).encode(),
            source_path=source_path,
        ),
        source_path=source_path,
        document_id="document:marker-unlocated-test",
        document_version="v1",
        run_id="run:marker-adapter-test",
    )
    figure = next(
        item for item in output.document_ir.elements if item.element_type.value == "figure"
    )
    digest = hashlib.sha256(image).hexdigest()
    artifact_name = f"marker-unlocated-figure-{digest}"
    source_map = json.loads(output.artifact_payloads["marker-source-map"])
    source_figure = next(
        block
        for block in source_map["pages"][0]["blocks"]
        if block.get("element_id") == figure.element_id
    )

    assert output.artifact_payloads[artifact_name] == image
    assert "marker-figure-manifest" not in output.artifact_payloads
    assert figure.geometry_status.value == "unavailable"
    assert "Source image: sha256:" not in figure.text
    assert source_figure["source_page_bbox"]["x1"] == "110"
    assert source_figure["geometry_status"] == "unavailable"
    assert "not clipped" in source_figure["geometry_reason"]

    store = DocumentLibraryStore(tmp_path / "library")
    store.initialize()
    snapshot = store.publish_document(
        document_ir=output.document_ir,
        projection=output.projection,
        reconstruction=output.reconstruction,
        artifact_payloads=output.artifact_payloads,
        original_name="marker-unlocated.pdf",
        ingested_at="2026-09-27T12:00:00Z",
    )
    resolved = store.resolve_marker_figure_asset(
        generation_id=snapshot.generation.generation_id,
        document_id=output.document_ir.document_id,
        figure_element_id=figure.element_id,
    )
    assert resolved is None


@pytest.mark.parametrize("local_ocr", [False, True])
def test_mixed_readable_and_unresolved_page_never_publishes_as_complete(
    tmp_path: Path, local_ocr: bool
) -> None:
    payload = json.loads(_native_table_group())
    payload["children"].append(
        {
            "id": "/page/1/Page/0",
            "block_type": "Page",
            "bbox": [0, 0, 100, 100],
            "html": "",
            "children": [],
            "images": None,
        }
    )
    source = tmp_path / "mixed.pdf"
    result = _contained_result(json.dumps(payload).encode(), source_path=source)
    preflight = result.preflight.model_copy(update={"page_count": 2})
    policy = canonical_json_bytes({"files": {"assets/ocr/model.gguf": "b" * 64}})
    result = replace(
        result,
        preflight=preflight,
        preflight_payload=reconstruction_json_bytes(preflight),
        ocr_policy_sha256=hashlib.sha256(policy).hexdigest() if local_ocr else None,
        ocr_policy_payload=policy if local_ocr else None,
    )
    output = adapt_marker_result(
        result,
        source_path=source,
        document_id="document:mixed",
        document_version="v1",
        run_id=preflight.run_id,
    )
    assert output.reconstruction.coverage_status.value == "incomplete"
    assert output.reconstruction.included_page_indexes == [0]
    assert output.reconstruction.excluded_page_indexes == [1]
    assert not output.reconstruction.quality_metrics.page_completeness_passed
    assert not output.reconstruction.publication_eligible
    store = DocumentLibraryStore(tmp_path / "library")
    store.initialize()
    with pytest.raises(ValueError):
        store.publish_document(
            document_ir=output.document_ir,
            projection=output.projection,
            reconstruction=output.reconstruction,
            artifact_payloads=output.artifact_payloads,
            original_name="mixed.pdf",
            ingested_at="2026-10-16T12:00:00Z",
        )
    assert store.active_snapshot() is None


@pytest.mark.parametrize(
    ("method", "expected"), [("surya", "used"), ("pdftext", "unknown"), (None, "unknown")]
)
def test_local_ocr_provenance_is_observed_and_policy_bound(
    tmp_path: Path, method: str | None, expected: str
) -> None:
    source = tmp_path / "source.pdf"
    result = _contained_result(_native_table_group(), source_path=source)
    policy = canonical_json_bytes({"files": {"assets/ocr/model.gguf": "a" * 64}})
    result = replace(
        result,
        ocr_policy_payload=policy,
        ocr_policy_sha256=hashlib.sha256(policy).hexdigest(),
        marker_meta_json=json.dumps(
            {"page_stats": [{"page_id": 0, "text_extraction_method": method}]}
        ).encode(),
    )
    output = adapt_marker_result(
        result,
        source_path=source,
        document_id="document:ocr",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    for key in ["marker-runtime-provenance", "component-registry"]:
        metadata = json.loads(output.artifact_payloads[key])
        metadata = metadata.get("marker", metadata)
        assert metadata["disable_ocr"] is False
        assert metadata["local_ocr"]["observed_use"] == expected
        assert metadata["local_ocr"]["asset_identities"]["assets/ocr/model.gguf"] == "a" * 64
    assert output.artifact_payloads["marker-local-ocr-policy"] == policy
    store = DocumentLibraryStore(tmp_path / "library")
    store.initialize()
    changed = dict(output.artifact_payloads)
    changed.pop("marker-local-ocr-policy")
    with pytest.raises(ValueError, match="OCR policy"):
        store.publish_document(
            document_ir=output.document_ir,
            projection=output.projection,
            reconstruction=output.reconstruction,
            artifact_payloads=changed,
            original_name="source.pdf",
            ingested_at="2026-10-16T12:00:00Z",
        )


@pytest.mark.parametrize("cancel_after_conversion", [False, True])
def test_normal_queue_marker_reaches_real_adapter_and_publication(
    tmp_path: Path, monkeypatch, cancel_after_conversion: bool
) -> None:
    from contextlib import contextmanager
    from io import BytesIO
    from threading import Event

    from super_rag.ingestion.marker_runtime import MarkerLocalOcrConfig, MarkerRuntimeConfig
    from super_rag.ingestion.marker_services import MarkerServiceBatch
    from super_rag.library.services import DocumentLibraryServices
    from super_rag.library.workflow import DocumentLibraryApplication
    from super_rag.ragi.contracts import JobKind
    from super_rag.ragi.database import RagiDatabase
    from super_rag.ragi.runtime import RagiRuntime
    from super_rag.ragi.uploads import UploadManager

    source = tmp_path / "fixture.pdf"
    result = _contained_result(_native_table_group(), source_path=source)
    policy = tmp_path / "policy.json"
    policy.write_bytes(canonical_json_bytes({"files": {}}))
    cleanup = []
    seen = []
    stored_stage = Event()

    @contextmanager
    def lease(batch):
        yield MarkerRuntimeConfig(
            executable=tmp_path / "marker",
            executable_sha256="a" * 64,
            layout_service_state=tmp_path / "layout",
            scratch_root=tmp_path / "scratch",
            limits=ReconstructionLimits(),
            local_ocr=MarkerLocalOcrConfig(
                tmp_path / "ocr-state",
                tmp_path / "quality-state",
                tmp_path / "assets",
                hashlib.sha256(policy.read_bytes()).hexdigest(),
            ),
        )

    monkeypatch.setattr(MarkerServiceBatch, "__enter__", lambda batch: batch)
    monkeypatch.setattr(MarkerServiceBatch, "__exit__", lambda *args: cleanup.append(True))
    monkeypatch.setattr(MarkerServiceBatch, "lease", lease)

    def convert(path, *, config, run_id, **kwargs):
        seen.append(config)
        assert stored_stage.wait(5), "running Marker stage was not durably recorded"
        if cancel_after_conversion:
            runtime.cancel_ingestion_job(admission.job.job_id)
        preflight = result.preflight.model_copy(update={"run_id": run_id})
        return replace(
            result,
            preflight=preflight,
            preflight_payload=reconstruction_json_bytes(preflight),
            ocr_policy_sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),
            ocr_policy_payload=policy.read_bytes(),
        )

    monkeypatch.setattr("super_rag.ingestion.marker_reconstructor.run_marker_contained", convert)
    store = DocumentLibraryStore(tmp_path / "library")
    store.initialize()
    database = RagiDatabase(store.root)
    record_progress = database.record_job_progress

    def persist_progress(snapshot):
        record_progress(snapshot)
        if snapshot.stage.value in {"starting_marker", "extracting_document"}:
            stored_stage.set()

    monkeypatch.setattr(database, "record_job_progress", persist_progress)
    manager = UploadManager(
        store.root, database, marker_policy=policy, allow_http_link_annotations=False
    )
    admission = manager.admit_stream(
        "table.pdf", BytesIO(source.read_bytes()), idempotency_key="table", extractor="marker"
    )
    app = DocumentLibraryApplication(store)
    runtime = RagiRuntime(store.root, database, DocumentLibraryServices(app), document_store=store)
    job = runtime.process_one(JobKind.ingestion)
    if cancel_after_conversion:
        assert job.error_code == "cancelled"
        assert store.active_snapshot() is None
        assert (manager.library_root / admission.upload.admitted_relative_path).exists()
        assert cleanup == [True]
        return
    assert job.state.value == "completed" and job.ingestion_outcome.value == "ingested"
    assert seen[0].limits == admission.upload.preparation.limits
    assert seen[0].allow_inert_link_annotations is False
    assert cleanup == [True]
    assert len(store.active_snapshot().documents) == 1
    assert any(
        e.preparation_progress
        and e.preparation_progress.stage.value in {"starting_marker", "extracting_document"}
        and e.preparation_progress.percent is None
        for e in database.events_after(0)
    )


@pytest.mark.parametrize("pages", [[True], [-1], [1], [0, 0]])
def test_ocr_metadata_cannot_attribute_use_to_another_or_duplicate_page(
    tmp_path: Path, pages: list[int]
) -> None:
    source = tmp_path / "source.pdf"
    result = _contained_result(_native_table_group(), source_path=source)
    result = replace(
        result,
        marker_meta_json=json.dumps(
            {"page_stats": [{"page_id": page, "text_extraction_method": "surya"} for page in pages]}
        ).encode(),
        ocr_policy_sha256="a" * 64,
    )
    with pytest.raises(ValueError, match="page index"):
        adapt_marker_result(
            result,
            source_path=source,
            document_id="document:metadata",
            document_version="v1",
            run_id=result.preflight.run_id,
        )


def test_versioned_local_table_ocr_preserves_cells_and_exact_configuration(tmp_path: Path) -> None:
    native = json.loads(_native_table_group())
    table = native["children"][0]["children"][2]["children"][1]
    table["html"] = (
        '<table><tr><th>A</th><th>B</th></tr><tr><td colspan="2">Group</td></tr><tr><td>Category</td><td>Policy</td></tr></table>'
    )
    source = tmp_path / "source.pdf"
    policy = canonical_json_bytes(
        {
            "schema_version": "ragi-marker-local-ocr.v2",
            "table_recognition": "local_ocr",
            "cache_pdftext_pages": False,
            "files": {},
        }
    )
    result = replace(
        _contained_result(json.dumps(native).encode(), source_path=source),
        ocr_policy_payload=policy,
        ocr_policy_sha256=hashlib.sha256(policy).hexdigest(),
        table_recognition="local_ocr",
        cache_pdftext_pages=False,
    )
    output = adapt_marker_result(
        result,
        source_path=source,
        document_id="document:local-table",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    assert output.reconstruction.publication_eligible
    assert len(output.document_ir.tables) == 1
    structure = output.document_ir.tables[0]
    assert any(cell.column_span == 2 and cell.text == "Group" for cell in structure.cells)
    elements = {e.element_id: e for e in output.document_ir.elements}
    assert all(
        elements[cell.element_id].parent_element_id == structure.element_id
        for cell in structure.cells
    )
    assert structure.caption_element_id is not None
    provenance = json.loads(output.artifact_payloads["marker-runtime-provenance"])
    assert provenance["conversion_options"] == {
        "min_recon_score": "1.01",
        "cache_pdftext_pages": False,
    }
    with pytest.raises(ValueError, match="cache setting"):
        adapt_marker_result(
            replace(result, cache_pdftext_pages=True),
            source_path=source,
            document_id="document:local-table",
            document_version="v1",
            run_id=result.preflight.run_id,
        )


def _mixed_source_observation_result(tmp_path: Path) -> ContainedMarkerResult:
    payload = json.loads(_native_table_group())
    payload["children"].append(
        {
            "id": "/page/1/Page/0",
            "block_type": "Page",
            "bbox": [0, 0, 100, 100],
            "html": "",
            "children": [],
            "images": None,
        }
    )
    result = _contained_result(json.dumps(payload).encode(), source_path=tmp_path / "mixed.pdf")
    preflight = result.preflight.model_copy(update={"page_count": 2})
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
    metadata = {
        "page_stats": [],
        "ragi_page_observations": [
            {
                "page_index": 1,
                "render_scale": 2,
                "width": 200,
                "height": 200,
                "rgb_sha256": hashlib.sha256(b"\xff" * (200 * 200 * 3)).hexdigest(),
                "all_white": True,
                "recovery": "source_blank",
            }
        ],
    }
    return replace(
        result,
        preflight=preflight,
        preflight_payload=reconstruction_json_bytes(preflight),
        marker_meta_json=json.dumps(metadata).encode(),
        ocr_policy_payload=policy,
        ocr_policy_sha256=hashlib.sha256(policy).hexdigest(),
        table_recognition="local_ocr",
        cache_pdftext_pages=False,
        page_batch_size=8,
        pdftext_workers=1,
        driver_sha256="e" * 64,
    )


def test_source_bound_rendered_blank_completes_without_invented_text(tmp_path: Path) -> None:
    result = _mixed_source_observation_result(tmp_path)
    output = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    assert output.reconstruction.publication_eligible
    assert output.reconstruction.included_page_indexes == [0, 1]
    assert not [e for e in output.document_ir.elements if e.page_index == 1]
    provenance = json.loads(output.artifact_payloads["marker-runtime-provenance"])
    assert provenance["source_page_observations"][0]["recovery"] == "source_blank"


@pytest.mark.parametrize(
    "damage", ["pixels", "small_crop", "duplicate", "bool_page", "recovery", "legacy"]
)
def test_source_blank_observation_refuses_unbound_or_inconsistent_proof(
    tmp_path: Path, damage: str
) -> None:
    result = _mixed_source_observation_result(tmp_path)
    meta = json.loads(result.marker_meta_json)
    item = meta["ragi_page_observations"][0]
    if damage == "pixels":
        item["rgb_sha256"] = "0" * 64
    elif damage == "small_crop":
        item.update(width=2, height=2)
    elif damage == "duplicate":
        meta["ragi_page_observations"].append(dict(item))
    elif damage == "bool_page":
        item["page_index"] = True
    elif damage == "recovery":
        item["recovery"] = "force_ocr"
    else:
        result = replace(result, page_batch_size=None)
    result = replace(result, marker_meta_json=json.dumps(meta).encode())
    with pytest.raises(ValueError):
        adapt_marker_result(
            result,
            source_path=tmp_path / "mixed.pdf",
            document_id="document:mixed",
            document_version="v1",
            run_id=result.preflight.run_id,
        )


@pytest.mark.parametrize("name", ["marker-meta-json", "marker-runtime-provenance"])
@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_published_blank_coverage_requires_retained_authenticated_source_proof(
    tmp_path: Path, name: str, damage: str
) -> None:
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact

    result = _mixed_source_observation_result(tmp_path)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    validate_marker_native_artifact(out.document_ir, out.reconstruction, out.artifact_payloads)
    damaged = dict(out.artifact_payloads)
    if damage == "missing":
        damaged.pop(name)
    else:
        damaged[name] += b" "
    with pytest.raises(ValueError, match="source page evidence"):
        validate_marker_native_artifact(out.document_ir, out.reconstruction, damaged)


def _mixed_provider_text_result(tmp_path: Path) -> ContainedMarkerResult:
    result = _mixed_source_observation_result(tmp_path)
    meta = json.loads(result.marker_meta_json)
    meta["ragi_page_observations"][0].update(
        all_white=False, recovery="provider_text", rgb_sha256="0" * 64
    )
    box = {"bbox": [10, 10, 40, 60]}
    meta["ragi_provider_text"] = [
        {
            "page_index": 1,
            "page_bbox": [0, 0, 100, 100],
            "lines": [
                {
                    "line": {"page_id": 1, "block_type": "1", "polygon": box},
                    "spans": [
                        {
                            "page_id": 1,
                            "block_type": "2",
                            "text_extraction_method": "pdftext",
                            "text": "Source divider ",
                            "polygon": box,
                        }
                    ],
                }
            ],
        }
    ]
    return replace(result, marker_meta_json=json.dumps(meta).encode())


def test_provider_text_is_separate_authenticated_source_observation_without_native_rewrite(
    tmp_path: Path,
) -> None:
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact

    result = _mixed_provider_text_result(tmp_path)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    assert out.reconstruction.publication_eligible
    text = [e for e in out.document_ir.elements if e.page_index == 1]
    assert len(text) == 1 and text[0].text == "Source divider"
    assert text[0].element_id.startswith("marker-provider:1:")
    archive = json.loads(out.artifact_payloads["marker-native-json"])
    assert (
        archive["native_document"]["children"][1] == json.loads(result.native_json)["children"][1]
    )
    proof = json.loads(out.artifact_payloads["marker-runtime-provenance"])
    assert proof["source_provider_text"][0]["element_id"] == text[0].element_id
    assert proof["local_ocr"]["observed_use"] == "unknown"
    validate_marker_native_artifact(out.document_ir, out.reconstruction, out.artifact_payloads)


@pytest.mark.parametrize(
    "damage",
    [
        "page",
        "page_box",
        "line_box",
        "span_box",
        "line_type",
        "method",
        "missing_proof",
        "empty_text",
        "legacy",
    ],
)
def test_provider_text_refuses_wrong_source_geometry_method_or_missing_proof(
    tmp_path: Path, damage: str
) -> None:
    result = _mixed_provider_text_result(tmp_path)
    meta = json.loads(result.marker_meta_json)
    record = meta["ragi_provider_text"][0]
    item = record["lines"][0]
    if damage == "page":
        item["spans"][0]["page_id"] = 0
    elif damage == "page_box":
        record["page_bbox"] = [1, 0, 101, 100]
    elif damage == "line_box":
        item["line"]["polygon"]["bbox"] = [10, 10, 101, 60]
    elif damage == "span_box":
        item["spans"][0]["polygon"]["bbox"] = [0, 0, 100, 100]
    elif damage == "line_type":
        item["line"]["block_type"] = "2"
    elif damage == "method":
        item["spans"][0]["text_extraction_method"] = "surya"
    elif damage == "missing_proof":
        meta["ragi_page_observations"] = []
    elif damage == "empty_text":
        item["spans"][0]["text"] = "  "
    else:
        result = replace(result, page_batch_size=None)
    result = replace(result, marker_meta_json=json.dumps(meta).encode())
    with pytest.raises(ValueError):
        adapt_marker_result(
            result,
            source_path=tmp_path / "mixed.pdf",
            document_id="document:mixed",
            document_version="v1",
            run_id=result.preflight.run_id,
        )


@pytest.mark.parametrize("whitespace", [" ", " \t\n"])
def test_provider_whitespace_span_preserves_raw_geometry_outside_line(
    tmp_path: Path, whitespace: str
) -> None:
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact

    result = _mixed_provider_text_result(tmp_path)
    meta = json.loads(result.marker_meta_json)
    item = meta["ragi_provider_text"][0]["lines"][0]
    whitespace_span = dict(item["spans"][0])
    # Marker expands a zero-area pdftext separator to a positive-area box.
    # Its box can extend beyond the parent line, while still inside the page.
    whitespace_span.update(text=whitespace, polygon={"bbox": [40, 20, 41, 21]})
    item["spans"].append(whitespace_span)
    result = replace(result, marker_meta_json=json.dumps(meta).encode())
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    assert out.reconstruction.publication_eligible
    text = [e for e in out.document_ir.elements if e.page_index == 1]
    assert len(text) == 1 and text[0].text == "Source divider"
    assert out.artifact_payloads["marker-meta-json"] == result.marker_meta_json
    assert json.loads(out.artifact_payloads["marker-meta-json"])["ragi_provider_text"][0][
        "lines"
    ][0]["spans"][1] == whitespace_span
    archive = json.loads(out.artifact_payloads["marker-native-json"])
    assert archive["original_native_sha256"] == hashlib.sha256(result.native_json).hexdigest()
    assert archive["native_document"]["children"][1] == json.loads(result.native_json)["children"][1]
    baseline = adapt_marker_result(
        _mixed_provider_text_result(tmp_path),
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    # The existing archive replaces embedded base64 images by asset references;
    # that unchanged transformation must be identical with or without separators.
    assert out.artifact_payloads["marker-native-json"] == baseline.artifact_payloads[
        "marker-native-json"
    ]
    validate_marker_native_artifact(out.document_ir, out.reconstruction, out.artifact_payloads)


@pytest.mark.parametrize(
    "damage",
    [
        "whitespace_outside_page",
        "visible_outside_line",
        "mixed_outside_line",
        "wrong_span_type",
        "non_string_text",
        "empty_box",
        "nonfinite_box",
        "malformed_box",
        "whitespace_only_page",
    ],
)
def test_provider_span_exception_does_not_accept_unusable_text_or_geometry(
    tmp_path: Path, damage: str
) -> None:
    result = _mixed_provider_text_result(tmp_path)
    meta = json.loads(result.marker_meta_json)
    item = meta["ragi_provider_text"][0]["lines"][0]
    span = dict(item["spans"][0])
    span.update(text=" ", polygon={"bbox": [40, 20, 41, 21]})
    item["spans"].append(span)
    if damage == "whitespace_outside_page":
        span["polygon"] = {"bbox": [100, 20, 101, 21]}
    elif damage == "visible_outside_line":
        span["text"] = "A"
    elif damage == "mixed_outside_line":
        span["text"] = " \tA "
    elif damage == "wrong_span_type":
        span["block_type"] = "1"
    elif damage == "non_string_text":
        span["text"] = None
    elif damage == "empty_box":
        span["polygon"] = {"bbox": [40, 20, 40, 21]}
    elif damage == "nonfinite_box":
        span["polygon"] = {"bbox": [40, 20, float("inf"), 21]}
    elif damage == "malformed_box":
        span["polygon"] = {"bbox": [40, 20, 41]}
    else:
        item["spans"][0]["text"] = " "
    result = replace(result, marker_meta_json=json.dumps(meta).encode())
    with pytest.raises(ValueError):
        adapt_marker_result(
            result,
            source_path=tmp_path / "mixed.pdf",
            document_id="document:mixed",
            document_version="v1",
            run_id=result.preflight.run_id,
        )


def test_native_picture_group_has_explicit_caption_and_conditional_parser_identity(tmp_path):
    native = json.loads(_native_document(_png_bytes()))
    ordinary_source = tmp_path / "ordinary.pdf"
    ordinary = adapt_marker_result(
        _contained_result(json.dumps(native).encode(), source_path=ordinary_source),
        source_path=ordinary_source,
        document_id="document:picture-group",
        document_version="v1",
        run_id="run:marker-adapter-test",
    )
    group = native["children"][0]["children"][1]
    group["block_type"] = "PictureGroup"
    # The native block type, rather than a guessed ID spelling, selects the policy.
    group["id"] = "/page/0/NativeGroup/1"
    picture = group["children"][0]
    picture["block_type"] = "Picture"
    old_id = picture["id"]
    picture["id"] = "/page/0/Picture/2"
    picture["images"] = {picture["id"]: picture["images"][old_id]}
    group["html"] = group["html"].replace(old_id, picture["id"])
    source = tmp_path / "picture.pdf"
    output = adapt_marker_result(
        _contained_result(json.dumps(native).encode(), source_path=source),
        source_path=source,
        document_id="document:picture-group",
        document_version="v1",
        run_id="run:marker-adapter-test",
    )
    figure = next(e for e in output.document_ir.elements if e.element_type.value == "figure")
    caption = next(e for e in output.document_ir.elements if e.element_type.value == "caption")
    assert any(
        e.from_element_id == caption.element_id
        and e.to_element_id == figure.element_id
        and e.relation == "caption_of"
        for e in output.document_ir.reading_order
    )
    assert (
        json.loads(output.artifact_payloads["observation-00000000"])["parser_specification_hash"]
        != json.loads(ordinary.artifact_payloads["observation-00000000"])[
            "parser_specification_hash"
        ]
    )
    retained = json.loads(output.artifact_payloads["marker-native-json"])["native_document"][
        "children"
    ][0]["children"][1]
    assert retained["id"] == group["id"]
    assert retained["block_type"] == "PictureGroup"
    assert retained["children"][0]["block_type"] == "Picture"
    assert output.reconstruction.publication_eligible


def _reviewed_visual_result(tmp_path):
    from super_rag.ingestion.marker_visual_review import ReviewedMarkerVisualPage

    result = _mixed_source_observation_result(tmp_path)
    native = json.loads(result.native_json)
    image_id = "/page/1/Picture/0"
    native["children"][1]["children"] = [
        {
            "id": image_id,
            "block_type": "Picture",
            "bbox": [0, 0, 100, 100],
            "html": "<img src='picture'>",
            "children": [],
            "images": {image_id: base64.b64encode(_png_bytes()).decode()},
        }
    ]
    meta = json.loads(result.marker_meta_json)
    observation = meta["ragi_page_observations"][0]
    observation.update(all_white=False, recovery="unresolved", rgb_sha256="a" * 64)
    result = replace(
        result, native_json=json.dumps(native).encode(), marker_meta_json=json.dumps(meta).encode()
    )
    review = ReviewedMarkerVisualPage(
        source_sha256=result.source_sha256,
        original_native_sha256=hashlib.sha256(result.native_json).hexdigest(),
        marker_meta_sha256=hashlib.sha256(result.marker_meta_json).hexdigest(),
        driver_sha256=result.driver_sha256,
        page_index=1,
        source_page_bbox=[0, 0, 100, 100],
        render={k: observation[k] for k in ("render_scale", "width", "height", "rgb_sha256")},
        located_images={image_id: hashlib.sha256(_png_bytes()).hexdigest()},
        reviewer_reference="independent-agent:fixture-reviewer",
        reviewed_at="2026-10-16T20:00:00Z",
        review_basis="Exact source render and retained image inspected.",
        source_observation="An unlabeled illustration; no visible text. Retain the image without prose.",
    )
    return result, review


def test_explicit_visual_review_preserves_image_without_inventing_text(tmp_path):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact

    result, review = _reviewed_visual_result(tmp_path)
    arguments = dict(
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    unreviewed = adapt_marker_result(result, **arguments)
    assert not unreviewed.reconstruction.publication_eligible
    out = adapt_marker_result(result, visual_page_reviews=(review,), **arguments)
    assert out.reconstruction.publication_eligible
    assert out.reconstruction.included_page_indexes == [0, 1]
    assert not out.reconstruction.excluded_page_indexes
    assert out.reconstruction.coverage_status.value == "complete"
    image_elements = [e for e in out.document_ir.elements if e.page_index == 1]
    assert len(image_elements) == 1 and image_elements[0].element_type.value == "figure"
    assert image_elements[0].text == (
        "Picture on page 2\nSource image: sha256:" + hashlib.sha256(_png_bytes()).hexdigest()
    )
    assert out.reconstruction.prohibited_claim_scopes == [
        "textual or quantitative claims inferred solely from reviewed visual-only pages"
    ]
    assert out.reconstruction.minimum_extraction_assurance.value == "single_route"
    assert any("visual-only" in w for w in out.document_ir.warnings)
    assert (
        json.loads(out.artifact_payloads["component-registry"])["schema_version"]
        == "super-rag-marker-component-registry.v6"
    )
    validate_marker_native_artifact(out.document_ir, out.reconstruction, out.artifact_payloads)
    store = DocumentLibraryStore(tmp_path / "reviewed-library")
    store.initialize()
    snapshot = store.publish_document(
        document_ir=out.document_ir,
        projection=out.projection,
        reconstruction=out.reconstruction,
        artifact_payloads=out.artifact_payloads,
        original_name="visual.pdf",
        ingested_at="2026-10-16T20:00:00Z",
    )
    path = store.root / snapshot.documents[0].artifact_directory / "marker-visual-page-reviews.json"
    assert path.read_bytes() == out.artifact_payloads["marker-visual-page-reviews"]
    store.archive_original(
        tmp_path / "mixed.pdf",
        raw_digest=out.document_ir.raw_file_hash.digest,
        receipt_id="fixture:visual",
        duplicate=False,
    )
    from super_rag.library.migration import _load_retained_document_ir

    assert _load_retained_document_ir(store, snapshot.documents[0]) == out.document_ir
    path.unlink()
    with pytest.raises(ValueError, match="visual"):
        _load_retained_document_ir(store, snapshot.documents[0])


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "changed",
        "dropped_member",
        "old_registry",
        "old_registry_missing_meta",
        "no_native",
        "direct_hash_dropped",
    ],
)
def test_visual_review_publication_refuses_missing_or_changed_proof(tmp_path, damage):
    from super_rag.corpus.canonical import CANONICAL_JSON_VERSION
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact

    result, review = _reviewed_visual_result(tmp_path)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
        visual_page_reviews=(review,),
    )
    payloads = dict(out.artifact_payloads)
    reconstruction = out.reconstruction
    if damage == "no_native":
        del payloads["marker-native-json"]
        reconstruction = reconstruction.model_copy(update={"marker_native_artifact_hash": None})
    elif damage == "direct_hash_dropped":
        reconstruction = reconstruction.model_copy(update={"marker_visual_page_reviews_hash": None})
    elif damage == "missing":
        del payloads["marker-visual-page-reviews"]
    elif damage == "changed":
        payloads["marker-visual-page-reviews"] += b" "
    elif damage == "dropped_member":
        value = json.loads(payloads["marker-visual-page-reviews"])
        value["reviews"] = []
        payloads["marker-visual-page-reviews"] = canonical_json_bytes(value)
    else:
        registry = json.loads(payloads["component-registry"])
        registry["schema_version"] = (
            "super-rag-marker-component-registry.v4"
            if damage == "old_registry_missing_meta"
            else "super-rag-marker-component-registry.v5"
        )
        if damage == "old_registry_missing_meta":
            del payloads["marker-meta-json"]
            del payloads["marker-runtime-provenance"]
        registry["marker"].pop("visual_page_reviews_sha256")
        payloads["component-registry"] = canonical_json_bytes(registry)
        reconstruction = reconstruction.model_copy(
            update={
                "component_registry_hash": hash_content(
                    payloads["component-registry"],
                    domain=HashDomain.canonical_json,
                    canonicalization_version=CANONICAL_JSON_VERSION,
                )
            }
        )
        del payloads["marker-visual-page-reviews"]
    with pytest.raises(ValueError, match="visual"):
        validate_marker_native_artifact(out.document_ir, reconstruction, payloads)


@pytest.mark.parametrize("damage", ["invented_text", "assurance_upgrade", "claim_scope"])
def test_visual_review_cannot_authorize_prose_assurance_or_factual_scope(tmp_path, damage):
    from super_rag.ingestion.contracts import ExtractionAssurance
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact

    result, review = _reviewed_visual_result(tmp_path)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
        visual_page_reviews=(review,),
    )
    ir, reconstruction = out.document_ir, out.reconstruction
    if damage == "claim_scope":
        reconstruction = reconstruction.model_copy(update={"prohibited_claim_scopes": []})
    else:
        changes = (
            {"text": "Invented source prose"}
            if damage == "invented_text"
            else {"extraction_assurance": ExtractionAssurance.human_reviewed}
        )
        ir = ir.model_copy(
            update={
                "elements": [
                    e.model_copy(update=changes) if e.page_index == 1 else e for e in ir.elements
                ]
            }
        )
    with pytest.raises(ValueError, match="visual"):
        validate_marker_native_artifact(ir, reconstruction, out.artifact_payloads)


def test_retained_visual_review_cannot_be_downgraded_to_skip_proof(tmp_path):
    from super_rag.corpus.canonical import CANONICAL_JSON_VERSION
    from super_rag.library.migration import _load_retained_document_ir

    result, review = _reviewed_visual_result(tmp_path)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
        visual_page_reviews=(review,),
    )
    store = DocumentLibraryStore(tmp_path / "library")
    store.initialize()
    snapshot = store.publish_document(
        document_ir=out.document_ir,
        projection=out.projection,
        reconstruction=out.reconstruction,
        artifact_payloads=out.artifact_payloads,
        original_name="visual.pdf",
        ingested_at="2026-10-16T20:00:00Z",
    )
    store.archive_original(
        tmp_path / "mixed.pdf",
        raw_digest=out.document_ir.raw_file_hash.digest,
        receipt_id="fixture:visual",
        duplicate=False,
    )
    directory = store.root / snapshot.documents[0].artifact_directory
    registry = json.loads((directory / "component-registry.json").read_bytes())
    registry["schema_version"] = "super-rag-marker-component-registry.v5"
    registry["marker"].pop("visual_page_reviews_sha256")
    registry_payload = canonical_json_bytes(registry)
    (directory / "component-registry.json").write_bytes(registry_payload)
    reconstruction = out.reconstruction.model_copy(
        update={
            "component_registry_hash": hash_content(
                registry_payload,
                domain=HashDomain.canonical_json,
                canonicalization_version=CANONICAL_JSON_VERSION,
            )
        }
    )
    (directory / "reconstruction.json").write_bytes(reconstruction_json_bytes(reconstruction))
    (directory / "marker-visual-page-reviews.json").unlink()
    with pytest.raises(ValueError, match="visual"):
        _load_retained_document_ir(store, snapshot.documents[0])


def test_ambiguous_caption_group_retains_words_without_wrong_target(tmp_path):
    payload = json.loads(_native_document(_png_bytes()))
    group = payload["children"][0]["children"][1]
    group["bbox"] = [10, 25, 91, 58]
    group["children"].append(
        {
            "id": "/page/0/Caption/6",
            "block_type": "Caption",
            "bbox": [10, 55, 90, 58],
            "html": "<p>Table 8.3 Separate table caption</p>",
            "children": [],
            "images": {},
        }
    )
    source = tmp_path / "source.pdf"
    result = _contained_result(json.dumps(payload).encode(), source_path=source)
    out = adapt_marker_result(
        result,
        source_path=source,
        document_id="document:ambiguous",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    assert out.reconstruction.publication_eligible
    assert (
        "caption targets from ambiguous Marker groups" in out.reconstruction.prohibited_claim_scopes
    )
    assert any("ambiguous" in w for w in out.document_ir.warnings)
    for block_id, words in [
        ("/page/0/Caption/3", "Regional methane emissions"),
        ("/page/0/Caption/6", "Table 8.3 Separate table caption"),
    ]:
        element = next(
            e for e in out.document_ir.elements if e.element_id == "marker:0:" + block_id
        )
        assert element.element_type.value == "paragraph"
        assert element.text == "Caption: " + words
        assert not any(
            edge.from_element_id == element.element_id and edge.relation == "caption_of"
            for edge in out.document_ir.reading_order
        )
    manifest = json.loads(out.artifact_payloads["marker-figure-manifest"])
    assert all(f["caption_element_id"] is None for f in manifest["figures"].values())
    source_map = json.loads(out.artifact_payloads["marker-source-map"])
    assert source_map["pages"][0]["ambiguous_figure_groups"][0]["caption_block_ids"] == [
        "/page/0/Caption/3",
        "/page/0/Caption/6",
    ]
    assert (
        "caption_group_policy" in json.loads(out.artifact_payloads["component-registry"])["marker"]
    )


def test_empty_native_table_caption_preserves_sibling_words_without_alias(tmp_path):
    payload = json.loads(_native_table_group())
    children = payload["children"][0]["children"]
    group = children[2]
    group["children"][0]["html"] = ""
    children.insert(
        2,
        {
            "id": "/page/0/SectionHeader/8",
            "block_type": "SectionHeader",
            "bbox": [5, 55, 95, 60],
            "html": "<h3>Table 7.1 Example policies</h3>",
            "children": [],
            "images": {},
        },
    )
    source = tmp_path / "source.pdf"
    result = _contained_result(json.dumps(payload).encode(), source_path=source)
    out = adapt_marker_result(
        result,
        source_path=source,
        document_id="document:empty-caption",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    assert out.reconstruction.publication_eligible
    assert any(
        e.element_id == "marker:0:/page/0/SectionHeader/8"
        and e.text == "Table 7.1 Example policies"
        and e.element_type.value == "paragraph"
        for e in out.document_ir.elements
    )
    assert not any(e.element_id == "marker:0:/page/0/Caption/6" for e in out.document_ir.elements)
    assert not any(
        e.from_element_id == "marker:0:/page/0/Caption/6" for e in out.document_ir.reading_order
    )
    assert not out.document_ir.tables
    assert any("empty table caption" in w for w in out.document_ir.warnings)
    archive = json.loads(out.artifact_payloads["marker-native-json"])
    assert archive["native_document"]["children"][0]["children"][3]["children"][0]["html"] == ""


@pytest.mark.parametrize("malformed_table", [False, True])
def test_flattened_native_list_preserves_group_text_without_factual_item_bindings(
    tmp_path, malformed_table
):
    payload = json.loads(_native_document(_png_bytes()))
    if malformed_table:
        table = next(
            block for block in payload["children"][0]["children"] if block["block_type"] == "Table"
        )
        table["html"] = (
            "<table><tr><th>Region</th><th>Sector</th></tr><tr><td>North</td></tr></table>"
        )
    html = "<ol><li>41. First source</li><li>Second source without a label</li></ol>"
    payload["children"][0]["children"].append(
        {
            "id": "/page/0/ListGroup/9",
            "block_type": "ListGroup",
            "bbox": [5, 82, 95, 95],
            "html": html,
            "children": [],
            "images": None,
        }
    )
    source = tmp_path / "source.pdf"
    result = _contained_result(json.dumps(payload).encode(), source_path=source)
    out = adapt_marker_result(
        result,
        source_path=source,
        document_id="document:flat-list",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    element = next(
        e for e in out.document_ir.elements if e.element_id == "marker:0:/page/0/ListGroup/9"
    )
    assert element.text == "41. First source\nSecond source without a label"
    assert element.element_type.value == "paragraph"
    assert element.requires_review
    assert not any(e.element_type.value == "list_item" for e in out.document_ir.elements)
    assert any("flattened Marker list" in w for w in out.document_ir.warnings)
    table_warnings = [
        warning
        for warning in out.document_ir.warnings
        if "table block(s) with inconsistent row/cell boundaries" in warning
    ]
    if malformed_table:
        assert len(table_warnings) == 1
        assert table_warnings[0].startswith("1 table block(s)")
    else:
        assert table_warnings == []
    assert (
        "item identities, item geometry or numbered-reference targets inferred from flattened Marker lists"
        in out.reconstruction.prohibited_claim_scopes
    )
    registry = json.loads(out.artifact_payloads["component-registry"])
    provenance = json.loads(out.artifact_payloads["marker-runtime-provenance"])
    for record in (registry["marker"], provenance):
        assert record["flattened_list_group_policy"] == (
            "retained-html-text-without-item-bindings.v1"
        )
    source_map = json.loads(out.artifact_payloads["marker-source-map"])
    assert source_map["pages"][0]["list_groups"] == []
    archive = json.loads(out.artifact_payloads["marker-native-json"])
    retained = archive["native_document"]["children"][0]["children"][-1]
    assert retained["id"] == "/page/0/ListGroup/9"
    assert retained["html"] == html
    assert retained["children"] == []
    store = DocumentLibraryStore(tmp_path / "library")
    store.initialize()
    snapshot = store.publish_document(
        document_ir=out.document_ir,
        projection=out.projection,
        reconstruction=out.reconstruction,
        artifact_payloads=out.artifact_payloads,
        original_name="list.pdf",
        ingested_at="2026-10-16T20:00:00Z",
    )
    assert all(element.element_id not in leaf.element_ids for leaf in snapshot.leaves)


def _unlocated_provider_result(tmp_path, *, healthy=True):
    result = _mixed_source_observation_result(tmp_path)
    native = json.loads(result.native_json)
    native["children"][1]["children"] = [
        {
            "id": "/page/1/Picture/0",
            "block_type": "Picture",
            "bbox": [-1, -1, 101, 101],
            "html": "<img src='inert'>",
            "children": [],
            "images": {"/page/1/Picture/0": base64.b64encode(_png_bytes()).decode()},
        }
    ]
    if not healthy:
        native["children"][0]["children"] = []
    meta = json.loads(result.marker_meta_json)
    meta["ragi_page_observations"][0].update(all_white=False, recovery="unresolved")
    if not healthy:
        meta["ragi_page_observations"].append(
            {
                "page_index": 0,
                "render_scale": 2,
                "width": 200,
                "height": 200,
                "rgb_sha256": hashlib.sha256(b"\xff" * (200 * 200 * 3)).hexdigest(),
                "all_white": True,
                "recovery": "source_blank",
            }
        )
    polygon = {"polygon": [[-1, -1], [101, -1], [101, 101], [-1, 101]], "bbox": [-1, -1, 101, 101]}
    line = {
        "page_id": 1,
        "block_type": "1",
        "polygon": polygon,
        "removed": False,
        "ignore_for_output": False,
    }
    span = {**line, "block_type": "2", "text": "A", "text_extraction_method": "pdftext"}
    meta["ragi_rejected_provider_text"] = [
        {
            "source_sha256": result.source_sha256,
            "driver_sha256": result.driver_sha256,
            "page_index": 1,
            "page_bbox": [0, 0, 100, 100],
            "reason": "polygon_outside_source_page",
            "invalid_polygons": [
                {"line_index": 0, "span_index": None},
                {"line_index": 0, "span_index": 0},
            ],
            "lines": [{"line": line, "spans": [span], "chars": [[]]}],
        }
    ]
    return replace(
        result, native_json=json.dumps(native).encode(), marker_meta_json=json.dumps(meta).encode()
    )


@pytest.mark.parametrize("healthy", [False, True])
def test_unlocated_provider_text_is_review_required_without_facts_or_layout(tmp_path, healthy):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from super_rag.library.migration import _load_retained_document_ir

    result = _unlocated_provider_result(tmp_path, healthy=healthy)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:unlocated",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    assert out.reconstruction.publication_eligible
    assert out.reconstruction.coverage_status.value == "approved_partial"
    assert out.reconstruction.excluded_page_indexes == []
    affected = [e for e in out.document_ir.elements if e.page_index == 1]
    assert len(affected) == 2 and all(e.requires_review for e in affected)
    text = next(e for e in affected if e.element_id.startswith("marker-provider-unlocated:"))
    assert text.text == "A" and text.element_type.value == "paragraph"
    assert text.bounding_box is None and text.coordinate_space_id is None
    assert text.geometry_status.value == "unavailable" and text.geometry_reason
    assert text.reading_order_index is None and text.section_path == []
    assert text.extraction_assurance.value == "single_route"
    assert not any(
        edge.from_element_id in {e.element_id for e in affected}
        or edge.to_element_id in {e.element_id for e in affected}
        for edge in out.document_ir.reading_order
    )
    observations = [
        json.loads(v) for k, v in out.artifact_payloads.items() if k.startswith("observation-")
    ]
    observation = next(
        o for o in observations if o["observation_id"] == text.selected_observation_id
    )
    assert observation["confidence"] is None and observation["bounding_box"] is None
    assert len(out.reconstruction.review_record_hashes) == 1
    assert out.reconstruction.quality_metrics.unresolved_disagreement_count == 2
    assert out.artifact_payloads["marker-meta-json"] == result.marker_meta_json
    assert json.loads(out.artifact_payloads["component-registry"])["schema_version"].endswith("v7")
    validate_marker_native_artifact(out.document_ir, out.reconstruction, out.artifact_payloads)
    store = DocumentLibraryStore(tmp_path / "library")
    store.initialize()
    args = dict(
        document_ir=out.document_ir,
        projection=out.projection,
        reconstruction=out.reconstruction,
        artifact_payloads=out.artifact_payloads,
        original_name="unlocated.pdf",
        ingested_at="2026-10-16T23:00:00Z",
    )
    if not healthy:
        with pytest.raises(ValueError, match="at least one non-empty source leaf"):
            store.publish_document(**args)
    else:
        snapshot = store.publish_document(**args)
        assert not any(
            set(leaf.element_ids) & {e.element_id for e in affected} for leaf in snapshot.leaves
        )
        store.archive_original(
            tmp_path / "mixed.pdf",
            raw_digest=out.document_ir.raw_file_hash.digest,
            receipt_id="unlocated-fixture",
            duplicate=False,
        )
        reopened = _load_retained_document_ir(
            DocumentLibraryStore(store.root), snapshot.documents[0]
        )
        assert reopened == out.document_ir
        proof = (
            store.root
            / snapshot.documents[0].artifact_directory
            / "marker-unlocated-provider-text.json"
        )
        assert proof.read_bytes() == out.artifact_payloads["marker-unlocated-provider-text"]
        proof.unlink()
        with pytest.raises(ValueError):
            _load_retained_document_ir(DocumentLibraryStore(store.root), snapshot.documents[0])


@pytest.mark.parametrize(
    "damage",
    [
        "proof",
        "review_hash",
        "text",
        "image_review",
        "scope",
        "downgrade",
        "claims",
        "source_map",
        "observation",
    ],
)
def test_unlocated_provider_publication_proof_refuses_tampering(tmp_path, damage):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact

    result = _unlocated_provider_result(tmp_path)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:unlocated",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    assert "marker-unlocated-provider-text" in out.artifact_payloads
    payloads = dict(out.artifact_payloads)
    ir, reconstruction = out.document_ir, out.reconstruction
    if damage == "proof":
        del payloads["marker-unlocated-provider-text"]
    elif damage == "review_hash":
        reconstruction = reconstruction.model_copy(update={"review_record_hashes": []})
    elif damage in {"text", "image_review", "scope"}:
        changed = []
        for element in ir.elements:
            if (
                damage == "image_review"
                and element.page_index == 1
                and element.element_type.value == "figure"
            ):
                element = element.model_copy(update={"requires_review": False})
            if element.element_id.startswith("marker-provider-unlocated:"):
                if damage == "text":
                    element = element.model_copy(update={"text": "Invented B"})
                if damage == "scope":
                    element = element.model_copy(update={"section_path": ["Invented heading"]})
            changed.append(element)
        ir = ir.model_copy(update={"elements": changed})
    elif damage == "downgrade":
        registry = json.loads(payloads["component-registry"])
        registry["schema_version"] = "super-rag-marker-component-registry.v5"
        registry["marker"].pop("unlocated_provider_text_sha256", None)
        payloads["component-registry"] = canonical_json_bytes(registry)
        reconstruction = reconstruction.model_copy(
            update={
                "component_registry_hash": hash_content(
                    payloads["component-registry"],
                    domain=HashDomain.canonical_json,
                    canonicalization_version="canonical-json.v1",
                )
            }
        )
    elif damage == "claims":
        reconstruction = reconstruction.model_copy(update={"prohibited_claim_scopes": []})
    elif damage == "source_map":
        source_map = json.loads(payloads["marker-source-map"])
        source_map["pages"][1]["blocks"] = []
        payloads["marker-source-map"] = reconstruction_json_bytes(source_map)
    else:
        key = next(
            k
            for k, v in payloads.items()
            if k.startswith("observation-") and b"observation:marker-provider-unlocated:" in v
        )
        observation = json.loads(payloads[key])
        observation["confidence"] = 1.0
        payloads[key] = reconstruction_json_bytes(observation)
    with pytest.raises(ValueError):
        validate_marker_native_artifact(ir, reconstruction, payloads)


def test_unlocated_provider_does_not_replace_readable_native_page_html(tmp_path):
    result = _unlocated_provider_result(tmp_path)
    native = json.loads(result.native_json)
    native["children"][1]["html"] = "<table><tr><td>Genuine native table value</td></tr></table>"
    result = replace(result, native_json=json.dumps(native).encode())
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:unlocated",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    assert "marker-unlocated-provider-text" not in out.artifact_payloads
    assert out.reconstruction.excluded_page_indexes == [1]
    assert not out.reconstruction.publication_eligible


@pytest.mark.parametrize("retained_signal", ["namespace", "registry", "proof", "review_hash"])
def test_unlocated_provider_missing_native_cannot_take_historical_return(tmp_path, retained_signal):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact

    out = adapt_marker_result(
        _unlocated_provider_result(tmp_path),
        source_path=tmp_path / "mixed.pdf",
        document_id="document:unlocated",
        document_version="v1",
        run_id=_unlocated_provider_result(tmp_path).preflight.run_id,
    )
    payloads = dict(out.artifact_payloads)
    del payloads["marker-native-json"]
    reconstruction = out.reconstruction.model_copy(update={"marker_native_artifact_hash": None})
    ir = out.document_ir
    if retained_signal != "namespace":
        ir = ir.model_copy(
            update={
                "elements": [
                    e.model_copy(
                        update={
                            "element_id": "changed:" + e.element_id,
                            "selected_observation_id": None,
                        }
                    )
                    for e in ir.elements
                ]
            }
        )
    if retained_signal not in {"registry", "review_hash"}:
        payloads.pop("component-registry")
    if retained_signal != "proof":
        payloads.pop("marker-unlocated-provider-text")
    if retained_signal != "review_hash":
        reconstruction = reconstruction.model_copy(update={"review_record_hashes": []})
    # The remaining direct signal must still prevent historical acceptance.
    with pytest.raises(ValueError):
        validate_marker_native_artifact(ir, reconstruction, payloads)


@pytest.mark.parametrize("uses_unlocated_proof", [False, True])
def test_marker_preserves_unrelated_historical_review_identities(tmp_path, uses_unlocated_proof):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from super_rag.ingestion.serialization import RECONSTRUCTION_JSON_VERSION

    source = tmp_path / ("mixed.pdf" if uses_unlocated_proof else "source.pdf")
    result = (
        _unlocated_provider_result(tmp_path)
        if uses_unlocated_proof
        else _contained_result(_native_document(_png_bytes()), source_path=source)
    )
    out = adapt_marker_result(
        result,
        source_path=source,
        document_id="document:review-history",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    generic_review = hash_content(
        b'{"historical_review":"approve_partial"}',
        domain=HashDomain.canonical_json,
        canonicalization_version=RECONSTRUCTION_JSON_VERSION,
    )
    reconstruction = out.reconstruction.model_copy(
        update={
            "review_record_hashes": [generic_review, *out.reconstruction.review_record_hashes],
        }
    )
    validate_marker_native_artifact(out.document_ir, reconstruction, out.artifact_payloads)
    assert reconstruction.review_record_hashes[0] == generic_review
    if uses_unlocated_proof:
        assert (
            reconstruction.review_record_hashes[1].canonicalization_version
            == "marker-unlocated-provider-text.v1"
        )


@pytest.mark.parametrize("typed_proof_identity", [False, True])
def test_marker_review_identity_alone_preserves_or_refuses_historical_return(
    tmp_path, typed_proof_identity
):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from super_rag.ingestion.serialization import RECONSTRUCTION_JSON_VERSION

    source = tmp_path / "source.pdf"
    result = _contained_result(_native_document(_png_bytes()), source_path=source)
    out = adapt_marker_result(
        result,
        source_path=source,
        document_id="document:legacy-review-only",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    review_identity = hash_content(
        b"{}",
        domain=HashDomain.canonical_json,
        canonicalization_version=(
            "marker-unlocated-provider-text.v1"
            if typed_proof_identity
            else RECONSTRUCTION_JSON_VERSION
        ),
    )
    reconstruction = out.reconstruction.model_copy(
        update={
            "marker_native_artifact_hash": None,
            "review_record_hashes": [review_identity],
        }
    )
    if typed_proof_identity:
        with pytest.raises(ValueError, match="requires authenticated native evidence"):
            validate_marker_native_artifact(out.document_ir, reconstruction, {})
    else:
        validate_marker_native_artifact(out.document_ir, reconstruction, {})


def test_genuine_unlocated_proof_identity_survives_removed_other_signals(tmp_path):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact

    result = _unlocated_provider_result(tmp_path, healthy=False)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:genuine-review-only",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    removed = {
        e.element_id
        for e in out.document_ir.elements
        if e.element_id.startswith("marker-provider-unlocated:")
    }
    ir = out.document_ir.model_copy(
        update={
            "elements": [e for e in out.document_ir.elements if e.element_id not in removed],
            "pages": [
                page.model_copy(
                    update={"element_ids": [i for i in page.element_ids if i not in removed]}
                )
                for page in out.document_ir.pages
            ],
        }
    )
    reconstruction = out.reconstruction.model_copy(update={"marker_native_artifact_hash": None})
    assert not any(e.element_id.startswith("marker-provider-unlocated:") for e in ir.elements)
    assert reconstruction.review_record_hashes == out.reconstruction.review_record_hashes
    with pytest.raises(ValueError, match="requires authenticated native evidence"):
        validate_marker_native_artifact(ir, reconstruction, {})


@pytest.mark.parametrize(
    "retained_signal",
    [
        "selected_observation",
        "orphan_proof",
        "dangling_proof",
        "registry_v7",
        "registry_declaration",
        "metadata",
    ],
)
def test_unlocated_feature_signals_require_proof_when_reopening(tmp_path, retained_signal):
    from super_rag.ingestion.projection import project_document_ir
    from super_rag.ingestion.serialization import RECONSTRUCTION_JSON_VERSION
    from super_rag.library.migration import _load_retained_document_ir

    result = _unlocated_provider_result(tmp_path)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:retained-signal",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    store = DocumentLibraryStore(tmp_path / "retained-signal-library")
    store.initialize()
    snapshot = store.publish_document(
        document_ir=out.document_ir,
        projection=out.projection,
        reconstruction=out.reconstruction,
        artifact_payloads=out.artifact_payloads,
        original_name="mixed.pdf",
        ingested_at="2026-10-16T23:00:00Z",
    )
    store.archive_original(
        tmp_path / "mixed.pdf",
        raw_digest=out.document_ir.raw_file_hash.digest,
        receipt_id="retained-signal-fixture",
        duplicate=False,
    )
    rename = {
        e.element_id: "renamed-provider-element"
        for e in out.document_ir.elements
        if e.element_id.startswith("marker-provider-unlocated:")
    }
    ir = out.document_ir.model_copy(
        update={
            "elements": [
                e.model_copy(
                    update={
                        "element_id": rename.get(e.element_id, e.element_id),
                        "selected_observation_id": (
                            None
                            if retained_signal != "selected_observation" and e.element_id in rename
                            else e.selected_observation_id
                        ),
                    }
                )
                for e in out.document_ir.elements
            ],
            "pages": [
                p.model_copy(update={"element_ids": [rename.get(i, i) for i in p.element_ids]})
                for p in out.document_ir.pages
            ],
        }
    )
    projection = project_document_ir(ir)

    def identity(payload):
        return hash_content(
            payload,
            domain=HashDomain.canonical_json,
            canonicalization_version=RECONSTRUCTION_JSON_VERSION,
        )

    registry = json.loads(out.artifact_payloads["component-registry"])
    registry["schema_version"] = (
        "super-rag-marker-component-registry.v7"
        if retained_signal == "registry_v7"
        else "super-rag-marker-component-registry.v4"
    )
    if retained_signal != "registry_declaration":
        registry["marker"].pop("unlocated_provider_text_sha256")
        registry["marker"].pop("unlocated_provider_text_policy")
    registry_payload = reconstruction_json_bytes(registry)
    reconstruction = out.reconstruction.model_copy(
        update={
            "document_ir_hash": projection.record.document_ir_hash,
            "projection_hashes": [
                identity(reconstruction_json_bytes(projection.record)),
                projection.record.markdown_hash,
            ],
            "marker_native_artifact_hash": None,
            "review_record_hashes": [],
            "component_registry_hash": identity(registry_payload),
        }
    )
    directory = store.root / snapshot.documents[0].artifact_directory
    for name, payload in {
        "document-ir.json": reconstruction_json_bytes(ir),
        "reconstruction.json": reconstruction_json_bytes(reconstruction),
        "projection.json": reconstruction_json_bytes(projection.record),
        "document.md": projection.markdown.encode(),
        "component-registry.json": registry_payload,
    }.items():
        (directory / name).write_bytes(payload)
    (directory / "marker-native-json.json").unlink()
    if retained_signal != "metadata":
        (directory / "marker-meta-json.json").unlink()
    proof = directory / "marker-unlocated-provider-text.json"
    if retained_signal != "orphan_proof":
        proof.unlink()
    if retained_signal == "dangling_proof":
        proof.symlink_to(directory / "missing-proof.json")
    with pytest.raises((ValueError, OSError)):
        _load_retained_document_ir(DocumentLibraryStore(store.root), snapshot.documents[0])


@pytest.mark.parametrize(
    "case", ["same_included_page", "different_pages", "boolean_index", "excluded_page"]
)
def test_unlocated_metadata_signal_requires_same_strict_included_page(tmp_path, case):
    from super_rag.ingestion.marker_artifacts import marker_unlocated_provider_signal

    source = tmp_path / "source.pdf"
    result = _contained_result(_native_document(_png_bytes()), source_path=source)
    out = adapt_marker_result(
        result,
        source_path=source,
        document_id="document:metadata-signal",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    rejected_index = False if case == "boolean_index" else 0
    observed_index = 1 if case == "different_pages" else 0
    reconstruction = out.reconstruction
    if case == "excluded_page":
        reconstruction = reconstruction.model_copy(update={"included_page_indexes": []})
    payload = json.dumps(
        {
            "ragi_rejected_provider_text": [{"page_index": rejected_index}],
            "ragi_page_observations": [{"page_index": observed_index, "recovery": "unresolved"}],
        }
    ).encode()
    assert marker_unlocated_provider_signal(
        out.document_ir, reconstruction, metadata_payload=payload
    ) is (case == "same_included_page")


def test_table_navigation_anchor_reaches_native_archive_without_new_reference_or_text(tmp_path):
    native = json.loads(_native_table_group())
    group = next(n for n in native["children"][0]["children"] if n["block_type"] == "TableGroup")
    table = next(n for n in group["children"] if n["block_type"] == "Table")
    reference = {
        "id": "/page/0/Reference/1246",
        "block_type": "Reference",
        "bbox": list(table["bbox"]),
        "html": '<span id="page-6-0"></span>',
        "children": None,
        "images": {},
    }
    table["children"] = [reference]
    table["html"] = "<content-ref src='/page/0/Reference/1246'></content-ref>" + table["html"]
    source = tmp_path / "source.pdf"
    result = _contained_result(json.dumps(native).encode(), source_path=source)
    out = adapt_marker_result(
        result,
        source_path=source,
        document_id="document:table-anchor",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    canonical = next(e for e in out.document_ir.elements if e.element_type.value == "table")
    assert canonical.text == "Region | Sector\nNorth | Waste"
    assert not any(
        "Reference/1246" in e.element_id or "page-6-0" in (e.text or "")
        for e in out.document_ir.elements
    )
    assert not any(
        "Reference/1246" in edge.from_element_id or "Reference/1246" in edge.to_element_id
        for edge in out.document_ir.reading_order
    )
    assert any(
        edge.to_element_id == canonical.element_id and edge.relation == "caption_of"
        for edge in out.document_ir.reading_order
    )
    source_map = json.loads(out.artifact_payloads["marker-source-map"])
    retained = next(b for b in source_map["pages"][0]["blocks"] if b["block_id"] == table["id"])
    assert retained["nested_source_block_ids"] == [reference["id"]]
    assert retained["nested_source_bboxes"] == [
        {
            "x0": str(table["bbox"][0]),
            "y0": str(table["bbox"][1]),
            "x1": str(table["bbox"][2]),
            "y1": str(table["bbox"][3]),
        }
    ]
    archived = json.loads(out.artifact_payloads["marker-native-json"])["native_document"]
    archived_group = next(
        n for n in archived["children"][0]["children"] if n["block_type"] == "TableGroup"
    )
    assert next(n for n in archived_group["children"] if n["block_type"] == "Table") == table


def test_toc_anchor_preserves_plaintext_role_without_reference_lookup_alias(tmp_path):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from super_rag.retrieval.contracts import canonical_digest
    from super_rag.retrieval.internal_reference_store import project_internal_reference_base

    native = json.loads(_native_document(_png_bytes()))
    reference = {
        "id": "/page/0/Reference/99", "block_type": "Reference",
        "bbox": [5, 60, 95, 90], "html": '<span id="page-0-0"></span>',
        "children": None, "images": {},
    }
    toc = {
        "id": "/page/0/TableOfContents/98", "block_type": "TableOfContents",
        "bbox": [5, 60, 95, 90], "children": [reference], "images": None,
        "html": "<content-ref src='/page/0/Reference/99'></content-ref>"
        "<table><tr><td>1. Introduction</td><td>2</td></tr></table>",
    }
    native["children"][0]["children"].append(toc)
    result = _contained_result(json.dumps(native).encode(), source_path=tmp_path / "toc.pdf")
    out = adapt_marker_result(
        result, source_path=tmp_path / "toc.pdf", document_id="document:toc",
        document_version="v1", run_id=result.preflight.run_id,
    )
    ident = "marker:0:/page/0/TableOfContents/98"
    element = next(e for e in out.document_ir.elements if e.element_id == ident)
    assert element.element_type.value == "paragraph" and element.text == "1. Introduction | 2"
    assert element.parent_element_id is None and not element.child_element_ids
    assert not any(t.element_id == ident for t in out.document_ir.tables)
    assert not any("Reference/99" in e.element_id for e in out.document_ir.elements)
    assert json.loads(out.artifact_payloads["marker-native-json"])["native_document"][
        "children"
    ][0]["children"][-1] == toc
    validate_marker_native_artifact(out.document_ir, out.reconstruction, out.artifact_payloads)
    refs = project_internal_reference_base(
        document_ir=out.document_ir, generation_id="generation:toc-test",
        source_leaf_ids_by_element={e.element_id: ("leaf:" + e.element_id,)
                                   for e in out.document_ir.elements},
        representation_ids_by_element={e.element_id: ("rep:" + e.element_id,)
                                       for e in out.document_ir.elements},
        parser_component_id="toc-test", parser_artifact_digest=canonical_digest({"toc": 1}),
    )
    assert not any("Reference/99" in str(a.model_dump()) for a in refs.anchors)
    assert not any("Reference/99" in str(o.model_dump()) for o in refs.native_observations)


def test_ambiguous_table_captions_remain_paragraphs_without_named_reference_targets(tmp_path):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from super_rag.retrieval.contracts import canonical_digest
    from super_rag.retrieval.internal_reference_store import project_internal_reference_base

    payload = json.loads(_native_table_group())
    blocks = payload["children"][0]["children"]
    group = next(b for b in blocks if b["block_type"] == "TableGroup")
    group["children"][0]["html"] = "<p>Table 4. First table caption</p>"
    group["bbox"] = [5, 55, 95, 95]
    group["children"].append({
        "id": "/page/0/Caption/80", "block_type": "Caption", "bbox": [5, 83, 95, 86],
        "html": "<p>Table 5. Separate table caption</p>", "children": None, "images": {},
    })
    group["html"] = "".join(
        f"<content-ref src='{child['id']}'></content-ref>" for child in group["children"]
    )
    following = {
        "id": "/page/0/Table/81", "block_type": "Table", "bbox": [5, 87, 95, 95],
        "html": "<table><tr><th>Proxy</th><th>Value</th></tr>"
                "<tr><td>Mean</td><td>1</td></tr></table>",
        "children": [], "images": None,
    }
    blocks.append(following)
    result = _contained_result(json.dumps(payload).encode(), source_path=tmp_path / "tables.pdf")
    out = adapt_marker_result(
        result, source_path=tmp_path / "tables.pdf", document_id="document:ambiguous-tables",
        document_version="v1", run_id=result.preflight.run_id,
    )
    assert out.reconstruction.publication_eligible
    caption_ids = {"marker:0:" + c["id"] for c in group["children"] if c["block_type"] == "Caption"}
    elements = {e.element_id: e for e in out.document_ir.elements}
    assert all(elements[i].element_type.value == "paragraph" for i in caption_ids)
    assert {elements[i].text for i in caption_ids} == {
        "Caption: Table 4. First table caption", "Caption: Table 5. Separate table caption",
    }
    assert not any(e.relation == "caption_of" and e.from_element_id in caption_ids
                   for e in out.document_ir.reading_order)
    assert elements["marker:0:" + following["id"]].element_type.value == "table"
    assert "caption targets from ambiguous Marker groups" in out.reconstruction.prohibited_claim_scopes
    source_map = json.loads(out.artifact_payloads["marker-source-map"])
    assert source_map["pages"][0]["ambiguous_table_groups"][0]["caption_block_ids"] == [
        group["children"][0]["id"], group["children"][2]["id"],
    ]
    assert source_map["pages"][0]["table_groups"] == []
    for key in ["component-registry", "marker-runtime-provenance"]:
        evidence = json.loads(out.artifact_payloads[key])
        assert evidence.get("marker", evidence)["caption_group_policy"]["ambiguous_groups"] == (
            "retained-without-target-or-adjacency.v1"
        )
    validate_marker_native_artifact(out.document_ir, out.reconstruction, out.artifact_payloads)
    refs = project_internal_reference_base(
        document_ir=out.document_ir, generation_id="generation:ambiguous-tables",
        source_leaf_ids_by_element={i: ("leaf:" + i,) for i in elements},
        representation_ids_by_element={i: ("rep:" + i,) for i in elements},
        parser_component_id="ambiguous-tables", parser_artifact_digest=canonical_digest({"v": 1}),
    )
    assert not any(
        caption_ids.intersection(a.target_element_ids)
        for a in refs.anchors if a.target_kind.value in {"table", "figure"}
    )
    assert not any("Table 4" in str(a.model_dump()) or "Table 5" in str(a.model_dump())
                   for a in refs.anchors)
    assert out.artifact_payloads["marker-meta-json"] == result.marker_meta_json
    archive = json.loads(out.artifact_payloads["marker-native-json"])
    assert archive["original_native_sha256"] == hashlib.sha256(result.native_json).hexdigest()
    archived_blocks = archive["native_document"]["children"][0]["children"]
    assert next(b for b in archived_blocks if b["id"] == group["id"]) == group
    assert next(b for b in archived_blocks if b["id"] == following["id"]) == following


@pytest.mark.parametrize("local_table_ocr", [False, True])
def test_captionless_table_group_is_review_required_without_factual_cells_or_named_targets(
    tmp_path, local_table_ocr
):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from super_rag.retrieval.contracts import canonical_digest
    from super_rag.retrieval.internal_reference_store import project_internal_reference_base

    payload = json.loads(_native_table_group())
    blocks = payload["children"][0]["children"]
    group = next(b for b in blocks if b["block_type"] == "TableGroup")
    caption = group["children"].pop(0)
    blocks.insert(blocks.index(group), caption)
    group["bbox"] = [5, 60, 95, 95]
    group["children"].append({
        "id": "/page/0/Footnote/80", "block_type": "Footnote", "bbox": [5, 85, 95, 95],
        "html": "<p>* Literal source note.</p>", "children": None, "images": {},
    })
    group["html"] = "".join(
        f"<content-ref src='{c['id']}'></content-ref>" for c in group["children"]
    )
    result = _contained_result(json.dumps(payload).encode(), source_path=tmp_path / "table.pdf")
    if local_table_ocr:
        policy = canonical_json_bytes({
            "schema_version": "ragi-marker-local-ocr.v2", "table_recognition": "local_ocr",
            "cache_pdftext_pages": False, "files": {},
        })
        result = replace(
            result, ocr_policy_payload=policy,
            ocr_policy_sha256=hashlib.sha256(policy).hexdigest(),
            table_recognition="local_ocr", cache_pdftext_pages=False,
        )
    out = adapt_marker_result(
        result, source_path=tmp_path / "table.pdf", document_id="document:captionless-table",
        document_version="v1", run_id=result.preflight.run_id,
    )
    elements = {e.element_id: e for e in out.document_ir.elements}
    table_id = "marker:0:" + group["children"][0]["id"]
    table = elements[table_id]
    assert table.requires_review and not table.child_element_ids
    assert table.text == "Region | Sector\nNorth | Waste"
    assert not any(t.element_id == table_id for t in out.document_ir.tables)
    assert not any(e.parent_element_id == table_id for e in elements.values())
    assert elements["marker:0:" + caption["id"]].text == "Caption: Table 7.1 Example policies"
    assert elements["marker:0:/page/0/Footnote/80"].text == "Footnote: * Literal source note."
    assert not any(edge.relation in {"caption_of", "footnote_of"} and edge.to_element_id == table_id
                   for edge in out.document_ir.reading_order)
    assert out.reconstruction.coverage_status.value == "approved_partial"
    assert "factual or named-reference claims from captionless Marker table groups" in (
        out.reconstruction.prohibited_claim_scopes
    )
    assert not any("inconsistent row/cell" in w for w in out.document_ir.warnings)
    source_map = json.loads(out.artifact_payloads["marker-source-map"])
    source_table = next(b for b in source_map["pages"][0]["blocks"]
                        if b["block_id"] == group["children"][0]["id"])
    assert source_table["table_structure_supported"] is True and source_table["requires_review"]
    for key in ["component-registry", "marker-runtime-provenance"]:
        evidence = json.loads(out.artifact_payloads[key])
        assert evidence.get("marker", evidence)["caption_group_policy"]["captionless_tables"] == (
            "native-footnote-group-review-required.v1"
        )
    validate_marker_native_artifact(out.document_ir, out.reconstruction, out.artifact_payloads)
    refs = project_internal_reference_base(
        document_ir=out.document_ir, generation_id="generation:captionless-table",
        source_leaf_ids_by_element={i: ("leaf:" + i,) for i in elements},
        representation_ids_by_element={i: ("rep:" + i,) for i in elements},
        parser_component_id="captionless-table", parser_artifact_digest=canonical_digest({"v": 1}),
    )
    assert not any(table_id in a.target_element_ids for a in refs.anchors)
    assert not any("Table 7.1" in str(a.model_dump()) for a in refs.anchors)
    archive = json.loads(out.artifact_payloads["marker-native-json"])
    archived_blocks = archive["native_document"]["children"][0]["children"]
    assert next(b for b in archived_blocks if b["id"] == group["id"]) == group
    assert out.artifact_payloads["marker-meta-json"] == result.marker_meta_json


@pytest.mark.parametrize("keep_native_and_proof", [False, True])
def test_visual_signals_refuse_dropped_both_identities_at_publication(tmp_path, keep_native_and_proof):
    result, review = _reviewed_visual_result(tmp_path)
    out = adapt_marker_result(
        result, source_path=tmp_path / "mixed.pdf", document_id="document:visual-gate",
        document_version="v1", run_id=result.preflight.run_id, visual_page_reviews=(review,),
    )
    payloads = dict(out.artifact_payloads)
    reconstruction = out.reconstruction.model_copy(update={
        "marker_native_artifact_hash": None, "marker_visual_page_reviews_hash": None,
    })
    payloads["reconstruction"] = reconstruction_json_bytes(reconstruction)
    if not keep_native_and_proof:
        payloads.pop("marker-native-json")
        payloads.pop("marker-visual-page-reviews")
    # Its authenticated v6 registry is unchanged: missing optional identities
    # cannot turn a declared reviewed page into a historical Original record.
    assert reconstruction.component_registry_hash == out.reconstruction.component_registry_hash
    store = DocumentLibraryStore(tmp_path / "publisher")
    store.initialize()
    with pytest.raises(ValueError, match="visual"):
        store.publish_document(
            document_ir=out.document_ir, projection=out.projection,
            reconstruction=reconstruction, artifact_payloads=payloads,
            original_name="visual.pdf", ingested_at="2026-10-17T00:00:00Z",
        )


@pytest.mark.parametrize("keep_native_and_proof", [False, True])
def test_retained_visual_signals_refuse_dropped_both_identities(tmp_path, keep_native_and_proof):
    from super_rag.library.migration import _load_retained_document_ir

    result, review = _reviewed_visual_result(tmp_path)
    out = adapt_marker_result(
        result, source_path=tmp_path / "mixed.pdf", document_id="document:retained-visual-gate",
        document_version="v1", run_id=result.preflight.run_id, visual_page_reviews=(review,),
    )
    store = DocumentLibraryStore(tmp_path / "retained")
    store.initialize()
    snapshot = store.publish_document(
        document_ir=out.document_ir, projection=out.projection,
        reconstruction=out.reconstruction, artifact_payloads=out.artifact_payloads,
        original_name="visual.pdf", ingested_at="2026-10-17T00:00:00Z",
    )
    store.archive_original(tmp_path / "mixed.pdf", raw_digest=out.document_ir.raw_file_hash.digest,
                           receipt_id="fixture:visual-gate", duplicate=False)
    assert _load_retained_document_ir(store, snapshot.documents[0]) == out.document_ir
    directory = store.root / snapshot.documents[0].artifact_directory
    reconstruction = out.reconstruction.model_copy(update={
        "marker_native_artifact_hash": None, "marker_visual_page_reviews_hash": None,
    })
    (directory / "reconstruction.json").write_bytes(reconstruction_json_bytes(reconstruction))
    if not keep_native_and_proof:
        (directory / "marker-native-json.json").unlink()
        (directory / "marker-visual-page-reviews.json").unlink()
    with pytest.raises(ValueError, match="visual"):
        _load_retained_document_ir(store, snapshot.documents[0])


@pytest.mark.parametrize("signal", [
    "registry_version", "registry_declaration", "proof_presence", "included_unresolved",
    "excluded_unresolved", "boolean_page", "unrelated_metadata", "unrelated_registry",
])
def test_visual_proof_obligation_signal_is_narrow_and_shared(tmp_path, signal):
    from super_rag.ingestion.marker_artifacts import marker_visual_page_signal

    result, review = _reviewed_visual_result(tmp_path)
    out = adapt_marker_result(
        result, source_path=tmp_path / "mixed.pdf", document_id="document:signal",
        document_version="v1", run_id=result.preflight.run_id, visual_page_reviews=(review,),
    )
    reconstruction = out.reconstruction.model_copy(update={
        "marker_native_artifact_hash": None, "marker_visual_page_reviews_hash": None,
    })
    registry, metadata, proof_present = {}, {}, False
    if signal == "registry_version":
        registry = {"schema_version": "super-rag-marker-component-registry.v6"}
    elif signal == "registry_declaration":
        registry = {"marker": {"visual_page_reviews_sha256": None}}
    elif signal == "proof_presence":
        proof_present = True
    elif signal in {"included_unresolved", "excluded_unresolved", "boolean_page"}:
        index = False if signal == "boolean_page" else 1
        metadata = {"ragi_page_observations": [{"page_index": index, "recovery": "unresolved"}]}
        if signal == "excluded_unresolved":
            reconstruction = reconstruction.model_copy(update={"included_page_indexes": [0]})
    elif signal == "unrelated_metadata":
        metadata = {"ragi_page_observations": [{"page_index": 1, "recovery": "source_blank"}]}
    else:
        registry = {"schema_version": "super-rag-marker-component-registry.v4", "marker": {}}
    assert marker_visual_page_signal(
        reconstruction, registry_payload=json.dumps(registry).encode(),
        metadata_payload=json.dumps(metadata).encode(), proof_present=proof_present,
    ) is (signal in {"registry_version", "registry_declaration", "proof_presence", "included_unresolved"})


@pytest.mark.parametrize("version", [2, 3, 4])
@pytest.mark.parametrize("boundary", ["publication", "retained_reopen"])
def test_declared_native_registry_requires_native_identity_at_both_boundaries(tmp_path, version, boundary):
    from super_rag.corpus.canonical import CANONICAL_JSON_VERSION
    from super_rag.library.migration import _load_retained_document_ir

    source = tmp_path / "source.pdf"
    result = _contained_result(_native_document(_png_bytes()), source_path=source)
    out = adapt_marker_result(
        result, source_path=source, document_id="document:ordinary-native",
        document_version="v1", run_id=result.preflight.run_id,
    )
    assert out.reconstruction.marker_visual_page_reviews_hash is None
    payloads = dict(out.artifact_payloads)
    registry = json.loads(payloads["component-registry"])
    registry["schema_version"] = f"super-rag-marker-component-registry.v{version}"
    payloads["component-registry"] = canonical_json_bytes(registry)
    reconstruction = out.reconstruction.model_copy(update={
        "component_registry_hash": hash_content(
            payloads["component-registry"], domain=HashDomain.canonical_json,
            canonicalization_version=CANONICAL_JSON_VERSION,
        ),
    })
    payloads["reconstruction"] = reconstruction_json_bytes(reconstruction)
    store = DocumentLibraryStore(tmp_path / "native-library")
    store.initialize()
    # Ordinary native image closure remains valid without any visual-review proof.
    snapshot = store.publish_document(
        document_ir=out.document_ir, projection=out.projection, reconstruction=reconstruction,
        artifact_payloads=payloads, original_name="source.pdf", ingested_at="2026-10-17T00:00:00Z",
    )
    store.archive_original(source, raw_digest=out.document_ir.raw_file_hash.digest,
                           receipt_id="fixture:native-gate", duplicate=False)
    assert _load_retained_document_ir(store, snapshot.documents[0]) == out.document_ir
    changed = reconstruction.model_copy(update={"marker_native_artifact_hash": None})
    if boundary == "publication":
        payloads.pop("marker-native-json")
        payloads["reconstruction"] = reconstruction_json_bytes(changed)
        with pytest.raises(ValueError, match="native"):
            store.publish_document(
                document_ir=out.document_ir, projection=out.projection, reconstruction=changed,
                artifact_payloads=payloads, original_name="source.pdf", ingested_at="2026-10-17T00:00:00Z",
            )
    else:
        directory = store.root / snapshot.documents[0].artifact_directory
        (directory / "reconstruction.json").write_bytes(reconstruction_json_bytes(changed))
        (directory / "marker-native-json.json").unlink()
        with pytest.raises(ValueError, match="native"):
            _load_retained_document_ir(store, snapshot.documents[0])


def test_historical_marker_v1_without_native_declaration_still_publishes_and_reopens(tmp_path):
    from super_rag.corpus.canonical import CANONICAL_JSON_VERSION
    from super_rag.library.migration import _load_retained_document_ir

    source = tmp_path / "legacy.pdf"
    result = _contained_result(_native_document(_png_bytes()), source_path=source)
    out = adapt_marker_result(
        result, source_path=source, document_id="document:historical-marker",
        document_version="v1", run_id=result.preflight.run_id,
    )
    payloads = dict(out.artifact_payloads)
    registry = json.loads(payloads["component-registry"])
    registry["schema_version"] = "super-rag-marker-component-registry.v1"
    registry["marker"].pop("native_artifact_sha256")
    payloads["component-registry"] = canonical_json_bytes(registry)
    payloads.pop("marker-native-json")
    reconstruction = out.reconstruction.model_copy(update={
        "marker_native_artifact_hash": None,
        "component_registry_hash": hash_content(
            payloads["component-registry"], domain=HashDomain.canonical_json,
            canonicalization_version=CANONICAL_JSON_VERSION,
        ),
    })
    payloads["reconstruction"] = reconstruction_json_bytes(reconstruction)
    store = DocumentLibraryStore(tmp_path / "legacy-marker")
    store.initialize()
    snapshot = store.publish_document(
        document_ir=out.document_ir, projection=out.projection, reconstruction=reconstruction,
        artifact_payloads=payloads, original_name="legacy.pdf", ingested_at="2026-10-17T00:00:00Z",
    )
    store.archive_original(source, raw_digest=out.document_ir.raw_file_hash.digest,
                           receipt_id="fixture:legacy-marker", duplicate=False)
    assert _load_retained_document_ir(store, snapshot.documents[0]) == out.document_ir


@pytest.mark.parametrize("local_table_ocr", [False, True])
@pytest.mark.parametrize("readable", [False, True])
def test_leaf_form_keeps_source_record_without_answers_cells_or_reference_targets(
    tmp_path, local_table_ocr, readable
):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from super_rag.retrieval.contracts import canonical_digest
    from super_rag.retrieval.internal_reference_store import project_internal_reference_base

    payload = json.loads(_native_document(_png_bytes()))
    form = {
        "id": "/page/0/Form/90", "block_type": "Form", "bbox": [5, 85, 95, 90],
        "html": ("<table><tr><td>Table 9.1</td><td>Unfilled rank</td></tr></table>"
                 if readable else "<table><tr><td></td></tr></table>"),
        "children": [], "images": {},
    }
    payload["children"][0]["children"].insert(1, form)
    result = _contained_result(json.dumps(payload).encode(), source_path=tmp_path / "form.pdf")
    if local_table_ocr:
        policy = canonical_json_bytes({
            "schema_version": "ragi-marker-local-ocr.v2", "table_recognition": "local_ocr",
            "cache_pdftext_pages": False, "files": {},
        })
        result = replace(result, ocr_policy_payload=policy,
                         ocr_policy_sha256=hashlib.sha256(policy).hexdigest(),
                         table_recognition="local_ocr", cache_pdftext_pages=False)
    out = adapt_marker_result(
        result, source_path=tmp_path / "form.pdf", document_id="document:leaf-form",
        document_version="v1", run_id=result.preflight.run_id,
    )
    form_id = "marker:0:" + form["id"]
    elements = {e.element_id: e for e in out.document_ir.elements}
    if readable:
        element = elements[form_id]
        assert element.text == "Table 9.1 | Unfilled rank"
        assert element.requires_review and not element.child_element_ids
        assert element.element_type.value == "paragraph"
        assert out.reconstruction.coverage_status.value == "approved_partial"
    else:
        assert form_id not in elements
    assert not any(t.element_id == form_id for t in out.document_ir.tables)
    assert not any(e.parent_element_id == form_id for e in elements.values())
    assert not any(edge.to_element_id == form_id and edge.relation in {"caption_of", "footnote_of"}
                   for edge in out.document_ir.reading_order)
    source_map = json.loads(out.artifact_payloads["marker-source-map"])
    source_form = next(b for b in source_map["pages"][0]["blocks"] if b.get("block_id") == form["id"])
    assert source_form["marker_block_type"] == "Form"
    native_records = [b for b in source_map["pages"][0]["blocks"] if "block_id" in b]
    assert [b["reading_order_index"] for b in native_records] == sorted(
        b["reading_order_index"] for b in native_records
    )
    assert native_records[1]["block_id"] == form["id"]
    assert len(native_records) > 2
    for key in ("component-registry", "marker-runtime-provenance"):
        evidence = json.loads(out.artifact_payloads[key])
        assert evidence.get("marker", evidence)["form_policy"] == (
            "leaf-source-record-without-answer-or-field-bindings.v1"
        )
    refs = project_internal_reference_base(
        document_ir=out.document_ir, generation_id="generation:leaf-form",
        source_leaf_ids_by_element={i: ("leaf:" + i,) for i in elements},
        representation_ids_by_element={i: ("rep:" + i,) for i in elements},
        parser_component_id="leaf-form", parser_artifact_digest=canonical_digest({"v": 1}),
    )
    assert not any(form_id in a.target_element_ids for a in refs.anchors)
    assert not any("Table 9.1" in str(a.model_dump()) for a in refs.anchors)
    validate_marker_native_artifact(out.document_ir, out.reconstruction, out.artifact_payloads)
    archive = json.loads(out.artifact_payloads["marker-native-json"])
    assert archive["native_document"]["children"][0]["children"][1] == form
    assert out.artifact_payloads["marker-meta-json"] == result.marker_meta_json
    from super_rag.library.store import DocumentLibraryStore

    store = DocumentLibraryStore(tmp_path / "private-form-store")
    store.initialize()
    with store.mutation_lock(actor="form-regression"):
        snapshot = store.publish_document(
            document_ir=out.document_ir, projection=out.projection,
            reconstruction=out.reconstruction, artifact_payloads=out.artifact_payloads,
            original_name="form.pdf", ingested_at="2026-10-17T00:00:00Z",
        )
    assert not any(form_id in leaf.element_ids for leaf in snapshot.leaves)


@pytest.mark.parametrize("native_file", ["regular", "symlink", "dangling_symlink"])
def test_retained_orphan_native_artifact_cannot_bypass_legacy_gate(tmp_path, native_file):
    from super_rag.corpus.canonical import CANONICAL_JSON_VERSION
    from super_rag.library.migration import _load_retained_document_ir

    source = tmp_path / "source.pdf"
    result = _contained_result(_native_document(_png_bytes()), source_path=source)
    out = adapt_marker_result(
        result, source_path=source, document_id="document:orphan-native",
        document_version="v1", run_id=result.preflight.run_id,
    )
    store = DocumentLibraryStore(tmp_path / "orphan-native")
    store.initialize()
    snapshot = store.publish_document(
        document_ir=out.document_ir, projection=out.projection,
        reconstruction=out.reconstruction, artifact_payloads=out.artifact_payloads,
        original_name="source.pdf", ingested_at="2026-10-17T00:00:00Z",
    )
    store.archive_original(source, raw_digest=out.document_ir.raw_file_hash.digest,
                           receipt_id="fixture:orphan-native", duplicate=False)
    assert _load_retained_document_ir(store, snapshot.documents[0]) == out.document_ir
    directory = store.root / snapshot.documents[0].artifact_directory
    registry = json.loads((directory / "component-registry.json").read_bytes())
    registry["schema_version"] = "super-rag-marker-component-registry.v1"
    registry["marker"].pop("native_artifact_sha256")
    registry_payload = canonical_json_bytes(registry)
    (directory / "component-registry.json").write_bytes(registry_payload)
    reconstruction = out.reconstruction.model_copy(update={
        "marker_native_artifact_hash": None,
        "component_registry_hash": hash_content(
            registry_payload, domain=HashDomain.canonical_json,
            canonicalization_version=CANONICAL_JSON_VERSION,
        ),
    })
    (directory / "reconstruction.json").write_bytes(reconstruction_json_bytes(reconstruction))
    native_path = directory / "marker-native-json.json"
    if native_file != "regular":
        outside = tmp_path / "native-target.json"
        if native_file == "symlink":
            outside.write_bytes(native_path.read_bytes())
        native_path.unlink()
        native_path.symlink_to(outside)
    with pytest.raises((ValueError, OSError)):
        _load_retained_document_ir(store, snapshot.documents[0])


def _external_provider_result(result):
    from super_rag.ingestion.marker_provider_payload import PROVIDER_VERSION
    meta = json.loads(result.marker_meta_json)
    records = meta.pop("ragi_provider_text")
    envelope = {"schema_version": PROVIDER_VERSION,
                "source_sha256": result.source_sha256,
                "driver_sha256": result.driver_sha256, "records": records}
    payload = json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode()
    meta["ragi_provider_records"] = {
        "schema_version": PROVIDER_VERSION, "filename": "provider-records.json",
        "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload),
        "source_sha256": result.source_sha256, "driver_sha256": result.driver_sha256,
        "page_indexes": [record["page_index"] for record in records],
    }
    return replace(result, marker_meta_json=json.dumps(meta).encode(),
                   provider_records_json=payload)


def test_external_provider_transport_preserves_elements_and_authenticates_artifact(tmp_path):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    inline = _mixed_provider_text_result(tmp_path)
    external = _external_provider_result(inline)
    def adapt(result):
        return adapt_marker_result(result, source_path=tmp_path / "mixed.pdf",
                                   document_id="document:mixed", document_version="v1",
                                   run_id=result.preflight.run_id)
    before, after = adapt(inline), adapt(external)
    assert before.document_ir.elements == after.document_ir.elements
    assert after.reconstruction.publication_eligible
    assert after.reconstruction.review_record_hashes == before.reconstruction.review_record_hashes
    assert after.reconstruction.marker_provider_records_hash is not None
    assert "marker_provider_records_hash" not in before.reconstruction.model_dump(mode="json")
    assert after.artifact_payloads["marker-provider-records"] == external.provider_records_json
    validate_marker_native_artifact(after.document_ir, after.reconstruction, after.artifact_payloads)
    damaged = dict(after.artifact_payloads)
    damaged.pop("marker-provider-records")
    with pytest.raises(ValueError):
        validate_marker_native_artifact(after.document_ir, after.reconstruction, damaged)


@pytest.mark.parametrize("damage", ["missing", "orphan", "inline", "null", "hash", "size", "path", "version", "source", "driver", "page", "boolpage"])
def test_external_provider_transport_refuses_descriptor_damage(tmp_path, damage):
    from super_rag.ingestion.marker_provider_payload import provider_records
    result = _external_provider_result(_mixed_provider_text_result(tmp_path))
    meta = json.loads(result.marker_meta_json)
    payload = result.provider_records_json
    descriptor = meta["ragi_provider_records"]
    if damage == "missing":
        payload = None
    elif damage == "orphan":
        del meta["ragi_provider_records"]
    elif damage == "inline":
        meta["ragi_provider_text"] = []
    elif damage == "null":
        meta["ragi_provider_records"] = None
    else:
        key, value = {"hash": ("sha256", "0" * 64), "size": ("bytes", True),
                      "path": ("filename", "../provider-records.json"),
                      "version": ("schema_version", "other"),
                      "source": ("source_sha256", "0" * 64),
                      "driver": ("driver_sha256", "0" * 64),
                      "page": ("page_indexes", [99]),
                      "boolpage": ("page_indexes", [True])}[damage]
        descriptor[key] = value
    with pytest.raises(ValueError):
        provider_records(meta, payload, source_sha256=result.source_sha256,
                         driver_sha256=result.driver_sha256, page_indexes=[0, 1, 2])


@pytest.mark.parametrize("damage", ["missing", "changed", "symlink"])
def test_external_provider_publication_reopen_refuses_damage(tmp_path, damage):
    from super_rag.library.migration import _load_retained_document_ir
    result = _external_provider_result(_mixed_provider_text_result(tmp_path))
    out = adapt_marker_result(result, source_path=tmp_path / "mixed.pdf",
                              document_id="document:mixed", document_version="v1",
                              run_id=result.preflight.run_id)
    store = DocumentLibraryStore(tmp_path / "published")
    store.initialize()
    snapshot = store.publish_document(
        document_ir=out.document_ir, projection=out.projection,
        reconstruction=out.reconstruction, artifact_payloads=out.artifact_payloads,
        original_name="mixed.pdf", ingested_at="2026-10-17T00:00:00Z")
    store.archive_original(tmp_path / "mixed.pdf", raw_digest=out.document_ir.raw_file_hash.digest,
                           receipt_id="fixture:provider", duplicate=False)
    assert _load_retained_document_ir(store, snapshot.documents[0]) == out.document_ir
    payload = store.root / snapshot.documents[0].artifact_directory / "marker-provider-records.json"
    original = payload.read_bytes()
    payload.unlink()
    if damage == "changed":
        payload.write_bytes(original + b" ")
    elif damage == "symlink":
        target = tmp_path / "outside.json"
        target.write_bytes(original)
        payload.symlink_to(target)
    with pytest.raises((ValueError, OSError)):
        _load_retained_document_ir(store, snapshot.documents[0])


@pytest.mark.parametrize("damage", ["source", "driver", "page", "duplicate", "version", "oversize"])
def test_external_provider_envelope_and_bound_refuse_rehashed_tamper(tmp_path, monkeypatch, damage):
    from super_rag.ingestion import marker_provider_payload as transport
    result = _external_provider_result(_mixed_provider_text_result(tmp_path))
    meta = json.loads(result.marker_meta_json)
    envelope = json.loads(result.provider_records_json)
    if damage in {"source", "driver"}:
        envelope[damage + "_sha256"] = "0" * 64
    elif damage == "page":
        envelope["records"][0]["page_index"] = 99
    elif damage == "duplicate":
        envelope["records"] *= 2
    elif damage == "version":
        envelope["schema_version"] = "wrong"
    else:
        monkeypatch.setattr(transport, "MAX_PROVIDER_BYTES", 1)
    payload = json.dumps(envelope).encode()
    meta["ragi_provider_records"].update(sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))
    with pytest.raises(ValueError):
        transport.provider_records(meta, payload, source_sha256=result.source_sha256,
                                   driver_sha256=result.driver_sha256, page_indexes=[0, 1, 2])


@pytest.mark.parametrize("damage", ["decimal_record_gap", "decimal_text_gap", "nonlist_spans"])
def test_external_provider_preserves_decimal_page_bounds_and_span_type(tmp_path, damage):
    from super_rag.ingestion.marker_provider_payload import provider_records
    result = _external_provider_result(_mixed_provider_text_result(tmp_path))
    meta = json.loads(result.marker_meta_json)
    envelope = json.loads(result.provider_records_json)
    line = envelope["records"][0]["lines"][0]
    if damage == "decimal_record_gap":
        line["padding"] = "x" * 16_000_001
        assert len(json.dumps(envelope["records"][0]).encode()) < 16 * 1024 * 1024
    elif damage == "decimal_text_gap":
        line["spans"][0]["text"] = "x" * 5_000_001
        assert len(line["spans"][0]["text"]) < 5 * 1024 * 1024
    else:
        line["spans"] = {}
    payload = json.dumps(envelope).encode()
    meta["ragi_provider_records"].update(sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))
    with pytest.raises(ValueError):
        provider_records(meta, payload, source_sha256=result.source_sha256,
                         driver_sha256=result.driver_sha256, page_indexes=[0, 1, 2])


@pytest.mark.parametrize("metadata", [b"unrelated legacy metadata", b"[]", b"null", b'{"comment":"ragi_provider_records"}'])
def test_provider_signal_does_not_change_legacy_metadata_gate(tmp_path, metadata):
    from super_rag.corpus.canonical import CANONICAL_JSON_VERSION
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    source = tmp_path / "legacy.pdf"
    result = _contained_result(_native_document(_png_bytes()), source_path=source)
    out = adapt_marker_result(result, source_path=source, document_id="document:legacy",
                              document_version="v1", run_id=result.preflight.run_id)
    payloads = dict(out.artifact_payloads)
    registry = json.loads(payloads["component-registry"])
    registry["schema_version"] = "super-rag-marker-component-registry.v1"
    registry["marker"].pop("native_artifact_sha256")
    payloads["component-registry"] = canonical_json_bytes(registry)
    payloads.pop("marker-native-json")
    payloads["marker-meta-json"] = metadata
    reconstruction = out.reconstruction.model_copy(update={
        "marker_native_artifact_hash": None,
        "component_registry_hash": hash_content(payloads["component-registry"],
            domain=HashDomain.canonical_json, canonicalization_version=CANONICAL_JSON_VERSION)})
    validate_marker_native_artifact(out.document_ir, reconstruction, payloads)
    payloads["marker-provider-records"] = b"{}"
    with pytest.raises(ValueError, match="provider transport"):
        validate_marker_native_artifact(out.document_ir, reconstruction, payloads)


@pytest.mark.parametrize("damage", ["page_bbox", "span_page_id", "span_text"])
@pytest.mark.parametrize("stage", ["publisher", "reopen"])
def test_external_provider_rehashed_records_still_bind_canonical_source(tmp_path, damage, stage):
    from super_rag.corpus.canonical import CANONICAL_JSON_VERSION
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from super_rag.library.migration import _load_retained_document_ir
    result = _external_provider_result(_mixed_provider_text_result(tmp_path))
    out = adapt_marker_result(result, source_path=tmp_path / "mixed.pdf",
                              document_id="document:mixed", document_version="v1",
                              run_id=result.preflight.run_id)
    payloads = dict(out.artifact_payloads)
    envelope = json.loads(payloads["marker-provider-records"])
    record = envelope["records"][0]
    if damage == "page_bbox":
        record["page_bbox"] = [0, 0, 999, 999]
    elif damage == "span_page_id":
        record["lines"][0]["spans"][0]["page_id"] = 999
    else:
        record["lines"][0]["spans"][0]["text"] = "Invented text"
    payloads["marker-provider-records"] = canonical_json_bytes(envelope)
    meta = json.loads(payloads["marker-meta-json"])
    meta["ragi_provider_records"].update(
        sha256=hashlib.sha256(payloads["marker-provider-records"]).hexdigest(),
        bytes=len(payloads["marker-provider-records"]))
    payloads["marker-meta-json"] = canonical_json_bytes(meta)
    registry = json.loads(payloads["component-registry"])
    registry["marker"]["marker_meta_sha256"] = hashlib.sha256(payloads["marker-meta-json"]).hexdigest()
    payloads["component-registry"] = canonical_json_bytes(registry)
    reconstruction = out.reconstruction.model_copy(update={
        "component_registry_hash": hash_content(payloads["component-registry"],
            domain=HashDomain.canonical_json, canonicalization_version=CANONICAL_JSON_VERSION),
        "marker_provider_records_hash": hash_content(payloads["marker-provider-records"],
            domain=HashDomain.raw_bytes, canonicalization_version="marker-provider-records.v1")})
    if stage == "publisher":
        with pytest.raises(ValueError):
            validate_marker_native_artifact(out.document_ir, reconstruction, payloads)
    else:
        store = DocumentLibraryStore(tmp_path / "rehashed")
        store.initialize()
        snapshot = store.publish_document(document_ir=out.document_ir, projection=out.projection,
            reconstruction=out.reconstruction, artifact_payloads=out.artifact_payloads,
            original_name="mixed.pdf", ingested_at="2026-10-17T00:00:00Z")
        store.archive_original(tmp_path / "mixed.pdf", raw_digest=out.document_ir.raw_file_hash.digest,
                               receipt_id="fixture:rehashed", duplicate=False)
        directory = store.root / snapshot.documents[0].artifact_directory
        for name in ["marker-provider-records", "marker-meta-json", "component-registry"]:
            (directory / (name + ".json")).write_bytes(payloads[name])
        (directory / "reconstruction.json").write_bytes(reconstruction_json_bytes(reconstruction))
        with pytest.raises(ValueError):
            _load_retained_document_ir(store, snapshot.documents[0])


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("location", ["line", "span"])
def test_provider_polygon_none_is_typed_refusal(tmp_path, external, location):
    result = _mixed_provider_text_result(tmp_path)
    meta = json.loads(result.marker_meta_json)
    line = meta["ragi_provider_text"][0]["lines"][0]
    (line["line"] if location == "line" else line["spans"][0])["polygon"] = None
    result = replace(result, marker_meta_json=json.dumps(meta).encode())
    if external:
        result = _external_provider_result(result)
    with pytest.raises(ValueError, match="polygon"):
        adapt_marker_result(result, source_path=tmp_path / "mixed.pdf",
            document_id="document:mixed", document_version="v1", run_id=result.preflight.run_id)


def test_external_provider_float_coordinates_publish_and_reopen_exactly(tmp_path):
    from super_rag.library.migration import _load_retained_document_ir
    result = _mixed_provider_text_result(tmp_path)
    metadata = json.loads(result.marker_meta_json)
    item = metadata["ragi_provider_text"][0]["lines"][0]
    item["line"]["polygon"]["bbox"] = [10.125, 10.25, 40.5, 60.75]
    item["spans"][0]["polygon"]["bbox"] = [10.125, 10.25, 40.5, 60.75]
    result = _external_provider_result(replace(result, marker_meta_json=json.dumps(metadata).encode()))
    out = adapt_marker_result(result, source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed", document_version="v1", run_id=result.preflight.run_id)
    assert out.artifact_payloads["marker-provider-records"] == result.provider_records_json
    identity = out.reconstruction.marker_provider_records_hash
    assert identity is not None
    assert identity.domain == HashDomain.raw_bytes
    store = DocumentLibraryStore(tmp_path / "float-provider")
    store.initialize()
    snapshot = store.publish_document(document_ir=out.document_ir, projection=out.projection,
        reconstruction=out.reconstruction, artifact_payloads=out.artifact_payloads,
        original_name="mixed.pdf", ingested_at="2026-10-17T00:00:00Z")
    store.archive_original(tmp_path / "mixed.pdf", raw_digest=out.document_ir.raw_file_hash.digest,
                           receipt_id="fixture:floats", duplicate=False)
    assert _load_retained_document_ir(store, snapshot.documents[0]) == out.document_ir
    path = store.root / snapshot.documents[0].artifact_directory / "marker-provider-records.json"
    path.write_bytes(path.read_bytes().replace(b"10.125", b"10.126"))
    with pytest.raises(ValueError):
        _load_retained_document_ir(store, snapshot.documents[0])


@pytest.mark.parametrize("boundary", ["trimmed_text", "compact_lines_without_wrapper"])
def test_external_provider_transport_uses_existing_admission_metrics(tmp_path, boundary):
    from super_rag.ingestion.marker_provider_payload import provider_records
    result = _mixed_provider_text_result(tmp_path)
    metadata = json.loads(result.marker_meta_json)
    record = metadata["ragi_provider_text"][0]
    line = record["lines"][0]
    if boundary == "trimmed_text":
        line["spans"][0]["text"] = " " * 5_100_000 + "literal"
        assert len("".join(span["text"] for span in line["spans"]).strip().encode()) == 7
    else:
        line["padding"] = ""
        count = len(json.dumps(line, ensure_ascii=False, separators=(",", ":")).encode())
        line["padding"] = "x" * (16_000_000 - count)
        assert len(json.dumps(line, ensure_ascii=False, separators=(",", ":")).encode()) == 16_000_000
        assert len(json.dumps(record, ensure_ascii=False).encode()) > 16_000_000
    result = _external_provider_result(replace(result, marker_meta_json=json.dumps(metadata).encode()))
    admitted = provider_records(json.loads(result.marker_meta_json), result.provider_records_json,
        source_sha256=result.source_sha256, driver_sha256=result.driver_sha256, page_indexes=[0, 1, 2])
    assert len(admitted) == 1
    assert admitted[0]["lines"][0] == line


@pytest.mark.parametrize("damage", ["missing", "domain", "version"])
def test_external_provider_dedicated_identity_cannot_be_downgraded(tmp_path, damage):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    result = _external_provider_result(_mixed_provider_text_result(tmp_path))
    out = adapt_marker_result(result, source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed", document_version="v1", run_id=result.preflight.run_id)
    identity = out.reconstruction.marker_provider_records_hash
    assert identity is not None
    changed = None if damage == "missing" else identity.model_copy(update={
        "domain": HashDomain.canonical_json} if damage == "domain" else {
        "canonicalization_version": "wrong.v1"})
    record = out.reconstruction.model_copy(update={"marker_provider_records_hash": changed})
    with pytest.raises(ValueError, match="provider transport"):
        validate_marker_native_artifact(out.document_ir, record, out.artifact_payloads)


@pytest.mark.parametrize("bad_second_page", [False, True])
def test_provider_observation_validation_is_once_per_call_not_per_page(tmp_path, monkeypatch, bad_second_page):
    import copy

    from super_rag.ingestion import marker_reconstructor as adapter

    result = _mixed_provider_text_result(tmp_path)
    native_data = json.loads(result.native_json)
    page = copy.deepcopy(native_data["children"][1])
    page["id"] = "/page/2/Page/0"
    native_data["children"].append(page)
    metadata = json.loads(result.marker_meta_json)
    observation = copy.deepcopy(metadata["ragi_page_observations"][0])
    observation["page_index"] = 2
    metadata["ragi_page_observations"].append(observation)
    record = copy.deepcopy(metadata["ragi_provider_text"][0])
    record["page_index"] = 2
    record["lines"][0]["line"]["page_id"] = 2
    record["lines"][0]["spans"][0]["page_id"] = 999 if bad_second_page else 2
    metadata["ragi_provider_text"].append(record)
    result = replace(result, native_json=json.dumps(native_data).encode(),
                     marker_meta_json=json.dumps(metadata).encode(),
                     preflight=result.preflight.model_copy(update={"page_count": 3}))
    result = _external_provider_result(result)
    native = adapter.parse_marker_native_json(result.native_json)
    original = adapter._provider_page_text
    calls = []
    def tracked(result, native):
        calls.append(True)
        return original(result, native)
    monkeypatch.setattr(adapter, "_provider_page_text", tracked)
    if bad_second_page:
        with pytest.raises(ValueError, match="invalid source provider text span"):
            adapter._source_page_observations(result, native)
        assert len(calls) == 1
    else:
        assert adapter._source_page_observations(result, native) == metadata["ragi_page_observations"]
        assert len(calls) == 1
        # Every invocation revalidates; there is no cache across calls.
        adapter._source_page_observations(result, native)
        assert len(calls) == 2


def test_reviewed_image_label_keeps_literal_out_of_facts_and_reopens(tmp_path):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from super_rag.library.migration import _load_retained_document_ir
    from tests.unit.test_super_rag_marker_visual_review import _image_label_review

    result, old = _reviewed_visual_result(tmp_path)
    label = _image_label_review(old)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
        visual_page_reviews=(label,),
    )
    assert out.reconstruction.publication_eligible
    assert out.reconstruction.coverage_status.value == "approved_partial"
    assert not out.reconstruction.excluded_page_indexes
    image = next(e for e in out.document_ir.elements if e.page_index == 1)
    assert image.requires_review and image.extraction_assurance.value == "single_route"
    assert image.element_type.value == "figure"
    from super_rag.retrieval.contracts import canonical_digest
    from super_rag.retrieval.internal_reference_store import project_internal_reference_base

    references = project_internal_reference_base(
        document_ir=out.document_ir,
        generation_id="generation:label-test",
        source_leaf_ids_by_element={
            e.element_id: ("leaf:" + e.element_id,) for e in out.document_ir.elements
        },
        representation_ids_by_element={
            e.element_id: ("rep:" + e.element_id,) for e in out.document_ir.elements
        },
        parser_component_id="label-test",
        parser_artifact_digest=canonical_digest({"test": "label"}),
    )
    assert all(image.element_id not in str(anchor.model_dump()) for anchor in references.anchors)
    # Even supplied mappings and misleading structural kinds cannot promote a restricted image.
    from super_rag.ingestion.contracts import ElementType

    for kind in (ElementType.heading, ElementType.caption, ElementType.table):
        altered = image.model_copy(update={"element_type": kind, "text": "Table 99"})
        restricted_ir = out.document_ir.model_copy(
            update={
                "elements": [
                    altered if e.element_id == image.element_id else e
                    for e in out.document_ir.elements
                ]
            }
        )
        projected = project_internal_reference_base(
            document_ir=restricted_ir,
            generation_id="generation:label-test",
            source_leaf_ids_by_element={
                e.element_id: ("leaf:" + e.element_id,) for e in restricted_ir.elements
            },
            representation_ids_by_element={
                e.element_id: ("rep:" + e.element_id,) for e in restricted_ir.elements
            },
            source_order_by_element={e.element_id: i for i, e in enumerate(restricted_ir.elements)},
            parser_component_id="label-test",
            parser_artifact_digest=canonical_digest({"test": "label"}),
        )
        assert all(image.element_id not in str(a.model_dump()) for a in projected.anchors)
    with pytest.raises(ValueError):
        project_internal_reference_base(
            document_ir=out.document_ir,
            generation_id="generation:label-test",
            source_leaf_ids_by_element={image.element_id: ("supplied",)},
            representation_ids_by_element={image.element_id: ("supplied",)},
            parser_component_id="label-test",
            parser_artifact_digest=canonical_digest({"test": "label"}),
            reviewed_table_groups=(("reviewed-association", (image.element_id, "a", "b", "c")),),
        )
    assert b"WORLD BANK GROUP" not in out.artifact_payloads["markdown"]
    assert all("WORLD BANK GROUP" not in (e.text or "") for e in out.document_ir.elements)
    assert any("label" in w for w in out.document_ir.warnings)
    validate_marker_native_artifact(out.document_ir, out.reconstruction, out.artifact_payloads)
    store = DocumentLibraryStore(tmp_path / "labels")
    store.initialize()
    snap = store.publish_document(
        document_ir=out.document_ir,
        projection=out.projection,
        reconstruction=out.reconstruction,
        artifact_payloads=out.artifact_payloads,
        original_name="labels.pdf",
        ingested_at="2026-10-17T10:00:00Z",
    )
    store.archive_original(
        tmp_path / "mixed.pdf",
        raw_digest=out.document_ir.raw_file_hash.digest,
        receipt_id="label-fixture",
        duplicate=False,
    )
    assert _load_retained_document_ir(store, snap.documents[0]) == out.document_ir
    promoted = image.model_copy(update={"requires_review": False})
    ir = out.document_ir.model_copy(
        update={
            "elements": [
                promoted if e.element_id == image.element_id else e
                for e in out.document_ir.elements
            ]
        }
    )
    with pytest.raises(ValueError):
        validate_marker_native_artifact(ir, out.reconstruction, out.artifact_payloads)


@pytest.mark.parametrize("damage", ["review_flag", "count", "scope", "text", "missing_proof"])
def test_image_label_publication_refuses_rehashed_canonical_tamper(tmp_path, damage):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from tests.unit.test_super_rag_marker_visual_review import _image_label_review

    result, old = _reviewed_visual_result(tmp_path)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
        visual_page_reviews=(_image_label_review(old),),
    )
    ir, record, payloads = out.document_ir, out.reconstruction, dict(out.artifact_payloads)
    if damage in {"review_flag", "text"}:
        ir = ir.model_copy(
            update={
                "elements": [
                    e.model_copy(
                        update=(
                            {"requires_review": False}
                            if damage == "review_flag"
                            else {"text": "WORLD BANK GROUP"}
                        )
                    )
                    if e.page_index == 1
                    else e
                    for e in ir.elements
                ]
            }
        )
    elif damage == "count":
        record = record.model_copy(
            update={
                "quality_metrics": record.quality_metrics.model_copy(
                    update={"unresolved_disagreement_count": 0}
                )
            }
        )
    elif damage == "scope":
        record = record.model_copy(update={"prohibited_claim_scopes": []})
    else:
        payloads.pop("marker-visual-page-reviews")
    # Real artifact validator independently inspects IR and proof, rather than relying on outer hashes.
    with pytest.raises(ValueError):
        validate_marker_native_artifact(ir, record, payloads)


def test_image_label_only_document_does_not_create_factual_corpus(tmp_path):
    from tests.unit.test_super_rag_marker_visual_review import _image_label_review

    result, old = _reviewed_visual_result(tmp_path)
    native = json.loads(result.native_json)
    native["children"][0]["children"] = []
    meta = json.loads(result.marker_meta_json)
    meta["ragi_page_observations"].append(
        {
            "page_index": 0,
            "render_scale": 2,
            "width": 200,
            "height": 200,
            "rgb_sha256": hashlib.sha256(b"\xff" * 120000).hexdigest(),
            "all_white": True,
            "recovery": "source_blank",
        }
    )
    result = replace(
        result, native_json=json.dumps(native).encode(), marker_meta_json=json.dumps(meta).encode()
    )
    old = old.model_copy(
        update={
            "original_native_sha256": hashlib.sha256(result.native_json).hexdigest(),
            "marker_meta_sha256": hashlib.sha256(result.marker_meta_json).hexdigest(),
        }
    )
    with pytest.raises(ValueError):
        adapt_marker_result(
            result,
            source_path=tmp_path / "mixed.pdf",
            document_id="document:mixed",
            document_version="v1",
            run_id=result.preflight.run_id,
            visual_page_reviews=(_image_label_review(old),),
        )


@pytest.mark.parametrize("review_kind", ["scene", "back_cover"])
def test_reviewed_artwork_keeps_untranscribed_markings_out_of_facts_and_reopens(tmp_path, review_kind):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from super_rag.library.migration import _load_retained_document_ir
    from tests.unit.test_super_rag_marker_visual_review import _back_cover_review, _scene_review

    result, old = _reviewed_visual_result(tmp_path)
    label = _back_cover_review(old) if review_kind == "back_cover" else _scene_review(old)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
        visual_page_reviews=(label,),
    )
    assert out.reconstruction.publication_eligible
    assert out.reconstruction.coverage_status.value == "approved_partial"
    assert not out.reconstruction.excluded_page_indexes
    image = next(e for e in out.document_ir.elements if e.page_index == 1)
    assert image.requires_review and image.extraction_assurance.value == "single_route"
    assert image.element_type.value == "figure"
    from super_rag.retrieval.contracts import canonical_digest
    from super_rag.retrieval.internal_reference_store import project_internal_reference_base

    references = project_internal_reference_base(
        document_ir=out.document_ir,
        generation_id="generation:label-test",
        source_leaf_ids_by_element={
            e.element_id: ("leaf:" + e.element_id,) for e in out.document_ir.elements
        },
        representation_ids_by_element={
            e.element_id: ("rep:" + e.element_id,) for e in out.document_ir.elements
        },
        parser_component_id="label-test",
        parser_artifact_digest=canonical_digest({"test": "label"}),
    )
    assert all(image.element_id not in str(anchor.model_dump()) for anchor in references.anchors)
    # Even supplied mappings and misleading structural kinds cannot promote a restricted image.
    from super_rag.ingestion.contracts import ElementType

    for kind in (ElementType.heading, ElementType.caption, ElementType.table):
        altered = image.model_copy(update={"element_type": kind, "text": "Table 99"})
        restricted_ir = out.document_ir.model_copy(
            update={
                "elements": [
                    altered if e.element_id == image.element_id else e
                    for e in out.document_ir.elements
                ]
            }
        )
        projected = project_internal_reference_base(
            document_ir=restricted_ir,
            generation_id="generation:label-test",
            source_leaf_ids_by_element={
                e.element_id: ("leaf:" + e.element_id,) for e in restricted_ir.elements
            },
            representation_ids_by_element={
                e.element_id: ("rep:" + e.element_id,) for e in restricted_ir.elements
            },
            source_order_by_element={e.element_id: i for i, e in enumerate(restricted_ir.elements)},
            parser_component_id="label-test",
            parser_artifact_digest=canonical_digest({"test": "label"}),
        )
        assert all(image.element_id not in str(a.model_dump()) for a in projected.anchors)
    with pytest.raises(ValueError):
        project_internal_reference_base(
            document_ir=out.document_ir,
            generation_id="generation:label-test",
            source_leaf_ids_by_element={image.element_id: ("supplied",)},
            representation_ids_by_element={image.element_id: ("supplied",)},
            parser_component_id="label-test",
            parser_artifact_digest=canonical_digest({"test": "label"}),
            reviewed_table_groups=(("reviewed-association", (image.element_id, "a", "b", "c")),),
        )
    assert b"WORLD BANK GROUP" not in out.artifact_payloads["markdown"]
    assert all("WORLD BANK GROUP" not in (e.text or "") for e in out.document_ir.elements)
    warning = ("blurred branding remains untranscribed" if review_kind == "back_cover"
               else "incidental markings remain untranscribed")
    assert any(warning in value for value in out.document_ir.warnings)
    validate_marker_native_artifact(out.document_ir, out.reconstruction, out.artifact_payloads)
    store = DocumentLibraryStore(tmp_path / "labels")
    store.initialize()
    snap = store.publish_document(
        document_ir=out.document_ir,
        projection=out.projection,
        reconstruction=out.reconstruction,
        artifact_payloads=out.artifact_payloads,
        original_name="labels.pdf",
        ingested_at="2026-10-17T10:00:00Z",
    )
    store.archive_original(
        tmp_path / "mixed.pdf",
        raw_digest=out.document_ir.raw_file_hash.digest,
        receipt_id="label-fixture",
        duplicate=False,
    )
    assert _load_retained_document_ir(store, snap.documents[0]) == out.document_ir
    promoted = image.model_copy(update={"requires_review": False})
    ir = out.document_ir.model_copy(
        update={
            "elements": [
                promoted if e.element_id == image.element_id else e
                for e in out.document_ir.elements
            ]
        }
    )
    with pytest.raises(ValueError):
        validate_marker_native_artifact(ir, out.reconstruction, out.artifact_payloads)


@pytest.mark.parametrize("damage", ["review_flag", "count", "scope", "text", "missing_proof", "document_warning", "element_warning", "coverage"])
@pytest.mark.parametrize("review_kind", ["scene", "back_cover"])
def test_reviewed_artwork_publication_refuses_rehashed_canonical_tamper(tmp_path, damage, review_kind):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from tests.unit.test_super_rag_marker_visual_review import _back_cover_review, _scene_review

    result, old = _reviewed_visual_result(tmp_path)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
        visual_page_reviews=((_back_cover_review(old) if review_kind == "back_cover" else _scene_review(old)),),
    )
    ir, record, payloads = out.document_ir, out.reconstruction, dict(out.artifact_payloads)
    if damage in {"review_flag", "text"}:
        ir = ir.model_copy(
            update={
                "elements": [
                    e.model_copy(
                        update=(
                            {"requires_review": False}
                            if damage == "review_flag"
                            else {"text": "WORLD BANK GROUP"}
                        )
                    )
                    if e.page_index == 1
                    else e
                    for e in ir.elements
                ]
            }
        )
    elif damage == "document_warning":
        ir = ir.model_copy(update={"warnings": []})
    elif damage == "element_warning":
        ir = ir.model_copy(update={"elements": [
            e.model_copy(update={"warnings": []}) if e.page_index == 1 else e
            for e in ir.elements
        ]})
    elif damage == "coverage":
        from super_rag.ingestion.contracts import CoverageStatus
        record = record.model_copy(update={"coverage_status": CoverageStatus.complete})
    elif damage == "count":
        record = record.model_copy(
            update={
                "quality_metrics": record.quality_metrics.model_copy(
                    update={"unresolved_disagreement_count": 0}
                )
            }
        )
    elif damage == "scope":
        record = record.model_copy(update={"prohibited_claim_scopes": []})
    else:
        payloads.pop("marker-visual-page-reviews")
    # Real artifact validator independently inspects IR and proof, rather than relying on outer hashes.
    with pytest.raises(ValueError):
        validate_marker_native_artifact(ir, record, payloads)



def test_scene_only_document_does_not_create_factual_corpus(tmp_path):
    from tests.unit.test_super_rag_marker_visual_review import _scene_review

    result, old = _reviewed_visual_result(tmp_path)
    native = json.loads(result.native_json)
    native["children"][0]["children"] = []
    meta = json.loads(result.marker_meta_json)
    meta["ragi_page_observations"].append(
        {
            "page_index": 0,
            "render_scale": 2,
            "width": 200,
            "height": 200,
            "rgb_sha256": hashlib.sha256(b"\xff" * 120000).hexdigest(),
            "all_white": True,
            "recovery": "source_blank",
        }
    )
    result = replace(
        result, native_json=json.dumps(native).encode(), marker_meta_json=json.dumps(meta).encode()
    )
    old = old.model_copy(
        update={
            "original_native_sha256": hashlib.sha256(result.native_json).hexdigest(),
            "marker_meta_sha256": hashlib.sha256(result.marker_meta_json).hexdigest(),
        }
    )
    with pytest.raises(ValueError):
        adapt_marker_result(
            result,
            source_path=tmp_path / "mixed.pdf",
            document_id="document:mixed",
            document_version="v1",
            run_id=result.preflight.run_id,
            visual_page_reviews=(_scene_review(old),),
        )


def test_ambiguous_caption_group_inert_reference_stays_out_of_semantic_projection(tmp_path):
    from super_rag.retrieval.contracts import canonical_digest
    from super_rag.retrieval.internal_reference_store import project_internal_reference_base

    payload = json.loads(_native_document(_png_bytes()))
    group = payload["children"][0]["children"][1]
    group["bbox"] = [10, 25, 91, 58]
    group["children"].append({
        "id": "/page/0/Caption/6", "block_type": "Caption", "bbox": [10, 55, 90, 58],
        "html": "<p>Fig. 2. A separate caption</p>", "children": [], "images": {},
    })
    group["children"][1]["html"] = "<p>Fig. 1. First caption</p>"
    group["children"].insert(0, {
        "id": "/page/0/Reference/112", "block_type": "Reference", "bbox": group["bbox"],
        "html": '<span id="page-0-1"></span>', "children": [], "images": {},
    })
    group["html"] = "".join(
        f"<content-ref src='{child['id']}'></content-ref>" for child in group["children"]
    )
    source = tmp_path / "source.pdf"
    result = _contained_result(json.dumps(payload).encode(), source_path=source)
    out = adapt_marker_result(result, source_path=source, document_id="document:inert-ambiguous",
                              document_version="v1", run_id=result.preflight.run_id)
    assert out.reconstruction.publication_eligible
    sm = json.loads(out.artifact_payloads["marker-source-map"])
    retained = sm["pages"][0]["ambiguous_figure_groups"][0]
    assert retained["inert_references"][0]["block_id"] == "/page/0/Reference/112"
    assert retained["child_block_ids"] == [child["id"] for child in group["children"]]
    semantic_ids = {"marker:0:" + child["id"] for child in group["children"][1:]}
    assert all(e.requires_review for e in out.document_ir.elements if e.element_id in semantic_ids)
    assert not any("Reference/112" in e.element_id for e in out.document_ir.elements)
    assert not any(e.relation == "caption_of" and e.from_element_id in semantic_ids
                   for e in out.document_ir.reading_order)
    refs = project_internal_reference_base(
        document_ir=out.document_ir, generation_id="generation:inert-ambiguous",
        source_leaf_ids_by_element={e.element_id: ("leaf:" + e.element_id,) for e in out.document_ir.elements},
        representation_ids_by_element={e.element_id: ("rep:" + e.element_id,) for e in out.document_ir.elements},
        parser_component_id="inert-ambiguous", parser_artifact_digest=canonical_digest({"scope": "test"}),
    )
    assert not any(set(a.target_element_ids) & semantic_ids for a in refs.anchors)
    assert not any("page-0-1" in str(a.model_dump()) for a in refs.anchors)


def _source_render_photo_result(tmp_path):
    from super_rag.ingestion.marker_visual_review import parse_visual_page_reviews

    result, old = _reviewed_visual_result(tmp_path)
    native = json.loads(result.native_json)
    block = {
        "id": "/page/1/Text/2",
        "block_type": "Text",
        "bbox": [2, 3, 40, 50],
        "html": '<img alt="Unverified model description"/>',
        "children": [],
    }
    native["children"][1]["children"] = [block]
    native["children"][1]["html"] = "<content-ref src='/page/1/Text/2'></content-ref>"
    result = replace(result, native_json=json.dumps(native).encode())
    record = old.model_dump(mode="json")
    record.update(
        schema_version="reviewed-marker-source-render-photograph-page.v1",
        original_native_sha256=hashlib.sha256(result.native_json).hexdigest(),
        source_page_bbox=[str(x) for x in old.source_page_bbox],
        located_images={},
        native_empty_blocks={
            block["id"]: hashlib.sha256(
                json.dumps(
                    block, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                ).encode()
            ).hexdigest()
        },
        semantic_disposition="reviewed_source_render_photograph_without_native_image",
        native_empty_block_ids=[block["id"]],
        native_image_status="absent",
        transcription_completeness="not_established",
        markings_geometry="unknown",
        content_kind="photograph_without_document_text_or_data_panels",
        source_observation="Source photograph has incidental markings, not transcribed; native image is absent.",
    )
    payload = json.dumps(
        {"schema_version": "marker-visual-page-reviews.v4", "reviews": [record]}
    ).encode()
    return result, payload, parse_visual_page_reviews(payload)[0]


def test_source_render_photograph_empty_native_publication_and_reopen(tmp_path):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from super_rag.library.migration import _load_retained_document_ir
    from super_rag.retrieval.contracts import canonical_digest
    from super_rag.retrieval.internal_reference_store import project_internal_reference_base

    result, _payload, review = _source_render_photo_result(tmp_path)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
        visual_page_reviews=(review,),
    )
    assert (
        out.reconstruction.publication_eligible
        and out.reconstruction.coverage_status.value == "approved_partial"
    )
    assert not out.reconstruction.excluded_page_indexes
    empty = [e for e in out.document_ir.elements if e.page_index == 1]
    assert (
        len(empty) == 1 and empty[0].requires_review and empty[0].element_type.value == "paragraph"
    )
    assert not empty[0].text
    assert "Unverified model description" not in out.artifact_payloads["markdown"].decode()
    assert not any(e.element_type.value == "figure" for e in empty)
    refs = project_internal_reference_base(
        document_ir=out.document_ir,
        generation_id="generation:source-render",
        source_leaf_ids_by_element={
            e.element_id: ("leaf:" + e.element_id,) for e in out.document_ir.elements
        },
        representation_ids_by_element={
            e.element_id: ("rep:" + e.element_id,) for e in out.document_ir.elements
        },
        parser_component_id="source-render",
        parser_artifact_digest=canonical_digest({"test": "source-render"}),
    )
    assert all(empty[0].element_id not in str(a.model_dump()) for a in refs.anchors)
    from super_rag.ingestion.contracts import ElementType

    for kind in (ElementType.heading, ElementType.caption, ElementType.table):
        altered = empty[0].model_copy(update={"element_type": kind, "text": "Table 99"})
        restricted_ir = out.document_ir.model_copy(update={
            "elements": [altered if e.page_index == 1 else e for e in out.document_ir.elements]
        })
        projected = project_internal_reference_base(
            document_ir=restricted_ir, generation_id="generation:source-render",
            source_leaf_ids_by_element={e.element_id: ("leaf:" + e.element_id,) for e in restricted_ir.elements},
            representation_ids_by_element={e.element_id: ("rep:" + e.element_id,) for e in restricted_ir.elements},
            source_order_by_element={e.element_id: i for i, e in enumerate(restricted_ir.elements)},
            parser_component_id="source-render", parser_artifact_digest=canonical_digest({"test": "source-render"}),
        )
        assert all(empty[0].element_id not in str(a.model_dump()) for a in projected.anchors)
    with pytest.raises(ValueError):
        project_internal_reference_base(
            document_ir=out.document_ir, generation_id="generation:source-render",
            source_leaf_ids_by_element={empty[0].element_id: ("supplied",)},
            representation_ids_by_element={empty[0].element_id: ("supplied",)},
            parser_component_id="source-render", parser_artifact_digest=canonical_digest({"test": "source-render"}),
            reviewed_table_groups=(("association", (empty[0].element_id, "a", "b", "c")),),
        )
    validate_marker_native_artifact(out.document_ir, out.reconstruction, out.artifact_payloads)
    store = DocumentLibraryStore(tmp_path / "render-library")
    store.initialize()
    snap = store.publish_document(
        document_ir=out.document_ir,
        projection=out.projection,
        reconstruction=out.reconstruction,
        artifact_payloads=out.artifact_payloads,
        original_name="mixed.pdf",
        ingested_at="2026-10-17T20:00:00Z",
    )
    store.archive_original(
        tmp_path / "mixed.pdf",
        raw_digest=out.document_ir.raw_file_hash.digest,
        receipt_id="source-render-test",
        duplicate=False,
    )
    assert _load_retained_document_ir(store, snap.documents[0]) == out.document_ir
    for change in [
        {"requires_review": False},
        {"text": "guessed transcription"},
        {"element_type": "figure"},
    ]:
        bad = out.document_ir.model_copy(
            update={
                "elements": [
                    e.model_copy(update=change) if e.page_index == 1 else e
                    for e in out.document_ir.elements
                ]
            }
        )
        with pytest.raises((ValueError, AttributeError)):
            validate_marker_native_artifact(bad, out.reconstruction, out.artifact_payloads)


@pytest.mark.parametrize(
    "damage",
    [
        "readable",
        "image",
        "nested",
        "foreign",
        "bbox",
        "provider",
        "render",
        "digest",
        "downgrade",
        "inventory",
        "proof_order",
        "duplicate",
    ],
)
def test_source_render_photograph_rejects_changed_native_or_proof(tmp_path, damage):
    from super_rag.ingestion.marker_visual_review import (
        parse_visual_page_reviews,
        validate_visual_page_reviews,
    )

    result, payload, _ = _source_render_photo_result(tmp_path)
    env = json.loads(payload)
    record = env["reviews"][0]
    native = json.loads(result.native_json)
    block = native["children"][1]["children"][0]
    meta = json.loads(result.marker_meta_json)
    if damage == "readable":
        block["html"] = "<p>Substantive source text</p>"
    elif damage == "image":
        block["images"] = {block["id"]: base64.b64encode(_png_bytes()).decode()}
    elif damage == "nested":
        block["children"] = [{**block, "id": "/page/1/Text/9"}]
    elif damage == "foreign":
        block["id"] = "/page/0/Text/2"
    elif damage == "bbox":
        block["bbox"] = [0, 0, 101, 101]
    elif damage == "provider":
        meta["ragi_provider_text"] = [{"page_index": 1}]
    elif damage == "render":
        record["render"]["rgb_sha256"] = "f" * 64
    elif damage == "digest":
        record["native_empty_blocks"][block["id"]] = "f" * 64
    elif damage == "downgrade":
        env["schema_version"] = "marker-visual-page-reviews.v3"
    elif damage == "inventory":
        record["native_empty_blocks"] = {}
    elif damage == "proof_order":
        second = {**block, "id": "/page/1/Text/3"}
        native["children"][1]["children"].append(second)
        native["children"][1]["html"] += "<content-ref src='/page/1/Text/3'></content-ref>"
        record["native_empty_blocks"][second["id"]] = hashlib.sha256(
            json.dumps(second, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
        record["native_empty_block_ids"] = [second["id"], block["id"]]
    elif damage == "duplicate":
        record["native_empty_block_ids"] = [block["id"], block["id"]]
    nb = json.dumps(native).encode()
    mb = json.dumps(meta).encode()
    record["original_native_sha256"] = hashlib.sha256(nb).hexdigest()
    record["marker_meta_sha256"] = hashlib.sha256(mb).hexdigest()
    # Rebinding the envelope does not authorize semantic/native changes.
    if damage in {"readable", "image", "nested", "foreign", "bbox"}:
        record["native_empty_blocks"] = {
            block["id"]: hashlib.sha256(
                json.dumps(
                    block, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                ).encode()
            ).hexdigest()
        }
    with pytest.raises(ValueError):
        reviews = parse_visual_page_reviews(json.dumps(env).encode())
        validate_visual_page_reviews(
            reviews,
            source_sha256=result.source_sha256,
            original_native_sha256=hashlib.sha256(nb).hexdigest(),
            native_document=native,
            marker_meta_json=mb,
            driver_sha256=result.driver_sha256,
        )


def test_source_render_photograph_without_healthy_companion_refuses(tmp_path):
    result, _payload, review = _source_render_photo_result(tmp_path)
    native = json.loads(result.native_json)
    native["children"][0]["children"] = []
    meta = json.loads(result.marker_meta_json)
    meta["ragi_page_observations"].append(
        {
            "page_index": 0,
            "render_scale": 2,
            "width": 200,
            "height": 200,
            "rgb_sha256": hashlib.sha256(b"\xff" * 120000).hexdigest(),
            "all_white": True,
            "recovery": "source_blank",
        }
    )
    result = replace(
        result, native_json=json.dumps(native).encode(), marker_meta_json=json.dumps(meta).encode()
    )
    review = review.model_copy(
        update={
            "original_native_sha256": hashlib.sha256(result.native_json).hexdigest(),
            "marker_meta_sha256": hashlib.sha256(result.marker_meta_json).hexdigest(),
        }
    )
    with pytest.raises(ValueError, match="otherwise empty factual corpus"):
        adapt_marker_result(
            result,
            source_path=tmp_path / "mixed.pdf",
            document_id="document:mixed",
            document_version="v1",
            run_id=result.preflight.run_id,
            visual_page_reviews=(review,),
        )


@pytest.mark.parametrize(
    "damage",
    ["geometry", "order", "section", "observation", "source_map", "scope", "count", "coverage"],
)
def test_source_render_photograph_reopen_rederives_empty_provenance(tmp_path, damage):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact

    result, _payload, review = _source_render_photo_result(tmp_path)
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
        visual_page_reviews=(review,),
    )
    ir, rec, payloads = out.document_ir, out.reconstruction, dict(out.artifact_payloads)
    e = next(e for e in ir.elements if e.page_index == 1)
    if damage in {"geometry", "order", "section"}:
        changes = {
            "geometry": {"bounding_box": None},
            "order": {"reading_order_index": 99},
            "section": {"section_path": ["Invented heading"]},
        }[damage]
        ir = ir.model_copy(
            update={
                "elements": [x.model_copy(update=changes) if x == e else x for x in ir.elements]
            }
        )
    elif damage == "observation":
        key = next(
            k
            for k, v in payloads.items()
            if k.startswith("observation-")
            and json.loads(v)["observation_id"] == e.selected_observation_id
        )
        item = json.loads(payloads[key])
        item["text"] = "invented text"
        payloads[key] = json.dumps(item).encode()
    elif damage == "source_map":
        item = json.loads(payloads["marker-source-map"])
        item["pages"][1]["blocks"][0]["requires_review"] = False
        payloads["marker-source-map"] = json.dumps(item).encode()
    elif damage == "scope":
        rec = rec.model_copy(update={"prohibited_claim_scopes": []})
    elif damage == "count":
        rec = rec.model_copy(
            update={
                "quality_metrics": rec.quality_metrics.model_copy(
                    update={"unresolved_disagreement_count": 0}
                )
            }
        )
    elif damage == "coverage":
        rec = rec.model_copy(update={"coverage_status": "complete"})
    with pytest.raises((ValueError, AttributeError)):
        validate_marker_native_artifact(ir, rec, payloads)
def _complete_metadata_v2_result(result):
    metadata = json.loads(result.marker_meta_json)
    metadata["page_stats"] = [
        {"page_id": i, "text_extraction_method": "pdftext"}
        for i in range(result.preflight.page_count)
    ]
    metadata["diagnostic_padding"] = "unaltered diagnostic " * 110_000
    payload = json.dumps(
        {
            "schema_version": "marker-provider-records.v2",
            "source_sha256": result.source_sha256,
            "driver_sha256": result.driver_sha256,
            "metadata": metadata,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    envelope = {
        "ragi_provider_records": {
            "schema_version": "marker-provider-records.v2",
            "filename": "provider-records.json",
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
            "source_sha256": result.source_sha256,
            "driver_sha256": result.driver_sha256,
            "page_indexes": list(range(result.preflight.page_count)),
        }
    }
    return replace(
        result, marker_meta_json=json.dumps(envelope).encode(), provider_records_json=payload
    )


@pytest.mark.parametrize(
    "route", ["provider", "visual", "unlocated", "source_render", "empty_provider"]
)
def test_metadata_v2_full_semantics_publish_and_reopen(tmp_path, monkeypatch, route):
    from super_rag.ingestion import marker_provider_payload as transport
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from super_rag.library.migration import _load_retained_document_ir
    from super_rag.retrieval.contracts import canonical_digest
    from super_rag.retrieval.internal_reference_store import project_internal_reference_base

    review = None
    if route == "provider":
        result = _mixed_provider_text_result(tmp_path)
    elif route == "visual":
        result, review = _reviewed_visual_result(tmp_path)
    elif route == "unlocated":
        result = _unlocated_provider_result(tmp_path)
    elif route == "source_render":
        result, _, review = _source_render_photo_result(tmp_path)
    else:
        result = _mixed_source_observation_result(tmp_path)
    full = _complete_metadata_v2_result(result)
    if review:
        review = review.model_copy(
            update={"marker_meta_sha256": hashlib.sha256(full.marker_meta_json).hexdigest()}
        )
    calls = []
    original = transport.hydrate_marker_metadata

    def hydrate(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(transport, "hydrate_marker_metadata", hydrate)
    out = adapt_marker_result(
        full,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=full.preflight.run_id,
        visual_page_reviews=(review,) if review else (),
    )
    assert len(calls) == 1
    assert out.reconstruction.publication_eligible
    assert (
        out.reconstruction.marker_provider_records_hash.canonicalization_version
        == "marker-provider-records.v2"
    )
    assert out.artifact_payloads["marker-meta-json"] == full.marker_meta_json
    assert out.artifact_payloads["marker-provider-records"] == full.provider_records_json
    assert "unaltered diagnostic" not in (out.artifact_payloads["markdown"].decode())
    validate_marker_native_artifact(out.document_ir, out.reconstruction, out.artifact_payloads)
    assert len(calls) == 2
    store = DocumentLibraryStore(tmp_path / "v2-library")
    store.initialize()
    snapshot = store.publish_document(
        document_ir=out.document_ir,
        projection=out.projection,
        reconstruction=out.reconstruction,
        artifact_payloads=out.artifact_payloads,
        original_name="mixed.pdf",
        ingested_at="2026-10-17T22:00:00Z",
    )
    store.archive_original(
        tmp_path / "mixed.pdf",
        raw_digest=out.document_ir.raw_file_hash.digest,
        receipt_id="fixture:metadata-v2",
        duplicate=False,
    )
    assert _load_retained_document_ir(store, snapshot.documents[0]) == out.document_ir
    assert len(calls) == 4  # adaptation, direct validator, publisher, retained reader
    refs = project_internal_reference_base(
        document_ir=out.document_ir,
        generation_id="generation:v2",
        source_leaf_ids_by_element={
            e.element_id: ("leaf:" + e.element_id,) for e in out.document_ir.elements
        },
        representation_ids_by_element={
            e.element_id: ("rep:" + e.element_id,) for e in out.document_ir.elements
        },
        parser_component_id="v2",
        parser_artifact_digest=canonical_digest({"test": "v2"}),
    )
    restricted = {e.element_id for e in out.document_ir.elements if e.requires_review}
    assert all(not (set(a.target_element_ids) & restricted) for a in refs.anchors)
    assert full.metadata_context.metadata["diagnostic_padding"] == "unaltered diagnostic " * 110_000


@pytest.mark.parametrize(
    "damage", ["text", "frame", "span_page", "raw_scope", "method", "missing", "downgrade"]
)
def test_metadata_v2_rehashed_semantic_or_missing_proof_refused(tmp_path, damage):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact

    result = _complete_metadata_v2_result(_mixed_provider_text_result(tmp_path))
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    artifacts = dict(out.artifact_payloads)
    record = out.reconstruction
    if damage == "missing":
        artifacts.pop("marker-provider-records")
    elif damage == "downgrade":
        record = record.model_copy(update={"marker_provider_records_hash": None})
    else:
        payload = json.loads(artifacts["marker-provider-records"])
        data = payload["metadata"]["ragi_provider_text"][0]
        if damage == "text":
            data["lines"][0]["spans"][0]["text"] = "forged text"
        elif damage == "frame":
            data["page_bbox"][2] -= 1
        elif damage == "span_page":
            data["lines"][0]["spans"][0]["page_id"] = 0
        elif damage == "method":
            data["lines"][0]["spans"][0]["text_extraction_method"] = "surya"
        else:
            payload["metadata"]["ragi_page_observations"][0]["recovery"] = "unresolved"
        raw = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
        meta = json.loads(artifacts["marker-meta-json"])
        meta["ragi_provider_records"].update(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
        artifacts["marker-provider-records"] = raw
        artifacts["marker-meta-json"] = json.dumps(meta).encode()
        record = record.model_copy(
            update={
                "marker_provider_records_hash": hash_content(
                    raw,
                    domain=HashDomain.raw_bytes,
                    canonicalization_version="marker-provider-records.v2",
                )
            }
        )
        registry = json.loads(artifacts["component-registry"])
        registry["marker"]["marker_meta_sha256"] = hashlib.sha256(
            artifacts["marker-meta-json"]
        ).hexdigest()
        artifacts["component-registry"] = canonical_json_bytes(registry)
        record = record.model_copy(
            update={
                "component_registry_hash": hash_content(
                    artifacts["component-registry"],
                    domain=record.component_registry_hash.domain,
                    canonicalization_version=record.component_registry_hash.canonicalization_version,
                )
            }
        )
    with pytest.raises(ValueError):
        validate_marker_native_artifact(out.document_ir, record, artifacts)


@pytest.mark.parametrize("damage", ["missing", "changed", "symlink"])
def test_metadata_v2_retained_reopen_preserves_transport_obligation(tmp_path, damage):
    from super_rag.library.migration import _load_retained_document_ir

    result = _complete_metadata_v2_result(_mixed_source_observation_result(tmp_path))
    out = adapt_marker_result(
        result,
        source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed",
        document_version="v1",
        run_id=result.preflight.run_id,
    )
    store = DocumentLibraryStore(tmp_path / "v2-reopen")
    store.initialize()
    snapshot = store.publish_document(
        document_ir=out.document_ir,
        projection=out.projection,
        reconstruction=out.reconstruction,
        artifact_payloads=out.artifact_payloads,
        original_name="mixed.pdf",
        ingested_at="2026-10-17T22:00:00Z",
    )
    store.archive_original(
        tmp_path / "mixed.pdf",
        raw_digest=out.document_ir.raw_file_hash.digest,
        receipt_id="v2-reopen",
        duplicate=False,
    )
    assert _load_retained_document_ir(store, snapshot.documents[0]) == out.document_ir
    p = store.root / snapshot.documents[0].artifact_directory / "marker-provider-records.json"
    payload = p.read_bytes()
    p.unlink()
    if damage == "changed":
        p.write_bytes(payload + b" ")
    elif damage == "symlink":
        outside = tmp_path / "outside.json"
        outside.write_bytes(payload)
        p.symlink_to(outside)
    with pytest.raises((ValueError, OSError)):
        _load_retained_document_ir(store, snapshot.documents[0])


def _two_page_provider_metadata_v2_result(tmp_path):
    from copy import deepcopy

    result = _mixed_provider_text_result(tmp_path)
    native = json.loads(result.native_json)
    page = deepcopy(native["children"][1])
    page["id"] = "/page/2/Page/0"
    native["children"].append(page)
    metadata = json.loads(result.marker_meta_json)
    observation = deepcopy(metadata["ragi_page_observations"][0])
    observation["page_index"] = 2
    metadata["ragi_page_observations"].append(observation)
    record = deepcopy(metadata["ragi_provider_text"][0])
    record["page_index"] = 2
    record["lines"][0]["line"]["page_id"] = 2
    record["lines"][0]["spans"][0]["page_id"] = 2
    record["lines"][0]["spans"][0]["text"] = "Second source divider"
    metadata["ragi_provider_text"].append(record)
    preflight = result.preflight.model_copy(update={"page_count": 3})
    return _complete_metadata_v2_result(replace(
        result, native_json=json.dumps(native).encode(),
        marker_meta_json=json.dumps(metadata).encode(), preflight=preflight,
        preflight_payload=reconstruction_json_bytes(preflight),
    ))


@pytest.mark.parametrize("empty", [False, True])
def test_metadata_v2_ordered_and_empty_provider_publication_reopen(tmp_path, empty):
    from super_rag.ingestion.marker_artifacts import validate_marker_native_artifact
    from super_rag.library.migration import _load_retained_document_ir

    result = (_complete_metadata_v2_result(_mixed_source_observation_result(tmp_path))
              if empty else _two_page_provider_metadata_v2_result(tmp_path))
    out = adapt_marker_result(result, source_path=tmp_path / "mixed.pdf",
        document_id="document:mixed", document_version="v1", run_id=result.preflight.run_id)
    store = DocumentLibraryStore(tmp_path / "order-library")
    store.initialize()
    snapshot = store.publish_document(document_ir=out.document_ir, projection=out.projection,
        reconstruction=out.reconstruction, artifact_payloads=out.artifact_payloads,
        original_name="mixed.pdf", ingested_at="2026-10-17T22:30:00Z")
    store.archive_original(tmp_path / "mixed.pdf", raw_digest=out.document_ir.raw_file_hash.digest,
        receipt_id="fixture:ordered-metadata", duplicate=False)
    assert _load_retained_document_ir(store, snapshot.documents[0]) == out.document_ir
    assert [r["page_index"] for r in result.metadata_context.records] == ([] if empty else [1, 2])
    if empty:
        return
    artifacts = dict(out.artifact_payloads)
    payload = json.loads(artifacts["marker-provider-records"])
    payload["metadata"]["ragi_provider_text"].reverse()
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    meta = json.loads(artifacts["marker-meta-json"])
    meta["ragi_provider_records"].update(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
    artifacts["marker-provider-records"] = raw
    artifacts["marker-meta-json"] = json.dumps(meta).encode()
    registry = json.loads(artifacts["component-registry"])
    registry["marker"]["marker_meta_sha256"] = hashlib.sha256(artifacts["marker-meta-json"]).hexdigest()
    artifacts["component-registry"] = canonical_json_bytes(registry)
    reconstruction = out.reconstruction.model_copy(update={
        "marker_provider_records_hash": hash_content(raw, domain=HashDomain.raw_bytes,
            canonicalization_version="marker-provider-records.v2"),
        "component_registry_hash": hash_content(artifacts["component-registry"],
            domain=out.reconstruction.component_registry_hash.domain,
            canonicalization_version=out.reconstruction.component_registry_hash.canonicalization_version),
    })
    with pytest.raises(ValueError, match="order"):
        validate_marker_native_artifact(out.document_ir, reconstruction, artifacts)
    refused = DocumentLibraryStore(tmp_path / "refused-order-library")
    refused.initialize()
    with pytest.raises(ValueError, match="order"):
        refused.publish_document(document_ir=out.document_ir, projection=out.projection,
            reconstruction=reconstruction, artifact_payloads=artifacts,
            original_name="mixed.pdf", ingested_at="2026-10-17T22:30:00Z")
    directory = store.root / snapshot.documents[0].artifact_directory
    for key in ["marker-provider-records", "marker-meta-json", "component-registry"]:
        (directory / (key + ".json")).write_bytes(artifacts[key])
    (directory / "reconstruction.json").write_bytes(reconstruction_json_bytes(reconstruction))
    with pytest.raises(ValueError, match="order"):
        _load_retained_document_ir(store, snapshot.documents[0])


@pytest.mark.parametrize("chars", [None, []])
def test_unlocated_empty_span_line_preserves_record_and_geometry(tmp_path, chars):
    import copy

    from super_rag.ingestion.marker_unlocated_provider import (
        validate_rejected_provider_candidate,
    )

    result = _unlocated_provider_result(tmp_path)
    candidate = json.loads(result.marker_meta_json)["ragi_rejected_provider_text"][0]

    empty = copy.deepcopy(candidate["lines"][0])
    empty["spans"] = []
    empty["chars"] = chars
    empty["line"]["block_id"] = 17
    candidate["lines"].insert(0, empty)
    candidate["invalid_polygons"] = [
        {"line_index": 0, "span_index": None},
        {"line_index": 1, "span_index": None},
        {"line_index": 1, "span_index": 0},
    ]
    before = json.dumps(candidate, sort_keys=True)
    out = validate_rejected_provider_candidate(
        candidate,
        source_sha256=result.source_sha256,
        driver_sha256=result.driver_sha256,
        page_index=1,
        source_page_bbox=[0, 0, 100, 100],
    )
    assert out.text == "\nA"
    assert json.dumps(candidate, sort_keys=True) == before
    expected = hashlib.sha256(
        json.dumps(
            candidate,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    assert out.candidate_sha256 == expected


@pytest.mark.parametrize(
    "bad",
    [
        "chars",
        "spans_type",
        "chars_type",
        "flags",
        "page",
        "polygon",
        "positions",
        "duplicate",
        "all_empty",
    ],
)
def test_unlocated_empty_span_line_keeps_strict_guards(tmp_path, bad):
    import copy

    from super_rag.ingestion.marker_unlocated_provider import (
        validate_rejected_provider_candidate,
    )

    result = _unlocated_provider_result(tmp_path)
    candidate = json.loads(result.marker_meta_json)["ragi_rejected_provider_text"][0]
    empty = copy.deepcopy(candidate["lines"][0])
    empty.update(spans=[], chars=[])
    empty["line"]["block_id"] = 17
    candidate["lines"].insert(0, empty)
    candidate["invalid_polygons"] = [
        {"line_index": 0, "span_index": None},
        {"line_index": 1, "span_index": None},
        {"line_index": 1, "span_index": 0},
    ]
    if bad == "chars":
        empty["chars"] = [[]]
    if bad == "spans_type":
        empty["spans"] = {}
    if bad == "chars_type":
        empty["chars"] = {}
    if bad == "flags":
        empty["line"]["removed"] = True
    if bad == "page":
        empty["line"]["page_id"] = 2
    if bad == "polygon":
        empty["line"]["polygon"] = None
    if bad == "positions":
        candidate["invalid_polygons"].pop(0)
    if bad == "duplicate":
        candidate["lines"].append(copy.deepcopy(empty))
    if bad == "all_empty":
        candidate["lines"] = [empty]
        candidate["invalid_polygons"] = [{"line_index": 0, "span_index": None}]
    with pytest.raises(ValueError):
        validate_rejected_provider_candidate(
            candidate,
            source_sha256=result.source_sha256,
            driver_sha256=result.driver_sha256,
            page_index=1,
            source_page_bbox=[0, 0, 100, 100],
        )
