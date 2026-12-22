"""Retain inert native Marker structure in the existing document artifact bundle."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

from super_rag.corpus.canonical import (
    HashDomain,
    hash_content,
    verify_content,
)
from super_rag.ingestion.contracts import (
    DocumentElement,
    DocumentIR,
    DocumentPreflightRecord,
    DocumentReconstructionRecord,
    ElementType,
    ExtractionAssurance,
    GeometryStatus,
    ParseObservation,
)
from super_rag.ingestion.marker_native import (
    MarkerFigureBlock,
    MarkerNativeDocument,
    parse_marker_native_json,
)
from super_rag.ingestion.marker_page_driver import has_readable_text
from super_rag.ingestion.marker_provider_payload import MarkerMetadataContext
from super_rag.ingestion.marker_unlocated_provider import is_unlocated_provider_identity
from super_rag.ingestion.serialization import RECONSTRUCTION_JSON_VERSION, reconstruction_json_bytes

MAX_MARKER_NATIVE_JSON_BYTES = 128 * 1024 * 1024

UNLOCATED_PROVIDER_POLICY = "literal-provider-text-unlocated-review-required.v1"
UNLOCATED_PROVIDER_CLAIM_SCOPE = "geometry, reading order, headings or named structural relationships inferred from unlocated provider text"
UNLOCATED_PROVIDER_GEOMETRY_REASON = (
    "Genuine provider text has an out-of-page polygon; its source position is unavailable."
)
UNLOCATED_PROVIDER_WARNING = "Literal genuine provider text is retained for review without usable geometry, reading order or structural bindings."
UNLOCATED_PROVIDER_PAGE_WARNING = "Image/navigation content on an unlocated-provider review page is retained for review and excluded from factual retrieval."


def marker_native_artifact(
    native_json: bytes,
    *,
    native: MarkerNativeDocument,
    document_id: str,
    document_version: str,
    raw_file_hash: dict[str, Any],
    source_sha256: str,
    image_names_by_block: Mapping[str, str],
) -> bytes:
    if len(native_json) > MAX_MARKER_NATIVE_JSON_BYTES:
        raise ValueError("Marker native JSON exceeds its byte bound")
    document = json.loads(native_json)
    # The strict native parser already admitted this tree. Preserve all original
    # HTML/coordinates/IDs, replacing only canonical base64 image material with
    # references to the same figure assets the publisher already stores.
    pending = [document]
    while pending:
        node = pending.pop()
        images = node.get("images")
        if images:
            node["images"] = {block_id: image_names_by_block[block_id] for block_id in images}
        pending.extend(node.get("children") or [])
    payload = json.dumps(
        {
            "schema_version": "super-rag-marker-native-artifact.v1",
            "document_id": document_id,
            "document_version": document_version,
            "raw_file_hash": raw_file_hash,
            "source_sha256": source_sha256,
            "original_native_sha256": hashlib.sha256(native_json).hexdigest(),
            "parser_version": native.parser_version,
            "image_storage": "existing-figure-artifact-references",
            "native_document": document,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if len(payload) > MAX_MARKER_NATIVE_JSON_BYTES:
        raise ValueError("Marker native artifact exceeds its byte bound")
    return payload


def marker_unlocated_provider_signal(
    document_ir: DocumentIR,
    reconstruction: DocumentReconstructionRecord,
    *,
    registry_payload: bytes | None = None,
    metadata_payload: bytes | None = None,
    proof_present: bool = False,
) -> bool:
    """Identify a proof obligation, without authenticating or accepting evidence.

    Optional legacy payloads are inspected only for positive feature signals.
    The caller must authenticate all evidence through native validation once a
    signal is present. Missing or unrelated historical artifacts add no obligation.
    """
    if (
        proof_present
        or any(is_unlocated_provider_identity(h) for h in reconstruction.review_record_hashes)
        or any(
            element.element_id.startswith("marker-provider-unlocated:")
            or (element.selected_observation_id or "").startswith(
                "observation:marker-provider-unlocated:"
            )
            for element in document_ir.elements
        )
    ):
        return True

    def optional_object(payload: bytes | None) -> dict[str, Any]:
        if payload is not None:
            try:
                value = json.loads(payload)
            except (ValueError, UnicodeDecodeError):
                return {}
            if isinstance(value, dict):
                return value
        return {}

    registry = optional_object(registry_payload)
    marker = registry.get("marker")
    if registry.get("schema_version") == "super-rag-marker-component-registry.v7" or (
        isinstance(marker, dict) and "unlocated_provider_text_sha256" in marker
    ):
        return True
    metadata = optional_object(metadata_payload)
    rejected = metadata.get("ragi_rejected_provider_text")
    observations = metadata.get("ragi_page_observations")
    if not isinstance(rejected, list) or not isinstance(observations, list):
        return False
    included = set(reconstruction.included_page_indexes)
    unresolved = {
        item["page_index"]
        for item in observations
        if isinstance(item, dict)
        and type(item.get("page_index")) is int
        and item["page_index"] in included
        and item.get("recovery") == "unresolved"
    }
    return any(
        isinstance(item, dict)
        and type(item.get("page_index")) is int
        and item["page_index"] in unresolved
        for item in rejected
    )



def marker_native_artifact_signal(registry_payload: bytes | None) -> bool:
    """Recognize a declared native-artifact obligation without accepting evidence."""
    if registry_payload is None:
        return False
    try:
        registry = json.loads(registry_payload)
    except (ValueError, UnicodeDecodeError):
        return False
    if not isinstance(registry, dict):
        return False
    marker = registry.get("marker")
    return registry.get("schema_version") in {
        "super-rag-marker-component-registry.v2",
        "super-rag-marker-component-registry.v3",
        "super-rag-marker-component-registry.v4",
        "super-rag-marker-component-registry.v5",
        "super-rag-marker-component-registry.v6",
        "super-rag-marker-component-registry.v7",
    } or (isinstance(marker, dict) and "native_artifact_sha256" in marker)


def marker_visual_page_signal(
    reconstruction: DocumentReconstructionRecord,
    *,
    registry_payload: bytes | None = None,
    metadata_payload: bytes | None = None,
    proof_present: bool = False,
) -> bool:
    """Detect a native/visual proof obligation before historical early returns.

    This is classification only. Included unresolved pages require authenticated
    native validation, which then distinguishes visual-only coverage from valid
    unlocated provider text; the latter need not have a visual-review identity.
    Missing unrelated legacy evidence does not create a new requirement.
    """
    if reconstruction.marker_visual_page_reviews_hash is not None or proof_present:
        return True

    def optional_object(payload: bytes | None) -> dict[str, Any]:
        if payload is not None:
            try:
                value = json.loads(payload)
            except (ValueError, UnicodeDecodeError):
                return {}
            if isinstance(value, dict):
                return value
        return {}

    registry = optional_object(registry_payload)
    marker = registry.get("marker")
    if registry.get("schema_version") == "super-rag-marker-component-registry.v6" or (
        isinstance(marker, dict) and "visual_page_reviews_sha256" in marker
    ):
        return True
    observations = optional_object(metadata_payload).get("ragi_page_observations")
    if not isinstance(observations, list):
        return False
    included = set(reconstruction.included_page_indexes)
    return any(
        isinstance(item, dict)
        and type(item.get("page_index")) is int
        and item["page_index"] in included
        and item.get("recovery") == "unresolved"
        for item in observations
    )


def validate_marker_native_artifact(
    document_ir: DocumentIR,
    reconstruction: DocumentReconstructionRecord,
    artifact_payloads: Mapping[str, bytes],
) -> None:
    """Authenticate the native artifact before the publisher writes anything.

    A Marker v1 bundle may omit the native artifact. A v2 component registry
    requires the artifact and its digest.
    """
    provider_payload = artifact_payloads.get("marker-provider-records")
    provider_identity = reconstruction.marker_provider_records_hash
    provider_meta_bytes = artifact_payloads.get("marker-meta-json", b"{}")
    try:
        provider_metadata = json.loads(provider_meta_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError):
        provider_metadata = {}
    if not isinstance(provider_metadata, dict):
        provider_metadata = {}
    provider_declared = "ragi_provider_records" in provider_metadata
    if provider_payload is not None or provider_identity is not None or provider_declared:
        if provider_identity is None or provider_payload is None or not provider_declared:
            raise ValueError("Marker provider transport proof is missing or orphaned")
        if (provider_identity.domain != HashDomain.raw_bytes
                or provider_identity.canonicalization_version not in {"marker-provider-records.v1", "marker-provider-records.v2"}):
            raise ValueError("Marker provider transport identity has an invalid domain or version")
        verify_content(provider_payload, provider_identity)
        if reconstruction.marker_native_artifact_hash is None:
            raise ValueError("Marker provider transport requires native evidence")
    registry_payload = artifact_payloads.get("component-registry")
    payload = artifact_payloads.get("marker-native-json")
    identity = reconstruction.marker_native_artifact_hash
    unlocated_signal = marker_unlocated_provider_signal(
        document_ir,
        reconstruction,
        registry_payload=registry_payload,
        metadata_payload=artifact_payloads.get("marker-meta-json"),
        proof_present="marker-unlocated-provider-text" in artifact_payloads,
    )
    if unlocated_signal and (identity is None or payload is None):
        raise ValueError("unlocated provider text requires authenticated native evidence")
    visual_signal = marker_visual_page_signal(
        reconstruction,
        registry_payload=registry_payload,
        metadata_payload=artifact_payloads.get("marker-meta-json"),
        proof_present="marker-visual-page-reviews" in artifact_payloads,
    )
    if visual_signal and (identity is None or payload is None):
        raise ValueError("Marker visual page evidence requires authenticated native evidence")
    if (
        artifact_payloads.get("marker-visual-page-reviews") is not None
        and reconstruction.marker_visual_page_reviews_hash is None
    ):
        raise ValueError("Marker visual page review lacks its direct reconstruction identity")
    if reconstruction.marker_visual_page_reviews_hash is not None and identity is None:
        raise ValueError("Marker visual page review requires authenticated native evidence")
    if marker_native_artifact_signal(registry_payload) and (identity is None or payload is None):
        raise ValueError("Marker native artifact declared by its registry is missing or unbound")
    if identity is None and payload is None:
        # Historical records and Original publications have no new requirement.
        return
    if registry_payload is None or identity is None:
        raise ValueError(
            "Marker native artifact requires its authenticated component registry and identity"
        )
    try:
        verify_content(registry_payload, reconstruction.component_registry_hash)
    except ValueError as exc:
        raise ValueError("Marker native component registry differs from reconstruction") from exc
    registry = json.loads(registry_payload)
    if not isinstance(registry, dict) or registry.get("schema_version") not in {
        "super-rag-marker-component-registry.v2",
        "super-rag-marker-component-registry.v3",
        "super-rag-marker-component-registry.v4",
        "super-rag-marker-component-registry.v5",
        "super-rag-marker-component-registry.v6",
        "super-rag-marker-component-registry.v7",
    }:
        raise ValueError("Marker native artifact requires its v2 component registry")
    if payload is None:
        raise ValueError("Marker native artifact is required by reconstruction")
    if len(payload) > MAX_MARKER_NATIVE_JSON_BYTES:
        raise ValueError("Marker native artifact exceeds its byte bound")
    try:
        verify_content(payload, identity)
    except ValueError as exc:
        raise ValueError("Marker native artifact differs from reconstruction") from exc
    if hashlib.sha256(payload).hexdigest() != registry["marker"].get("native_artifact_sha256"):
        raise ValueError("Marker native artifact differs from its authenticated digest")
    if registry["schema_version"] in {
        "super-rag-marker-component-registry.v5",
        "super-rag-marker-component-registry.v6",
        "super-rag-marker-component-registry.v7",
    }:
        for artifact_name, digest_name in (
            ("marker-meta-json", "marker_meta_sha256"),
            ("marker-runtime-provenance", "runtime_provenance_sha256"),
        ):
            evidence = artifact_payloads.get(artifact_name)
            if evidence is None or hashlib.sha256(evidence).hexdigest() != registry["marker"].get(
                digest_name
            ):
                raise ValueError("Marker source page evidence is missing or changed")
    ocr = registry["marker"].get("local_ocr", {})
    if ocr.get("enabled"):
        policy = artifact_payloads.get("marker-local-ocr-policy")
        if policy is None or hashlib.sha256(policy).hexdigest() != ocr.get("policy_sha256"):
            raise ValueError("Marker native OCR policy is missing or changed")
    archive = json.loads(payload)
    if (
        archive.get("schema_version") != "super-rag-marker-native-artifact.v1"
        or archive.get("document_id") != document_ir.document_id
        or archive.get("document_version") != document_ir.document_version
        or archive.get("raw_file_hash") != document_ir.raw_file_hash.model_dump(mode="json")
        or archive.get("source_sha256") != registry["marker"].get("source_sha256")
        or archive.get("image_storage") != "existing-figure-artifact-references"
    ):
        raise ValueError("Marker native artifact source binding differs from reconstruction")
    from super_rag.ingestion.marker_provider_payload import hydrate_marker_metadata
    metadata_context = hydrate_marker_metadata(
        artifact_payloads.get("marker-meta-json", b"{}"), provider_payload,
        source_sha256=archive["source_sha256"], driver_sha256=registry["marker"].get("driver_sha256"),
        page_indexes=[p.page_index for p in document_ir.pages])
    if provider_identity is not None and provider_identity.canonicalization_version != metadata_context.payload_version:
        raise ValueError("Marker metadata transport identity version differs from descriptor")
    if provider_payload is not None:
        _validate_external_provider_elements(document_ir, reconstruction, artifact_payloads, registry, archive, metadata_context)
    unlocated_pages = _validate_unlocated_provider_coverage(
        document_ir, reconstruction, artifact_payloads, registry, archive, metadata_context
    )
    _validate_visual_page_coverage(
        document_ir, reconstruction, artifact_payloads, registry, archive, unlocated_pages, metadata_context
    )
    pending = [archive["native_document"]]
    while pending:
        node = pending.pop()
        for name in (node.get("images") or {}).values():
            if not isinstance(name, str) or not name.startswith(
                ("marker-figure-", "marker-unlocated-figure-")
            ):
                raise ValueError("Marker native image reference is invalid")
            image = artifact_payloads.get(name)
            if image is None or not name.endswith(hashlib.sha256(image).hexdigest()):
                raise ValueError("Marker native image reference is missing or changed")
        pending.extend(node.get("children") or [])


def _validate_visual_page_coverage(
    document_ir: DocumentIR,
    reconstruction: DocumentReconstructionRecord,
    artifact_payloads: Mapping[str, bytes],
    registry: dict[str, Any],
    archive: dict[str, Any],
    unlocated_pages: set[int],
    metadata_context: MarkerMetadataContext,
) -> None:
    from super_rag.ingestion.marker_visual_review import (
        BACK_COVER_DOCUMENT_WARNING,
        BACK_COVER_IMAGE_WARNING,
        ReviewedMarkerBackCoverPage,
        ReviewedMarkerImageLabelPage,
        ReviewedMarkerPhotographicScenePage,
        ReviewedMarkerSourceRenderPhotographPage,
        parse_visual_page_reviews,
        validate_visual_page_reviews,
    )

    meta_payload = artifact_payloads.get("marker-meta-json", b"{}")
    meta = metadata_context.metadata
    # Derive required proof from included unresolved source pages independently
    # of the declared review list or registry version. Dropping a review cannot
    # make an otherwise textless nonwhite page complete.
    required = {
        item["page_index"]
        for item in meta.get("ragi_page_observations", [])
        if item.get("recovery") == "unresolved"
        and item.get("page_index") in reconstruction.included_page_indexes
        and item.get("page_index") not in unlocated_pages
    }
    proof = artifact_payloads.get("marker-visual-page-reviews")
    declared = registry["marker"].get("visual_page_reviews_sha256")
    direct_identity = reconstruction.marker_visual_page_reviews_hash
    if direct_identity is not None:
        if proof is None:
            raise ValueError("Marker visual page review is required by reconstruction")
        try:
            verify_content(proof, direct_identity)
        except ValueError as exc:
            raise ValueError("Marker visual page review differs from reconstruction") from exc
    elif proof is not None or declared is not None:
        raise ValueError("Marker visual page review lacks its direct reconstruction identity")
    if not required and proof is None and declared is None and direct_identity is None:
        if registry["schema_version"] == "super-rag-marker-component-registry.v6":
            raise ValueError("Marker visual review registry has no reviewed page")
        return
    if (
        not required
        or proof is None
        or declared is None
        or registry["schema_version"]
        not in {"super-rag-marker-component-registry.v6", "super-rag-marker-component-registry.v7"}
        or hashlib.sha256(proof).hexdigest() != declared
    ):
        raise ValueError("Marker visual page review is missing, changed or unbound")
    reviews = validate_visual_page_reviews(
        parse_visual_page_reviews(proof),
        source_sha256=archive["source_sha256"],
        original_native_sha256=archive["original_native_sha256"],
        native_document=archive["native_document"],
        marker_meta_json=meta_payload,
        metadata_context=metadata_context,
        artifact_payloads=artifact_payloads,
        driver_sha256=registry["marker"].get("driver_sha256"),
    )
    if {review.page_index for review in reviews} != required:
        raise ValueError("Marker visual review does not cover exactly the required pages")
    from super_rag.ingestion.marker_reconstructor import _element_id

    pending = [archive["native_document"]]
    native_kinds = {}
    while pending:
        node = pending.pop()
        native_kinds[node.get("id")] = node.get("block_type")
        pending.extend(node.get("children") or [])
    if (
        "textual or quantitative claims inferred solely from reviewed visual-only pages"
        not in reconstruction.prohibited_claim_scopes
    ):
        raise ValueError("Marker visual review requires its prohibited factual claim scope")
    scene_pages = {
        r.page_index for r in reviews if isinstance(r, ReviewedMarkerPhotographicScenePage)
    }
    if scene_pages:
        scene_warning = (
            "Reviewed photographic pages retain source images; incidental markings remain "
            "untranscribed and transcription completeness is not established: "
            + ", ".join(map(str, sorted(scene_pages)))
        )
        if scene_warning not in document_ir.warnings:
            raise ValueError("reviewed photographic pages require their unresolved-markings warning")
    source_render_pages = {
        r.page_index for r in reviews if isinstance(r, ReviewedMarkerSourceRenderPhotographPage)
    }
    if source_render_pages:
        warning = (
            "Reviewed source photographs lack native images; original PDF page access and empty native provenance are retained, "
            "incidental markings remain untranscribed and transcription completeness is not established: "
            + ", ".join(map(str, sorted(source_render_pages)))
        )
        if warning not in document_ir.warnings:
            raise ValueError("source-render photographic disposition warning is required")
    cover_pages = {r.page_index for r in reviews if isinstance(r, ReviewedMarkerBackCoverPage)}
    if cover_pages and (
        BACK_COVER_DOCUMENT_WARNING + ", ".join(map(str, sorted(cover_pages)))
        not in document_ir.warnings
    ):
        raise ValueError("reviewed back cover requires its untranscribed-branding warning")
    restricted_pages = scene_pages | source_render_pages | cover_pages | {
        r.page_index for r in reviews if isinstance(r, ReviewedMarkerImageLabelPage)
    }
    if restricted_pages and (
        reconstruction.coverage_status.value != "approved_partial"
        or not any(
            not element.requires_review and element.element_type.value != "figure"
            and bool(element.text and element.text.strip()) for element in document_ir.elements
        )
        or reconstruction.quality_metrics is None
        or reconstruction.quality_metrics.unresolved_disagreement_count
        != sum(element.requires_review for element in document_ir.elements)
        or not {"claims sourced only from review-required elements", "document-wide completeness"}
        .issubset(reconstruction.prohibited_claim_scopes)
    ):
        raise ValueError("reviewed image labels require partial coverage and claim restrictions")
    for review in reviews:
        elements = [
            element for element in document_ir.elements if element.page_index == review.page_index
        ]
        if review.page_index in scene_pages and any(
            "Reviewed photograph has incidental markings that remain untranscribed. "
            "Textual and quantitative claims from this image are prohibited." not in element.warnings
            for element in elements
        ):
            raise ValueError("reviewed photographic elements require their unresolved-markings warning")
        if review.page_index in cover_pages and any(
            BACK_COVER_IMAGE_WARNING not in element.warnings for element in elements
        ):
            raise ValueError("reviewed back cover images require their untranscribed-branding warning")
        # Preserve the existing structural image label and digest. These are
        # navigation metadata, not recovered source prose or inferred content.
        expected: dict[str, str | None] = {
            _element_id(review.page_index, block_id): (
                f"{native_kinds[block_id]} on page {review.page_index + 1}\nSource image: sha256:{digest}"
            )
            for block_id, digest in review.located_images.items()
        }
        if isinstance(review, ReviewedMarkerSourceRenderPhotographPage):
            expected = {_element_id(review.page_index, block_id): None for block_id in review.native_empty_blocks}
            from super_rag.ingestion.contracts import BoundingBox
            from super_rag.ingestion.marker_reconstructor import _canonical_bbox

            page_node = archive["native_document"]["children"][review.page_index]
            frame = BoundingBox(x0=review.source_page_bbox[0], y0=review.source_page_bbox[1],
                                x1=review.source_page_bbox[2], y1=review.source_page_bbox[3])
            expected_blocks = []
            for order, node in enumerate(page_node["children"]):
                bbox = BoundingBox(x0=node["bbox"][0], y0=node["bbox"][1],
                                   x1=node["bbox"][2], y1=node["bbox"][3])
                element_id = _element_id(review.page_index, node["id"])
                selected = [e for e in elements if e.element_id == element_id]
                if len(selected) != 1:
                    raise ValueError("source-render empty element identity differs")
                e = selected[0]
                if (e.bounding_box != _canonical_bbox(bbox, frame)
                        or e.geometry_status != GeometryStatus.available
                        or e.reading_order_index != order or e.section_path
                        or e.child_element_ids or e.parent_element_id):
                    raise ValueError("source-render empty element geometry or relationships differ")
                obs = [ParseObservation.model_validate_json(v) for k, v in artifact_payloads.items()
                       if k.startswith("observation-")]
                matched = [o for o in obs if o.observation_id == e.selected_observation_id]
                if (len(matched) != 1 or matched[0].text != ""
                        or matched[0].page_index != review.page_index
                        or matched[0].element_type != ElementType.paragraph
                        or matched[0].bounding_box != e.bounding_box
                        or matched[0].warnings != e.warnings):
                    raise ValueError("source-render empty observation differs")
                expected_blocks.append({
                    "block_id": node["id"], "element_id": element_id, "marker_block_type": "Text",
                    "source_page_bbox": bbox.model_dump(mode="json"), "geometry_status": "available",
                    "geometry_reason": None, "reading_order_index": order,
                    "document_element_type": "paragraph", "requires_review": True,
                    "nested_source_block_ids": [], "nested_source_bboxes": [],
                })
            source_map = json.loads(artifact_payloads["marker-source-map"])
            mapped = [p for p in source_map["pages"] if p["page_index"] == review.page_index]
            if (len(mapped) != 1 or mapped[0]["blocks"] != json.loads(reconstruction_json_bytes(expected_blocks))):
                raise ValueError("source-render empty source-map provenance differs")
            if any(
                "Reviewed source photograph has no retained native image; empty native provenance only. "
                "Textual and quantitative claims from this image are prohibited." not in e.warnings
                for e in elements
            ):
                raise ValueError("source-render empty elements require their exact warning")
        if (
            any(
                (review.page_index in restricted_pages and not element.requires_review)
                or element.element_type.value != ("paragraph" if review.page_index in source_render_pages else "figure")
                or element.extraction_assurance.value != "single_route"
                for element in elements
            )
            or {element.element_id: element.text for element in elements} != expected
        ):
            raise ValueError("Marker visual review conflicts with retained canonical page")


def _validate_unlocated_provider_coverage(
    document_ir, reconstruction, artifacts, registry, archive, metadata_context: MarkerMetadataContext
) -> set[int]:
    from super_rag.ingestion.marker_reconstructor import (
        _box_within_page,
        _canonical_bbox,
        _element_id,
    )
    from super_rag.ingestion.marker_unlocated_provider import (
        parse_unlocated_provider_proof,
        proof_identity,
        validate_unlocated_provider_proof,
    )
    from super_rag.ingestion.marker_visual_review import _native_with_images

    proof_payload = artifacts.get("marker-unlocated-provider-text")
    marker = registry["marker"]
    declared = marker.get("unlocated_provider_text_sha256")
    metadata_payload = artifacts.get("marker-meta-json", b"{}")
    metadata = metadata_context.metadata
    if not isinstance(metadata, dict):
        raise ValueError("invalid unlocated source metadata")
    rejected = metadata.get("ragi_rejected_provider_text", [])
    page_observations = metadata.get("ragi_page_observations", [])
    if (
        not isinstance(rejected, list)
        or not isinstance(page_observations, list)
        or any(
            not isinstance(r, dict)
            or type(r.get("page_index")) is not int
            or not 0 <= r["page_index"] < len(document_ir.pages)
            for r in rejected
        )
        or any(
            not isinstance(o, dict) or type(o.get("page_index")) is not int
            for o in page_observations
        )
    ):
        raise ValueError("invalid unlocated provider page evidence")
    namespace: set[int] = {
        e.page_index
        for e in document_ir.elements
        if e.element_id.startswith("marker-provider-unlocated:")
    }
    unresolved: set[int] = {
        o["page_index"]
        for o in page_observations
        if o.get("recovery") == "unresolved"
        and o.get("page_index") in reconstruction.included_page_indexes
    }
    required: set[int] = {r["page_index"] for r in rejected} & unresolved
    signal = bool(
        proof_payload is not None
        or declared is not None
        or namespace
        or required
        or any(is_unlocated_provider_identity(h) for h in reconstruction.review_record_hashes)
        or registry["schema_version"].endswith(".v7")
    )
    if not signal:
        return set()
    if (
        not required
        or proof_payload is None
        or not declared
        or registry["schema_version"] != "super-rag-marker-component-registry.v7"
        or marker.get("unlocated_provider_text_policy") != UNLOCATED_PROVIDER_POLICY
        or hashlib.sha256(proof_payload).hexdigest() != declared
    ):
        raise ValueError("unlocated provider proof is missing, downgraded or unbound")
    proof_hash = proof_identity(proof_payload)
    typed_review_hashes = [
        h for h in reconstruction.review_record_hashes if is_unlocated_provider_identity(h)
    ]
    if typed_review_hashes != [proof_hash]:
        raise ValueError("unlocated provider proof requires its exact review identity")
    for name, key in (
        ("marker-meta-json", "marker_meta_sha256"),
        ("marker-runtime-provenance", "runtime_provenance_sha256"),
        ("marker-source-map", "source_map_sha256"),
    ):
        if name not in artifacts or hashlib.sha256(artifacts[name]).hexdigest() != marker.get(key):
            raise ValueError("unlocated provider source evidence is missing or changed")
    if "preflight" not in artifacts:
        raise ValueError("unlocated provider requires its preflight")
    verify_content(artifacts["preflight"], reconstruction.preflight_record_hash)
    preflight = DocumentPreflightRecord.model_validate_json(artifacts["preflight"])
    if (
        reconstruction.reconstruction_id != "reconstruction:" + preflight.run_id
        or preflight.raw_file_hash != document_ir.raw_file_hash
    ):
        raise ValueError("unlocated provider run differs from reconstruction")
    native = parse_marker_native_json(
        _native_with_images(archive["native_document"], artifacts, set())
    )
    if len(native.pages) != len(document_ir.pages) or len(native.pages) != preflight.page_count:
        raise ValueError("unlocated native page scope differs")
    if any(has_readable_text(archive["native_document"]["children"][index]) for index in required):
        raise ValueError("unlocated provider page has readable native text")
    for index in required:
        render = [o for o in page_observations if o["page_index"] == index]
        box = native.pages[index].source_page_bbox
        if (
            len(render) != 1
            or set(render[0])
            != {
                "page_index",
                "render_scale",
                "width",
                "height",
                "rgb_sha256",
                "all_white",
                "recovery",
            }
            or type(render[0]["render_scale"]) is not int
            or render[0]["render_scale"] != 2
            or type(render[0]["width"]) is not int
            or type(render[0]["height"]) is not int
            or render[0]["width"] <= 0
            or render[0]["height"] <= 0
            or render[0]["width"] * render[0]["height"]
            > preflight.limits.max_rendered_pixels_per_page
            or abs(render[0]["width"] - math.ceil((box.x1 - box.x0) * 2)) > 1
            or abs(render[0]["height"] - math.ceil((box.y1 - box.y0) * 2)) > 1
            or not isinstance(render[0]["rgb_sha256"], str)
            or len(render[0]["rgb_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in render[0]["rgb_sha256"])
        ):
            raise ValueError("unlocated provider lacks its bounded full-page render evidence")
    proof = parse_unlocated_provider_proof(proof_payload)
    candidates = validate_unlocated_provider_proof(
        proof,
        source_sha256=archive["source_sha256"],
        original_native_sha256=archive["original_native_sha256"],
        marker_meta_json=metadata_payload,
        metadata_context=metadata_context,
        driver_sha256=marker.get("driver_sha256"),
        run_id=preflight.run_id,
        document_id=document_ir.document_id,
        document_version=document_ir.document_version,
        source_page_bboxes={
            p.page_index: [
                p.source_page_bbox.x0,
                p.source_page_bbox.y0,
                p.source_page_bbox.x1,
                p.source_page_bbox.y1,
            ]
            for p in native.pages
        },
        page_indexes=sorted(required),
    )
    if namespace != required:
        raise ValueError("unlocated provider canonical pages differ from required proof")
    provenance = json.loads(artifacts["marker-runtime-provenance"])
    if (
        provenance.get("source_sha256") != archive["source_sha256"]
        or provenance.get("driver_sha256") != proof.driver_sha256
        or provenance.get("source_page_observations") != metadata.get("ragi_page_observations", [])
        or provenance.get("local_ocr", {}).get("enabled") is not True
    ):
        raise ValueError("unlocated provider runtime binding differs")
    required_scopes = {
        "claims sourced only from review-required elements",
        "document-wide completeness",
        UNLOCATED_PROVIDER_CLAIM_SCOPE,
    }
    if (
        not required_scopes.issubset(reconstruction.prohibited_claim_scopes)
        or reconstruction.coverage_status.value != "approved_partial"
    ):
        raise ValueError("unlocated provider requires partial coverage and prohibited claims")
    observations = {}
    for key, payload in artifacts.items():
        if key.startswith("observation-"):
            observation = ParseObservation.model_validate_json(payload)
            identity = hash_content(
                payload,
                domain=HashDomain.canonical_json,
                canonicalization_version=RECONSTRUCTION_JSON_VERSION,
            )
            if (
                identity not in reconstruction.parse_observation_hashes
                or observation.observation_id in observations
            ):
                raise ValueError("unlocated source observation is unbound or duplicated")
            observations[observation.observation_id] = observation
    source_map = json.loads(artifacts["marker-source-map"])
    if source_map.get("source_sha256") != archive["source_sha256"]:
        raise ValueError("unlocated source map identity differs")
    for binding, candidate in zip(proof.pages, candidates, strict=True):
        index = binding.page_index
        canonical_page = document_ir.pages[index]
        native_page = native.pages[index]
        para = DocumentElement(
            element_id=binding.element_id,
            document_id=document_ir.document_id,
            document_version=document_ir.document_version,
            page_index=index,
            element_type=ElementType.paragraph,
            geometry_status=GeometryStatus.unavailable,
            geometry_reason=UNLOCATED_PROVIDER_GEOMETRY_REASON,
            selected_observation_id=binding.observation_id,
            text=candidate.text,
            extraction_assurance=ExtractionAssurance.single_route,
            requires_review=True,
            warnings=[UNLOCATED_PROVIDER_WARNING],
        )
        elements = {e.element_id: e for e in document_ir.elements if e.page_index == index}
        figures = [b for b in native_page.blocks if isinstance(b, MarkerFigureBlock)]
        expected_ids = [_element_id(index, b.block_id) for b in figures] + [binding.element_id]
        if (
            set(elements) != set(expected_ids)
            or canonical_page.element_ids != expected_ids
            or elements.get(binding.element_id) != para
        ):
            raise ValueError("unlocated provider canonical literal text or membership differs")
        if any(
            edge.from_element_id in elements or edge.to_element_id in elements
            for edge in document_ir.reading_order
        ):
            raise ValueError("unlocated review page has inferred relationships")
        selected_observation = observations.get(binding.observation_id)
        if (
            selected_observation is None
            or selected_observation.observation_type.value != "native_text"
            or selected_observation.element_type != ElementType.paragraph
            or selected_observation.text != candidate.text
            or selected_observation.page_index != index
            or selected_observation.document_id != document_ir.document_id
            or selected_observation.document_version != document_ir.document_version
            or selected_observation.parser_id != "marker-pdf-2.0.0"
            or selected_observation.parser_version_or_model_revision != "2.0.0"
            or selected_observation.source_crop_artifact is not None
            or selected_observation.confidence is not None
            or selected_observation.bounding_box is not None
            or selected_observation.coordinate_space_id is not None
            or selected_observation.geometry_status != GeometryStatus.unavailable
            or selected_observation.geometry_reason != UNLOCATED_PROVIDER_GEOMETRY_REASON
            or selected_observation.warnings != [UNLOCATED_PROVIDER_WARNING]
            or selected_observation.parent_observation_ids
        ):
            raise ValueError(
                "unlocated provider observation differs from genuine unknown-confidence text"
            )
        map_pages = [p for p in source_map.get("pages", []) if p.get("page_index") == index]
        if len(map_pages) != 1:
            raise ValueError("unlocated source map page is missing or duplicated")
        entries = map_pages[0].get("blocks", [])
        expected_entry = {
            "element_id": binding.element_id,
            "source": UNLOCATED_PROVIDER_POLICY,
            "provider_candidate_sha256": candidate.candidate_sha256,
            "readable_text": candidate.text,
            "geometry_status": "unavailable",
            "requires_review": True,
        }
        if [e for e in entries if e.get("element_id") == binding.element_id] != [expected_entry]:
            raise ValueError("unlocated provider source map differs")
        for block in figures:
            element = elements[_element_id(index, block.block_id)]
            valid = _box_within_page(block.source_page_bbox, native_page.source_page_bbox)
            text = (
                f"{block.marker_block_type} on page {index + 1}\nSource image: {block.image_sha256}"
                if valid
                else f"Figure image with unavailable source geometry\nImage SHA-256: {block.image_sha256}"
            )
            if (
                element.element_type != ElementType.figure
                or element.text != text
                or element.extraction_assurance != ExtractionAssurance.single_route
                or not element.requires_review
                or element.section_path
                or element.parent_element_id
                or element.child_element_ids
                or element.reading_order_index != block.reading_order_index
                or element.bounding_box
                != (
                    _canonical_bbox(block.source_page_bbox, native_page.source_page_bbox)
                    if valid
                    else None
                )
                or element.coordinate_space_id
                != (canonical_page.geometry.coordinate_space_id if valid else None)
                or element.geometry_status
                != (GeometryStatus.available if valid else GeometryStatus.unavailable)
                or element.geometry_reason
                != (
                    None
                    if valid
                    else "Marker source-page bbox extends outside its declared page bounds."
                )
                or UNLOCATED_PROVIDER_PAGE_WARNING not in element.warnings
            ):
                raise ValueError("unlocated page image/navigation disposition differs")
            image_obs = observations.get(element.selected_observation_id)
            if (
                image_obs is None
                or image_obs.confidence is not None
                or image_obs.text != element.text
                or image_obs.document_id != document_ir.document_id
                or image_obs.document_version != document_ir.document_version
                or image_obs.page_index != index
                or image_obs.parser_id != "marker-pdf-2.0.0"
                or image_obs.parser_version_or_model_revision != "2.0.0"
                or image_obs.observation_type.value != "layout"
                or image_obs.element_type != element.element_type
                or image_obs.bounding_box != element.bounding_box
                or image_obs.coordinate_space_id != element.coordinate_space_id
                or image_obs.geometry_status != element.geometry_status
                or image_obs.geometry_reason != element.geometry_reason
                or image_obs.warnings != element.warnings
                or image_obs.parent_observation_ids
                or image_obs.source_crop_artifact is not None
            ):
                raise ValueError("unlocated image observation differs")
            if [
                e.get("requires_review")
                for e in entries
                if e.get("element_id") == element.element_id
            ] != [True]:
                raise ValueError("unlocated image source map lost review restriction")
    metrics = reconstruction.quality_metrics
    if metrics is None or metrics.unresolved_disagreement_count != sum(
        e.requires_review for e in document_ir.elements
    ):
        raise ValueError("unlocated review count differs from canonical content")
    fraction = sum(
        e.geometry_status == GeometryStatus.available for e in document_ir.elements
    ) / len(document_ir.elements)
    if reconstruction_json_bytes(
        {"fraction": metrics.elements_with_geometry_fraction}
    ) != reconstruction_json_bytes({"fraction": fraction}):
        raise ValueError("unlocated geometry metric differs from actual canonical content")
    return required


def _validate_external_provider_elements(
    document_ir: DocumentIR, reconstruction: DocumentReconstructionRecord,
    artifacts: Mapping[str, bytes], registry: dict[str, Any], archive: dict[str, Any],
    metadata_context: MarkerMetadataContext,
) -> None:
    """Re-derive source records without rerunning extraction or trusting envelope hashes alone."""
    from super_rag.ingestion.marker_provider_payload import ProviderRecordContext
    from super_rag.ingestion.marker_reconstructor import _canonical_bbox, _provider_page_text
    from super_rag.ingestion.marker_visual_review import _native_with_images

    preflight_payload = artifacts.get("preflight")
    if preflight_payload is None:
        raise ValueError("external provider requires retained preflight")
    verify_content(preflight_payload, reconstruction.preflight_record_hash)
    preflight = DocumentPreflightRecord.model_validate_json(preflight_payload)
    if (preflight.raw_file_hash != document_ir.raw_file_hash
            or reconstruction.reconstruction_id != "reconstruction:" + preflight.run_id):
        raise ValueError("external provider preflight source or run differs")
    marker = registry["marker"]
    native = parse_marker_native_json(_native_with_images(archive["native_document"], artifacts, set()))
    if len(native.pages) != len(document_ir.pages) or len(native.pages) != preflight.page_count:
        raise ValueError("external provider page scope differs")
    context = ProviderRecordContext(
        marker_meta_json=artifacts["marker-meta-json"],
        provider_records_json=artifacts["marker-provider-records"],
        source_sha256=archive["source_sha256"], driver_sha256=marker.get("driver_sha256"),
        page_batch_size=marker.get("page_batch_size"), table_recognition=marker.get("table_recognition"),
    )
    derived = _provider_page_text(context, native, metadata_context=metadata_context)
    provenance = json.loads(artifacts["marker-runtime-provenance"])
    expected_provenance = [
        {"page_index": page, "element_id": item[0], "provider_record_sha256": item[3]}
        for page, items in derived.items() for item in items
    ]
    if provenance.get("source_provider_text") != expected_provenance:
        raise ValueError("external provider derived identities differ from runtime evidence")
    elements = {e.element_id: e for e in document_ir.elements
                if e.element_id.startswith("marker-provider:")}
    if set(elements) != {item[0] for items in derived.values() for item in items}:
        raise ValueError("external provider canonical element set differs")
    source_map = json.loads(artifacts["marker-source-map"])
    if source_map.get("source_sha256") != archive["source_sha256"]:
        raise ValueError("external provider source map source differs")
    actual_blocks = [(page["page_index"], b) for page in source_map["pages"] for b in page["blocks"]
                     if b.get("source") == "marker-pdf-provider-pdftext.v1"]
    expected_blocks = []
    observations = {}
    for key, value in artifacts.items():
        if key.startswith("observation-"):
            parsed_observation = ParseObservation.model_validate_json(value)
            if parsed_observation.observation_id in observations:
                raise ValueError("duplicate external provider observation")
            observations[parsed_observation.observation_id] = (parsed_observation, value)
    for index, items in derived.items():
        for ordinal, (element_id, text, source_box, digest) in enumerate(items):
            element = elements[element_id]
            box = _canonical_bbox(source_box, native.pages[index].source_page_bbox)
            observation_id = f"observation:{preflight.run_id}:provider:{index}:{ordinal}"
            if (element.page_index != index or element.text != text
                    or element.bounding_box != box or element.element_type != ElementType.paragraph
                    or element.selected_observation_id != observation_id):
                raise ValueError("external provider canonical text, geometry or observation differs")
            observation, observation_payload = observations.get(observation_id, (None, None))
            if (observation is None or observation_payload is None or observation.text != text or observation.bounding_box != box
                    or observation.page_index != index or observation.element_type != ElementType.paragraph
                    or observation.confidence is not None
                    or observation.coordinate_space_id != element.coordinate_space_id
                    or hash_content(observation_payload, domain=HashDomain.canonical_json,
                                    canonicalization_version=RECONSTRUCTION_JSON_VERSION)
                    not in reconstruction.parse_observation_hashes):
                raise ValueError("external provider parse observation differs")
            expected_blocks.append((index, {"element_id": element_id,
                "source": "marker-pdf-provider-pdftext.v1", "provider_record_sha256": digest,
                "readable_text": text, "source_page_bbox": source_box.model_dump(mode="json")}))
    if reconstruction_json_bytes(actual_blocks) != reconstruction_json_bytes(expected_blocks):
        raise ValueError("external provider source map records differ")
