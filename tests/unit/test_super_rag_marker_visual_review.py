from __future__ import annotations

import base64
import copy
import hashlib
import json

import pytest

from super_rag.ingestion.marker_visual_review import (
    MAX_VISUAL_PAGE_REVIEW_BYTES,
    ReviewedMarkerBackCoverPage,
    ReviewedMarkerVisualPage,
    parse_visual_page_reviews,
    serialize_visual_page_reviews,
    validate_visual_page_reviews,
)
from tests.unit.test_super_rag_marker_reconstructor import _png_bytes


@pytest.fixture
def visual_page():
    image = _png_bytes()
    native = {
        "block_type": "Document",
        "children": [
            {
                "id": "/page/0/Page/1",
                "block_type": "Page",
                "bbox": [0, 0, 100, 100],
                "html": "",
                "images": None,
                "children": [
                    {
                        "id": "/page/0/Picture/0",
                        "block_type": "Picture",
                        "bbox": [1, 1, 99, 99],
                        "html": "",
                        "children": [],
                        "images": {"/page/0/Picture/0": base64.b64encode(image).decode()},
                    }
                ],
            }
        ],
    }
    observation = {
        "page_index": 0,
        "render_scale": 2,
        "width": 200,
        "height": 200,
        "rgb_sha256": "d" * 64,
        "all_white": False,
        "recovery": "unresolved",
    }
    metadata = json.dumps(
        {
            "page_stats": [{"page_id": 0, "text_extraction_method": "pdftext"}],
            "ragi_page_observations": [observation],
            "ragi_provider_text": [],
        }
    ).encode()
    context = dict(
        source_sha256="a" * 64,
        original_native_sha256=hashlib.sha256(json.dumps(native).encode()).hexdigest(),
        native_document=native,
        marker_meta_json=metadata,
        driver_sha256="b" * 64,
    )
    record = ReviewedMarkerVisualPage(
        source_sha256=context["source_sha256"],
        original_native_sha256=context["original_native_sha256"],
        marker_meta_sha256=hashlib.sha256(metadata).hexdigest(),
        driver_sha256=context["driver_sha256"],
        page_index=0,
        source_page_bbox=(0, 0, 100, 100),
        render={k: observation[k] for k in ("render_scale", "width", "height", "rgb_sha256")},
        located_images={"/page/0/Picture/0": hashlib.sha256(image).hexdigest()},
        reviewer_reference="independent-review:fixture",
        reviewed_at="2026-10-16T19:00:00Z",
        review_basis="Reviewed the exact source render and native image.",
        source_observation="Decorative chart without text; retained image is the source evidence.",
    )
    return record, context, image


def test_review_requires_explicit_source_disposition_and_round_trips(visual_page):
    record, context, _ = visual_page
    assert validate_visual_page_reviews((record,), **context) == (record,)
    assert validate_visual_page_reviews((), **context) == ()
    payload = serialize_visual_page_reviews((record,))
    assert len(payload) <= MAX_VISUAL_PAGE_REVIEW_BYTES
    assert parse_visual_page_reviews(payload) == (record,)
    assert serialize_visual_page_reviews(parse_visual_page_reviews(payload)) == payload


def test_same_validation_accepts_authenticated_archive_image_references(visual_page):
    record, context, image = visual_page
    archived = copy.deepcopy(context["native_document"])
    name = "marker-figure-" + hashlib.sha256(image).hexdigest()
    archived["children"][0]["children"][0]["images"] = {"/page/0/Picture/0": name}
    assert validate_visual_page_reviews(
        (record,), **{**context, "native_document": archived}, artifact_payloads={name: image}
    ) == (record,)
    with pytest.raises(ValueError):
        validate_visual_page_reviews(
            (record,), **{**context, "native_document": archived}, artifact_payloads={}
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_sha256", "c" * 64),
        ("original_native_sha256", "c" * 64),
        ("marker_meta_sha256", "c" * 64),
        ("driver_sha256", "c" * 64),
        ("page_index", 1),
        ("source_page_bbox", (0, 0, 99, 100)),
        ("located_images", {"/page/0/Picture/0": "c" * 64}),
    ],
)
def test_review_refuses_stale_source_extraction_page_frame_and_image(visual_page, field, value):
    record, context, _ = visual_page
    with pytest.raises(ValueError):
        validate_visual_page_reviews((record.model_copy(update={field: value}),), **context)


@pytest.mark.parametrize(
    "damage",
    [
        "white",
        "recovered",
        "render",
        "duplicate",
        "provider",
        "native_text",
        "missing_image",
        "unlocated",
        "unaccounted",
        "driver_absent",
    ],
)
def test_review_refuses_missing_or_contradictory_source_evidence(visual_page, damage):
    record, context, _ = visual_page
    context = copy.deepcopy(context)
    metadata = json.loads(context["marker_meta_json"])
    if damage == "white":
        metadata["ragi_page_observations"][0]["all_white"] = True
    elif damage == "recovered":
        metadata["ragi_page_observations"][0]["recovery"] = "force_ocr"
    elif damage == "render":
        metadata["ragi_page_observations"][0]["width"] = 1
    elif damage == "duplicate":
        metadata["ragi_page_observations"].append(dict(metadata["ragi_page_observations"][0]))
    elif damage == "provider":
        metadata["ragi_provider_text"].append(
            {"page_index": 0, "lines": [{"text": "Real source words"}]}
        )
    elif damage == "native_text":
        context["native_document"]["children"][0]["children"].append(
            {
                "id": "/page/0/Text/9",
                "block_type": "Text",
                "bbox": [1, 1, 9, 9],
                "html": "<p>Words</p>",
                "children": [],
                "images": None,
            }
        )
    elif damage == "missing_image":
        context["native_document"]["children"][0]["children"][0]["images"] = {}
    elif damage == "unlocated":
        context["native_document"]["children"][0]["children"][0]["bbox"] = [1, 1, 101, 101]
    elif damage == "unaccounted":
        context["native_document"]["children"][0]["children"].append(
            {
                "id": "/page/0/Table/9",
                "block_type": "Table",
                "bbox": [1, 1, 9, 9],
                "html": "",
                "children": [],
                "images": None,
            }
        )
    else:
        context["driver_sha256"] = None
    context["marker_meta_json"] = json.dumps(metadata).encode()
    record = record.model_copy(
        update={"marker_meta_sha256": hashlib.sha256(context["marker_meta_json"]).hexdigest()}
    )
    with pytest.raises(ValueError):
        validate_visual_page_reviews((record,), **context)


@pytest.mark.parametrize(
    "field,value",
    [
        ("page_index", True),
        ("source_page_bbox", (0, 0, float("nan"), 100)),
        ("review_basis", " "),
        ("source_observation", ""),
        ("reviewer_reference", " "),
        ("reviewed_at", "2026-10-16T19:00:00"),
        ("located_images", {}),
    ],
)
def test_review_contract_is_strict_and_requires_a_review(visual_page, field, value):
    record, _, _ = visual_page
    with pytest.raises(ValueError):
        ReviewedMarkerVisualPage.model_validate({**record.model_dump(), field: value})


def test_duplicate_stale_and_oversized_review_artifacts_refuse(visual_page):
    record, context, _ = visual_page
    with pytest.raises(ValueError):
        serialize_visual_page_reviews((record, record))
    with pytest.raises(ValueError):
        validate_visual_page_reviews((record, record), **context)
    with pytest.raises(ValueError):
        parse_visual_page_reviews(b" " * (MAX_VISUAL_PAGE_REVIEW_BYTES + 1))
    payload = json.loads(serialize_visual_page_reviews((record,)))
    payload["reviews"][0]["source_sha256"] = "c" * 64
    with pytest.raises(ValueError):
        validate_visual_page_reviews(
            parse_visual_page_reviews(json.dumps(payload).encode()), **context
        )


def test_nonwhite_label_cannot_override_known_white_rgb_digest(visual_page):
    record, context, _ = visual_page
    metadata = json.loads(context["marker_meta_json"])
    digest = hashlib.sha256(b"\xff" * (200 * 200 * 3)).hexdigest()
    metadata["ragi_page_observations"][0]["rgb_sha256"] = digest
    context = {**context, "marker_meta_json": json.dumps(metadata).encode()}
    record = record.model_copy(
        update={
            "marker_meta_sha256": hashlib.sha256(context["marker_meta_json"]).hexdigest(),
            "render": record.render.model_copy(update={"rgb_sha256": digest}),
        }
    )
    with pytest.raises(ValueError):
        validate_visual_page_reviews((record,), **context)


def test_unrelated_unlocated_archive_image_does_not_change_reviewed_page(visual_page):
    record, context, image = visual_page
    native = copy.deepcopy(context["native_document"])
    other = copy.deepcopy(native["children"][0])
    other["id"] = "/page/1/Page/1"
    other["children"][0]["id"] = "/page/1/Picture/0"
    other["children"][0]["bbox"] = [1, 1, 101, 101]
    digest = hashlib.sha256(image).hexdigest()
    located = "marker-figure-" + digest
    unlocated = "marker-unlocated-figure-" + digest
    other["children"][0]["images"] = {"/page/1/Picture/0": unlocated}
    native["children"].append(other)
    native["children"][0]["children"][0]["images"] = {"/page/0/Picture/0": located}
    artifacts = {located: image, unlocated: image}
    assert validate_visual_page_reviews(
        (record,), **{**context, "native_document": native}, artifact_payloads=artifacts
    ) == (record,)
    native["children"][0]["children"][0]["images"] = {"/page/0/Picture/0": unlocated}
    with pytest.raises(ValueError):
        validate_visual_page_reviews(
            (record,), **{**context, "native_document": native}, artifact_payloads=artifacts
        )


def test_artifact_bounds_duplicate_json_keys_and_image_tamper_refuse(visual_page):
    record, context, image = visual_page
    with pytest.raises(ValueError):
        parse_visual_page_reviews(
            b'{"schema_version":"marker-visual-page-reviews.v1","reviews":[],"reviews":[]}'
        )
    with pytest.raises(ValueError):
        serialize_visual_page_reviews(
            tuple(record.model_copy(update={"page_index": index}) for index in range(101))
        )
    native = copy.deepcopy(context["native_document"])
    name = "marker-figure-" + hashlib.sha256(image).hexdigest()
    native["children"][0]["children"][0]["images"] = {"/page/0/Picture/0": name}
    with pytest.raises(ValueError):
        validate_visual_page_reviews(
            (record,),
            **{**context, "native_document": native},
            artifact_payloads={name: image + b"changed"},
        )


def test_archived_visual_review_retains_native_null_leaf_children(visual_page):
    record, context, image = visual_page
    raw = copy.deepcopy(context["native_document"])
    raw["children"][0]["children"][0]["children"] = None
    digest = hashlib.sha256(json.dumps(raw).encode()).hexdigest()
    record = record.model_copy(update={"original_native_sha256": digest})
    archived = copy.deepcopy(raw)
    name = "marker-figure-" + hashlib.sha256(image).hexdigest()
    archived["children"][0]["children"][0]["images"] = {"/page/0/Picture/0": name}
    assert validate_visual_page_reviews(
        (record,),
        **{**context, "original_native_sha256": digest, "native_document": archived},
        artifact_payloads={name: image},
    ) == (record,)


@pytest.fixture
def unlocated_candidate():
    def block(kind, text=None):
        value = {
            "page_id": 0,
            "block_type": kind,
            "block_id": None,
            "removed": False,
            "ignore_for_output": False,
            "polygon": {"polygon": [[-1, 0], [10, 0], [10, 10], [-1, 10]], "bbox": [-1, 0, 10, 10]},
            "text_extraction_method": "pdftext" if kind == "2" else None,
        }
        if text is not None:
            value["text"] = text
        return value

    return {
        "source_sha256": "a" * 64,
        "driver_sha256": "b" * 64,
        "page_index": 0,
        "page_bbox": [0, 0, 100, 100],
        "reason": "polygon_outside_source_page",
        "invalid_polygons": [
            {"line_index": 0, "span_index": None},
            {"line_index": 0, "span_index": 0},
        ],
        "lines": [{"line": block("1"), "spans": [block("2", "A")], "chars": [[]]}],
    }


def test_unlocated_provider_literal_candidate_and_identity(unlocated_candidate):
    from super_rag.ingestion.marker_unlocated_provider import validate_rejected_provider_candidate

    result = validate_rejected_provider_candidate(
        unlocated_candidate,
        source_sha256="a" * 64,
        driver_sha256="b" * 64,
        page_index=0,
        source_page_bbox=(0, 0, 100, 100),
    )
    assert result.text == "A"
    assert result.page_index == 0
    assert len(result.candidate_sha256) == 64


@pytest.mark.parametrize(
    "mutation",
    [
        "later_page",
        "later_nan",
        "boolean",
        "method",
        "bbox",
        "positions",
        "empty",
        "source",
        "driver",
    ],
)
def test_unlocated_provider_rejects_entire_bad_candidate(unlocated_candidate, mutation):
    from super_rag.ingestion.marker_unlocated_provider import validate_rejected_provider_candidate

    value = copy.deepcopy(unlocated_candidate)
    span = value["lines"][0]["spans"][0]
    if mutation.startswith("later"):
        span = copy.deepcopy(span)
        value["lines"][0]["spans"].append(span)
        value["invalid_polygons"].append({"line_index": 0, "span_index": 1})
    if mutation == "later_page":
        span["page_id"] = 1
    elif mutation == "later_nan":
        span["polygon"]["polygon"][0][0] = float("nan")
    elif mutation == "boolean":
        span["polygon"]["bbox"][1] = False
    elif mutation == "method":
        span["text_extraction_method"] = "surya"
    elif mutation == "bbox":
        span["polygon"]["bbox"][0] = 0
    elif mutation == "positions":
        value["invalid_polygons"].pop()
    elif mutation == "empty":
        span["text"] = " "
    elif mutation == "source":
        value["source_sha256"] = "c" * 64
    elif mutation == "driver":
        value["driver_sha256"] = "c" * 64
    with pytest.raises(ValueError):
        validate_rejected_provider_candidate(
            value,
            source_sha256="a" * 64,
            driver_sha256="b" * 64,
            page_index=0,
            source_page_bbox=(0, 0, 100, 100),
        )


def _unlocated_context(candidate):
    return dict(
        source_sha256="a" * 64,
        original_native_sha256="c" * 64,
        driver_sha256="b" * 64,
        run_id="run:unlocated",
        document_id="document:unlocated",
        document_version="version:1",
        source_page_bboxes={0: (0, 0, 100, 100)},
        page_indexes=[0],
        marker_meta_json=json.dumps(
            {
                "ragi_rejected_provider_text": [candidate],
                "ragi_page_observations": [
                    {"page_index": 0, "all_white": False, "recovery": "unresolved"}
                ],
                "ragi_provider_text": [],
            }
        ).encode(),
    )


def test_unlocated_provider_preserves_all_literal_companions(unlocated_candidate):
    from super_rag.ingestion.marker_unlocated_provider import validate_rejected_provider_candidate

    value = copy.deepcopy(unlocated_candidate)
    companion = copy.deepcopy(value["lines"][0])
    companion["spans"][0]["text"] = "  companion\r\ntext "
    for block in [companion["line"], companion["spans"][0]]:
        block["polygon"] = {"polygon": [[1, 1], [10, 1], [10, 10], [1, 10]], "bbox": [1, 1, 10, 10]}
    value["lines"].append(companion)
    result = validate_rejected_provider_candidate(
        value,
        source_sha256="a" * 64,
        driver_sha256="b" * 64,
        page_index=0,
        source_page_bbox=(0, 0, 100, 100),
    )
    assert result.text == "A\n  companion\r\ntext "
    assert result.text_sha256 == hashlib.sha256(result.text.encode()).hexdigest()


def test_unlocated_provider_proof_roundtrip_and_namespaced_identity(unlocated_candidate):
    from super_rag.ingestion.marker_unlocated_provider import (
        build_unlocated_provider_proof,
        parse_unlocated_provider_proof,
        serialize_unlocated_provider_proof,
        validate_unlocated_provider_proof,
    )

    context = _unlocated_context(unlocated_candidate)
    proof = build_unlocated_provider_proof(**context)
    payload = serialize_unlocated_provider_proof(proof)
    assert parse_unlocated_provider_proof(payload) == proof
    assert validate_unlocated_provider_proof(proof, **context)[0].text == "A"
    assert proof.pages[0].element_id.startswith("marker-provider-unlocated:0:")
    assert proof.pages[0].observation_id.startswith("observation:marker-provider-unlocated:0:")
    assert "lines" not in json.loads(payload)
    assert json.loads(payload)["pages"][0]["source_page_bbox"] == ["0.0", "0.0", "100.0", "100.0"]


@pytest.mark.parametrize(
    "key",
    [
        "source_sha256",
        "original_native_sha256",
        "driver_sha256",
        "run_id",
        "document_id",
        "document_version",
        "marker_meta_json",
    ],
)
def test_unlocated_provider_proof_refuses_stale_binding(unlocated_candidate, key):
    from super_rag.ingestion.marker_unlocated_provider import (
        build_unlocated_provider_proof,
        validate_unlocated_provider_proof,
    )

    context = _unlocated_context(unlocated_candidate)
    proof = build_unlocated_provider_proof(**context)
    context[key] = context[key] + (b" " if isinstance(context[key], bytes) else "x")
    with pytest.raises(ValueError):
        validate_unlocated_provider_proof(proof, **context)


@pytest.mark.parametrize(
    "mutation",
    [
        "text",
        "element",
        "observation",
        "duplicate",
        "downgrade",
        "missing",
        "numeric_frame",
        "bool_page",
    ],
)
def test_unlocated_provider_proof_refuses_tamper(unlocated_candidate, mutation):
    from super_rag.ingestion.marker_unlocated_provider import (
        build_unlocated_provider_proof,
        parse_unlocated_provider_proof,
        serialize_unlocated_provider_proof,
        validate_unlocated_provider_proof,
    )

    context = _unlocated_context(unlocated_candidate)
    proof = build_unlocated_provider_proof(**context)
    value = json.loads(serialize_unlocated_provider_proof(proof))
    if mutation == "text":
        value["pages"][0]["text_sha256"] = "d" * 64
    elif mutation == "element":
        value["pages"][0]["element_id"] = "/page/0/Text/0"
    elif mutation == "observation":
        value["pages"][0]["observation_id"] = "observation:invented"
    elif mutation == "duplicate":
        value["pages"].append(copy.deepcopy(value["pages"][0]))
    elif mutation == "downgrade":
        value["schema_version"] = "marker-unlocated-provider-text.v0"
    elif mutation == "missing":
        del value["driver_sha256"]
    elif mutation == "numeric_frame":
        value["pages"][0]["source_page_bbox"] = [0, 0, 100, 100]
    elif mutation == "bool_page":
        value["pages"][0]["page_index"] = False
    from super_rag.corpus.canonical import canonical_json_bytes

    with pytest.raises(ValueError):
        modified = parse_unlocated_provider_proof(canonical_json_bytes(value))
        validate_unlocated_provider_proof(modified, **context)


@pytest.mark.parametrize(
    "mutation",
    ["white", "recovered", "accepted", "duplicate", "missing_frame", "duplicate_requested"],
)
def test_unlocated_provider_requires_disjoint_unresolved_page(unlocated_candidate, mutation):
    from super_rag.ingestion.marker_unlocated_provider import build_unlocated_provider_proof

    context = _unlocated_context(unlocated_candidate)
    meta = json.loads(context["marker_meta_json"])
    if mutation == "white":
        meta["ragi_page_observations"][0]["all_white"] = True
    elif mutation == "recovered":
        meta["ragi_page_observations"][0]["recovery"] = "force_ocr"
    elif mutation == "accepted":
        meta["ragi_provider_text"] = [{"page_index": 0}]
    elif mutation == "duplicate":
        meta["ragi_rejected_provider_text"].append(copy.deepcopy(unlocated_candidate))
    elif mutation == "missing_frame":
        context["source_page_bboxes"] = {}
    elif mutation == "duplicate_requested":
        context["page_indexes"] = [0, 0]
    context["marker_meta_json"] = json.dumps(meta).encode()
    with pytest.raises(ValueError):
        build_unlocated_provider_proof(**context)


@pytest.mark.parametrize(
    "bound,value",
    [
        ("MAX_CANDIDATE_BYTES", 10),
        ("MAX_PROVIDER_LINES", 0),
        ("MAX_PROVIDER_SPANS", 0),
        ("MAX_PROVIDER_TEXT", 0),
    ],
)
def test_unlocated_provider_refuses_bounds_without_truncation(
    unlocated_candidate, monkeypatch, bound, value
):
    import super_rag.ingestion.marker_unlocated_provider as module

    monkeypatch.setattr(module, bound, value)
    with pytest.raises(ValueError):
        module.validate_rejected_provider_candidate(
            unlocated_candidate,
            source_sha256="a" * 64,
            driver_sha256="b" * 64,
            page_index=0,
            source_page_bbox=(0, 0, 100, 100),
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate_span",
        "duplicate_line",
        "no_violation",
        "bool_page",
        "bool_position",
        "unknown_key",
        "wrong_kind",
        "removed",
        "ignored",
        "flag",
        "unknown_source_digest",
    ],
)
def test_unlocated_provider_strict_whole_candidate_refusals(unlocated_candidate, mutation):
    from super_rag.ingestion.marker_unlocated_provider import validate_rejected_provider_candidate

    value = copy.deepcopy(unlocated_candidate)
    span = value["lines"][0]["spans"][0]
    source = "a" * 64
    if mutation == "duplicate_span":
        value["lines"][0]["spans"].append(copy.deepcopy(span))
        value["lines"][0]["chars"].append([])
        value["invalid_polygons"].append({"line_index": 0, "span_index": 1})
    elif mutation == "duplicate_line":
        value["lines"].append(copy.deepcopy(value["lines"][0]))
        value["invalid_polygons"].extend(
            [{"line_index": 1, "span_index": None}, {"line_index": 1, "span_index": 0}]
        )
    elif mutation == "no_violation":
        for block in (span, value["lines"][0]["line"]):
            block["polygon"] = {
                "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]],
                "bbox": [0, 0, 10, 10],
            }
        value["invalid_polygons"] = []
    elif mutation == "bool_page":
        value["page_index"] = False
    elif mutation == "bool_position":
        value["invalid_polygons"][0]["line_index"] = False
    elif mutation == "unknown_key":
        value["transcription"] = "guessed"
    elif mutation == "wrong_kind":
        span["block_type"] = "Text"
    elif mutation == "removed":
        span["removed"] = True
    elif mutation == "ignored":
        span["ignore_for_output"] = True
    elif mutation == "flag":
        span["has_superscript"] = 1
    elif mutation == "unknown_source_digest":
        source = value["source_sha256"] = "not-a-hash"
    with pytest.raises(ValueError):
        validate_rejected_provider_candidate(
            value,
            source_sha256=source,
            driver_sha256="b" * 64,
            page_index=0,
            source_page_bbox=(0, 0, 100, 100),
        )


def test_unlocated_provider_accepts_genuine_optional_character_records(unlocated_candidate):
    from super_rag.ingestion.marker_unlocated_provider import validate_rejected_provider_candidate

    unlocated_candidate["lines"][0]["chars"] = None
    assert (
        validate_rejected_provider_candidate(
            unlocated_candidate,
            source_sha256="a" * 64,
            driver_sha256="b" * 64,
            page_index=0,
            source_page_bbox=(0, 0, 100, 100),
        ).text
        == "A"
    )


def test_unlocated_provider_metadata_duplicate_keys_refuse(unlocated_candidate):
    from super_rag.ingestion.marker_unlocated_provider import build_unlocated_provider_proof

    context = _unlocated_context(unlocated_candidate)
    context["marker_meta_json"] = (
        context["marker_meta_json"][:-1] + b', "ragi_rejected_provider_text": []}'
    )
    with pytest.raises(ValueError, match="duplicate"):
        build_unlocated_provider_proof(**context)


def test_unlocated_provider_typed_identity_separates_generic_reviews(unlocated_candidate):
    from super_rag.corpus.canonical import HashDomain, hash_content, verify_content
    from super_rag.ingestion.marker_unlocated_provider import (
        build_unlocated_provider_proof,
        is_unlocated_provider_identity,
        proof_identity,
        serialize_unlocated_provider_proof,
    )

    payload = serialize_unlocated_provider_proof(
        build_unlocated_provider_proof(**_unlocated_context(unlocated_candidate))
    )
    identity = proof_identity(payload)
    generic = hash_content(
        payload, domain=HashDomain.canonical_json, canonicalization_version="canonical-json-nfc-v1"
    )
    assert identity.domain == HashDomain.canonical_json
    assert identity.canonicalization_version == "marker-unlocated-provider-text.v1"
    assert identity != generic
    assert identity.digest != generic.digest
    assert is_unlocated_provider_identity(identity)
    assert not is_unlocated_provider_identity(generic)
    verify_content(payload, identity)
    with pytest.raises(ValueError):
        verify_content(payload.replace(b"run:unlocated", b"run:modified!"), identity)


@pytest.mark.parametrize(
    "domain,version,expected",
    [
        ("canonical_json", "marker-unlocated-provider-text.v1", True),
        ("raw_bytes", "marker-unlocated-provider-text.v1", False),
        ("projection_text", "marker-unlocated-provider-text.v1", False),
        ("canonical_json", "marker-unlocated-provider-text.v0", False),
        ("canonical_json", "super-rag-reconstruction-record.v1", False),
    ],
)
def test_unlocated_provider_identity_requires_domain_and_version(domain, version, expected):
    from super_rag.corpus.canonical import HashDomain, hash_content
    from super_rag.ingestion.marker_unlocated_provider import is_unlocated_provider_identity

    identity = hash_content(b"{}", domain=HashDomain(domain), canonicalization_version=version)
    assert is_unlocated_provider_identity(identity) is expected


def test_unlocated_provider_identity_refuses_nonproof_bytes():
    from super_rag.ingestion.marker_unlocated_provider import proof_identity

    with pytest.raises(ValueError):
        proof_identity(b"{}")


def _image_label_review(record):
    payload = json.loads(serialize_visual_page_reviews((record,)))
    payload["schema_version"] = "marker-visual-page-reviews.v2"
    item = payload["reviews"][0]
    item["schema_version"] = "reviewed-marker-image-label-page.v1"
    item["source_observation"] = (
        "Visible branding is retained in its source image, not recovered text."
    )
    item["semantic_disposition"] = "reviewed_image_label_only"
    item["labels"] = [
        {
            "image_id": next(iter(record.located_images)),
            "image_sha256": next(iter(record.located_images.values())),
            "literal_text": "WORLD BANK GROUP",
            "geometry_status": "unknown",
        }
    ]
    return parse_visual_page_reviews(json.dumps(payload).encode())[0]


def test_image_label_disposition_is_distinct_and_does_not_widen_v1(visual_page):
    record, context, _ = visual_page
    old = serialize_visual_page_reviews((record,))
    label = _image_label_review(record)
    assert validate_visual_page_reviews((label,), **context) == (label,)
    encoded = serialize_visual_page_reviews((label,))
    assert json.loads(encoded)["schema_version"] == "marker-visual-page-reviews.v2"
    assert serialize_visual_page_reviews(parse_visual_page_reviews(encoded)) == encoded
    assert serialize_visual_page_reviews((record,)) == old
    forged = json.loads(encoded)
    forged["schema_version"] = "marker-visual-page-reviews.v1"
    with pytest.raises(ValueError):
        parse_visual_page_reviews(json.dumps(forged).encode())


@pytest.mark.parametrize("damage", ["image_id", "image_sha256", "empty", "geometry", "duplicate"])
def test_image_label_annotation_binding_refuses_damage(visual_page, damage):
    record, context, _ = visual_page
    label = _image_label_review(record)
    payload = json.loads(serialize_visual_page_reviews((label,)))
    item = payload["reviews"][0]
    if damage == "image_id":
        item["labels"][0]["image_id"] = "/page/99/Picture/0"
    elif damage == "image_sha256":
        item["labels"][0]["image_sha256"] = "f" * 64
    elif damage == "empty":
        item["labels"][0]["literal_text"] = "   "
    elif damage == "geometry":
        item["labels"][0]["geometry_status"] = "available"
    else:
        item["labels"] *= 2
    with pytest.raises(ValueError):
        validate_visual_page_reviews(
            parse_visual_page_reviews(json.dumps(payload).encode()), **context
        )


@pytest.mark.parametrize(
    "damage",
    ["source_sha256", "original_native_sha256", "marker_meta_sha256", "driver_sha256", "render"],
)
def test_image_label_rehashed_envelope_still_binds_source_evidence(visual_page, damage):
    record, context, _ = visual_page
    payload = json.loads(serialize_visual_page_reviews((_image_label_review(record),)))
    if damage == "render":
        payload["reviews"][0]["render"]["rgb_sha256"] = "f" * 64
    else:
        payload["reviews"][0][damage] = "f" * 64
    with pytest.raises(ValueError):
        validate_visual_page_reviews(
            parse_visual_page_reviews(json.dumps(payload).encode()), **context
        )


def _scene_review(record):
    envelope = json.loads(serialize_visual_page_reviews((record,)))
    envelope["schema_version"] = "marker-visual-page-reviews.v3"
    envelope["reviews"][0].update(
        schema_version="reviewed-marker-photographic-scene-page.v1",
        semantic_disposition="reviewed_photograph_with_untranscribed_incidental_markings",
        markings_status="present_untranscribed",
        transcription_completeness="not_established",
        markings_geometry="unknown",
        content_kind="photograph_without_document_text_or_data_panels",
    )
    return parse_visual_page_reviews(json.dumps(envelope).encode())[0]


def _back_cover_review(record):
    return ReviewedMarkerBackCoverPage(
        **record.model_dump(exclude={"schema_version"}),
        content_kind="back_cover_artwork_with_unreadable_branding",
        transcription_completeness="not_established",
        branding_image_id=next(iter(record.located_images)),
    )


def test_back_cover_review_authenticates_its_final_page_and_branding_image(visual_page):
    old, context, _ = visual_page
    review = _back_cover_review(old)
    payload = serialize_visual_page_reviews((review,))
    assert json.loads(payload)["schema_version"] == "marker-visual-page-reviews.v5"
    assert validate_visual_page_reviews(parse_visual_page_reviews(payload), **context) == (review,)
    with pytest.raises(ValueError, match="branding must bind a retained image"):
        serialize_visual_page_reviews((review.model_copy(update={"branding_image_id": "other-image"}),))

    native = copy.deepcopy(context["native_document"])
    native["children"].append({
        "id": "/page/1/Page/1", "block_type": "Page", "bbox": [0, 0, 100, 100],
        "html": "", "images": None, "children": [],
    })
    with pytest.raises(ValueError, match="requires the final page"):
        validate_visual_page_reviews((review,), **{**context, "native_document": native})


def test_scene_public_parse_preserves_old_versions(visual_page):
    record, context, _ = visual_page
    old1 = serialize_visual_page_reviews((record,))
    old2 = serialize_visual_page_reviews((_image_label_review(record),))
    scene = _scene_review(record)
    assert validate_visual_page_reviews((scene,), **context) == (scene,)
    payload = serialize_visual_page_reviews((scene,))
    assert json.loads(payload)["schema_version"] == "marker-visual-page-reviews.v3"
    assert serialize_visual_page_reviews(parse_visual_page_reviews(payload)) == payload
    assert serialize_visual_page_reviews((record,)) == old1
    assert serialize_visual_page_reviews((_image_label_review(record),)) == old2


@pytest.mark.parametrize("damage", ["downgrade1", "downgrade2", "labels", "geometry", "complete", "kind", "disposition", "source_sha256", "original_native_sha256", "marker_meta_sha256", "driver_sha256", "render", "image"])
def test_scene_proof_refuses_semantic_or_bound_tamper(visual_page, damage):
    record, context, _ = visual_page
    envelope = json.loads(serialize_visual_page_reviews((_scene_review(record),)))
    item = envelope["reviews"][0]
    if damage.startswith("downgrade"):
        envelope["schema_version"] = "marker-visual-page-reviews.v" + damage[-1]
    elif damage == "labels":
        item["labels"] = [{"literal_text": "invented"}]
    elif damage == "geometry":
        item["markings_geometry"] = "measured"
    elif damage == "complete":
        item["transcription_completeness"] = "complete"
    elif damage == "kind":
        item["content_kind"] = "table"
    elif damage == "disposition":
        item.pop("semantic_disposition")
    elif damage == "render":
        item["render"]["rgb_sha256"] = "f" * 64
    elif damage == "image":
        item["located_images"] = {"/page/99/Picture/1": "f" * 64}
    else:
        item[damage] = "f" * 64
    with pytest.raises(ValueError):
        validate_visual_page_reviews(parse_visual_page_reviews(json.dumps(envelope).encode()), **context)


@pytest.mark.parametrize("damage", ["white", "recovered", "render", "duplicate", "provider", "native_text", "missing_image", "unlocated", "unaccounted", "driver_absent"])
def test_scene_reuses_strict_native_and_provider_guards(visual_page, damage):
    record, context, payload = visual_page
    test_review_refuses_missing_or_contradictory_source_evidence(
        (_scene_review(record), context, payload), damage
    )


def test_scene_duplicate_or_overlapping_dispositions_refuse(visual_page):
    record, _, _ = visual_page
    scene = _scene_review(record)
    for records in ((scene, scene), (scene, record), (scene, _image_label_review(record))):
        with pytest.raises(ValueError):
            serialize_visual_page_reviews(records)
