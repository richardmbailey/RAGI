"""Run pinned Marker page ranges in one bounded process, retaining original page records.

This file is staged into the contained job and runs with the isolated Marker Python.
No Marker/model import occurs in the application process.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import math
import sys
from contextlib import contextmanager, nullcontext
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


def _normalize_empty_page_identity(
    page: dict[str, Any], *, evidence: list[dict[str, Any]], force_ocr: bool,
) -> None:
    """Marker omits the allocation suffix on a PageGroup with no allocated blocks."""
    identifier = page.get("id")
    if not isinstance(identifier, str):
        return
    parts = identifier.split("/")
    if len(parts) != 3 or parts[:2] != ["", "page"]:
        return
    page_number = parts[2]
    frame = page.get("bbox")
    if (
        not page_number.isascii()
        or not page_number.isdigit()
        or str(int(page_number)) != page_number
        or page.get("block_type") != "Page"
        or page.get("children") != []
        or page.get("html") != ""
        or page.get("images") not in (None, {})
        or not isinstance(frame, list)
        or len(frame) != 4
        or any(type(value) not in (int, float) or not math.isfinite(value) for value in frame)
        or frame[0] >= frame[2]
        or frame[1] >= frame[3]
    ):
        raise ValueError("unallocated Marker page identity must be an empty source page with a valid frame")
    normalized = f"{identifier}/Page/0"
    page["id"] = normalized
    evidence.append({
        "page_index": int(page_number), "original_id": identifier,
        "normalized_id": normalized, "force_ocr": force_ocr,
    })


def merge_page_batches(batches: list[dict[str, Any]], page_count: int) -> dict[str, Any]:
    if not batches:
        raise ValueError("no Marker page output")
    pages = [page for batch in batches for page in batch["children"]]
    indexes = []
    for page in pages:
        parts = page.get("id", "").split("/")
        if (
            len(parts) < 4
            or parts[1] != "page"
            or not parts[2].isascii()
            or not parts[2].isdigit()
            or page.get("block_type") != "Page"
        ):
            raise ValueError("invalid original Marker page identity")
        indexes.append(int(parts[2]))
    if indexes != list(range(page_count)):
        raise ValueError("Marker page batches omit, duplicate or reorder source pages")
    merged = dict(batches[0])
    merged["children"] = pages
    return merged


RENDER_SCALE = 2
MAX_RENDERED_PIXELS_PER_PAGE = 50_000_000
_FIGURE_TYPES = frozenset({"Figure", "Picture", "Diagram", "FigureGroup"})


class _VisibleText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "template", "noscript"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style", "template", "noscript"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _nodes(node):
    yield node
    for child in node.get("children") or []:
        yield from _nodes(child)


def has_readable_text(page: dict[str, Any]) -> bool:
    for node in _nodes(page):
        if node.get("block_type") in _FIGURE_TYPES:
            continue
        parser = _VisibleText()
        parser.feed(node.get("html") or "")
        if "".join(parser.parts).strip():
            return True
    return False


def observe_source_page(source: Path, page_index: int, maximum_pixels: int) -> dict[str, Any]:
    """Render the entire displayed source page; exact white is the only blank proof."""
    if type(maximum_pixels) is not int or not 1 <= maximum_pixels <= MAX_RENDERED_PIXELS_PER_PAGE:
        raise ValueError("invalid source-page render bound")
    pdfium = importlib.import_module("pypdfium2")
    with pdfium.PdfDocument(str(source)) as document:
        if type(page_index) is not int or not 0 <= page_index < len(document):
            raise ValueError("source-page render index is outside the document")
        document.init_forms()
        page = document[page_index]
        try:
            size = page.get_size()
            if len(size) != 2 or any(not math.isfinite(value) or value <= 0 for value in size):
                raise ValueError("source page has invalid render dimensions")
            expected = tuple(math.ceil(value * RENDER_SCALE) for value in size)
            if expected[0] * expected[1] > maximum_pixels:
                raise ValueError("source page exceeds the pixel render bound")
            bitmap = page.render(
                scale=RENDER_SCALE,
                draw_annots=True,
                may_draw_forms=True,
                fill_color=(255, 255, 255, 255),
            )
            try:
                image = bitmap.to_pil()
                try:
                    rgb = image.convert("RGB")
                    try:
                        if rgb.size != expected or rgb.width * rgb.height > maximum_pixels:
                            raise ValueError("source-page renderer returned unexpected dimensions")
                        pixels = rgb.tobytes()
                        if len(pixels) != rgb.width * rgb.height * 3:
                            raise ValueError(
                                "source-page render does not contain complete RGB pixels"
                            )
                        return {
                            "page_index": page_index,
                            "render_scale": RENDER_SCALE,
                            "width": rgb.width,
                            "height": rgb.height,
                            "rgb_sha256": hashlib.sha256(pixels).hexdigest(),
                            "all_white": rgb.getextrema() == ((255, 255),) * 3,
                        }
                    finally:
                        rgb.close()
                finally:
                    image.close()
            finally:
                bitmap.close()
        finally:
            page.close()


class RejectedProviderGeometryError(ValueError):
    """A complete, otherwise valid provider candidate has unusable page geometry."""

    def __init__(self, evidence: dict[str, Any]):
        super().__init__("PDF provider polygon lies outside its source page")
        self.evidence = evidence


def recover_provider_text(source: Path, page_index: int, original: dict[str, Any]):
    """Retain genuine provider records separately from Marker layout/native blocks."""
    provider_type = importlib.import_module("marker.providers.pdf").PdfProvider
    provider = provider_type(
        str(source),
        {
            "page_range": [page_index],
            "pdftext_workers": 1,
            "cache_pdftext_pages": False,
            "force_ocr": False,
        },
    )
    bbox = list(provider.page_bboxes[page_index])
    parts = str(original.get("id", "")).split("/")
    if (
        type(page_index) is not int
        or len(parts) != 5
        or parts[:2] != ["", "page"]
        or parts[2] != str(page_index)
        or parts[3] != "Page"
        or not parts[4].isascii()
        or not parts[4].isdigit()
        or original.get("block_type") != "Page"
        or bbox != original.get("bbox")
        or len(bbox) != 4
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in bbox)
        or bbox[0] >= bbox[2]
        or bbox[1] >= bbox[3]
    ):
        raise ValueError("PDF provider changed source page identity or geometry")
    outputs = provider.page_lines.get(page_index, [])
    if len(outputs) > 10_000:
        raise ValueError("PDF provider exceeds line bound")
    lines, total_bytes, total_spans, readable = [], 0, 0, False
    invalid_polygons = []
    for line_index, output in enumerate(outputs):
        encoded = output.model_dump_json()
        total_bytes += len(encoded.encode("utf-8"))
        if total_bytes > 16_000_000:
            raise ValueError("PDF provider exceeds retained text byte bound")
        record = json.loads(encoded)
        spans = record.get("spans")
        if not isinstance(spans, list):
            raise ValueError("PDF provider has invalid spans")
        total_spans += len(spans)
        if total_spans > 100_000:
            raise ValueError("PDF provider exceeds span bound")
        for block, kind, span_index in [
            (record.get("line"), "1", None),
            *((span, "2", index) for index, span in enumerate(spans)),
        ]:
            if (
                not isinstance(block, dict)
                or type(block.get("page_id")) is not int
                or block["page_id"] != page_index
                or block.get("block_type") != kind
                or block.get("removed") is not False
                or block.get("ignore_for_output") is not False
            ):
                raise ValueError("PDF provider has invalid source line/span identity")
            polygon = block.get("polygon", {})
            if not isinstance(polygon, dict):
                raise ValueError("PDF provider has invalid source polygon")
            points, bounds = polygon.get("polygon"), polygon.get("bbox")
            if (
                not isinstance(points, list)
                or len(points) != 4
                or any(not isinstance(point, list) or len(point) != 2 for point in points)
                or any(
                    type(v) not in (int, float) or not math.isfinite(v)
                    for point in points
                    for v in point
                )
                or bounds
                != [
                    min(p[0] for p in points),
                    min(p[1] for p in points),
                    max(p[0] for p in points),
                    max(p[1] for p in points),
                ]
            ):
                raise ValueError("PDF provider has invalid source polygon")
            if any(not bbox[0] <= x <= bbox[2] or not bbox[1] <= y <= bbox[3] for x, y in points):
                invalid_polygons.append({"line_index": line_index, "span_index": span_index})
            if kind == "2":
                if block.get("text_extraction_method") != "pdftext" or not isinstance(
                    block.get("text"), str
                ):
                    raise ValueError("PDF provider span is not genuine pdftext")
                readable |= bool(block["text"].strip())
        lines.append(record)
    if invalid_polygons:
        # Reject the whole candidate only after every companion record has been
        # validated. These raw records are evidence, never accepted text/coverage.
        with source.open("rb") as stream:
            source_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        evidence = {
            "source_sha256": source_digest,
            "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "page_index": page_index,
            "page_bbox": bbox,
            "reason": "polygon_outside_source_page",
            "invalid_polygons": invalid_polygons,
            "lines": lines,
        }
        if len(json.dumps(evidence, ensure_ascii=False).encode("utf-8")) > 16_000_000:
            raise ValueError("PDF provider exceeds retained text byte bound")
        raise RejectedProviderGeometryError(evidence)
    if not readable:
        return None
    return {"page_index": page_index, "page_bbox": bbox, "lines": lines}


def merge_recovered_text(
    original: dict[str, Any], recovered: dict[str, Any]
) -> dict[str, Any] | None:
    """Keep original native records and add only unambiguous OCR-native text subtrees."""
    # Marker PageGroup.block_id is an allocation counter incremented when child
    # blocks are added. Full-page OCR therefore legitimately changes the Page
    # suffix. The source page index and coordinate frame must still match.
    original_parts = str(original.get("id", "")).split("/")
    recovered_parts = str(recovered.get("id", "")).split("/")
    valid_ids = all(
        len(parts) == 5
        and parts[:2] == ["", "page"]
        and parts[3] == "Page"
        and parts[2].isascii()
        and parts[2].isdigit()
        and parts[4].isascii()
        and parts[4].isdigit()
        for parts in (original_parts, recovered_parts)
    )
    if (
        not valid_ids
        or original_parts[2] != recovered_parts[2]
        or recovered.get("bbox") != original.get("bbox")
        or original.get("block_type") != "Page"
        or recovered.get("block_type") != "Page"
    ):
        detail = {
            "original_id": original.get("id"),
            "original_bbox": original.get("bbox"),
            "recovered_id": recovered.get("id"),
            "recovered_bbox": recovered.get("bbox"),
        }
        raise ValueError(
            "OCR recovery changed the original source page identity or geometry: "
            + json.dumps(detail, sort_keys=True)
        )
    original_ids = {node["id"] for node in _nodes(original) if "id" in node}
    added = []
    for child in recovered.get("children") or []:
        # Preserve original images and their native groups. Never replace them
        # with re-recognized figures or fabricate a text block for a picture.
        nodes = list(_nodes(child))
        if any(node.get("block_type") in _FIGURE_TYPES for node in nodes) or not has_readable_text(
            child
        ):
            continue
        candidate_ids = [node.get("id") for node in nodes]
        if (
            any(not isinstance(value, str) or not value for value in candidate_ids)
            or len(candidate_ids) != len(set(candidate_ids))
            or original_ids.intersection(candidate_ids)
        ):
            return None
        original_ids.update(candidate_ids)
        added.append(child)
    if not added:
        return None
    result = dict(original)
    result["children"] = [*(original.get("children") or []), *added]
    return result


def _forced_native_diagnostic(page):
    """Retain a bounded inspectable native result without repeating image bytes."""
    result: dict[str, Any] = {}
    pending = [(page, result)]
    count = 0
    while pending:
        original, target = pending.pop()
        count += 1
        if count > 100_000:
            raise ValueError("forced OCR diagnostic exceeds its node bound")
        if not isinstance(original, dict):
            raise ValueError("forced OCR diagnostic has an invalid native node")
        target.update({key: original.get(key) for key in ("id", "block_type", "bbox", "html")})
        if "polygon" in original:
            target["polygon"] = original["polygon"]
        images = original.get("images") or {}
        if not isinstance(images, dict) or any(
            not isinstance(value, str) for value in images.values()
        ):
            raise ValueError("forced OCR diagnostic has invalid image records")
        if images:
            target["image_base64_sha256"] = {
                name: hashlib.sha256(value.encode("utf-8")).hexdigest()
                for name, value in images.items()
            }
        children = original.get("children") or []
        if not isinstance(children, list) or len(children) + count + len(pending) > 100_000:
            raise ValueError("forced OCR diagnostic exceeds its node bound")
        target["children"] = [{} for _ in children]
        pending.extend(zip(reversed(children), reversed(target["children"]), strict=True))
    if len(json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")) > 16_000_000:
        raise ValueError("forced OCR diagnostic exceeds its byte bound")
    return result


@contextmanager
def _forced_page_provider(source, config, first, last, expected_page_bbox):
    """Withhold text only from the fresh provider for one forced child conversion."""
    if (
        type(first) is not int
        or type(last) is not int
        or first < 0
        or first != last
        or config.get("force_ocr") is not True
        or config.get("PdfProvider_force_ocr") is not False
        or any(
            config.get(key, False) is not False
            for key in ("disable_ocr", "LineBuilder_disable_ocr", "DocumentBuilder_disable_ocr")
        )
        or not isinstance(expected_page_bbox, list)
        or len(expected_page_bbox) != 4
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in expected_page_bbox)
        or expected_page_bbox[0] >= expected_page_bbox[2]
        or expected_page_bbox[1] >= expected_page_bbox[3]
    ):
        raise ValueError("forced OCR requires one enabled source page and its exact frame")
    converter_module: Any = importlib.import_module("marker.converters.pdf")
    provider_type = importlib.import_module("marker.providers.pdf").PdfProvider
    original_factory = converter_module.provider_from_filepath
    trusted_source = Path(source).resolve()
    constructed = False

    def provider_factory(filepath):
        if (
            Path(filepath).resolve() != trusted_source
            or original_factory(filepath) is not provider_type
        ):
            raise ValueError("forced OCR provider differs from its trusted PDF source")

        def construct(filepath, provider_config):
            nonlocal constructed
            if (
                constructed
                or Path(filepath).resolve() != trusted_source
                or provider_config is not config
            ):
                raise ValueError("forced OCR provider construction changed source or configuration")
            provider = provider_type(filepath, provider_config)
            frame = provider.page_bboxes.get(first)
            page_range = list(provider.page_range)
            if (
                type(provider) is not provider_type
                or page_range != [first]
                or any(type(index) is not int for index in page_range)
                or not isinstance(frame, list)
                or len(frame) != 4
                or any(
                    type(value) not in (int, float) or not math.isfinite(value) for value in frame
                )
                or frame != expected_page_bbox
                or not isinstance(provider.page_lines, dict)
                or any(
                    type(index) is not int or index < 0 or not isinstance(lines, list)
                    for index, lines in provider.page_lines.items()
                )
            ):
                raise ValueError("forced OCR provider changed its source page range or frame")
            # Keep the real class and ordinary rounded frame. The pinned
            # provider may omit a textless page key; only this fresh selected
            # entry is supplied or replaced. Other page lines stay untouched.
            # Empty lines select existing Surya OCR without geometry changes.
            provider.page_lines[first] = []
            constructed = True
            return provider

        return construct

    converter_module.provider_from_filepath = provider_factory
    try:
        yield
        if not constructed:
            raise ValueError("forced OCR converter did not use its scoped PDF provider")
    finally:
        converter_module.provider_from_filepath = original_factory


_PROVIDER_COLLISION_VERSION = "provider-line-majority-area-collision.v1"


def _valid_collision_rectangle(box: Any) -> bool:
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(type(value) in (int, float) and math.isfinite(value) for value in box)
        and box[2] > box[0]
        and box[3] > box[1]
        and math.isfinite((box[2] - box[0]) * (box[3] - box[1]))
        and (box[2] - box[0]) * (box[3] - box[1]) > 0
    )


def provider_line_collision_decision(
    page_bbox: Any,
    provider_bboxes: list[Any],
    configured_page_bad_fraction_threshold: Any,
    *,
    containment_bbox: Any = None,
) -> dict[str, Any]:
    """Detect substantial foreign-line occupation, without changing source boxes.

    This deliberately replaces the pinned neighbor-count heuristic. Ordinary
    font margins can intersect without occupying most of another line. It is
    not a semantic text check: OCR-error and layout decisions remain separate.
    """
    threshold = configured_page_bad_fraction_threshold
    if (
        type(threshold) not in (int, float)
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("invalid configured provider-line page fraction")
    decision: dict[str, Any] = {
        "provider_line_count": len(provider_bboxes),
        "colliding_line_count": None,
        "configured_page_bad_fraction_threshold": threshold,
        "passes_overlap_guard": False,
        "reason": "invalid_page_geometry",
    }
    if not _valid_collision_rectangle(page_bbox):
        return decision
    bounds = page_bbox if containment_bbox is None else containment_bbox
    if not _valid_collision_rectangle(bounds):
        return decision
    if not provider_bboxes:
        decision.update(
            colliding_line_count=0, passes_overlap_guard=True, reason="empty_handled_by_caller"
        )
        return decision
    if any(not _valid_collision_rectangle(box) for box in provider_bboxes):
        decision["reason"] = "invalid_line_geometry"
        return decision
    if any(
        box[0] < bounds[0] or box[1] < bounds[1] or box[2] > bounds[2] or box[3] > bounds[3]
        for box in provider_bboxes
    ):
        decision["reason"] = "outside_page_margin"
        return decision
    collisions = 0
    for index, subject in enumerate(provider_bboxes):
        area = (subject[2] - subject[0]) * (subject[3] - subject[1])
        for other_index, other in enumerate(provider_bboxes):
            # Equal coordinates at distinct indexes are separate records and
            # must still be compared: otherwise duplicate layers disappear.
            if index == other_index:
                continue
            intersection = max(0, min(subject[2], other[2]) - max(subject[0], other[0])) * max(
                0, min(subject[3], other[3]) - max(subject[1], other[1])
            )
            if intersection / area > 0.5:
                collisions += 1
                break
    passed = collisions / len(provider_bboxes) <= threshold
    decision.update(
        colliding_line_count=collisions,
        passes_overlap_guard=passed,
        reason="below_page_threshold" if passed else "majority_collisions",
    )
    return decision


def _provider_collision_descriptor() -> dict[str, Any]:
    return {
        "schema_version": _PROVIDER_COLLISION_VERSION,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "pair_rule": "any_foreign_intersection_area / positive_subject_line_area > 0.5",
        "self_exclusion": "same_input_index_only",
        "count_basis": "all_provider_lines; each_colliding_line_counted_once",
        "page_rule": "colliding_line_count / provider_line_count > configured_page_bad_fraction_threshold",
        "containment": "unchanged upstream page.polygon.expand(5, 5).bbox",
        "assurance": "overlap_guard_only; not_final_provider_selection_or_semantic_correctness",
        "checks": [],
    }


@contextmanager
def _provider_line_collision_checks(first: int, last: int, *, force_ocr: bool):
    """Scope the real builder method to this sequential contained conversion."""
    if (
        type(first) is not int
        or type(last) is not int
        or not 0 <= first <= last
        or last - first >= 16
    ):
        raise ValueError("invalid provider-line conversion page range")
    builder_type = importlib.import_module("marker.builders.line").LineBuilder
    # Preserve the raw class descriptor, not a bound method or a substitute
    # subclass (class-specific Marker configuration must keep its identity).
    original = vars(builder_type).get("check_line_overlaps")
    if not callable(original):
        raise ValueError("unsupported pinned provider-line builder descriptor")
    descriptor = _provider_collision_descriptor()
    seen: set[int] = set()

    def check(builder, document_page, provider_lines):
        page_index = document_page.page_id
        if type(page_index) is not int or not first <= page_index <= last or page_index in seen:
            raise ValueError("provider-line check duplicates or leaves its source page range")
        seen.add(page_index)
        page_bbox = document_page.polygon.bbox
        # Preserve the *call*, including the pinned PolygonBox implementation's
        # relative-margin semantics. It is not described as a five-point margin.
        bounds = (
            document_page.polygon.expand(5, 5).bbox
            if _valid_collision_rectangle(page_bbox)
            else None
        )
        result = provider_line_collision_decision(
            page_bbox,
            [line.line.polygon.bbox for line in provider_lines],
            builder.overlap_line_fraction_threshold,
            containment_bbox=bounds,
        )
        descriptor["checks"].append(
            {
                "page_index": page_index,
                "conversion_page_range": [first, last],
                "force_ocr": force_ocr,
                **result,
            }
        )
        return result["passes_overlap_guard"]

    builder_type.check_line_overlaps = check
    try:
        yield descriptor
    finally:
        builder_type.check_line_overlaps = original


def _append_provider_collision_checks(
    metadata: dict[str, Any], batch_metadata: dict[str, Any], page_count: int
) -> None:
    """Keep ordinary and forced checks distinct, with at most two per source page."""
    incoming = batch_metadata["ragi_provider_line_collision"]
    target = metadata.setdefault("ragi_provider_line_collision", _provider_collision_descriptor())
    if {k: v for k, v in target.items() if k != "checks"} != {
        k: v for k, v in incoming.items() if k != "checks"
    }:
        raise ValueError("provider-line collision rule changed within one source conversion")
    existing = {(entry["page_index"], entry["force_ocr"]) for entry in target["checks"]}
    for entry in incoming["checks"]:
        index, forced = entry["page_index"], entry["force_ocr"]
        bounds = entry["conversion_page_range"]
        if (
            type(index) is not int
            or not 0 <= index < page_count
            or type(forced) is not bool
            or not isinstance(bounds, list)
            or len(bounds) != 2
            or any(type(value) is not int for value in bounds)
            or not 0 <= bounds[0] <= index <= bounds[1] < page_count
            or bounds[1] - bounds[0] >= 16
            or (forced and bounds != [index, index])
            or (index, forced) in existing
            or len(target["checks"]) >= page_count * 2
        ):
            raise ValueError("provider-line metadata exceeds its ordinary/forced source-page scope")
        existing.add((index, forced))
        target["checks"].append(entry)


_RETRY_OWNERSHIP_VERSION = "fullpage-repeat-owner-recognizer.v1"
_RETRY_SDK_PINS = {
    "marker.models": "411ecd580d1bdf40601aa7551fefe4fb878fb658ceed2f552655b174babed59f",
    "surya.inference": "e672f132c46cf5273e896ff69e5042f04cc9f2ff9af9b37898abe5f691aaae10",
    "surya.recognition": "6aa7ec482e83e2c41759e74d28f9ac33c8afc7ea8a58d930c446d8cb6f796e72",
    "surya.inference.backends.openai_client": "aa196ea026f158a481acc39e97cd62dc03a05ca9cde1c22e106b0ca21b926822",
    "surya.inference.backends.llamacpp": "fd2a097e21b913c0e89e14a747221fdbe3a2173ea5e1e97805bf5caf5e819df1",
}


def _ocr_png_encode_level1(image):
    """Preserve the SDK mode; only genuine RGB requests use level 1."""
    import base64
    import io

    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _ocr_png_descriptor() -> dict[str, Any]:
    return {
        "version": "owned-ocr-rgb-png-level1.v1",
        "sdk_sha256": dict(_RETRY_SDK_PINS),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "binding": "owned inference_manager.backend.generate function globals",
        "compress_level": 1,
        "rgb_only": True,
        "non_rgb": "original SDK encoder",
        "pixels_mode_scaling_retry_tokens_context_unchanged": True,
    }


@contextmanager
def _fullpage_retry_ownership(models):
    """Compose retry ownership and PNG encoding on one exact owned backend."""
    import inspect
    import threading
    import types

    modules = {name: importlib.import_module(name) for name in _RETRY_SDK_PINS}
    for name, module in modules.items():
        if module.__file__ is None or hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != _RETRY_SDK_PINS[name]:
            raise ValueError("retry ownership requires exact reviewed SDK bytes")
    recognition = modules["surya.recognition"]
    backend = modules["surya.inference.backends.llamacpp"]
    client = modules["surya.inference.backends.openai_client"]
    owner = backend.LlamaCppBackend
    original = inspect.getattr_static(owner, "generate")

    def verified(function, module, name, class_name=None):
        # Compare the live code with the pinned file without executing its imports.
        code: Any = compile(Path(module.__file__).read_bytes(), module.__file__, "exec", dont_inherit=True)
        if class_name is not None:
            code = next((c for c in code.co_consts if isinstance(c, types.CodeType) and c.co_name == class_name), None)
        expected = next((c for c in code.co_consts if isinstance(c, types.CodeType) and c.co_name == name), None) if code is not None else None
        return (
            isinstance(function, types.FunctionType)
            and function.__module__ == module.__name__
            and function.__globals__ is vars(module)
            and function.__code__ == expected
        )

    names = ("chat_completions_batch", "_generate_one", "_build_messages", "encode_image_b64", "_should_retry")
    functions = {name: getattr(client, name) for name in names}
    if (
        not verified(original, backend, "generate", "LlamaCppBackend")
        or any(not verified(fn, client, name) for name, fn in functions.items())
        or not verified(recognition.RecognitionPredictor._full_page_ocr, recognition, "_full_page_ocr", "RecognitionPredictor")
        or not verified(recognition._detect_repeat_loop, recognition, "_detect_repeat_loop")
        or original.__globals__.get("chat_completions_batch") is not functions["chat_completions_batch"]
    ):
        raise ValueError("unsupported OCR SDK function or alias")
    if type(models) is not dict:
        raise ValueError("unsupported owned OCR model dictionary")
    manager: Any = models.get("inference_manager")
    predictor: Any = models.get("recognition_model")
    if (
        modules["marker.models"].SuryaInferenceManager is not modules["surya.inference"].SuryaInferenceManager
        or modules["marker.models"].RecognitionPredictor is not recognition.RecognitionPredictor
        or type(manager) is not modules["surya.inference"].SuryaInferenceManager
        or type(predictor) is not recognition.RecognitionPredictor
        or predictor.manager is not manager
        or type(manager.backend) is not owner
    ):
        raise ValueError("unsupported owned OCR manager, predictor or backend")
    owned = manager.backend
    if "generate" in vars(owned):
        raise ValueError("owned OCR generate was already changed")
    fullpage_code = recognition.RecognitionPredictor._full_page_ocr.__code__
    lock = threading.Lock()
    descriptor: dict[str, Any] = {
        "version": _RETRY_OWNERSHIP_VERSION,
        "sdk_sha256": dict(_RETRY_SDK_PINS),
        "scope": "verified full-page recognizer batch with REGEN false and both repeat predicates true",
        "transport_error_retries": 3,
        "token_limits_unchanged": True,
        "eligible_batches": 0,
        "repeat_handoffs": 0,
    }

    def clone(function, replacements):
        namespace = dict(function.__globals__)
        namespace.update(replacements)
        copied = types.FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
        copied.__kwdefaults__ = function.__kwdefaults__
        return copied

    def encode(image):
        return _ocr_png_encode_level1(image) if image.mode == "RGB" else functions["encode_image_b64"](image)

    local_messages = clone(functions["_build_messages"], {"encode_image_b64": encode})
    local_one = clone(functions["_generate_one"], {"_build_messages": local_messages})

    def generate(self, batch):
        if (self is not owned or manager.backend is not owned or predictor.manager is not manager
                or models.get("inference_manager") is not manager
                or models.get("recognition_model") is not predictor):
            raise ValueError("owned OCR backend identity changed")
        eligible = False
        current_frame = inspect.currentframe()
        frame = current_frame.f_back if current_frame is not None else None
        del current_frame
        try:
            while frame is not None:
                if frame.f_code is fullpage_code and frame.f_locals.get("batch") is batch:
                    eligible = not recognition.settings.SURYA_FULLPAGE_REGEN
                    break
                frame = frame.f_back
        finally:
            del frame
        if eligible and (not batch or any(item.prompt_type != "high_accuracy_bbox" for item in batch)):
            raise ValueError("unsupported mixed full-page retry ownership batch")
        if eligible:
            with lock:
                descriptor["eligible_batches"] += 1
        unchanged = functions["_should_retry"]

        def should_retry(result, retries, max_retries):
            ordinary = unchanged(result, retries, max_retries)
            if eligible and ordinary and not result.error and recognition._detect_repeat_loop(result.raw):
                with lock:
                    descriptor["repeat_handoffs"] += 1
                return False
            return ordinary

        # Leave non-OCR calls byte-for-byte on the original SDK encoder path.
        replacements = {"_should_retry": should_retry}
        if batch and all(item.prompt_type in {"high_accuracy_bbox", "block", "table_rec"} for item in batch):
            replacements["_generate_one"] = local_one
        local_batch = clone(functions["chat_completions_batch"], replacements)
        local_generate = clone(original, {"chat_completions_batch": local_batch})
        return local_generate(self, batch)

    installed = types.MethodType(generate, owned)
    owned.generate = installed
    failure = None
    try:
        yield descriptor
    except BaseException as exc:
        failure = exc
        raise
    finally:
        # Restore the instance first. External deletion must not prevent cleanup;
        # detecting external tamper does not authorize rewriting SDK attributes.
        slot_changed = vars(owned).get("generate") is not installed
        vars(owned).pop("generate", None)
        changed = (
            slot_changed
            or inspect.getattr_static(owner, "generate", None) is not original
            or any(getattr(client, name, None) is not fn for name, fn in functions.items())
            or original.__globals__.get("chat_completions_batch") is not functions["chat_completions_batch"]
            or getattr(manager, "backend", None) is not owned
            or getattr(predictor, "manager", None) is not manager
            or models.get("inference_manager") is not manager
            or models.get("recognition_model") is not predictor
        )
        if changed:
            message = "owned OCR binding changed during conversion"
            if failure is not None:
                failure.add_note(message)
            else:
                raise ValueError(message)


def _retry_ownership_descriptor() -> dict[str, Any]:
    return {
        "version": _RETRY_OWNERSHIP_VERSION,
        "sdk_sha256": dict(_RETRY_SDK_PINS),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "verified full-page recognizer batch with REGEN false and both repeat predicates true",
        "transport_error_retries": 3,
        "token_limits_unchanged": True,
    }


def _append_retry_ownership(
    metadata: dict[str, Any],
    batch_metadata: dict[str, Any],
    page_count: int,
    *,
    first: int,
    last: int,
    force_ocr: bool,
) -> None:
    """Retain each ordinary/forced invocation even when its output is not merged."""
    static = _retry_ownership_descriptor()
    incoming = batch_metadata.get("ragi_fullpage_retry_ownership")
    dynamic = {"conversion_page_range", "force_ocr", "eligible_batches", "repeat_handoffs"}
    if (
        type(page_count) is not int
        or not 1 <= page_count <= 2500
        or type(first) is not int
        or type(last) is not int
        or not 0 <= first <= last < page_count
        or last - first >= 16
        or type(force_ocr) is not bool
        or (force_ocr and first != last)
        or not isinstance(incoming, dict)
        or set(incoming) != set(static) | dynamic
        or {k: incoming[k] for k in static} != static
        or any(type(incoming[k]) is not type(value) for k, value in static.items())
        or incoming["conversion_page_range"] != [first, last]
        or any(type(x) is not int for x in incoming["conversion_page_range"])
        or type(incoming["force_ocr"]) is not bool
        or incoming["force_ocr"] != force_ocr
        or type(incoming["eligible_batches"]) is not int
        or not 0 <= incoming["eligible_batches"] <= last - first + 1
        or type(incoming["repeat_handoffs"]) is not int
        or not 0 <= incoming["repeat_handoffs"] <= last - first + 1
        or incoming["repeat_handoffs"] > incoming["eligible_batches"] * (last - first + 1)
    ):
        raise ValueError("retry ownership identity, source scope or counts changed")
    target = metadata.setdefault(
        "ragi_fullpage_retry_ownership",
        {
            **static,
            "invocations": [],
            "eligible_batches": 0,
            "repeat_handoffs": 0,
        },
    )
    if {k: target.get(k) for k in static} != static:
        raise ValueError("retry ownership changed within one source conversion")
    ordinary: set[int] = set()
    forced: set[int] = set()
    for entry in target["invocations"]:
        bucket = forced if entry["force_ocr"] else ordinary
        bucket.update(
            range(entry["conversion_page_range"][0], entry["conversion_page_range"][1] + 1)
        )
    pages = set(range(first, last + 1))
    if (force_ocr and (pages & forced or not pages <= ordinary)) or (
        not force_ocr and pages & ordinary
    ):
        raise ValueError("duplicate or unpaired retry ownership invocation")
    target["invocations"].append({k: incoming[k] for k in dynamic})
    for key in ("eligible_batches", "repeat_handoffs"):
        target[key] = sum(entry[key] for entry in target["invocations"])


def _convert(
    parser_type, models, source, options, first, last, *, force_ocr=False, expected_page_bbox=None
):
    config = {
        **options,
        "mode": "fast",
        "output_format": "json",
        "disable_tqdm": True,
        "page_range": f"{first}-{last}",
    }
    if force_ocr:
        config["force_ocr"] = True
        # PdfProvider's global forced path uses fractional PDFium dimensions,
        # while ordinary extraction uses pdftext's page frame. Keep that same
        # provider frame. The scoped provider below withholds its lines to select
        # genuine Surya recognition; exact returned geometry/method checks remain.
        config["PdfProvider_force_ocr"] = False
    parser = parser_type(config)
    generated_config = parser.generate_config_dict()
    scope = (
        _forced_page_provider(source, generated_config, first, last, expected_page_bbox)
        if force_ocr
        else nullcontext()
    )
    with (
        scope,
        _provider_line_collision_checks(first, last, force_ocr=force_ocr) as collision,
        _fullpage_retry_ownership(models) as retry_ownership,
        _layout_png_encoding(models) as layout_png,
    ):
        converter = parser.get_converter_cls()(
            config=generated_config,
            artifact_dict=models,
            processor_list=parser.get_processors(),
            renderer=parser.get_renderer(),
            llm_service=parser.get_llm_service(),
        )
        rendered = converter(str(source))
    batch = json.loads(rendered.model_dump_json(exclude={"metadata"}))
    metadata = {
        **rendered.metadata,
        "ragi_layout_png_encoding": layout_png,
        "ragi_ocr_png_encoding": _ocr_png_descriptor(),
        "ragi_provider_line_collision": collision,
        "ragi_fullpage_retry_ownership": {
            **retry_ownership,
            "driver_sha256": _retry_ownership_descriptor()["driver_sha256"],
            "conversion_page_range": [first, last],
            "force_ocr": force_ocr,
        },
    }
    for entry in metadata.get("table_of_contents") or []:
        if (
            not isinstance(entry, dict)
            or type(entry.get("page_id")) is not int
            or not first <= entry["page_id"] <= last
        ):
            raise ValueError("Marker TOC entry is outside its original page batch")
    stats = metadata.get("page_stats") or []
    if [entry.get("page_id") for entry in stats] != list(range(first, last + 1)) or any(
        type(entry.get("page_id")) is not int for entry in stats
    ):
        raise ValueError("Marker metadata does not cover original source pages")
    del rendered, converter, parser
    gc.collect()
    return batch, metadata


_LAYOUT_PNG_SDK_SHA256 = {
    "marker.models": "411ecd580d1bdf40601aa7551fefe4fb878fb658ceed2f552655b174babed59f",
    "surya.fast_layout": "1e50361a1ed77b427eb047d92699909a2419deee77fa164b58745aeb36606d2b",
    "surya.fast_layout.client": "f320ebb954c4017834fe786dd8773dd83abc26544d69b12d137ebc5ce37b850e",
    "surya.common.batch_service.client": "62cd681a53d974fff3b210babb74a97b4cc76e073ddc5a8812cecdc7908659da",
    "surya.common.batch_service.serialize": "95ccda0bc516445110f24d5a3c5099336a7de7d86368795d39364e6feb168991"
}


def _layout_png_encode_level1(image):
    """Preserve the pinned layout RGB conversion; change only PNG compression."""
    import base64
    import io

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG", compress_level=1)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _layout_png_descriptor() -> dict[str, Any]:
    """Describe encoding; successful contexts separately validate its binding."""
    return {
        "version": "owned-fast-layout-rgb-png-level1.v1",
        "sdk_sha256": dict(_LAYOUT_PNG_SDK_SHA256),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "binding": "owned fast_layout_model._client._client._encode_item",
        "format": "PNG",
        "compress_level": 1,
        "mode_conversion": "unchanged RGB",
        "scope": "layout transport only; no OCR encoder or model settings changed",
    }


@contextmanager
def _layout_png_encoding(models: dict[str, Any]):
    """Temporarily bind only this conversion's owned layout encoder."""
    modules = {name: importlib.import_module(name) for name in _LAYOUT_PNG_SDK_SHA256}
    for name, module in modules.items():
        filename = module.__file__
        if not isinstance(filename, str):
            raise ValueError("unsupported layout PNG SDK module origin")
        path = Path(filename)
        if hashlib.sha256(path.read_bytes()).hexdigest() != _LAYOUT_PNG_SDK_SHA256[name]:
            raise ValueError("unsupported pinned layout PNG SDK source")
    if type(models) is not dict:
        raise ValueError("layout PNG requires the owned model dictionary")
    predictor = models.get("fast_layout_model")
    if type(predictor) is not modules["surya.fast_layout"].FastLayoutPredictor:
        raise ValueError("unsupported owned layout predictor")
    client = vars(predictor).get("_client")
    if type(client) is not modules["surya.fast_layout.client"].FastLayoutServerClient:
        raise ValueError("unsupported owned layout server client")
    batch: Any = vars(client).get("_client")
    if type(batch) is not modules["surya.common.batch_service.client"].BatchServiceClient:
        raise ValueError("unsupported owned layout batch client")
    encoder = modules["surya.common.batch_service.serialize"].encode_image
    if (
        vars(batch).get("_encode_item") is not encoder
        or modules["surya.fast_layout.client"].encode_image is not encoder
    ):
        raise ValueError("owned layout encoder was already changed")
    descriptor = _layout_png_descriptor()
    batch._encode_item = _layout_png_encode_level1
    try:
        yield descriptor
    finally:
        changed = vars(batch).get("_encode_item") is not _layout_png_encode_level1
        batch._encode_item = encoder
        if changed:
            raise ValueError("owned layout encoder changed during conversion")


_MAX_PROVIDER_PAYLOAD_BYTES = 128 * 1024 * 1024


def externalize_provider_records(metadata, source, output):
    """Preserve inline/v1 bytes; transport the whole oversized remainder in v2."""
    if len(json.dumps(metadata, ensure_ascii=False).encode("utf-8")) <= 2 * 1024 * 1024:
        return
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    driver_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    records = metadata.get("ragi_provider_text")
    replacement = None
    payload = b""
    version = "marker-provider-records.v1"
    indexes = []
    if records:
        payload = json.dumps({"schema_version": version,
            "source_sha256": source_sha, "driver_sha256": driver_sha, "records": records},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        indexes = [record["page_index"] for record in records]
        replacement = dict(metadata)
        del replacement["ragi_provider_text"]
        replacement["ragi_provider_records"] = {
            "schema_version": version, "filename": "provider-records.json",
            "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload),
            "source_sha256": source_sha, "driver_sha256": driver_sha, "page_indexes": indexes,
        }
    if replacement is None or len(json.dumps(replacement, ensure_ascii=False).encode()) > 2 * 1024 * 1024:
        # Nothing has been written or removed from the original metadata. v2
        # retains every original field, even with no provider records at all.
        version = "marker-provider-records.v2"
        indexes = [stat["page_id"] for stat in metadata["page_stats"]]
        payload = json.dumps({"schema_version": version,
            "source_sha256": source_sha, "driver_sha256": driver_sha, "metadata": metadata},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        replacement = {"ragi_provider_records": {
            "schema_version": version, "filename": "provider-records.json",
            "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload),
            "source_sha256": source_sha, "driver_sha256": driver_sha, "page_indexes": indexes,
        }}
    if len(payload) > _MAX_PROVIDER_PAYLOAD_BYTES:
        raise ValueError("Marker provider payload exceeds128MiB")
    if len(json.dumps(replacement, ensure_ascii=False).encode()) > 2 * 1024 * 1024:
        raise ValueError("Marker metadata envelope still exceeds2MiB")
    with (output / "provider-records.json").open("xb") as stream:
        stream.write(payload)
    metadata.clear()
    metadata.update(replacement)


def main() -> None:
    source, output, options_path = map(Path, sys.argv[1:4])
    options = json.loads(options_path.read_text())
    page_count = options.pop("ragi_page_count")
    batch_size = options.pop("ragi_page_batch_size")
    if (
        type(page_count) is not int
        or type(batch_size) is not int
        or not 1 <= batch_size <= 16
        or not 1 <= page_count <= 2500
    ):
        raise ValueError("invalid bounded Marker page range")
    maximum_pixels = options.pop("ragi_max_rendered_pixels_per_page", MAX_RENDERED_PIXELS_PER_PAGE)
    if type(maximum_pixels) is not int or not 1 <= maximum_pixels <= MAX_RENDERED_PIXELS_PER_PAGE:
        raise ValueError("invalid source-page render bound")
    parser_type = importlib.import_module("marker.config.parser").ConfigParser
    models = importlib.import_module("marker.models").create_model_dict()
    batches = []
    metadata: dict[str, Any] = {
        "table_of_contents": [],
        "page_stats": [],
        "ragi_page_observations": [],
        "ragi_provider_text": [],
        "ragi_layout_png_encoding": _layout_png_descriptor(),
        "ragi_ocr_png_encoding": _ocr_png_descriptor(),
    }
    empty_page_identities: list[dict[str, Any]] = []
    for first in range(0, page_count, batch_size):
        last = min(page_count - 1, first + batch_size - 1)
        batch, batch_metadata = _convert(parser_type, models, source, options, first, last)
        _append_provider_collision_checks(metadata, batch_metadata, page_count)
        _append_retry_ownership(
            metadata, batch_metadata, page_count, first=first, last=last, force_ocr=False
        )
        pages = batch["children"]
        # Validate original page scope before deciding whether a source render or
        # an additional same-process OCR attempt is appropriate.
        indexes = []
        for page in pages:
            _normalize_empty_page_identity(page, evidence=empty_page_identities, force_ocr=False)
            parts = page.get("id", "").split("/")
            if (
                len(parts) < 4
                or parts[1] != "page"
                or not parts[2].isascii()
                or not parts[2].isdigit()
                or page.get("block_type") != "Page"
            ):
                raise ValueError(f"invalid original Marker page identity: {page.get('id', '')!r}"[:240])
            indexes.append(int(parts[2]))
        if indexes != list(range(first, last + 1)):
            raise ValueError("Marker page batch does not cover its source range")
        for offset, page in enumerate(pages):
            if has_readable_text(page):
                continue
            page_index = first + offset
            observation = observe_source_page(source, page_index, maximum_pixels)
            observation["recovery"] = "source_blank" if observation["all_white"] else "unresolved"
            if not observation["all_white"]:
                try:
                    supplement = recover_provider_text(source, page_index, page)
                except RejectedProviderGeometryError as exc:
                    metadata.setdefault("ragi_rejected_provider_text", []).append(exc.evidence)
                    supplement = None
                if supplement is not None:
                    metadata["ragi_provider_text"].append(supplement)
                    observation["recovery"] = "provider_text"
                    metadata["ragi_page_observations"].append(observation)
                    continue
                recovered, recovered_metadata = _convert(
                    parser_type,
                    models,
                    source,
                    options,
                    page_index,
                    page_index,
                    force_ocr=True,
                    expected_page_bbox=page.get("bbox"),
                )
                _append_provider_collision_checks(metadata, recovered_metadata, page_count)
                _append_retry_ownership(
                    metadata,
                    recovered_metadata,
                    page_count,
                    first=page_index,
                    last=page_index,
                    force_ocr=True,
                )
                if len(recovered.get("children") or []) != 1:
                    raise ValueError("OCR recovery did not return its one source page")
                recovered_page = recovered["children"][0]
                _normalize_empty_page_identity(recovered_page, evidence=empty_page_identities, force_ocr=True)
                recovered_stat = recovered_metadata["page_stats"][0]
                attempt = {
                    "page_index": page_index,
                    "provider_lines_withheld": True,
                    "page_id": recovered_page.get("id"),
                    "page_bbox": recovered_page.get("bbox"),
                    "page_stat": recovered_stat,
                    "text_extraction_method": recovered_stat.get("text_extraction_method"),
                    "has_readable_native_text": has_readable_text(recovered_page),
                    "native_page_sha256": hashlib.sha256(
                        json.dumps(
                            recovered_page, sort_keys=True, ensure_ascii=False, allow_nan=False
                        ).encode("utf-8")
                    ).hexdigest(),
                    "merge_accepted": False,
                    "native_result": _forced_native_diagnostic(recovered_page),
                }
                metadata.setdefault("ragi_forced_ocr_attempts", []).append(attempt)
                selected = merge_recovered_text(page, recovered_page)
                if selected is not None and recovered_stat.get("text_extraction_method") == "surya":
                    attempt["merge_accepted"] = True
                    pages[offset] = selected
                    batch_metadata["page_stats"][offset] = recovered_stat
                    batch_metadata["table_of_contents"] = [
                        *(batch_metadata.get("table_of_contents") or []),
                        *(recovered_metadata.get("table_of_contents") or []),
                    ]
                    observation["recovery"] = "force_ocr"
            metadata["ragi_page_observations"].append(observation)
        batches.append(batch)
        for key in ("table_of_contents", "page_stats"):
            metadata[key].extend(batch_metadata.get(key) or [])
        print(
            f"RAGI Marker completed source pages {first + 1}-{last + 1} of {page_count}", flush=True
        )
        del batch, batch_metadata
        gc.collect()
    if [item.get("page_id") for item in metadata["page_stats"]] != list(range(page_count)) or any(
        type(item.get("page_id")) is not int for item in metadata["page_stats"]
    ):
        raise ValueError("Marker metadata does not cover original source pages")
    if empty_page_identities:
        metadata["ragi_empty_page_identity_normalizations"] = empty_page_identities
    merged = merge_page_batches(batches, page_count)
    output.mkdir(exist_ok=True)
    (output / "source.json").write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    externalize_provider_records(metadata, source, output)
    (output / "source_meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
