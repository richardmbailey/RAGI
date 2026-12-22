"""Immutable reviewed table identities, separate from parser-native evidence."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from super_rag.ingestion.contracts import DocumentReconstructionRecord, ElementType
from super_rag.ingestion.marker_artifacts import (
    MAX_MARKER_NATIVE_JSON_BYTES,
    validate_marker_native_artifact,
)
from super_rag.ingestion.marker_native import parse_marker_native_json
from super_rag.ingestion.marker_reconstructor import _element_id
from super_rag.library.migration import _load_retained_document_ir
from super_rag.retrieval.artifact_io import _safe_component, _safe_read, _write_new
from super_rag.retrieval.contracts import canonical_digest, canonical_json_bytes

MAX_ASSOCIATION_BYTES = 128 * 1024


class ReviewedTableFragment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    page_index: StrictInt = Field(ge=0)
    table_group_id: str = Field(min_length=1, max_length=1000)
    table_block_id: str = Field(min_length=1, max_length=1000)
    caption_block_id: str = Field(min_length=1, max_length=1000)


class ReviewedTableAssociation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal["reviewed-marker-table-association.v1"] = (
        "reviewed-marker-table-association.v1"
    )
    document_id: str = Field(min_length=1, max_length=1000)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    native_artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    document_ir_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    review_basis: str = Field(min_length=1, max_length=16000)
    source_observation: str = Field(min_length=1, max_length=16000)
    fragments: tuple[ReviewedTableFragment, ...] = Field(min_length=2, max_length=100)

    @model_validator(mode="after")
    def ordered_unique_fragments(self):
        pages = [fragment.page_index for fragment in self.fragments]
        ids = [
            value
            for fragment in self.fragments
            for value in (
                fragment.table_group_id,
                fragment.table_block_id,
                fragment.caption_block_id,
            )
        ]
        if pages != sorted(set(pages)) or len(ids) != len(set(ids)):
            raise ValueError("association requires distinct ordered pages and native IDs")
        if not self.review_basis.strip() or not self.source_observation.strip():
            raise ValueError("association requires a review and source observation")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))

    @property
    def element_ids(self) -> tuple[str, ...]:
        return tuple(
            _element_id(fragment.page_index, block_id)
            for fragment in self.fragments
            for block_id in (fragment.caption_block_id, fragment.table_block_id)
        )


def _safe_path(root: Path, path: Path) -> None:
    relative = path.relative_to(root)
    current = root
    if root.is_symlink():
        raise ValueError("association root cannot be a symbolic link")
    for part in relative.parts:
        if part in {"..", "."}:
            raise ValueError("association input path is unsafe")
        current = current / part
        if current.is_symlink():
            raise ValueError("association input path cannot contain symbolic links")


def association_directory(store, generation_id: str) -> Path:
    path = (
        store.root
        / "indexes"
        / "internal-references"
        / _safe_component(generation_id)
        / "associations"
    )
    _safe_path(store.root, path)
    return path


def validate_reviewed_table_associations(
    store, associations
) -> tuple[ReviewedTableAssociation, ...]:
    snapshot = store.active_generation_metadata()
    if snapshot is None:
        raise ValueError("table associations require an active corpus")
    associations = tuple(associations)
    if len(associations) > 1000:
        raise ValueError("reviewed association set exceeds its member bound")
    documents = {document.document_id: document for document in snapshot.documents}
    seen = set()
    validated = []
    for association in associations:
        association = ReviewedTableAssociation.model_validate(
            association.model_dump(mode="json")
            if isinstance(association, ReviewedTableAssociation)
            else association
        )
        document = documents.get(association.document_id)
        if document is None:
            raise ValueError("association document is missing or outside the admitted scope")
        directory = store.retained_source_directory(document.artifact_directory)
        for name in ("document-ir.json", "reconstruction.json", "projection.json", "document.md"):
            _safe_path(directory, directory / name)
        ir = _load_retained_document_ir(store, document)
        if canonical_digest(ir.model_dump(mode="json")) != association.document_ir_digest:
            raise ValueError("association retained DocumentIR digest is stale")
        reconstruction = DocumentReconstructionRecord.model_validate_json(
            _safe_read(directory / "reconstruction.json", MAX_MARKER_NATIVE_JSON_BYTES)
        )
        payloads = {}
        for path in directory.iterdir():
            if path.stem in {
                "component-registry",
                "marker-native-json",
                "marker-meta-json",
                    "marker-provider-records",
                "marker-runtime-provenance",
                "marker-local-ocr-policy",
                "marker-visual-page-reviews",
                "marker-unlocated-provider-text",
                "marker-source-map",
                "preflight",
            } or path.stem.startswith(
                ("marker-figure-", "marker-unlocated-figure-", "observation-")
            ):
                _safe_path(directory, path)
                payloads[path.stem] = _safe_read(path, MAX_MARKER_NATIVE_JSON_BYTES)
        validate_marker_native_artifact(ir, reconstruction, payloads)
        native_payload = payloads.get("marker-native-json")
        if (
            native_payload is None
            or hashlib.sha256(native_payload).hexdigest() != association.native_artifact_sha256
        ):
            raise ValueError("association native artifact digest is missing or stale")
        archive = json.loads(native_payload)
        if archive["source_sha256"] != association.source_sha256:
            raise ValueError("association source digest is stale")
        original_directory = (
            store.originals / "accepted" / document.raw_digest.removeprefix("sha256:")
        )
        _safe_path(store.root, original_directory)
        if not any(
            hashlib.sha256(_safe_read(path, 512 * 1024 * 1024)).hexdigest()
            == association.source_sha256
            for path in original_directory.iterdir()
            if not path.is_symlink() and path.is_file()
        ):
            raise ValueError("association source SHA256 differs from retained original")
        native_tree = archive["native_document"]
        pending = [native_tree]
        while pending:
            node = pending.pop()
            if node.get("images"):
                node["images"] = {
                    key: base64.b64encode(payloads[name]).decode("ascii")
                    for key, name in node["images"].items()
                }
            pending.extend(node.get("children") or [])
        native = parse_marker_native_json(native_tree)
        groups = {group.group_id: group for page in native.pages for group in page.table_groups}
        elements = {element.element_id: element for element in ir.elements}
        for fragment in association.fragments:
            group = groups.get(fragment.table_group_id)
            if group is None or (
                group.page_index,
                group.table_block_id,
                group.caption_block_id,
            ) != (fragment.page_index, fragment.table_block_id, fragment.caption_block_id):
                raise ValueError("association fragment differs from native TableGroup membership")
            for block_id, kind in (
                (fragment.table_block_id, ElementType.table),
                (fragment.caption_block_id, ElementType.caption),
            ):
                element_id = _element_id(fragment.page_index, block_id)
                element = elements.get(element_id)
                if (
                    element is None
                    or element.element_type != kind
                    or element.page_index != fragment.page_index
                ):
                    raise ValueError(
                        "association canonical element mapping is missing or has wrong type"
                    )
                key = (association.document_id, element_id)
                if key in seen:
                    raise ValueError("reviewed associations overlap existing membership")
                seen.add(key)
            if not any(
                edge.relation == "caption_of"
                and edge.from_element_id
                == _element_id(fragment.page_index, fragment.caption_block_id)
                and edge.to_element_id == _element_id(fragment.page_index, fragment.table_block_id)
                for edge in ir.reading_order
            ):
                raise ValueError("association has no authenticated native caption relation")
        validated.append(association)
    return tuple(sorted(validated, key=lambda item: item.digest))


def _committed_set(store):
    snapshot = store.active_generation_metadata()
    if snapshot is None:
        return None, (), None
    directory = association_directory(store, snapshot.generation.generation_id)
    # Activation lives outside the input directory so deleting all input files
    # cannot erase the generation's committed requirement and select the base.
    receipt_path = directory.parent / "ASSOCIATIONS_COMMITTED.json"
    _safe_path(store.root, receipt_path)
    if not receipt_path.exists():
        if directory.exists():
            raise ValueError("committed association receipt is missing")
        return None, (), None
    receipt = json.loads(_safe_read(receipt_path, MAX_ASSOCIATION_BYTES))
    if not isinstance(receipt, dict) or set(receipt) != {
        "schema_version",
        "association_digests",
        "set_digest",
    }:
        raise ValueError("association receipt is malformed")
    digests = receipt["association_digests"]
    if (
        receipt["schema_version"] != "reviewed-marker-table-association-set.v1"
        or not isinstance(digests, list)
        or len(digests) > 1000
        or any(
            not isinstance(value, str)
            or len(value) != 71
            or not value.startswith("sha256:")
            or any(char not in "0123456789abcdef" for char in value[7:])
            for value in digests
        )
        or digests != sorted(set(digests))
        or receipt["set_digest"] != canonical_digest({"association_digests": digests})
    ):
        raise ValueError("association receipt identity is invalid")
    if not digests:
        return receipt_path, (), None
    selected = directory / "sets" / receipt["set_digest"].removeprefix("sha256:")
    _safe_path(store.root, selected)
    expected = {value.removeprefix("sha256:") + ".json" for value in digests}
    if not selected.is_dir() or {path.name for path in selected.iterdir()} != expected:
        raise ValueError("committed association input set is missing or not closed")
    paths = tuple(selected / name for name in sorted(expected))
    return receipt_path, paths, selected


def association_input_paths(store) -> tuple[Path, ...]:
    receipt, paths, _ = _committed_set(store)
    return (receipt, *paths) if receipt else ()


def load_reviewed_table_associations(store) -> tuple[ReviewedTableAssociation, ...]:
    _, paths, _ = _committed_set(store)
    records = []
    for path in paths:
        _safe_path(store.root, path)
        record = ReviewedTableAssociation.model_validate_json(
            _safe_read(path, MAX_ASSOCIATION_BYTES)
        )
        if path.name != record.digest.removeprefix("sha256:") + ".json":
            raise ValueError("association filename does not authenticate its payload")
        records.append(record)
    return validate_reviewed_table_associations(store, records) if records else ()


def _set_receipt(associations) -> bytes:
    digests = sorted(item.digest for item in associations)
    return canonical_json_bytes(
        {
            "schema_version": "reviewed-marker-table-association-set.v1",
            "association_digests": digests,
            "set_digest": canonical_digest({"association_digests": digests}),
        }
    )


def register_reviewed_table_association(store, association: ReviewedTableAssociation):
    """Commit the exact input set only after its matching immutable index is built."""
    import shutil

    from super_rag.library.learned_runtime import _build_internal_reference_base

    association = ReviewedTableAssociation.model_validate(
        association.model_dump(mode="json")
        if isinstance(association, ReviewedTableAssociation)
        else association
    )
    if len(canonical_json_bytes(association.model_dump(mode="json"))) > MAX_ASSOCIATION_BYTES:
        raise ValueError("association exceeds its byte bound")
    with store.mutation_lock(actor="register-reviewed-table-association"):
        existing = load_reviewed_table_associations(store)
        proposed = (
            existing
            if any(item.digest == association.digest for item in existing)
            else (*existing, association)
        )
        proposed = validate_reviewed_table_associations(store, proposed)
        manifest = _build_internal_reference_base(store, associations=proposed)
        if proposed == existing:
            return manifest
        directory = association_directory(store, manifest.generation_id)
        receipt_payload = _set_receipt(proposed)
        set_digest = json.loads(receipt_payload)["set_digest"].removeprefix("sha256:")
        # Staging stays outside the activation directory. A failed first build or
        # staging write leaves an ordinary unassociated body unchanged.
        directory.parent.mkdir(parents=True, exist_ok=True)
        staging = directory.parent / (".association-" + uuid4().hex)
        staging.mkdir(mode=0o700)
        pending_receipt = directory.parent / (".association-receipt-" + uuid4().hex)
        initialized_empty_receipt = False
        activated = False
        try:
            for item in proposed:
                _write_new(
                    staging / (item.digest.removeprefix("sha256:") + ".json"),
                    canonical_json_bytes(item.model_dump(mode="json")),
                )
            _write_new(pending_receipt, receipt_payload)
            receipt_path = directory.parent / "ASSOCIATIONS_COMMITTED.json"
            _safe_path(store.root, receipt_path)
            if not receipt_path.exists():
                # Persist the previous empty state before exposing the input
                # directory. This is not a commitment to the proposed inputs.
                initial_receipt = directory.parent / (".association-empty-" + uuid4().hex)
                try:
                    _write_new(initial_receipt, _set_receipt(()))
                    os.replace(initial_receipt, receipt_path)
                    initialized_empty_receipt = True
                finally:
                    initial_receipt.unlink(missing_ok=True)
            directory.mkdir(exist_ok=True)
            sets = directory / "sets"
            _safe_path(store.root, sets)
            sets.mkdir(exist_ok=True)
            target = sets / set_digest
            _safe_path(store.root, target)
            if target.exists():
                if {path.name for path in target.iterdir()} != {
                    path.name for path in staging.iterdir()
                }:
                    raise ValueError("existing association set is not closed")
                for path in staging.iterdir():
                    _safe_path(store.root, target / path.name)
                    if _safe_read(target / path.name, MAX_ASSOCIATION_BYTES) != path.read_bytes():
                        raise ValueError("existing association set differs from proposed bytes")
            else:
                os.replace(staging, target)
            # This single replacement is the activation point. Previous sets and
            # profile directories remain available for historical references.
            os.replace(pending_receipt, receipt_path)
            activated = True
        finally:
            if initialized_empty_receipt and not activated:
                # Do not change an active body closure when the enclosing
                # mutation fails before activation and cannot publish its roots.
                if directory.exists():
                    shutil.rmtree(directory)
                receipt_path.unlink(missing_ok=True)
            if staging.exists():
                shutil.rmtree(staging)
            pending_receipt.unlink(missing_ok=True)
        return manifest
