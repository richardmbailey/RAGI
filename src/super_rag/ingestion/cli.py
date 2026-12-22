"""Offline operator commands for contained document reconstruction and review."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from super_rag.corpus import cli as corpus_cli
from super_rag.corpus.canonical import ContentHash, canonical_json_bytes, verify_content
from super_rag.corpus.contracts import CorpusGenerationManifest
from super_rag.corpus.store import LocalArtifactStore
from super_rag.ingestion.components import (
    RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE,
    ComponentAdmissionError,
)
from super_rag.ingestion.contracts import (
    ComponentCandidate,
    DocumentIR,
    DocumentPreflightRecord,
    DocumentReconstructionRecord,
    HumanReviewCorrection,
    HumanReviewRecord,
    MarkdownProjectionRecord,
    PageClassification,
    ParseObservation,
    ReconstructionLimits,
    WorkerOperation,
)
from super_rag.ingestion.isolation import (
    DocumentReconstructionCoordinator,
    ReconstructionContainmentError,
    ReconstructionSourceDenialError,
)
from super_rag.ingestion.observation_files import read_group
from super_rag.ingestion.projection import MarkdownProjection, validate_projection_round_trip
from super_rag.ingestion.review import (
    approve_reconstruction,
    compare_observation_routes,
    reject_reconstruction,
    render_review_html,
)
from super_rag.ingestion.serialization import reconstruction_json_bytes


class DocumentOperatorError(ValueError):
    """Raised for incomplete, unsafe, or inconsistent operator input."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    preflight = commands.add_parser("preflight")
    _add_worker_arguments(preflight)
    preflight.add_argument("--output-dir", type=Path)
    preflight.add_argument("--yes", action="store_true")

    reconstruct = commands.add_parser("reconstruct")
    _add_worker_arguments(reconstruct)
    reconstruct.add_argument("--output-dir", type=Path, required=True)
    reconstruct.add_argument("--artifact-root", type=Path)
    reconstruct.add_argument("--yes", action="store_true")

    compare = commands.add_parser("compare-routes")
    compare.add_argument("--observations-dir", type=Path, required=True)

    review = commands.add_parser("render-review")
    review.add_argument("--document-ir", type=Path, required=True)
    review.add_argument("--reconstruction", type=Path, required=True)
    review.add_argument("--page-renders-dir", type=Path)
    review.add_argument("--output", type=Path, required=True)
    review.add_argument("--yes", action="store_true")

    for name in ("approve", "reject"):
        decision = commands.add_parser(name)
        decision.add_argument("--document-ir", type=Path, required=True)
        decision.add_argument("--reconstruction", type=Path, required=True)
        decision.add_argument("--review-id", required=True)
        decision.add_argument("--reviewer-reference", required=True)
        decision.add_argument("--reason", required=True)
        decision.add_argument("--reviewed-at", required=True)
        decision.add_argument("--reviewed-element-id", action="append", default=[])
        decision.add_argument("--review-all-required", action="store_true")
        decision.add_argument("--corrections", type=Path)
        decision.add_argument("--output-dir", type=Path, required=True)
        decision.add_argument("--yes", action="store_true")

    stage = commands.add_parser("stage-reconstruction")
    stage.add_argument("--reconstruction", type=Path, required=True)
    stage.add_argument("--manifest", type=Path, required=True)
    stage.add_argument("--artifacts-dir", type=Path, required=True)
    stage.add_argument("--state-root", type=Path, required=True)
    stage.add_argument("--artifact-root", type=Path, required=True)
    stage.add_argument("--idempotency-key", required=True)
    stage.add_argument("--signed-manifest", type=Path)
    stage.add_argument("--trust-store", type=Path)
    stage.add_argument("--verification-time")
    stage.add_argument("--yes", action="store_true")
    return parser


def _add_worker_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--document-version", required=True)
    parser.add_argument(
        "--scratch-root",
        type=Path,
        default=Path("/tmp/super-rag-reconstruction"),
    )
    parser.add_argument("--max-file-bytes", type=int, default=25_000_000)
    parser.add_argument("--max-pages", type=int, default=500)
    parser.add_argument("--max-wall-seconds", type=int, default=120)
    parser.add_argument("--max-memory-bytes", type=int, default=2_000_000_000)
    parser.add_argument("--allow-http-link-annotations", action="store_true")
    parser.add_argument("--native-layout-cross-check", action="store_true")
    parser.add_argument(
        "--component-registry-profile",
        choices=("reference.v1", RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE),
        default="reference.v1",
        help="select the reviewed component registry for the contained worker",
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except ReconstructionSourceDenialError as exc:
        _write_json({"status": "denied", "denial": exc.denial.model_dump(mode="json")})
        return 1
    except (
        OSError, ValueError, ValidationError, ReconstructionContainmentError, ComponentAdmissionError
    ) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    mutating = args.command in {
        "reconstruct",
        "render-review",
        "approve",
        "reject",
        "stage-reconstruction",
    } or (args.command == "preflight" and args.output_dir is not None)
    if mutating and not args.yes:
        raise DocumentOperatorError(
            f"{args.command} writes durable state and requires explicit --yes confirmation"
        )
    if args.command in {"preflight", "reconstruct"}:
        return _run_worker(args)
    if args.command == "compare-routes":
        observations_directory = _existing_directory(
            args.observations_dir, label="observations directory"
        )
        grouped = read_group(observations_directory)
        payloads = grouped.values() if grouped else (
            path.read_bytes()
            for path in sorted(observations_directory.glob("observation-*.json"))
            if path.is_file() and not path.is_symlink()
        )
        observations = [ParseObservation.model_validate_json(raw) for raw in payloads]
        _write_json({"comparisons": compare_observation_routes(observations)})
        return 0
    if args.command == "render-review":
        document_ir = _read_model(args.document_ir, DocumentIR)
        reconstruction = _read_model(args.reconstruction, DocumentReconstructionRecord)
        renders = _read_page_renders(args.page_renders_dir)
        output = _new_output_path(args.output, label="review output")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            render_review_html(document_ir, reconstruction, page_render_payloads=renders),
            encoding="utf-8",
        )
        _write_json({"status": "written", "review_artifact": str(output)})
        return 0
    if args.command in {"approve", "reject"}:
        return _run_review_decision(args)
    return _stage_reconstruction(args)


def _run_worker(args: argparse.Namespace) -> int:
    source = _existing_file(args.source, label="source PDF")
    limits = ReconstructionLimits(
        max_file_bytes=args.max_file_bytes,
        max_pages=args.max_pages,
        max_wall_seconds=args.max_wall_seconds,
        max_memory_bytes=args.max_memory_bytes,
    )
    artifact_store = (
        LocalArtifactStore(_safe_root(args.artifact_root, label="artifact root"))
        if args.command == "reconstruct" and args.artifact_root is not None
        else None
    )
    coordinator = DocumentReconstructionCoordinator(
        scratch_root=_safe_root(args.scratch_root, label="scratch root"),
        artifact_store=artifact_store,
        component_registry_profile=args.component_registry_profile,
    )
    outcome = coordinator.run(
        source,
        operation=(
            WorkerOperation.preflight
            if args.command == "preflight"
            else WorkerOperation.reconstruct
        ),
        run_id=args.run_id,
        document_id=args.document_id,
        document_version=args.document_version,
        limits=limits,
        allow_http_link_annotations=args.allow_http_link_annotations,
        native_layout_cross_check=args.native_layout_cross_check,
    )
    if args.output_dir is not None:
        output_directory = _new_directory(args.output_dir, label="output directory")
        _materialize_worker_artifacts(
            outcome.result.artifacts, outcome.artifact_payloads, output_directory
        )
    summary = {
        "status": outcome.result.status.value,
        "reason_codes": outcome.result.reason_codes,
        "diagnostic_messages": outcome.result.diagnostic_messages,
        "artifact_identities": {
            name: identity.model_dump(mode="json")
            for name, identity in sorted(outcome.imported_artifacts.items())
        },
        "output_directory": str(args.output_dir.resolve()) if args.output_dir else None,
        "active_generation_changed": False,
    }
    _write_json(summary)
    return 0 if outcome.result.status.value == "completed" else 1


def _run_review_decision(args: argparse.Namespace) -> int:
    document_ir = _read_model(args.document_ir, DocumentIR)
    reconstruction = _read_model(args.reconstruction, DocumentReconstructionRecord)
    reviewed_ids = list(args.reviewed_element_id)
    if args.review_all_required:
        reviewed_ids.extend(
            element.element_id for element in document_ir.elements if element.requires_review
        )
    if not reviewed_ids:
        raise DocumentOperatorError("review decision requires explicit reviewed element IDs")
    output_directory = _new_directory(args.output_dir, label="review output directory")
    if args.command == "approve":
        corrections = _read_corrections(args.corrections)
        outcome = approve_reconstruction(
            document_ir,
            reconstruction,
            review_id=args.review_id,
            reviewer_reference=args.reviewer_reference,
            reason=args.reason,
            reviewed_at=args.reviewed_at,
            reviewed_element_ids=reviewed_ids,
            corrections=corrections,
        )
        for name, payload in outcome.artifact_payloads.items():
            suffix = ".md" if name == "markdown" else ".json"
            _write_new_file(output_directory / f"{name}{suffix}", payload)
        status = "approved"
        reconstruction_identity = outcome.artifact_identities["reconstruction"].model_dump(
            mode="json"
        )
    else:
        if args.corrections is not None:
            raise DocumentOperatorError("rejected reviews cannot publish corrected text")
        review = reject_reconstruction(
            reconstruction,
            review_id=args.review_id,
            reviewer_reference=args.reviewer_reference,
            reason=args.reason,
            reviewed_at=args.reviewed_at,
            reviewed_element_ids=reviewed_ids,
        )
        _write_new_file(output_directory / "review.json", reconstruction_json_bytes(review))
        status = "rejected"
        reconstruction_identity = None
    _write_json(
        {
            "status": status,
            "output_directory": str(output_directory),
            "reconstruction_identity": reconstruction_identity,
            "active_generation_changed": False,
        }
    )
    return 0


def _stage_reconstruction(args: argparse.Namespace) -> int:
    reconstruction = _read_model(args.reconstruction, DocumentReconstructionRecord)
    manifest = _read_model(args.manifest, CorpusGenerationManifest)
    if not reconstruction.publication_eligible:
        raise DocumentOperatorError("only a quality-passed reconstruction can be staged")
    matching_reconstructions = [
        record
        for record in manifest.reconstructions
        if record.document_ir_artifact == reconstruction.document_ir_hash
    ]
    if len(matching_reconstructions) != 1:
        raise DocumentOperatorError(
            "manifest must contain exactly one reconstruction bound to the reviewed DocumentIR"
        )
    manifest_reconstruction = matching_reconstructions[0]
    artifacts_directory = _existing_directory(args.artifacts_dir, label="artifacts directory")
    _validate_staged_reconstruction_bundle(
        reconstruction,
        manifest,
        manifest_reconstruction=manifest_reconstruction,
        artifacts_directory=artifacts_directory,
    )
    if not any(
        projection.reconstruction_record_id == manifest_reconstruction.record_id
        and projection.mapping_artifact in reconstruction.projection_hashes
        and projection.markdown_artifact in reconstruction.projection_hashes
        for projection in manifest.projections
    ):
        raise DocumentOperatorError("manifest has no matching Markdown projection and map")
    observation_hashes = {record.observation_artifact for record in manifest.parse_observations}
    if not set(reconstruction.parse_observation_hashes).issubset(observation_hashes):
        raise DocumentOperatorError("manifest omits one or more retained parse observations")
    if reconstruction.review_record_hashes and not any(
        record.target_record_id == manifest_reconstruction.record_id
        and record.decision_artifact in reconstruction.review_record_hashes
        for record in manifest.quality_decisions
    ):
        raise DocumentOperatorError("manifest omits the binding human-review decision")
    forwarded = [
        "generation-stage",
        "--state-root",
        str(args.state_root),
        "--artifact-root",
        str(args.artifact_root),
        "--manifest",
        str(args.manifest),
        "--artifacts-dir",
        str(args.artifacts_dir),
        "--idempotency-key",
        args.idempotency_key,
        "--yes",
    ]
    for flag, value in (
        ("--signed-manifest", args.signed_manifest),
        ("--trust-store", args.trust_store),
        ("--verification-time", args.verification_time),
    ):
        if value is not None:
            forwarded.extend([flag, str(value)])
    return corpus_cli.main(forwarded)


def _validate_staged_reconstruction_bundle(
    reconstruction: DocumentReconstructionRecord,
    manifest: CorpusGenerationManifest,
    *,
    manifest_reconstruction,
    artifacts_directory: Path,
) -> None:
    reconstruction_payload = reconstruction_json_bytes(reconstruction)
    if manifest_reconstruction.reconstruction_artifact is None:
        raise DocumentOperatorError("manifest reconstruction omits its decision artifact")
    verify_content(reconstruction_payload, manifest_reconstruction.reconstruction_artifact)
    expected_bindings = {
        "preflight": (
            manifest_reconstruction.preflight_artifact,
            reconstruction.preflight_record_hash,
        ),
        "DocumentIR": (
            manifest_reconstruction.document_ir_artifact,
            reconstruction.document_ir_hash,
        ),
        "component registry": (
            manifest_reconstruction.component_registry_artifact,
            reconstruction.component_registry_hash,
        ),
    }
    for label, (manifest_identity, reconstruction_identity) in expected_bindings.items():
        if manifest_identity is None or manifest_identity != reconstruction_identity:
            raise DocumentOperatorError(
                f"manifest {label} identity differs from the reconstruction decision"
            )
    if (
        manifest_reconstruction.page_classification_artifacts
        != reconstruction.page_classification_hashes
    ):
        raise DocumentOperatorError(
            "manifest page classifications differ from the reconstruction decision"
        )

    preflight = DocumentPreflightRecord.model_validate_json(
        _bound_artifact(artifacts_directory, reconstruction.preflight_record_hash)
    )
    if preflight.raw_file_hash != reconstruction.raw_file_hash:
        raise DocumentOperatorError("preflight and reconstruction raw-source identities differ")
    document_ir = DocumentIR.model_validate_json(
        _bound_artifact(artifacts_directory, reconstruction.document_ir_hash)
    )
    if (
        document_ir.document_id != reconstruction.document_id
        or document_ir.document_version != reconstruction.document_version
        or document_ir.raw_file_hash != reconstruction.raw_file_hash
        or document_ir.preflight_id != preflight.preflight_id
    ):
        raise DocumentOperatorError("DocumentIR identity does not match its reconstruction")
    document_record = next(
        (
            record
            for record in manifest.registered_documents
            if record.record_id == manifest_reconstruction.document_record_id
        ),
        None,
    )
    if document_record is None or document_record.document_id != reconstruction.document_id:
        raise DocumentOperatorError("manifest registered document differs from reconstruction")
    raw_record = next(
        (
            record
            for record in manifest.raw_sources
            if record.record_id == manifest_reconstruction.raw_source_record_id
        ),
        None,
    )
    if raw_record is None or raw_record.raw_artifact != reconstruction.raw_file_hash:
        raise DocumentOperatorError("manifest raw source differs from reconstruction")

    classifications = [
        PageClassification.model_validate_json(_bound_artifact(artifacts_directory, identity))
        for identity in reconstruction.page_classification_hashes
    ]
    if [item.page_index for item in classifications] != list(range(len(document_ir.pages))):
        raise DocumentOperatorError("page classifications do not cover every DocumentIR page")
    if any(
        page.classification_id != classification.classification_id
        for page, classification in zip(document_ir.pages, classifications, strict=True)
    ):
        raise DocumentOperatorError("DocumentIR pages bind different classifications")

    registry_payload = _bound_artifact(artifacts_directory, reconstruction.component_registry_hash)
    registry_json = json.loads(registry_payload)
    if not isinstance(registry_json, list):
        raise DocumentOperatorError("component registry artifact must contain a list")
    registry = [ComponentCandidate.model_validate(item) for item in registry_json]
    if len({component.component_id for component in registry}) != len(registry):
        raise DocumentOperatorError("component registry contains duplicate component IDs")

    manifest_observation_hashes = {
        record.observation_artifact
        for record in manifest.parse_observations
        if record.reconstruction_record_id == manifest_reconstruction.record_id
    }
    if manifest_observation_hashes != set(reconstruction.parse_observation_hashes):
        raise DocumentOperatorError(
            "manifest parse observations differ from the reconstruction decision"
        )
    observations = [
        ParseObservation.model_validate_json(_bound_artifact(artifacts_directory, identity))
        for identity in reconstruction.parse_observation_hashes
    ]
    observation_by_id = {item.observation_id: item for item in observations}
    if len(observation_by_id) != len(observations):
        raise DocumentOperatorError("parse observation IDs must be unique")
    observation_record_by_hash = {
        record.observation_artifact: record
        for record in manifest.parse_observations
        if record.reconstruction_record_id == manifest_reconstruction.record_id
    }
    component_record_by_id = {record.record_id: record for record in manifest.components}
    registry_by_id = {component.component_id: component for component in registry}
    for identity, observation in zip(
        reconstruction.parse_observation_hashes, observations, strict=True
    ):
        if observation.observation_type.value == "human_review":
            continue
        observation_record = observation_record_by_hash[identity]
        component_record = component_record_by_id.get(observation_record.component_record_id)
        component = registry_by_id.get(observation.parser_id)
        if (
            component_record is None
            or component is None
            or component_record.component_id != observation.parser_id
            or component_record.version != observation.parser_version_or_model_revision
            or component.executable_hash is None
            or component_record.binary_artifact != component.executable_hash
        ):
            raise DocumentOperatorError(
                f"observation {observation.observation_id!r} has no exact manifest component"
            )
    for element in document_ir.elements:
        bound_ids = [
            *([element.selected_observation_id] if element.selected_observation_id else []),
            *element.alternative_observation_ids,
        ]
        if any(observation_id not in observation_by_id for observation_id in bound_ids):
            raise DocumentOperatorError(
                f"element {element.element_id!r} references an unretained observation"
            )
        if len(bound_ids) != len(set(bound_ids)):
            raise DocumentOperatorError(
                f"element {element.element_id!r} repeats an observation binding"
            )
        if any(
            observation_by_id[observation_id].document_id != document_ir.document_id
            or observation_by_id[observation_id].document_version != document_ir.document_version
            or observation_by_id[observation_id].page_index != element.page_index
            for observation_id in bound_ids
        ):
            raise DocumentOperatorError(
                f"element {element.element_id!r} binds an observation from another source"
            )

    projection_records = [
        record
        for record in manifest.projections
        if record.reconstruction_record_id == manifest_reconstruction.record_id
    ]
    matching_projections = [
        record
        for record in projection_records
        if record.mapping_artifact in reconstruction.projection_hashes
        and record.markdown_artifact in reconstruction.projection_hashes
    ]
    if len(matching_projections) != 1 or len(reconstruction.projection_hashes) != 2:
        raise DocumentOperatorError(
            "reconstruction requires exactly one bound Markdown and projection map"
        )
    projection_record = matching_projections[0]
    projection = MarkdownProjectionRecord.model_validate_json(
        _bound_artifact(artifacts_directory, projection_record.mapping_artifact)
    )
    markdown_payload = _bound_artifact(artifacts_directory, projection_record.markdown_artifact)
    try:
        markdown = markdown_payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentOperatorError("Markdown projection is not valid UTF-8") from exc
    validate_projection_round_trip(
        document_ir,
        MarkdownProjection(markdown=markdown, record=projection),
    )

    decision_hashes = {
        record.decision_artifact
        for record in manifest.quality_decisions
        if record.target_record_id == manifest_reconstruction.record_id
    }
    if not set(reconstruction.review_record_hashes).issubset(decision_hashes):
        raise DocumentOperatorError("manifest omits a reconstruction review decision")
    for identity in reconstruction.review_record_hashes:
        HumanReviewRecord.model_validate_json(_bound_artifact(artifacts_directory, identity))


def _bound_artifact(root: Path, identity: ContentHash | None) -> bytes:
    if identity is None:
        raise DocumentOperatorError("required reconstruction artifact identity is missing")
    path = root / identity.digest.removeprefix("sha256:")
    if path.is_symlink():
        raise DocumentOperatorError("reconstruction artifact cannot be a symlink")
    resolved = path.resolve(strict=True)
    if resolved.parent != root or not resolved.is_file():
        raise DocumentOperatorError("reconstruction artifact escapes its artifact directory")
    payload = resolved.read_bytes()
    verify_content(payload, identity)
    return payload


def _materialize_worker_artifacts(
    descriptors: list[Any],
    payloads: dict[str, bytes],
    output_directory: Path,
) -> None:
    descriptor_by_name = {descriptor.name: descriptor for descriptor in descriptors}
    for name, payload in sorted(payloads.items()):
        descriptor = descriptor_by_name[name]
        filename = Path(descriptor.relative_path).name
        _write_new_file(output_directory / filename, payload)


def _read_page_renders(directory: Path | None) -> dict[int, bytes]:
    if directory is None:
        return {}
    root = _existing_directory(directory, label="page-render directory")
    renders: dict[int, bytes] = {}
    for path in sorted(root.glob("page-*-render.png")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            page_index = int(path.name.split("-")[1])
        except (IndexError, ValueError) as exc:
            raise DocumentOperatorError(f"invalid page-render name: {path.name}") from exc
        renders[page_index] = path.read_bytes()
    return renders


def _read_corrections(path: Path | None) -> list[HumanReviewCorrection]:
    if path is None:
        return []
    payload = json.loads(_existing_file(path, label="corrections JSON").read_bytes())
    if not isinstance(payload, list):
        raise DocumentOperatorError("corrections JSON must be a list")
    return [HumanReviewCorrection.model_validate(item) for item in payload]


def _read_model(path: Path, model_type):
    return model_type.model_validate_json(_existing_file(path, label="JSON input").read_bytes())


def _existing_file(path: Path, *, label: str) -> Path:
    original = path.expanduser().absolute()
    if original.is_symlink():
        raise DocumentOperatorError(f"{label} cannot be a symlink")
    resolved = original.resolve(strict=True)
    if not resolved.is_file():
        raise DocumentOperatorError(f"{label} must be a regular file")
    return resolved


def _existing_directory(path: Path, *, label: str) -> Path:
    resolved = _safe_root(path, label=label)
    if not resolved.is_dir() or resolved.is_symlink():
        raise DocumentOperatorError(f"{label} must be an existing non-symlink directory")
    return resolved


def _safe_root(path: Path, *, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == Path(resolved.anchor):
        raise DocumentOperatorError(f"{label} cannot be a filesystem root")
    return resolved


def _new_directory(path: Path, *, label: str) -> Path:
    resolved = _safe_root(path, label=label)
    if resolved.exists():
        raise DocumentOperatorError(f"{label} already exists; refusing to overwrite it")
    resolved.mkdir(parents=True, mode=0o700)
    return resolved


def _new_output_path(path: Path, *, label: str) -> Path:
    resolved = _safe_root(path, label=label)
    if resolved.exists():
        raise DocumentOperatorError(f"{label} already exists; refusing to overwrite it")
    return resolved


def _write_new_file(path: Path, payload: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(payload)


def _write_json(value: Any) -> None:
    sys.stdout.buffer.write(canonical_json_bytes(value))


if __name__ == "__main__":
    raise SystemExit(main())
