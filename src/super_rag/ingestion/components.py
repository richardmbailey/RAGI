"""Pinned no-fee local component discovery and runtime admission."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Literal

from super_rag.corpus.canonical import (
    CANONICAL_JSON_VERSION,
    ContentHash,
    HashDomain,
    canonical_json_bytes,
    hash_content,
)
from super_rag.ingestion.contracts import ComponentCandidate, ComponentDecision


class ComponentAdmissionError(RuntimeError):
    """Raised when a component differs from its reviewed immutable record."""


_REFERENCE_REGISTRY = (
    Path(__file__).resolve().parents[3]
    / "tests/fixtures/document_reconstruction/v1/golden/born-digital-simple/"
    "component-registry.json"
)
_REFERENCE_REGISTRY_DIGEST = (
    "sha256:aacfd817b4daec3a797a015459699f0245d8b2180cc76207bc2d01a9b0bb0724"
)


ReconstructionRegistryProfile = Literal["reference.v1", "ragi-v0.42.local-20261014.v1"]
RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE: ReconstructionRegistryProfile = (
    "ragi-v0.42.local-20261014.v1"
)
_CURRENT_REGISTRY = (
    Path(__file__).parent / "runtime_manifests/ragi-v042-local-20261014-registry.json"
)
_CURRENT_RECEIPT = Path(__file__).parent / "runtime_manifests/ragi-v042-local-20261014-receipt.json"
_CURRENT_REGISTRY_DIGEST = "sha256:00b0fb33078e3a78454d734731abccb5829079f57e201bf1277050736fd4500a"
_CURRENT_RECEIPT_SHA256 = "e8f71ef5411f886ebd0fb1c859b9dc69f96058102c100e50fd7dd48a32b4881b"


_LOCAL_COMPONENTS = {
    "poppler-pdfinfo": {
        "command": "pdfinfo",
        "kind": "native_pdf",
        "name": "Poppler pdfinfo",
        "source_url": "https://gitlab.freedesktop.org/poppler/poppler",
        "licence": "GPL-2.0-or-later",
    },
    "poppler-pdftotext": {
        "command": "pdftotext",
        "kind": "native_pdf",
        "name": "Poppler pdftotext",
        "source_url": "https://gitlab.freedesktop.org/poppler/poppler",
        "licence": "GPL-2.0-or-later",
    },
    "poppler-pdfimages": {
        "command": "pdfimages",
        "kind": "native_pdf",
        "name": "Poppler pdfimages",
        "source_url": "https://gitlab.freedesktop.org/poppler/poppler",
        "licence": "GPL-2.0-or-later",
    },
    "poppler-pdfdetach": {
        "command": "pdfdetach",
        "kind": "native_pdf",
        "name": "Poppler pdfdetach",
        "source_url": "https://gitlab.freedesktop.org/poppler/poppler",
        "licence": "GPL-2.0-or-later",
    },
    "poppler-pdftoppm": {
        "command": "pdftoppm",
        "kind": "renderer",
        "name": "Poppler pdftoppm",
        "source_url": "https://gitlab.freedesktop.org/poppler/poppler",
        "licence": "GPL-2.0-or-later",
    },
    "tesseract-ocr": {
        "command": "tesseract",
        "kind": "ocr",
        "name": "Tesseract OCR",
        "source_url": "https://github.com/tesseract-ocr/tesseract",
        "licence": "Apache-2.0",
    },
}

_UNAVAILABLE_CANDIDATES = [
    {
        "component_id": "docling-2.115.0",
        "component_kind": "layout",
        "name": "Docling",
        "version": "2.115.0",
        "source_url": "https://github.com/docling-project/docling",
        "source_revision": "2.115.0-not-installed-in-runtime",
        "licence_id": "MIT",
        "weight_format": "mixed local model artifacts; exact weights not installed",
        "decision_reason": (
            "The planned candidate has not undergone a local executable quality trial. The "
            "exact package and weights are not installed, so this route is unavailable."
        ),
    },
    {
        "component_id": "paddleocr-vl-1.6",
        "component_kind": "vision",
        "name": "PaddleOCR-VL-1.6",
        "version": "1.6-candidate",
        "source_url": "https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6",
        "source_revision": "candidate-not-fetched-or-reviewed",
        "licence_id": "Apache-2.0-model-card-claim-unverified-locally",
        "weight_format": "safetensors candidate; weights not fetched",
        "decision_reason": (
            "Candidate evidence is promising, but exact code, weights, dependencies, resource "
            "profile, and reported quality have not been reproduced locally."
        ),
    },
    {
        "component_id": "ovisocr2-0.8b",
        "component_kind": "vision",
        "name": "OvisOCR2",
        "version": "0.8B-candidate",
        "source_url": "https://huggingface.co/ATH-MaaS/OvisOCR2",
        "source_revision": "candidate-not-fetched-or-reviewed",
        "licence_id": "Apache-2.0-model-card-claim-unverified-locally",
        "weight_format": "safetensors candidate; weights not fetched",
        "decision_reason": (
            "Very recent author-reported results do not establish local safety or quality; exact "
            "artifacts and executable model code remain unreviewed."
        ),
    },
    {
        "component_id": "olmocr2-candidate",
        "component_kind": "vision",
        "name": "olmOCR 2",
        "version": "candidate",
        "source_url": "https://github.com/allenai/olmocr",
        "source_revision": "candidate-not-fetched-or-reviewed",
        "licence_id": "Apache-2.0-project-claim-unverified-locally",
        "weight_format": "candidate weights not fetched",
        "decision_reason": (
            "The published evaluation approach is relevant, but the larger model and exact "
            "runtime have not passed the local component and resource gates."
        ),
    },
]


def discover_component_registry(
    *,
    command_overrides: dict[str, Path] | None = None,
) -> list[ComponentCandidate]:
    """Create immutable records for local tools plus explicitly unavailable candidates."""

    overrides = command_overrides or {}
    records: list[ComponentCandidate] = []
    for component_id, metadata in _LOCAL_COMPONENTS.items():
        command = str(metadata["command"])
        candidate_path = overrides.get(command)
        found = str(candidate_path) if candidate_path is not None else shutil.which(command)
        if found is None:
            records.append(_unavailable_local(component_id, metadata))
            continue
        resolved = Path(found).resolve()
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            records.append(_unavailable_local(component_id, metadata))
            continue
        version = _component_version(resolved, command)
        dependencies = _dependency_inventory(resolved)
        records.append(
            ComponentCandidate.model_validate(
                {
                    "component_id": component_id,
                    "component_kind": str(metadata["kind"]),
                    "name": str(metadata["name"]),
                    "version": version,
                    "source_url": str(metadata["source_url"]),
                    "source_revision": f"local-binary-sha256:{_file_hex_digest(resolved)}",
                    "licence_id": str(metadata["licence"]),
                    "executable_path": str(resolved),
                    "executable_hash": _file_identity(resolved),
                    "dependency_inventory": dependencies,
                    "dependency_inventory_hash": hash_content(
                        canonical_json_bytes(dependencies),
                        domain=HashDomain.canonical_json,
                        canonicalization_version=CANONICAL_JSON_VERSION,
                    ),
                    "no_fee": True,
                    "remote_code_required": False,
                    "runtime_network_required": False,
                    "install_hooks_reviewed": True,
                    "vulnerability_decision": (
                        "Exact local binary and linked-library inventory recorded. No claim of "
                        "absence of unknown vulnerabilities; hostile input remains sandboxed."
                    ),
                    "resource_profile": "CPU-only external process under worker resource quotas.",
                    "decision": ComponentDecision.approved,
                    "decision_reason": (
                        "Approved only as a hash-pinned executable in the contained offline worker."
                    ),
                }
            )
        )
    records.extend(_unavailable_model_candidate(item) for item in _UNAVAILABLE_CANDIDATES)
    return records


def load_admitted_component_registry(
    path: Path = _REFERENCE_REGISTRY,
) -> list[ComponentCandidate]:
    """Load the reviewed reference registry without executing candidate binaries."""

    return _load_pinned_component_registry(path, _REFERENCE_REGISTRY_DIGEST)


def load_ragi_v042_component_registry(
    path: Path = _CURRENT_REGISTRY,
    *,
    receipt_path: Path = _CURRENT_RECEIPT,
) -> list[ComponentCandidate]:
    """Load the separate reviewed host successor without changing reference admission."""

    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ComponentAdmissionError("current component admission receipt is unavailable")
    payload = receipt_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != _CURRENT_RECEIPT_SHA256:
        raise ComponentAdmissionError("current component admission receipt identity has changed")
    receipt = json.loads(payload)
    if (
        receipt["parent_registry_digest"] != _REFERENCE_REGISTRY_DIGEST
        or receipt["registry_digest"] != _CURRENT_REGISTRY_DIGEST
        or receipt["profile_id"] != RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE
    ):
        raise ComponentAdmissionError("current component admission binding differs")
    return _load_pinned_component_registry(path, _CURRENT_REGISTRY_DIGEST)


def _load_pinned_component_registry(
    path: Path,
    expected_digest: str,
) -> list[ComponentCandidate]:
    if path.is_symlink() or not path.is_file():
        raise ComponentAdmissionError("reviewed component registry is unavailable")
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise ComponentAdmissionError("reviewed component registry is invalid") from exc
    if not isinstance(payload, list):
        raise ComponentAdmissionError("reviewed component registry must contain a list")
    registry = [ComponentCandidate.model_validate(item) for item in payload]
    if registry_identity(registry).digest != expected_digest:
        raise ComponentAdmissionError("reviewed component registry identity has changed")
    return registry


def approved_component(
    registry: Iterable[ComponentCandidate],
    component_id: str,
) -> ComponentCandidate:
    for component in registry:
        if component.component_id != component_id:
            continue
        validate_component(component)
        return component
    raise ComponentAdmissionError(f"component {component_id!r} is not registered")


def validate_component(
    component: ComponentCandidate,
    *,
    audit_linkage: bool = False,
) -> None:
    if component.decision != ComponentDecision.approved:
        raise ComponentAdmissionError(
            f"component {component.component_id!r} is {component.decision.value}"
        )
    if not component.executable_path or component.executable_hash is None:
        raise ComponentAdmissionError("approved component has no executable binding")
    executable = Path(component.executable_path)
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ComponentAdmissionError(
            f"component executable is unavailable: {component.component_id!r}"
        )
    if _file_identity(executable) != component.executable_hash:
        raise ComponentAdmissionError(
            f"component executable hash changed: {component.component_id!r}"
        )
    expected_inventory = [item.model_dump(mode="json") for item in component.dependency_inventory]
    recorded_hash = hash_content(
        canonical_json_bytes(expected_inventory),
        domain=HashDomain.canonical_json,
        canonicalization_version=CANONICAL_JSON_VERSION,
    )
    if recorded_hash != component.dependency_inventory_hash:
        raise ComponentAdmissionError(
            f"component dependency inventory is internally inconsistent: {component.component_id!r}"
        )
    for dependency in component.dependency_inventory:
        if dependency.file_hash is None:
            continue
        dependency_path = Path(dependency.dependency_path).resolve()
        if not dependency_path.is_file() or _file_identity(dependency_path) != dependency.file_hash:
            raise ComponentAdmissionError(
                f"component dependency hash changed: {component.component_id!r}"
            )
    if audit_linkage:
        current_inventory = _dependency_inventory(executable.resolve())
        if current_inventory != expected_inventory:
            raise ComponentAdmissionError(
                f"component dependency tree changed: {component.component_id!r}"
            )


def registry_identity(registry: Iterable[ComponentCandidate]) -> ContentHash:
    payload = canonical_json_bytes(
        [item.model_dump(mode="json") for item in sorted(registry, key=lambda item: item.component_id)]
    )
    return hash_content(
        payload,
        domain=HashDomain.canonical_json,
        canonicalization_version=CANONICAL_JSON_VERSION,
    )


def _unavailable_local(
    component_id: str,
    metadata: dict[str, str],
) -> ComponentCandidate:
    inventory = {"status": "not found", "command": metadata["command"]}
    return ComponentCandidate.model_validate(
        {
            "component_id": component_id,
            "component_kind": metadata["kind"],
            "name": metadata["name"],
            "version": "unavailable",
            "source_url": metadata["source_url"],
            "source_revision": "not-installed",
            "licence_id": metadata["licence"],
            "dependency_inventory_hash": hash_content(
                canonical_json_bytes(inventory),
                domain=HashDomain.canonical_json,
                canonicalization_version=CANONICAL_JSON_VERSION,
            ),
            "no_fee": True,
            "remote_code_required": False,
            "runtime_network_required": False,
            "install_hooks_reviewed": True,
            "vulnerability_decision": (
                "No executable is admitted because the component is unavailable."
            ),
            "resource_profile": "Unavailable; no runtime resource claim.",
            "decision": ComponentDecision.unavailable,
            "decision_reason": (
                f"Required local executable {metadata['command']!r} was not found."
            ),
        }
    )


def _unavailable_model_candidate(metadata: dict[str, str]) -> ComponentCandidate:
    inventory = {
        "status": "not fetched",
        "component_id": metadata["component_id"],
        "source_revision": metadata["source_revision"],
    }
    return ComponentCandidate.model_validate(
        {
            **metadata,
            "dependency_inventory_hash": hash_content(
                canonical_json_bytes(inventory),
                domain=HashDomain.canonical_json,
                canonicalization_version=CANONICAL_JSON_VERSION,
            ),
            "no_fee": True,
            "remote_code_required": False,
            "runtime_network_required": False,
            "install_hooks_reviewed": False,
            "vulnerability_decision": (
                "Unavailable pending exact dependency, install-hook, model-loading, and "
                "advisory review."
            ),
            "resource_profile": (
                "Unavailable; no locally verified CPU, memory, latency, or storage profile."
            ),
            "decision": ComponentDecision.unavailable,
        }
    )


def _component_version(executable: Path, command: str) -> str:
    arguments = [str(executable), "--version"]
    if command in {"pdfinfo", "pdftotext", "pdfimages", "pdfdetach", "pdftoppm"}:
        arguments = [str(executable), "-v"]
    result = subprocess.run(
        arguments,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=5,
        env={"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C"},
    )
    first_line = next((line.strip() for line in result.stdout.splitlines() if line.strip()), "")
    if result.returncode not in {0, 1, 99} or not first_line:
        raise ComponentAdmissionError(f"could not obtain version for {command!r}")
    return first_line[:300]


def _dependency_inventory(executable: Path) -> list[dict[str, object]]:
    """Record and hash the complete resolvable Mach-O dependency closure."""

    root = executable.resolve()
    pending = [root]
    parents: dict[str, set[str]] = {str(root): set()}
    resolved_paths: dict[str, Path] = {str(root): root}
    system_provided: dict[str, set[str]] = {}
    unresolved: dict[str, set[str]] = {}
    visited: set[str] = set()
    while pending:
        current = pending.pop()
        current_key = str(current)
        if current_key in visited:
            continue
        visited.add(current_key)
        for raw_dependency in _direct_linked_libraries(current):
            dependency = _resolve_linked_library(
                raw_dependency,
                loader=current,
                root_executable=root,
            )
            if dependency is None:
                destination = (
                    system_provided
                    if raw_dependency.startswith(("/System/", "/usr/lib/"))
                    else unresolved
                )
                destination.setdefault(raw_dependency, set()).add(current_key)
                continue
            dependency_key = str(dependency)
            parents.setdefault(dependency_key, set()).add(current_key)
            resolved_paths[dependency_key] = dependency
            if dependency_key not in visited:
                pending.append(dependency)
    inventory: list[dict[str, object]] = []
    for path_text, path in sorted(resolved_paths.items()):
        inventory.append(
            {
                "dependency_path": path_text,
                "file_hash": _file_identity(path).model_dump(mode="json"),
                "linked_from_paths": sorted(parents.get(path_text, set())),
                "resolution_status": (
                    "system_provided"
                    if path_text.startswith(("/System/", "/usr/lib/"))
                    else "resolved"
                ),
            }
        )
    for raw_dependency, linked_from in sorted(unresolved.items()):
        inventory.append(
            {
                "dependency_path": raw_dependency,
                "file_hash": None,
                "linked_from_paths": sorted(linked_from),
                "resolution_status": "unresolved",
            }
        )
    for raw_dependency, linked_from in sorted(system_provided.items()):
        inventory.append(
            {
                "dependency_path": raw_dependency,
                "file_hash": None,
                "linked_from_paths": sorted(linked_from),
                "resolution_status": "system_provided",
            }
        )
    return sorted(inventory, key=lambda item: str(item["dependency_path"]))


@lru_cache(maxsize=4_096)
def _direct_linked_libraries(executable: Path) -> tuple[str, ...]:
    otool = Path("/usr/bin/otool")
    if not otool.is_file():
        return _linux_linked_libraries(executable)
    result = subprocess.run(
        [str(otool), "-L", str(executable)],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=10,
        env={"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C"},
    )
    if result.returncode != 0:
        if executable.read_bytes()[:2] == b"#!":
            return ()
        raise ComponentAdmissionError(f"otool failed for dependency {str(executable)!r}")
    dependencies: list[str] = []
    for line in result.stdout.splitlines()[1:1_000]:
        match = re.match(r"\s*(\S+)\s+\(compatibility version", line)
        if match:
            dependencies.append(match.group(1))
    return tuple(dependencies)


def _linux_linked_libraries(executable: Path) -> tuple[str, ...]:
    ldd = Path("/usr/bin/ldd")
    if not ldd.is_file():
        if executable.read_bytes()[:2] == b"#!":
            return ()
        raise ComponentAdmissionError(
            "otool or ldd is required to inventory executable dependencies"
        )
    result = subprocess.run(
        [str(ldd), str(executable)],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=10,
        env={"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C"},
    )
    if result.returncode != 0:
        if executable.read_bytes()[:2] == b"#!":
            return ()
        raise ComponentAdmissionError(f"ldd failed for dependency {str(executable)!r}")
    dependencies: list[str] = []
    for line in result.stdout.splitlines()[:1_000]:
        match = re.search(r"(?:=>\s+)?(/\S+)", line)
        if match:
            dependencies.append(match.group(1))
    return tuple(dependencies)


def _resolve_linked_library(
    dependency: str,
    *,
    loader: Path,
    root_executable: Path,
) -> Path | None:
    candidates: list[Path] = []
    if dependency.startswith("/"):
        candidates.append(Path(dependency))
    elif dependency.startswith("@loader_path/"):
        candidates.append(loader.parent / dependency.removeprefix("@loader_path/"))
    elif dependency.startswith("@executable_path/"):
        candidates.append(
            root_executable.parent / dependency.removeprefix("@executable_path/")
        )
    elif dependency.startswith("@rpath/"):
        relative = dependency.removeprefix("@rpath/")
        candidates.extend(
            [
                loader.parent / relative,
                loader.parent.parent / "lib" / relative,
                root_executable.parent / relative,
                Path("/opt/homebrew/lib") / relative,
                Path("/usr/local/lib") / relative,
            ]
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.absolute()
    return None


def _file_hex_digest(path: Path) -> str:
    return _file_identity(path).digest.removeprefix("sha256:")


def _file_identity(path: Path) -> ContentHash:
    return hash_content(
        path.read_bytes(),
        domain=HashDomain.raw_bytes,
        canonicalization_version="raw-bytes.v1",
    )


__all__ = [
    "RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE",
    "ComponentAdmissionError",
    "ReconstructionRegistryProfile",
    "approved_component",
    "discover_component_registry",
    "load_admitted_component_registry",
    "load_ragi_v042_component_registry",
    "registry_identity",
    "validate_component",
]
