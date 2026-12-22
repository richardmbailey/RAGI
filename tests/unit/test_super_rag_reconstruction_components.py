"""Pinned component discovery and admission tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from super_rag.ingestion.components import (
    ComponentAdmissionError,
    approved_component,
    discover_component_registry,
    load_admitted_component_registry,
    load_ragi_v042_component_registry,
    registry_identity,
    validate_component,
)
from super_rag.ingestion.contracts import ComponentDecision


def _fake_tool(path: Path, version: str) -> None:
    path.write_text(f"#!/bin/sh\nprintf '{version}\\n'\n", encoding="utf-8")
    path.chmod(0o755)


def test_local_components_are_bound_to_version_and_binary_hash(tmp_path: Path) -> None:
    overrides: dict[str, Path] = {}
    for command in (
        "pdfinfo",
        "pdftotext",
        "pdfimages",
        "pdfdetach",
        "pdftoppm",
        "tesseract",
    ):
        path = tmp_path / command
        _fake_tool(path, f"{command} fixture-1")
        overrides[command] = path
    registry = discover_component_registry(command_overrides=overrides)
    approved = [item for item in registry if item.decision == ComponentDecision.approved]
    assert len(approved) == 6
    assert all(item.executable_hash is not None for item in approved)
    assert registry_identity(registry) == registry_identity(reversed(registry))


def test_component_hash_change_fails_before_execution(tmp_path: Path) -> None:
    paths: dict[str, Path] = {}
    for command in (
        "pdfinfo",
        "pdftotext",
        "pdfimages",
        "pdfdetach",
        "pdftoppm",
        "tesseract",
    ):
        path = tmp_path / command
        _fake_tool(path, f"{command} fixture-1")
        paths[command] = path
    component = discover_component_registry(command_overrides=paths)[0]
    assert component.executable_path is not None
    Path(component.executable_path).write_text("changed", encoding="utf-8")
    with pytest.raises(ComponentAdmissionError, match="hash changed"):
        validate_component(component)


def test_unavailable_model_cannot_be_selected() -> None:
    registry = discover_component_registry()
    docling = next(item for item in registry if item.component_id == "docling-2.115.0")
    assert docling.decision == ComponentDecision.unavailable
    with pytest.raises(ComponentAdmissionError, match="unavailable"):
        approved_component(registry, docling.component_id)


def test_unknown_component_fails_closed() -> None:
    with pytest.raises(ComponentAdmissionError, match="not registered"):
        approved_component(discover_component_registry(), "unknown-parser")


@pytest.mark.super_rag_reference_environment
@pytest.mark.skipif(
    os.environ.get("SUPER_RAG_CHECK_REFERENCE_HOST") != "1",
    reason="requires the exact reference Poppler and Tesseract installations",
)
def test_reference_host_matches_the_frozen_registry() -> None:
    registry = load_admitted_component_registry()
    assert registry_identity(registry) == registry_identity(discover_component_registry())


def test_runtime_registry_is_frozen_and_cannot_self_approve_a_change(tmp_path: Path) -> None:
    registry = load_admitted_component_registry()
    payload = [component.model_dump(mode="json") for component in registry]
    payload[0]["version"] = "unreviewed-version"
    changed = tmp_path / "changed-registry.json"
    changed.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ComponentAdmissionError, match="identity has changed"):
        load_admitted_component_registry(changed)


def test_current_host_registry_keeps_reference_admission_and_rejects_tampering(
    tmp_path: Path,
) -> None:
    old = load_admitted_component_registry()
    current = load_ragi_v042_component_registry()
    assert (
        registry_identity(old).digest
        == "sha256:aacfd817b4daec3a797a015459699f0245d8b2180cc76207bc2d01a9b0bb0724"
    )
    assert (
        registry_identity(current).digest
        == "sha256:00b0fb33078e3a78454d734731abccb5829079f57e201bf1277050736fd4500a"
    )
    old_by_id = {item.component_id: item for item in old}
    for item in current:
        assert item.executable_hash == old_by_id[item.component_id].executable_hash
        assert item.version == old_by_id[item.component_id].version
    changed = tmp_path / "changed-registry.json"
    payload = [item.model_dump(mode="json") for item in current]
    payload[0]["version"] = "unreviewed-version"
    changed.write_text(json.dumps(payload))
    with pytest.raises(ComponentAdmissionError, match="identity has changed"):
        load_ragi_v042_component_registry(changed)
    changed_receipt = tmp_path / "changed-receipt.json"
    changed_receipt.write_text("{}")
    with pytest.raises(ComponentAdmissionError, match="receipt identity has changed"):
        load_ragi_v042_component_registry(receipt_path=changed_receipt)
