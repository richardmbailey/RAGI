"""Verify the import decision independently of the Mac's current package versions."""

from __future__ import annotations

import pytest

from super_rag.ingestion import pdf_tool_compatibility as compat
from super_rag.ingestion import pdf_tool_update
from super_rag.ingestion.components import (
    ComponentAdmissionError,
    load_ragi_v042_component_registry,
)


@pytest.fixture
def installation(tmp_path, monkeypatch):
    tested = load_ragi_v042_component_registry()
    updated = [tested[0].model_copy(update={"version": "next-release"}), *tested[1:]]
    monkeypatch.setattr(compat, "load_ragi_v042_component_registry", lambda: tested)
    monkeypatch.setattr(compat, "_validate_tested", lambda registry: None)
    monkeypatch.setattr(
        pdf_tool_update,
        "discover_verified_update",
        lambda registry: (updated, ["PDF tools have been updated."]),
    )
    probes = []
    monkeypatch.setattr(
        compat, "_probe", lambda candidate, *, full: probes.append((candidate, full))
    )
    compat._quick_check.cache_clear()
    return compat.PdfToolCompatibility(tmp_path), tested, updated, probes


def test_update_checked_before_first_import_and_notice_persisted(installation, tmp_path):
    service, _, updated, probes = installation
    assert service.status()["notice_id"] is None
    assert service.registry_for_import() == updated
    assert probes == [(updated, False)]
    first = service.status()
    assert first["state"] == "compatible" and first["notice_id"]
    reopened = compat.PdfToolCompatibility(tmp_path)
    assert reopened.status() == first
    assert reopened.registry_for_import() == updated and len(probes) == 1
    assert reopened.check(full=True)["full_test_passed"]
    assert probes[-1] == (updated, True)
    assert reopened.status()["notice_id"] == first["notice_id"]


def test_verified_selection_persists_and_can_be_reversed(installation, tmp_path, monkeypatch):
    service, tested, updated, _ = installation
    # The active and fallback copies have identical public state on a fully tested install.
    monkeypatch.setattr(pdf_tool_update, "discover_verified_update", lambda r: (tested, []))
    assert service.registry_for_import() == tested
    assert service.select_tested(enabled=True)["use_tested"]
    reopened = compat.PdfToolCompatibility(tmp_path)
    monkeypatch.setattr(
        pdf_tool_update, "discover_verified_update", lambda r: (updated, ["Updated"])
    )
    assert reopened.registry_for_import() == tested
    assert reopened.status()["use_tested"]
    assert not reopened.select_tested(enabled=False)["use_tested"]
    assert reopened.registry_for_import() == updated


def test_failed_full_check_prevents_cached_quick_pass_from_releasing_document(
    installation, monkeypatch
):
    service, _, updated, _ = installation
    service.registry_for_import()

    def bad_probe(*args, **kwargs):
        raise ComponentAdmissionError("wrong page count")

    monkeypatch.setattr(compat, "_probe", bad_probe)
    assert service.check(full=True)["state"] == "unavailable"
    with pytest.raises(ComponentAdmissionError, match="full PDF compatibility check failed"):
        service.registry_for_import()
    monkeypatch.setattr(compat, "_probe", lambda *a, **kw: None)
    assert service.check(full=True)["full_test_passed"]
    assert service.registry_for_import() == updated


def test_failed_basic_probe_reports_reason_and_does_not_run_import(installation, monkeypatch):
    service, _, _, _ = installation

    def fail(*args, **kwargs):
        raise RuntimeError("PDF reader returned the wrong number of pages.")

    monkeypatch.setattr(compat, "_probe", fail)
    with pytest.raises(ComponentAdmissionError, match="wrong number of pages"):
        service.registry_for_import()
    assert service.status()["state"] == "unavailable"
    assert service.status()["tested_available"]


def test_switching_to_tested_and_back_rechecks_a_failed_installation(installation, monkeypatch):
    service, tested, updated, _ = installation
    service.registry_for_import()

    def fail(*args, **kwargs):
        raise ComponentAdmissionError("wrong page count")

    monkeypatch.setattr(compat, "_probe", fail)
    assert service.check(full=True)["state"] == "unavailable"
    assert service.select_tested(enabled=True)["use_tested"]
    with pytest.raises(ComponentAdmissionError, match="wrong page count"):
        service.select_tested(enabled=False)
    assert service.registry_for_import() == tested
    probes = []
    monkeypatch.setattr(
        compat, "_probe", lambda candidate, *, full: probes.append((candidate, full))
    )
    assert service.select_tested(enabled=False)["full_test_passed"]
    assert probes == [(updated, True)]


def test_unavailable_switch_preserves_previous_preference(installation, monkeypatch):
    service, tested, _, _ = installation
    service.select_tested(enabled=True)

    def fail(_):
        raise ComponentAdmissionError("The installed library has an unknown identity.")

    monkeypatch.setattr(pdf_tool_update, "discover_verified_update", fail)
    with pytest.raises(ComponentAdmissionError, match="unknown identity"):
        service.select_tested(enabled=False)
    assert service.status()["use_tested"] and service.registry_for_import() == tested
    monkeypatch.setattr(compat, "_validate_tested", fail)
    with pytest.raises(
        ComponentAdmissionError, match="previously tested PDF tools are unavailable"
    ):
        service.select_tested(enabled=True)
