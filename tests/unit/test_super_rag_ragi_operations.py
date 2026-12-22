"""Operational health and recoverable SQLite backup tests for RAGI."""

from __future__ import annotations

import shutil
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from super_rag.library.store import DocumentLibraryStore
from super_rag.library.workflow import DocumentLibraryApplication
from super_rag.ragi.contracts import ChatSessionView, JobKind, JobState
from super_rag.ragi.database import RagiDatabase
from super_rag.ragi.operations import RagiOperations, process_inbox_through_queue
from tests.unit.test_super_rag_document_library import (
    SOURCE,
    _Clock,
    _FixtureReconstructor,
)


def test_health_reports_database_workers_and_bounded_resource_figures(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library"
    database = RagiDatabase(root)
    operations = RagiOperations(root, database)

    health = operations.health(
        now=datetime(2026, 7, 28, 12, 0, tzinfo=UTC),
        ingestion_worker_ready=False,
        query_worker_ready=False,
    )

    assert health.status == "degraded"
    assert health.database_integrity == "ok"
    assert health.database_bytes > 0
    assert health.filesystem_free_bytes > 0
    assert set(health.reasons) == {
        "ingestion_worker_not_ready",
        "query_worker_not_ready",
    }


def test_online_backup_restore_keeps_a_pre_restore_safety_copy(tmp_path: Path) -> None:
    root = tmp_path / "library"
    database = RagiDatabase(root)
    operations = RagiOperations(root, database)
    first = ChatSessionView(
        session_id="session:first",
        created_at="2026-07-28T12:00:00Z",
        updated_at="2026-07-28T12:00:00Z",
    )
    database.create_session(first)
    backup = operations.backup(tmp_path / "backups" / "ragi.sqlite3")
    database.create_session(
        ChatSessionView(
            session_id="session:later",
            created_at="2026-07-28T12:01:00Z",
            updated_at="2026-07-28T12:01:00Z",
        )
    )

    safety = operations.restore(backup)

    assert safety.is_file()
    assert database.get_session("session:first") == first
    with pytest.raises(KeyError):
        database.get_session("session:later")
    assert database.integrity_ok() is True


def test_restore_rejects_non_database_input_without_changing_state(tmp_path: Path) -> None:
    root = tmp_path / "library"
    database = RagiDatabase(root)
    operations = RagiOperations(root, database)
    invalid = tmp_path / "not-a-database.sqlite3"
    invalid.write_text("not SQLite", encoding="utf-8")

    with pytest.raises(sqlite3.DatabaseError):
        operations.restore(invalid)

    assert database.integrity_ok() is True


def test_cli_compatibility_adapter_discovers_and_drains_the_shared_queue(
    tmp_path: Path,
) -> None:
    store = DocumentLibraryStore(tmp_path / "library")
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
    )
    application.initialize()
    shutil.copyfile(SOURCE, store.inbox / "queued-from-cli.pdf")

    report = process_inbox_through_queue(application, run_id="cli-queue:one")

    jobs = RagiDatabase(store.root).list_jobs(kind=JobKind.ingestion)
    assert report.run_id == "cli-queue:one"
    assert report.ingested_count == 1
    assert len(jobs) == 1 and jobs[0].state == JobState.completed
    assert jobs[0].result_id == report.receipts[0].receipt_id
    assert (store.inbox_runs / "cli-queue-one.json").is_file()


def test_cli_queue_preserves_configured_original_policy(tmp_path: Path, monkeypatch) -> None:
    from super_rag.ingestion.components import RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE
    from super_rag.ingestion.contracts import ReconstructionLimits
    from super_rag.library.workflow import ContainedPdfReconstructor

    limits = ReconstructionLimits(max_pages=17, max_wall_seconds=75)
    seen = []

    def reconstruct(reconstructor, source, **kwargs):
        seen.append(
            (
                reconstructor.coordinator.component_registry_profile,
                reconstructor.limits,
                reconstructor.allow_http_link_annotations,
                reconstructor.native_layout_cross_check,
            )
        )
        return _FixtureReconstructor().reconstruct(source, **kwargs)

    monkeypatch.setattr(ContainedPdfReconstructor, "reconstruct", reconstruct)
    store = DocumentLibraryStore(tmp_path / "library")
    app = DocumentLibraryApplication(
        store,
        reconstructor=ContainedPdfReconstructor(
            scratch_root=store.scratch / "worker",
            limits=limits,
            component_registry_profile=RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE,
            allow_http_link_annotations=False,
            native_layout_cross_check=False,
        ),
        now=_Clock(),
    )
    app.initialize()
    shutil.copyfile(SOURCE, store.inbox / "queued.pdf")
    report = process_inbox_through_queue(app, run_id="configured-original")
    assert report.ingested_count == 1
    assert seen == [(RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE, limits, False, False)]
    upload = RagiDatabase(store.root).list_uploads()[0]
    assert upload.preparation.limits == limits
    assert upload.preparation.registry_profile == RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE
    assert not upload.preparation.allow_http_link_annotations
    assert not upload.preparation.native_layout_cross_check
