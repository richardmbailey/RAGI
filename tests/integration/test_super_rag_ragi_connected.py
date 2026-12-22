"""Connected HTTP workflow through real PDF reconstruction, RAG, and wiki memory."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from super_rag.ingestion.components import RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE
from super_rag.library.reader_factory import build_reader_assembly
from super_rag.ragi.api import create_app
from super_rag.ragi.contracts import JobKind
from super_rag.ragi.knowledge_body import KnowledgeBodyStore
from super_rag.retrieval.answer_pipeline import ReaderVariant

SOURCE = Path("tests/fixtures/document_reconstruction/v1/sources/born-digital-simple.pdf")


@pytest.mark.integration
@pytest.mark.super_rag_ragi_connected
@pytest.mark.parametrize(
    ("extractor", "preparation_policy"),
    [
        pytest.param(
            "original",
            "original-poppler-tesseract.v1",
            id="original",
            marks=pytest.mark.super_rag_pr_smoke,
        ),
        pytest.param(
            None,
            "marker-local-ocr.v3",
            id="default-marker",
            marks=pytest.mark.skipif(
                os.environ.get("SUPER_RAG_RUN_MARKER_CONNECTED") != "1",
                reason="requires the admitted local Marker runtime",
            ),
        ),
    ],
)
def test_http_pdf_to_grounded_answer_wiki_and_safe_reuse(
    tmp_path: Path,
    extractor: str | None,
    preparation_policy: str,
) -> None:
    root = tmp_path / "library"
    # Use the ordinary PDF worker settings with the deterministic offline reader.
    reader = replace(
        build_reader_assembly(reader_variant=ReaderVariant.legacy),
        reconstruction_registry_profile=RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE,
    )
    client = TestClient(
        create_app(root, pdf_extractor="marker", reader_assembly=reader, run_workers=False)
    )
    browser_session = client.get("/api/v1/browser-session").json()
    client.headers.update(
        {
            "Origin": "http://testserver",
            "X-CSRF-Token": browser_session["csrf_token"],
        }
    )
    initialized = client.post(
        "/api/v1/knowledge-bodies/initialize",
        json={"command": {"idempotency_key": "connected-initialize"}},
    )
    assert initialized.status_code == 200, initialized.text
    settings = client.get("/api/v1/ingestion-settings")
    assert settings.status_code == 200, settings.text
    assert settings.json()["default_extractor"] == "marker"

    upload = client.post(
        "/api/v1/uploads",
        headers={"Idempotency-Key": "connected-upload:one"},
        data={"extractor": extractor} if extractor is not None else None,
        files={"file": (SOURCE.name, SOURCE.read_bytes(), "application/pdf")},
    )

    assert upload.status_code == 202, upload.text
    admitted = upload.json()
    preparation = admitted["upload"]["preparation"]
    assert preparation["policy_id"] == preparation_policy
    assert preparation["registry_profile"] == RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE
    queued = admitted["job"]
    assert queued["state"] == "queued"
    runtime = client.app.state.runtime
    processed = runtime.process_one(JobKind.ingestion)
    assert processed is not None and processed.job_id == queued["job_id"]
    ingestion_job = client.get(f"/api/v1/jobs/{queued['job_id']}").json()
    assert ingestion_job["state"] == "completed", ingestion_job
    assert ingestion_job["ingestion_outcome"] == "ingested", ingestion_job
    summary = client.get("/api/v1/repository/summary").json()
    assert summary["document_count"] == 1
    assert summary["source_leaf_count"] > 0
    assert summary["active_corpus_generation_id"]
    active_root = KnowledgeBodyStore(root).active_body_root
    (archived_source,) = (active_root / "filestore/originals/accepted").rglob("*.pdf")
    assert archived_source.read_bytes() == SOURCE.read_bytes()

    first_session = client.post("/api/v1/chat/sessions").json()
    first_submission = client.post(
        f"/api/v1/chat/sessions/{first_session['session_id']}/messages",
        headers={"Idempotency-Key": "connected-chat:first"},
        json={"question": "What is the synthetic source entry?"},
    )
    assert first_submission.status_code == 202
    assert first_submission.json()["job"]["state"] == "queued"
    runtime.process_one(JobKind.chat)
    first = client.get(f"/api/v1/chat/messages/{first_submission.json()['message_id']}").json()
    assert first["job"]["state"] == "completed"
    assert first["job"]["chat_outcome"] == "completed"
    assert "Synthetic source entry" in first["answer_text"]
    assert first["evidence_ids"]
    assert any(
        citation["document_name"] == SOURCE.name
        and citation["page_index"] == 0
        and citation["current"]
        and citation["evidence_id"] in first["evidence_ids"]
        and "Synthetic source entry" in citation["excerpt"]
        for citation in first["citations"]
    )
    assert first["wiki_admission_status"] == "accepted"
    assert first["wiki_revision_id"]

    updated = client.get("/api/v1/repository/summary").json()
    assert updated["wiki_entry_count"] == 1
    assert updated["verified_claim_count"] >= 1
    assert updated["active_wiki_generation_id"]
    graph = client.get("/api/v1/wiki/graph").json()
    assert graph["generation_id"] == updated["active_wiki_generation_id"]
    assert graph["nodes"] and graph["edges"]
    entry_summary = client.get("/api/v1/wiki/entries").json()["items"][0]
    entry = client.get(f"/api/v1/wiki/entries/{entry_summary['entry_id']}").json()
    assert entry["source_revalidation"] == "current"
    assert entry["claims"] and entry["citations"]

    second_session = client.post("/api/v1/chat/sessions").json()
    repeated_submission = client.post(
        f"/api/v1/chat/sessions/{second_session['session_id']}/messages",
        headers={"Idempotency-Key": "connected-chat:repeat"},
        json={"question": "What is the synthetic source entry?"},
    )
    runtime.process_one(JobKind.chat)
    repeated = client.get(
        f"/api/v1/chat/messages/{repeated_submission.json()['message_id']}"
    ).json()
    assert repeated["job"]["state"] == "completed"
    assert repeated["wiki_lane_used"] is True
    assert repeated["full_corpus_search_avoided"] is True
    assert repeated["wiki_admission_status"] == "already_in_wiki"
    assert client.get("/api/v1/repository/summary").json()["wiki_entry_count"] == 1
