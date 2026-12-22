"""Release acceptance workflow across several real synthetic PDF inputs."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from super_rag.ingestion.components import RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE
from super_rag.library.citation_projection import build_citation_projection
from super_rag.library.contracts import QuestionPlan, QuestionSessionSpec, QuestionSpec
from super_rag.library.reader_factory import build_reader_assembly
from super_rag.library.store import DocumentLibraryStore
from super_rag.ragi.api import create_app
from super_rag.ragi.contracts import ChatSessionView, JobKind
from super_rag.ragi.database import RagiDatabase
from super_rag.ragi.knowledge_body import KnowledgeBodyStore
from super_rag.retrieval.answer_pipeline import ReaderVariant
from super_rag.retrieval.contracts import canonical_json_bytes

FIXTURES = Path("tests/fixtures/document_reconstruction/v1/sources")
SIMPLE = FIXTURES / "born-digital-simple.pdf"
ALPHA = Path("tests/fixtures/ragi/alpha-metric.pdf")


def _client(root: Path) -> TestClient:
    # Exercise the application's PDF admission checks and a deterministic reader.
    reader = replace(
        build_reader_assembly(reader_variant=ReaderVariant.legacy),
        reconstruction_registry_profile=RAGI_V042_RECONSTRUCTION_REGISTRY_PROFILE,
    )
    client = TestClient(create_app(root, reader_assembly=reader, run_workers=False))
    browser_session = client.get("/api/v1/browser-session").json()
    client.headers.update(
        {
            "Origin": "http://testserver",
            "X-CSRF-Token": browser_session["csrf_token"],
        }
    )
    initialized = client.post(
        "/api/v1/knowledge-bodies/initialize",
        json={"command": {"idempotency_key": "release-initialize"}},
    )
    assert initialized.status_code == 200
    return client


def _upload(
    client: TestClient,
    source: Path,
    *,
    name: str,
    idempotency_key: str,
) -> dict[str, object]:
    response = client.post(
        "/api/v1/uploads",
        headers={"Idempotency-Key": idempotency_key},
        files={"file": (name, source.read_bytes(), "application/pdf")},
    )
    assert response.status_code == 202, response.text
    job_id = response.json()["job"]["job_id"]
    # Like Chat below, this test uses the real worker without background threads.
    processed = client.app.state.runtime.process_one(JobKind.ingestion)
    assert processed is not None and processed.job_id == job_id
    job = client.get(f"/api/v1/jobs/{job_id}")
    assert job.status_code == 200
    return job.json()


def _ask(
    client: TestClient,
    question: str,
    *,
    idempotency_key: str,
) -> dict[str, object]:
    session = client.post("/api/v1/chat/sessions")
    assert session.status_code == 201
    response = client.post(
        f"/api/v1/chat/sessions/{session.json()['session_id']}/messages",
        headers={"Idempotency-Key": idempotency_key},
        json={"question": question},
    )
    assert response.status_code == 202, response.text
    assert response.json()["job"]["state"] == "queued"
    client.app.state.runtime.process_one(JobKind.chat)
    message = client.get(f"/api/v1/chat/messages/{response.json()['message_id']}")
    assert message.status_code == 200
    return message.json()


def _command(*arguments: str) -> dict[str, object]:
    completed = subprocess.run(
        [sys.executable, "-m", *arguments],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert isinstance(result, dict)
    return result


@pytest.mark.integration
@pytest.mark.super_rag_ragi_connected
def test_release_workflow_builds_two_document_corpus_and_reusable_wiki(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library"
    client = _client(root)

    simple_job = _upload(
        client,
        SIMPLE,
        name="policy-note.pdf",
        idempotency_key="release-upload:simple",
    )
    alpha_job = _upload(
        client,
        ALPHA,
        name="alpha-metric.pdf",
        idempotency_key="release-upload:alpha",
    )
    duplicate_job = _upload(
        client,
        SIMPLE,
        name="policy-note-copy.pdf",
        idempotency_key="release-upload:duplicate",
    )

    assert simple_job["ingestion_outcome"] == "ingested"
    assert alpha_job["ingestion_outcome"] == "ingested"
    assert duplicate_job["ingestion_outcome"] == "duplicate"
    invalid = client.post(
        "/api/v1/uploads",
        headers={"Idempotency-Key": "release-upload:invalid"},
        files={"file": ("invalid.pdf", b"not a PDF", "application/pdf")},
    )
    assert invalid.status_code == 422
    assert invalid.json()["code"] == "invalid_pdf_magic"

    summary = client.get("/api/v1/repository/summary").json()
    assert summary["document_count"] == 2
    assert summary["source_leaf_count"] >= 10
    assert summary["active_corpus_generation_id"]
    active_root = KnowledgeBodyStore(root).active_body_root
    assert len(tuple((active_root / "filestore/originals/accepted").rglob("*.pdf"))) == 2
    assert len(tuple((active_root / "filestore/originals/duplicates").rglob("*.pdf"))) == 1

    source_answer = _ask(
        client,
        "What is the synthetic source entry?",
        idempotency_key="release-chat:source",
    )
    alpha_answer = _ask(
        client,
        "What is the alpha code?",
        idempotency_key="release-chat:alpha",
    )

    assert source_answer["job"]["chat_outcome"] == "completed"
    assert "Synthetic source entry" in str(source_answer["answer_text"])
    assert source_answer["wiki_admission_status"] == "accepted"
    assert alpha_answer["job"]["chat_outcome"] == "completed"
    assert "Alpha code is marbles" in str(alpha_answer["answer_text"])
    assert alpha_answer["wiki_admission_status"] == "accepted"
    alpha_citations = alpha_answer["citations"]
    assert any(
        citation["document_name"] == "alpha-metric.pdf"
        and citation["page_index"] == 0
        and "Alpha code is marbles" in citation["excerpt"]
        for citation in alpha_citations
    )

    grown = client.get("/api/v1/repository/summary").json()
    assert grown["wiki_entry_count"] == 2
    graph = client.get("/api/v1/wiki/graph").json()
    assert graph["generation_id"] == grown["active_wiki_generation_id"]
    assert sum(node["node_type"] == "entry" for node in graph["nodes"]) == 2
    assert {edge["edge_type"] for edge in graph["edges"]} == {
        "active_revision",
        "contains_claim",
        "supported_by",
    }

    reuse = _ask(
        client,
        "What is the alpha code?",
        idempotency_key="release-chat:alpha-reuse",
    )
    assert reuse["job"]["chat_outcome"] == "completed"
    assert reuse["wiki_lane_used"] is True
    assert reuse["full_corpus_search_avoided"] is True
    assert reuse["wiki_admission_status"] == "already_in_wiki"
    assert reuse["evidence_ids"] == alpha_answer["evidence_ids"]
    assert client.get("/api/v1/repository/summary").json()["wiki_entry_count"] == 2

    backup = tmp_path / "backups" / "ragi-before-rollback.sqlite3"
    _command(
        "super_rag.ragi.cli",
        "backup",
        "--root",
        str(root),
        "--output",
        str(backup),
    )
    database = RagiDatabase(root)
    database.create_session(
        ChatSessionView(
            session_id="session:after-backup",
            created_at="2026-07-28T15:00:00Z",
            updated_at="2026-07-28T15:00:00Z",
        )
    )
    client.close()
    restored = _command(
        "super_rag.ragi.cli",
        "restore",
        "--root",
        str(root),
        "--input",
        str(backup),
        "--confirm-restore",
    )
    assert Path(str(restored["safety_backup"])).is_file()
    with pytest.raises(KeyError):
        database.get_session("session:after-backup")

    cli_status = _command(
        "super_rag.library.cli",
        "--root",
        str(root),
        "status",
    )
    assert cli_status["document_count"] == 2
    assert cli_status["active_corpus_generation_id"] == grown[
        "active_corpus_generation_id"
    ]
    assert cli_status["active_wiki_generation_id"] == grown[
        "active_wiki_generation_id"
    ]

    rollback_plan = tmp_path / "rollback-question.json"
    rollback_plan.write_bytes(
        canonical_json_bytes(
            QuestionPlan(
                plan_id="release:rollback-cli",
                sessions=(
                    QuestionSessionSpec(
                        session_id="session:rollback-cli",
                        questions=(
                            QuestionSpec(
                                question_id="question:rollback-cli",
                                question="What is the alpha code?",
                                wiki_title="What is the alpha code?",
                            ),
                        ),
                    ),
                ),
            )
        )
    )
    cli_query = _command(
        "super_rag.library.cli",
        "--root",
        str(root),
        "run-questions",
        "--questions",
        str(rollback_plan),
        "--run-id",
        "release:rollback-cli",
    )
    cli_result = cli_query["sessions"][0]["questions"][0]  # type: ignore[index]
    assert cli_result["terminal_outcome"] == "completed"
    assert cli_result["wiki_lane_used"] is True
    assert cli_result["full_corpus_search_avoided"] is True


@pytest.mark.integration
@pytest.mark.super_rag_ragi_connected
def test_merged_lines_are_bound_to_the_requested_generation_after_each_append(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path / "library")
    store = client.app.state.runtime.store
    third = tmp_path / "third.pdf"
    third.write_bytes(SIMPLE.read_bytes() + b"\n% distinct third fixture\n")
    snapshots = []
    for number, source in enumerate((SIMPLE, ALPHA, third)):
        job = _upload(client, source, name=f"source-{number}.pdf", idempotency_key=f"lines:{number}")
        assert job["ingestion_outcome"] == "ingested", job
        snapshot = store.active_snapshot()
        assert snapshot is not None and len(snapshot.documents) == number + 1
        snapshots.append(snapshot)
        # Exercise an already read predecessor as well as a cold restart below.
        store.load_citation_projection(snapshot.generation.generation_id)

    client.close()
    restarted = DocumentLibraryStore(store.root)
    merged_ids: set[str] = set()
    for snapshot in reversed(snapshots):
        generation = snapshot.generation.generation_id
        projection = restarted.load_citation_projection(generation)
        expected = build_citation_projection(
            snapshot, restarted.load_paragraph_bundles(snapshot),
            snapshot_digest=projection.snapshot_digest,
        )
        assert projection == expected
        assert restarted.load_citation_projection(generation) == projection
        identifiers = tuple(row.evidence_id for row in projection.entries
                            if row.source_leaf_id.startswith("leaf:retrieval-unit:"))
        assert identifiers
        assert len(restarted.resolve_citation_entries(generation, identifiers)) == len(identifiers)
        for old_id in merged_ids:
            with pytest.raises(ValueError, match="unresolved"):
                restarted.resolve_citation_entries(generation, (old_id,))
        merged_ids.update(identifiers)

    current = snapshots[-1].generation.generation_id
    current_index = restarted.load_citation_projection(current)
    for wrong in merged_ids - {entry.evidence_id for entry in current_index.entries}:
        with pytest.raises(ValueError, match="unresolved"):
            current_index.resolve((wrong,))
