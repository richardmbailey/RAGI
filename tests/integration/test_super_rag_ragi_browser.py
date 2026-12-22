"""Browser workflow for multi-file Documents intake, progress, and reload recovery."""

from __future__ import annotations

import asyncio
import copy
import itertools
import json
import os
import re
import socket
import threading
import time
from pathlib import Path
from urllib.parse import unquote

import pytest
import uvicorn
from playwright.sync_api import Request, Route, expect, sync_playwright

from super_rag.library.contracts import QuestionStructuralRecoveryObservation
from super_rag.library.provider import RAGI_PARAGRAPH_CHILD_PARENT_PROFILE
from super_rag.library.services import DocumentLibraryServices
from super_rag.library.store import DocumentLibraryStore
from super_rag.library.workflow import DocumentLibraryApplication
from super_rag.ragi.api import create_app
from super_rag.ragi.contracts import (
    ChatMessageView,
    ChatSessionView,
    CitationView,
    GraphNode,
    JobEvent,
    JobKind,
    JobRecord,
    JobState,
    TerminalOutcomeKind,
    WikiEntryPage,
    WikiEntrySummary,
    WikiEntryView,
    WikiGraphView,
)
from super_rag.ragi.database import RagiDatabase
from super_rag.ragi.knowledge_body import KnowledgeBodyStore, new_body_instance_id
from super_rag.ragi.knowledge_body_lifecycle import (
    KnowledgeBodyLifecycleCommand,
    KnowledgeBodyLifecycleService,
    WikiStateBundle,
)
from super_rag.ragi.recycle_bin import FakeRecycleBinAdapter
from super_rag.ragi.repository import RepositoryReader
from super_rag.ragi.runtime import RagiRuntime
from super_rag.ragi.uploads import UploadManager
from super_rag.retrieval.answer_detail import AnswerDetailPreference
from super_rag.retrieval.answer_pipeline import ReaderVariant
from super_rag.runtime.integrated_profile import QUERY_PLANNED_WALKING_SKELETON_PROFILE
from super_rag.wiki.contracts import (
    ExactAnswerCandidateDecision,
    ExactAnswerCandidateOutcome,
    ExactAnswerCandidateReason,
)
from super_rag.wiki.routing_contracts import (
    QUERY_PLANNED_EVIDENCE_LANES,
    evaluation_lane_profile,
)
from tests.unit.test_super_rag_document_library import (
    SOURCE,
    _Clock,
    _CountingRequirementGrounder,
    _FixtureReconstructor,
    _SingleRequirementPlanner,
)
from tests.unit.test_super_rag_ragi_database import _saved_history_message


def _available_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


@pytest.fixture
def synthetic_pdf_reconstruction(monkeypatch: pytest.MonkeyPatch) -> None:
    # These browser tests exercise Topics and Wiki with synthetic documents.
    # The OS-specific PDF worker is covered by the containment tests.
    monkeypatch.setattr(
        "super_rag.ragi.api.ContainedPdfReconstructor",
        lambda **_kwargs: _FixtureReconstructor(),
    )


def _bootstrap_current_body(root: Path) -> DocumentLibraryStore:
    bodies = KnowledgeBodyStore(root)
    lifecycle = KnowledgeBodyLifecycleService(
        bodies,
        FakeRecycleBinAdapter(root.parent / f"{root.name}-trash"),
    )
    lifecycle.initialize_clean(
        KnowledgeBodyLifecycleCommand(idempotency_key=f"browser-bootstrap:{root.name}"),
        updated_at="2026-08-17T16:00:00Z",
    )
    store = DocumentLibraryStore(bodies.active_body_root)
    store.initialize()
    return store


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_saved_chat_history_switches_drafts_reload_and_deletes_without_submission(
    tmp_path: Path,
) -> None:
    root = tmp_path / "saved-chat-history-browser"
    _bootstrap_current_body(root)
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "saved-chat-history-browser-trash"),
        run_workers=False,
    )
    runtime = app.state.runtime
    with runtime.body_operation():
        session_a = runtime.create_session()
        session_b = runtime.create_session()
        message_a = _saved_history_message(
            runtime.database,
            "browser-a",
            session=session_a,
            question="Session A saved question with citations",
        )
        message_b = _saved_history_message(
            runtime.database,
            "browser-b",
            session=session_b,
            question="Session B saved question with citations",
        )

    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    requests: list[tuple[str, str]] = []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.on("request", lambda request: requests.append((request.method, request.url)))
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Chat", exact=True).click()

            open_a = page.get_by_role(
                "button", name="Open chat: Session A saved question with citations"
            )
            open_b = page.get_by_role(
                "button", name="Open chat: Session B saved question with citations"
            )
            expect(open_a).to_be_visible(timeout=10_000)
            expect(open_b).to_be_visible(timeout=10_000)
            assert [
                url for method, url in requests
                if method == "POST" and url.endswith("/api/v1/chat/sessions")
            ] == []
            assert {row.session_id for row in runtime.database.list_sessions().items} == {
                session_a.session_id, session_b.session_id,
            }
            expect(page.locator("#chat-session-status")).to_have_text(
                "No questions in this local session yet"
            )

            open_a.click()
            expect(page.locator("#selected-chat-title")).to_have_text(
                "Session A saved question with citations"
            )
            expect(page.locator("#chat-history .chat-message")).to_have_count(1)
            expect(page.locator("#chat-history .citation").first).to_contain_text(
                "Stored supporting passage."
            )
            expect(page.locator("#question")).to_be_enabled(timeout=10_000)
            page.locator("#question").fill("Draft belonging to session A")
            assert page.evaluate("localStorage.getItem('ragi.activeChatSession.v1')") == session_a.session_id

            current_pending_attempt = {
                "session_id": session_a.session_id,
                "question": "Current failed pending question",
                "profile_id": "ragi-evidence-lanes-production.v1",
                "answer_detail": "standard",
                "idempotency_key": "current-failed-pending-idempotency",
                "status": "failed",
                "error": "The question could not be admitted.",
            }
            page.evaluate(
                """
                attempt => sessionStorage.setItem(
                    "ragi.pendingChatAttempt.v1", JSON.stringify(attempt)
                )
                """,
                current_pending_attempt,
            )
            requests.clear()
            page.reload()
            page.get_by_role("tab", name="Chat", exact=True).click()
            expect(page.locator("#selected-chat-title")).to_have_text(
                "Session A saved question with citations", timeout=10_000
            )
            expect(page.locator('[data-local-pending="true"]')).to_be_visible(timeout=10_000)
            expect(page.get_by_role("button", name="Retry", exact=True)).to_be_visible()
            expect(page.get_by_role("button", name="Discard", exact=True)).to_be_visible()
            expect(page.locator("#question")).to_be_enabled()
            page.locator("#question").fill("Edited while failed pending")
            expect(page.get_by_role("button", name="Ask RAGI")).to_be_disabled()
            expect(page.locator("#new-chat-session")).to_be_disabled()
            expect(page.locator("#sidebar-new-chat")).to_be_disabled()
            expect(open_b).to_be_disabled()
            assert page.evaluate(
                "key => JSON.parse(sessionStorage.getItem(key))",
                "ragi.pendingChatAttempt.v1",
            ) == current_pending_attempt
            assert [url for method, url in requests if method == "POST"] == []

            page.get_by_role("button", name="Discard", exact=True).click()
            expect(page.locator('[data-local-pending="true"]')).to_have_count(0)
            expect(page.get_by_role("button", name="Retry", exact=True)).to_have_count(0)
            expect(page.get_by_role("button", name="Discard", exact=True)).to_have_count(0)
            expect(page.locator("#question")).to_be_enabled()
            expect(page.locator("#question")).to_have_value("Edited while failed pending")
            expect(page.locator("#new-chat-session")).to_be_enabled()
            expect(page.locator("#sidebar-new-chat")).to_be_enabled()
            expect(open_b).to_be_enabled()
            assert page.evaluate(
                "key => sessionStorage.getItem(key)",
                "ragi.pendingChatAttempt.v1",
            ) is None
            assert page.evaluate(
                "sessionId => sessionStorage.getItem('ragi.chatDraft.v1:' + sessionId)",
                session_a.session_id,
            ) == "Edited while failed pending"
            assert [url for method, url in requests if method == "POST"] == []

            open_b.click()
            expect(page.locator("#selected-chat-title")).to_have_text(
                "Session B saved question with citations"
            )
            expect(page.locator("#question")).to_have_value("")
            page.locator("#question").fill("Draft belonging to session B")
            assert page.evaluate("localStorage.getItem('ragi.activeChatSession.v1')") == session_b.session_id

            open_a.click()
            expect(page.locator("#question")).to_have_value("Edited while failed pending")
            expect(page.locator("#chat-history .citation").first).to_contain_text(
                "Stored supporting passage."
            )
            expect(
                page.get_by_role(
                    "button", name="Open chat: Session A saved question with citations"
                )
            ).to_have_attribute("aria-current", "true")
            page.screenshot(path=str(tmp_path / "desktop-session-history.png"), full_page=True)

            page.reload()
            page.get_by_role("tab", name="Chat", exact=True).click()
            expect(page.locator("#selected-chat-title")).to_have_text(
                "Session A saved question with citations",
                timeout=10_000,
            )
            expect(page.locator("#question")).to_have_value("Edited while failed pending")
            assert page.evaluate("localStorage.getItem('ragi.activeChatSession.v1')") == session_a.session_id

            page.locator("#sidebar-new-chat").click()
            expect(page.locator("#selected-chat-title")).to_have_text("New chat")
            expect(page.locator("#chat-history .chat-message")).to_have_count(0)
            assert page.get_by_role(
                "button", name="Open chat: Session A saved question with citations"
            ).count() == 1
            assert page.get_by_role(
                "button", name="Open chat: Session B saved question with citations"
            ).count() == 1
            new_session_id = page.evaluate("localStorage.getItem('ragi.activeChatSession.v1')")
            assert new_session_id not in {session_a.session_id, session_b.session_id}

            open_a.click()
            expect(page.locator("#question")).to_have_value("Edited while failed pending")
            page.get_by_role(
                "button", name="Delete chat: Session A saved question with citations"
            ).click()
            delete_dialog = page.locator("#delete-chat-dialog")
            expect(delete_dialog).to_be_visible()
            expect(delete_dialog).to_contain_text("Local audit records and their citations will be retained.")
            page.locator("#cancel-delete-chat").click()
            expect(delete_dialog).to_be_hidden()
            expect(page.locator("#selected-chat-title")).to_have_text(
                "Session A saved question with citations"
            )
            expect(page.locator("#question")).to_have_value("Edited while failed pending")
            assert page.evaluate("localStorage.getItem('ragi.activeChatSession.v1')") == session_a.session_id

            page.get_by_role(
                "button", name="Delete chat: Session B saved question with citations"
            ).click()
            page.locator("#confirm-delete-chat").click()
            expect(
                page.get_by_role(
                    "button", name="Open chat: Session B saved question with citations"
                )
            ).to_have_count(0, timeout=10_000)
            expect(
                page.get_by_role(
                    "button", name="Open chat: Session A saved question with citations"
                )
            ).to_have_count(1)
            expect(page.locator("#selected-chat-title")).to_have_text(
                "Session A saved question with citations"
            )
            expect(page.locator("#chat-history .citation").first).to_contain_text(
                "Stored supporting passage."
            )
            assert page.evaluate("localStorage.getItem('ragi.activeChatSession.v1')") == session_a.session_id
            assert page.evaluate(
                "sessionId => sessionStorage.getItem('ragi.chatDraft.v1:' + sessionId)",
                session_a.session_id,
            ) == "Edited while failed pending"
            assert page.evaluate(
                "sessionId => sessionStorage.getItem('ragi.chatDraft.v1:' + sessionId)",
                session_b.session_id,
            ) is None
            deleted_status = page.evaluate(
                """async sessionId => (
                    await fetch(`/api/v1/chat/sessions/${encodeURIComponent(sessionId)}`)
                ).status""",
                session_b.session_id,
            )
            assert deleted_status == 404
            assert runtime.database.session_is_deleted(session_b.session_id)
            retained = runtime.database.get_message(message_b.message_id)
            assert retained.model_dump_json() == message_b.model_dump_json()
            assert retained.citations[0].excerpt == "Stored supporting passage."

            page.get_by_role(
                "button", name="Delete chat: Session A saved question with citations"
            ).click()
            page.locator("#confirm-delete-chat").click()
            expect(
                page.get_by_role(
                    "button", name="Open chat: Session A saved question with citations"
                )
            ).to_have_count(0, timeout=10_000)
            expect(page.locator("#selected-chat-title")).to_have_text("New chat")
            expect(page.locator("#chat-history .chat-message")).to_have_count(0)
            expect(page.locator("#question")).to_be_enabled()
            assert page.evaluate("localStorage.getItem('ragi.activeChatSession.v1')") is None
            assert page.evaluate(
                "sessionId => sessionStorage.getItem('ragi.chatDraft.v1:' + sessionId)",
                session_a.session_id,
            ) is None
            deleted_a_status = page.evaluate(
                """async sessionId => (
                    await fetch(`/api/v1/chat/sessions/${encodeURIComponent(sessionId)}`)
                ).status""",
                session_a.session_id,
            )
            assert deleted_a_status == 404
            assert runtime.database.session_is_deleted(session_a.session_id)
            retained_a = runtime.database.get_message(message_a.message_id)
            assert retained_a.model_dump_json() == message_a.model_dump_json()
            assert retained_a.citations[0].excerpt == "Stored supporting passage."

            orphan_pending_attempt = {
                "session_id": session_a.session_id,
                "question": "Orphaned pending question from another tab",
                "profile_id": "ragi-evidence-lanes-production.v1",
                "answer_detail": "standard",
                "idempotency_key": "orphaned-pending-idempotency",
                "status": "sending",
            }
            page.evaluate(
                """
                ({sessionId, attempt, draft}) => {
                    localStorage.setItem("ragi.activeChatSession.v1", sessionId);
                    sessionStorage.setItem(
                        "ragi.pendingChatAttempt.v1", JSON.stringify(attempt)
                    );
                    sessionStorage.setItem(`ragi.chatDraft.v1:${sessionId}`, draft);
                }
                """,
                {
                    "sessionId": session_a.session_id,
                    "attempt": orphan_pending_attempt,
                    "draft": "Edited orphan draft",
                },
            )
            requests.clear()
            page.reload()
            page.get_by_role("tab", name="Chat", exact=True).click()
            expect(page.locator("#selected-chat-title")).to_have_text("New chat", timeout=10_000)
            expect(page.locator("#chat-session-notice")).to_contain_text("unavailable")
            expect(page.locator("#question")).to_be_enabled()
            expect(page.locator("#new-chat-session")).to_be_enabled()
            expect(page.locator("#sidebar-new-chat")).to_be_enabled()
            assert page.evaluate(
                "async sessionId => (await fetch(`/api/v1/chat/sessions/${encodeURIComponent(sessionId)}`)).status",
                session_a.session_id,
            ) == 404
            assert page.evaluate(
                "key => sessionStorage.getItem(key)",
                "ragi.pendingChatAttempt.v1",
            ) is None
            assert json.loads(
                page.evaluate(
                    "sessionId => sessionStorage.getItem('ragi.readOnlyChatAttempt.v1:' + sessionId)",
                    session_a.session_id,
                )
            ) == orphan_pending_attempt
            assert page.evaluate(
                "sessionId => sessionStorage.getItem('ragi.chatDraft.v1:' + sessionId)",
                session_a.session_id,
            ) == "Edited orphan draft"
            assert [
                url
                for method, url in requests
                if method == "POST" and url.endswith("/messages")
            ] == []
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_saved_chat_history_mobile_paginates_202_messages_without_overflow(
    tmp_path: Path,
) -> None:
    root = tmp_path / "saved-chat-history-paging-browser"
    _bootstrap_current_body(root)
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "saved-chat-history-paging-browser-trash"),
        run_workers=False,
    )
    runtime = app.state.runtime
    with runtime.body_operation():
        session = runtime.create_session()
        for index in range(202):
            _saved_history_message(
                runtime.database,
                f"page-{index:03d}",
                session=session,
                question=f"Paging saved question {index:03d}",
            )

    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    requests: list[tuple[str, str]] = []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 390, "height": 844})
            page.on("request", lambda request: requests.append((request.method, request.url)))
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Chat", exact=True).click()

            toggle = page.locator("#toggle-chat-sessions")
            sidebar = page.locator("#chat-sessions-sidebar")
            expect(toggle).to_be_visible()
            expect(sidebar).to_be_hidden()
            expect(toggle).to_have_attribute("aria-expanded", "false")
            toggle.click()
            expect(sidebar).to_be_visible()
            expect(
                page.get_by_role("button", name="Open chat: Paging saved question 000")
            ).to_be_visible(timeout=10_000)
            sidebar_box = sidebar.bounding_box()
            header_box = page.locator(".chat-workspace-heading").bounding_box()
            workspace_box = page.locator(".chat-workspace").bounding_box()
            assert sidebar_box is not None
            assert header_box is not None
            assert workspace_box is not None
            assert header_box["y"] + header_box["height"] <= sidebar_box["y"]
            assert sidebar_box["y"] + sidebar_box["height"] <= workspace_box["y"]
            page.screenshot(path=str(tmp_path / "mobile-session-history.png"), full_page=True)

            page.get_by_role("button", name="Open chat: Paging saved question 000").click()
            expect(sidebar).to_be_hidden()
            expect(toggle).to_have_attribute("aria-expanded", "false")
            earlier = page.locator("#load-earlier-chat-messages")
            expect(earlier).to_be_visible(timeout=20_000)
            messages = page.locator("#chat-history .chat-message")
            expect(messages).to_have_count(200, timeout=20_000)
            assert messages.first.locator(".chat-question p").text_content() == (
                "Paging saved question 002"
            )
            assert messages.last.locator(".chat-question p").text_content() == (
                "Paging saved question 201"
            )

            earlier.click()
            expect(messages).to_have_count(202, timeout=20_000)
            questions = messages.locator(".chat-question p").all_text_contents()
            assert questions == [f"Paging saved question {index:03d}" for index in range(202)]
            expect(earlier).to_be_hidden()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            assert [
                url
                for method, url in requests
                if method == "GET" and "/messages?cursor=" in url
            ], "expected one bounded older-message request"
            assert [
                url
                for method, url in requests
                if method == "POST" and url.endswith("/messages")
            ] == []

            def raw_history_rows(
                database: RagiDatabase,
            ) -> tuple[str, tuple[tuple[str, str], ...]]:
                with database.connect() as connection:
                    session_row = connection.execute(
                        "SELECT record_json FROM chat_sessions WHERE session_id = ?",
                        (session.session_id,),
                    ).fetchone()
                    message_rows = connection.execute(
                        """
                        SELECT message_id, record_json
                        FROM chat_messages
                        WHERE session_id = ?
                        ORDER BY COALESCE(created_at, updated_at), message_id
                        """,
                        (session.session_id,),
                    ).fetchall()
                assert session_row is not None
                return str(session_row["record_json"]), tuple(
                    (str(row["message_id"]), str(row["record_json"]))
                    for row in message_rows
                )

            # Citations are embedded in each persisted message row, so retain both the
            # exact rows and their citation projections across the contained app restart.
            raw_session_before, raw_messages_before = raw_history_rows(runtime.database)
            raw_citations_before = tuple(
                (message_id, json.loads(record_json)["citations"])
                for message_id, record_json in raw_messages_before
            )
            assert len(raw_messages_before) == 202

            # This restarts the disposable FastAPI app and runtime around the same fixture
            # root. It deliberately does not launch the normal application, workers, or provider.
            # Leave the browser open while releasing its old HTTP connection before stopping the server.
            page.goto("about:blank")
            # Let Uvicorn drain the requests and shut down the app lifespan
            # before starting the next server on this port.
            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()
            restarted_app = create_app(
                root,
                recycle_bin=FakeRecycleBinAdapter(
                    tmp_path / "saved-chat-history-paging-browser-trash"
                ),
                run_workers=False,
            )
            restarted_server = uvicorn.Server(
                uvicorn.Config(
                    restarted_app,
                    host="127.0.0.1",
                    port=port,
                    log_level="error",
                )
            )
            restarted_thread = threading.Thread(target=restarted_server.run, daemon=True)
            restarted_thread.start()
            restart_deadline = time.monotonic() + 10
            while not restarted_server.started:
                assert time.monotonic() < restart_deadline
                time.sleep(0.02)
            server = restarted_server
            thread = restarted_thread

            page.goto(f"http://127.0.0.1:{port}")
            page.reload()
            page.get_by_role("tab", name="Chat", exact=True).click()
            expect(toggle).to_be_visible(timeout=20_000)
            assert page.evaluate("localStorage.getItem('ragi.activeChatSession.v1')") == session.session_id
            expect(sidebar).to_be_hidden()
            toggle.click()
            expect(sidebar).to_be_visible()
            expect(
                page.get_by_role("button", name="Open chat: Paging saved question 000")
            ).to_be_visible(timeout=20_000)
            page.get_by_role("button", name="Open chat: Paging saved question 000").click()
            expect(sidebar).to_be_hidden()
            expect(page.locator("#selected-chat-title")).to_have_text(
                "Paging saved question 000", timeout=20_000
            )
            expect(messages).to_have_count(200, timeout=20_000)
            assert messages.first.locator(".chat-question p").text_content() == (
                "Paging saved question 002"
            )
            assert messages.last.locator(".chat-question p").text_content() == (
                "Paging saved question 201"
            )
            expect(messages.first.locator(".citation")).to_contain_text(
                "Stored supporting passage."
            )
            expect(earlier).to_be_visible(timeout=20_000)
            earlier.click()
            expect(messages).to_have_count(202, timeout=20_000)
            assert messages.locator(".chat-question p").all_text_contents() == [
                f"Paging saved question {index:03d}" for index in range(202)
            ]
            expect(earlier).to_be_hidden()

            raw_session_after, raw_messages_after = raw_history_rows(
                restarted_app.state.runtime.database
            )
            raw_citations_after = tuple(
                (message_id, json.loads(record_json)["citations"])
                for message_id, record_json in raw_messages_after
            )
            assert raw_session_after == raw_session_before
            assert raw_messages_after == raw_messages_before
            assert raw_citations_after == raw_citations_before
            assert [
                url
                for method, url in requests
                if method == "POST" and url.endswith("/messages")
            ] == []
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
@pytest.mark.parametrize("pending_status", ("failed", "sending"))
def test_historical_chat_with_stored_queued_and_timeout_records_is_read_only(
    tmp_path: Path,
    pending_status: str,
) -> None:
    root = tmp_path / "historical-chat-state-browser"
    _bootstrap_current_body(root)
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "historical-chat-state-browser-trash"),
        run_workers=False,
    )
    runtime = app.state.runtime
    now = "2026-10-15T11:00:00Z"
    queued_message_id = "message:historical-queued"
    timeout_message_id = "message:historical-timeout"
    with runtime.body_operation():
        session = runtime.create_session()
        queued_job = JobRecord(
            job_id="job:historical-queued",
            kind=JobKind.chat,
            state=JobState.queued,
            created_at=now,
            updated_at=now,
            attempt_count=0,
            message_id=queued_message_id,
        )
        timeout_job = JobRecord(
            job_id="job:historical-timeout",
            kind=JobKind.chat,
            state=JobState.completed,
            created_at=now,
            updated_at=now,
            attempt_count=1,
            message_id=timeout_message_id,
            chat_outcome=TerminalOutcomeKind.timeout,
            result_id="result:historical-timeout",
        )
        runtime.database.create_job(queued_job)
        runtime.database.create_message(
            ChatMessageView(
                message_id=queued_message_id,
                session_id=session.session_id,
                question="Historical queued question",
                job=queued_job,
                created_at=now,
            )
        )
        runtime.database.create_job(timeout_job)
        runtime.database.create_message(
            ChatMessageView(
                message_id=timeout_message_id,
                session_id=session.session_id,
                question="Historical timed out question",
                job=timeout_job,
                user_message="The saved question timed out before a supported answer was produced.",
                created_at=now,
            )
        )

    historical_instance_id = new_body_instance_id()
    with runtime.database.connect() as connection:
        row = connection.execute(
            "SELECT record_json FROM operational_body_bindings "
            "WHERE record_kind='chat_session' AND record_id=?",
            (session.session_id,),
        ).fetchone()
        assert row is not None
        binding = json.loads(row["record_json"])
        binding["binding"]["working_instance_id"] = historical_instance_id
        connection.execute(
            "UPDATE operational_body_bindings SET working_instance_id=?,record_json=? "
            "WHERE record_kind='chat_session' AND record_id=?",
            (historical_instance_id, json.dumps(binding), session.session_id),
        )

    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    requests: list[tuple[str, str]] = []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.on("request", lambda request: requests.append((request.method, request.url)))
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Chat", exact=True).click()
            open_historical = page.get_by_role(
                "button", name="Open chat: Historical queued question"
            )
            expect(open_historical).to_be_visible(timeout=10_000)
            open_historical.click()

            expect(page.locator("#chat-session-notice")).to_contain_text(
                "earlier topic or working copy"
            )
            expect(page.locator("#question")).to_be_disabled()
            expect(page.get_by_role("button", name="Ask RAGI")).to_be_disabled()
            expect(page.locator("#new-chat-session")).to_be_visible()
            expect(page.locator("#new-chat-session")).to_be_enabled()
            expect(page.locator("#sidebar-new-chat")).to_be_visible()
            expect(page.locator("#sidebar-new-chat")).to_be_enabled()
            expect(page.locator("#cancel-chat-job")).to_be_hidden()
            expect(page.locator("#chat-history .chat-message")).to_have_count(2)
            expect(page.locator('#chat-history .chat-message[data-state="queued"]')).to_have_count(1)
            expect(page.locator("#chat-history")).to_contain_text(
                "The saved question timed out before a supported answer was produced."
            )
            expect(page.get_by_role("button", name="Try this question again")).to_have_count(0)
            expect(page.get_by_role("button", name="Expand answer")).to_have_count(0)
            assert page.locator("#chat-session-status").text_content().startswith(
                "2 saved questions from"
            )
            page.screenshot(path=str(tmp_path / "historical-readonly-session.png"), full_page=True)

            pending_attempt = {
                "session_id": session.session_id,
                "question": "Historical pending question",
                "profile_id": "ragi-evidence-lanes-production.v1",
                "answer_detail": "standard",
                "idempotency_key": f"historical-pending-{pending_status}",
                "status": pending_status,
            }
            page.evaluate(
                """
                ({attempt, sessionId, draft}) => {
                    sessionStorage.setItem(
                        "ragi.pendingChatAttempt.v1", JSON.stringify(attempt)
                    );
                    sessionStorage.setItem(`ragi.chatDraft.v1:${sessionId}`, draft);
                }
                """,
                {
                    "attempt": pending_attempt,
                    "sessionId": session.session_id,
                    "draft": "Edited historical draft",
                },
            )
            requests.clear()
            page.reload()
            page.get_by_role("tab", name="Chat", exact=True).click()
            expect(page.locator("#selected-chat-title")).to_have_text(
                "Historical queued question", timeout=10_000
            )
            expect(page.locator("#question")).to_have_value("Edited historical draft")
            expect(page.locator("#question")).to_be_disabled()
            expect(page.get_by_role("button", name="Ask RAGI")).to_be_disabled()
            expect(page.locator("#new-chat-session")).to_be_enabled()
            expect(page.locator("#sidebar-new-chat")).to_be_enabled()
            expect(page.get_by_role("button", name="Retry", exact=True)).to_have_count(0)
            expect(page.get_by_role("button", name="Discard", exact=True)).to_have_count(0)
            expect(page.locator('[data-local-pending="true"]')).to_have_count(0)
            expect(page.locator("#chat-history .chat-message")).to_have_count(2)
            assert page.evaluate(
                "key => sessionStorage.getItem(key)",
                "ragi.pendingChatAttempt.v1",
            ) is None
            readonly_pending = page.evaluate(
                "sessionId => sessionStorage.getItem('ragi.readOnlyChatAttempt.v1:' + sessionId)",
                session.session_id,
            )
            assert readonly_pending is not None
            assert json.loads(readonly_pending) == pending_attempt
            assert page.evaluate(
                "sessionId => sessionStorage.getItem('ragi.chatDraft.v1:' + sessionId)",
                session.session_id,
            ) == "Edited historical draft"
            page.locator("#question").evaluate(
                "element => { element.value = 'guarded historical submit'; element.form.requestSubmit(); }"
            )
            page.locator("#cancel-chat-job").evaluate("element => element.click()")
            page.wait_for_timeout(250)
            assert [
                url
                for method, url in requests
                if method == "POST"
            ] == []
            assert [
                url
                for method, url in requests
                if method == "GET" and "/api/v1/chat/messages/" in url
            ] == []
            assert [url for method, url in requests if "/api/v1/jobs/" in url and "/events" in url] == []
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_shared_header_remains_visible_when_every_page_scrolls(
    tmp_path: Path,
) -> None:
    root = tmp_path / "fixed-header-browser"
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "fixed-header-browser-trash"),
        run_workers=False,
    )
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Chat", exact=True).click()
            question_label = page.locator('label[for="question"]')
            assert question_label.evaluate(
                """element => {
                  const style = getComputedStyle(element);
                  const box = element.getBoundingClientRect();
                  return style.position === 'absolute'
                    && style.overflow === 'hidden'
                    && box.width === 1
                    && box.height === 1;
                }"""
            )
            expect(page.get_by_role("textbox", name="Question")).to_be_visible()

            for width, height in ((1280, 720), (390, 844)):
                page.set_viewport_size({"width": width, "height": height})
                expected_scroll_positions = (
                    ("Topics", "topics", 80),
                    ("Documents", "documents", 120),
                    ("Wiki", "wiki", 240),
                    ("Chat", "chat", 360),
                )
                for tab_name, view_id, expected_scroll_top in expected_scroll_positions:
                    page.get_by_role("tab", name=tab_name, exact=True).click()
                    active_page = page.locator(f"#{view_id}")
                    active_page.evaluate(
                        """element => {
                          let spacer = element.querySelector('[data-scroll-test]');
                          if (!spacer) {
                            spacer = document.createElement('div');
                            spacer.dataset.scrollTest = 'true';
                            spacer.style.height = '1600px';
                            spacer.setAttribute('aria-hidden', 'true');
                            element.append(spacer);
                          }
                        }"""
                    )
                    header_before = page.locator("#app-header").bounding_box()
                    assert header_before is not None
                    active_page.evaluate(
                        "(element, top) => element.scrollTo(0, top)",
                        expected_scroll_top,
                    )
                    assert (
                        active_page.evaluate("element => element.scrollTop") == expected_scroll_top
                    )
                    header_after = page.locator("#app-header").bounding_box()
                    assert header_after is not None
                    assert header_after["y"] == header_before["y"] == 0
                    assert header_after["height"] == header_before["height"]
                    assert page.evaluate("window.scrollY") == 0
                    assert (
                        page.locator("#main-content").evaluate("element => element.scrollTop") == 0
                    )
                    assert page.locator("#primary-navigation").is_visible()

                for tab_name, view_id, expected_scroll_top in expected_scroll_positions:
                    page.get_by_role("tab", name=tab_name, exact=True).click()
                    assert (
                        page.locator(f"#{view_id}").evaluate("element => element.scrollTop")
                        == expected_scroll_top
                    )

            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_topics_help_explains_loading_and_selection_on_hover_keyboard_and_tap(tmp_path: Path) -> None:
    root = tmp_path / "topics-help-browser"
    _bootstrap_current_body(root)
    app = create_app(root, project_selection_enabled=True, run_workers=False)
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    url = f"http://127.0.0.1:{port}"
    help_name = "Help with loading and selecting topics"
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1024, "height": 768})
            page.goto(url)
            page.get_by_role("tab", name="Topics", exact=True).click()
            button = page.get_by_role("button", name=help_name, exact=True)
            panel = page.locator("#topics-help")
            expect(panel).to_be_hidden()
            expect(button).to_have_attribute("aria-expanded", "false")

            button.hover()
            expect(panel).to_be_visible()
            expect(button).to_have_attribute("aria-expanded", "true")
            expect(panel).to_contain_text("Only one topic is active at a time.")
            expect(panel).to_contain_text("Ask selected topics")
            expect(panel).to_contain_text("latest saved versions")
            expect(panel).to_contain_text("Save changes")
            panel.hover()
            expect(panel).to_be_visible()
            page.mouse.move(0, 0)
            expect(panel).to_be_hidden()

            page.keyboard.press("Tab")
            button.focus()
            expect(panel).to_be_visible()
            page.keyboard.press("Escape")
            expect(panel).to_be_hidden()
            expect(button).to_have_attribute("aria-expanded", "false")
            expect(button).to_be_focused()
            button.press("Enter")
            expect(panel).to_be_visible()
            button.press("Tab")
            expect(panel).to_be_hidden()

            mobile = browser.new_page(
                viewport={"width": 320, "height": 700}, has_touch=True, is_mobile=True,
            )
            mobile.goto(url)
            topics_tab = mobile.get_by_role("tab", name="Topics", exact=True)
            topics_tab.tap()
            mobile.get_by_role("button", name=help_name, exact=True).tap()
            mobile_panel = mobile.locator("#topics-help")
            expect(mobile_panel).to_be_visible()
            panel_box = mobile_panel.bounding_box()
            assert panel_box is not None
            assert 0 <= panel_box["x"] <= panel_box["x"] + panel_box["width"] <= 320
            topics_tab.tap()
            expect(mobile_panel).to_be_hidden()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_topic_cards_save_survive_reload_and_use_explicit_dirty_switch(
    tmp_path: Path,
) -> None:
    root = tmp_path / "topic-library-browser"
    _bootstrap_current_body(root)
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "topic-library-browser-trash"),
        run_workers=False,
        project_selection_enabled=True,
    )
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    long_title = "Origins, evolution, and Earth-system context " + "knowledge " * 10
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1180, "height": 760})
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Topics", exact=True).click()
            expect(page.get_by_role("heading", name="Unsaved work")).to_be_visible()
            page.get_by_label("Topic title").fill(long_title)
            page.get_by_role("button", name="Save as topic").click()
            expect(page.get_by_role("heading", name=long_title)).to_be_visible()
            expect(page.get_by_role("button", name="End modifications", exact=True)).to_be_visible()

            page.reload()
            page.get_by_role("tab", name="Topics", exact=True).click()
            expect(page.get_by_role("heading", name=long_title)).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            topic = page.locator("article.topic-card").filter(has=page.get_by_role("heading", name=long_title))
            topic.get_by_role("checkbox", name=long_title).check()
            expect(topic.get_by_role("button", name="Save", exact=True)).to_have_count(0)
            topic.get_by_role("button", name="Pause modifications", exact=True).click()
            expect(topic.get_by_role("button", name="Resume modifications", exact=True)).to_be_visible()
            expect(page.get_by_role("button", name="Ask selected topics")).to_be_enabled()
            topic.get_by_role("button", name="End modifications", exact=True).click()
            expect(page.locator("#topics-status")).to_have_text("No topic open for editing.")
            expect(topic.get_by_role("checkbox", name=long_title)).to_be_checked()
            expect(topic.get_by_role("button", name="Pause modifications", exact=True)).to_have_count(0)
            page.get_by_role("tab", name="Chat", exact=True).click()
            expect(page.locator("#chat-project-selection-summary")).to_contain_text(long_title.strip())
            expect(page.get_by_role("button", name="Ask RAGI", exact=True)).to_be_enabled()
            page.get_by_role("tab", name="Topics", exact=True).click()

            page.get_by_role("button", name="New topic").click()
            expect(page.get_by_role("heading", name="Unsaved work")).to_be_visible()
            page.get_by_role("button", name="End modifications", exact=True).click()
            prompt = page.get_by_role("dialog", name="End modifications?")
            expect(prompt.get_by_label("Save and end modifications")).to_be_checked()
            expect(prompt.get_by_label("Discard changes to the Recycle Bin")).to_be_visible()
            prompt.get_by_role("button", name="Cancel", exact=True).click()
            expect(page.get_by_role("heading", name="Unsaved work")).to_be_visible()
            page.get_by_role("button", name="Modify topic").click()
            expect(page.get_by_role("dialog", name="Switch topic?")).to_be_visible()
            page.get_by_label("Discard changes to the Recycle Bin").check()
            page.get_by_role("button", name="Continue").click()
            expect(page.get_by_role("heading", name="Unsaved work")).to_have_count(0)
            expect(topic.get_by_role("button", name="End modifications", exact=True)).to_be_visible()
            expect(page.get_by_role("checkbox", name=long_title)).to_be_checked()
            expect(page.locator("#topic-project-selection-count")).to_have_text("1 topic selected")
            page.get_by_role("tab", name="Chat", exact=True).click()
            expect(page.locator("#chat-project-selection-summary")).to_contain_text("(working copy)")
            expect(page.get_by_role("textbox", name="Question")).to_be_enabled()

            mobile = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
            mobile.goto(f"http://127.0.0.1:{port}")
            mobile.get_by_role("tab", name="Topics", exact=True).tap()
            card = mobile.locator("article.topic-card").filter(has=mobile.get_by_role("heading", name=long_title))
            help_button = card.get_by_role("button", name="Help with pausing", exact=True)
            help_button.tap()
            expect(card.get_by_text("Frees memory used for search", exact=False)).to_be_visible()
            expect(help_button).to_have_attribute("aria-expanded", "true")
            help_button.tap()
            expect(card.get_by_text("Frees memory used for search", exact=False)).to_be_hidden()
            card.get_by_role("button", name="Pause modifications", exact=True).tap()
            expect(card.get_by_text("Paused", exact=True)).to_be_visible()
            card.get_by_role("button", name="Resume modifications", exact=True).tap()
            expect(card.get_by_role("button", name="Pause modifications", exact=True)).to_be_enabled()
            assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_topic_search_preparation_tracks_the_active_working_copy(tmp_path: Path) -> None:
    root = tmp_path / "topic-preparation-browser"
    _bootstrap_current_body(root)
    app = create_app(root, project_selection_enabled=True, run_workers=False)
    active = app.state.runtime.knowledge_bodies.read_active_pointer()
    assert active is not None
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    generation = "corpus-generation:" + "a" * 64
    counts = {"document_count": 1, "wiki_entry_count": 0, "byte_size": 100}
    cards = [
        {
            "title": title,
            "body_id": body_id,
            "selected_version_id": version,
            "saved_at": "2026-08-29T12:00:00Z",
            "counts": counts,
            "is_active": is_active,
            "is_modified": False,
            "active_version_id": version if is_active else None,
            "saved_version_count": 1,
        }
        for title, body_id, version, is_active in (
            ("Agriculture", active.body_id, "knowledge-body-version:" + "b" * 32, True),
            ("Climate Change Mitigation", "knowledge-body:" + "c" * 32, "knowledge-body-version:" + "d" * 32, False),
        )
    ]
    cards[0]["is_modified"] = True
    cards[1]["saved_search_missing"] = True
    preparation = {
        "generation_id": generation,
        "state": "indexing",
        "revision": 1,
        "components": [{
            "kind": "dense",
            "required": True,
            "state": "indexing",
            "generation_id": generation,
            "active_job": {"job_id": "job:topic-preparation", "state": "queued", "attempt_count": 0},
        }],
    }

    def health(route: Route) -> None:
        response = route.fetch()
        payload = response.json()
        payload["learned_retrieval"].update(
            selected=True, overall_state="indexing", preparation=preparation,
        )
        route.fulfill(response=response, json=payload)

    def repository_summary(route: Route) -> None:
        response = route.fetch()
        payload = response.json()
        payload["active_corpus_generation_id"] = generation
        route.fulfill(response=response, json=payload)

    def prepare_saved_search(route: Route) -> None:
        cards[1].pop("saved_search_missing")
        route.fulfill(status=204)

    def retry_preparation(route: Route) -> None:
        component = preparation["components"][0]
        component.update(state="indexing", active_job={"job_id": "job:topic-preparation", "state": "queued"})
        component.pop("retryable_job")
        preparation.update(state="indexing", revision=8)
        route.fulfill(status=202, json=component["active_job"])

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(locale="en-GB")
            page.clock.install()
            page.route("**/api/v1/health", health)
            page.route("**/api/v1/repository/summary", repository_summary)
            page.route("**/api/v1/topics", lambda route: route.fulfill(json={
                "cards": cards, "unsaved_work": None, "project_selection_enabled": True,
            }))
            page.route("**/api/v1/preparation", lambda route: route.fulfill(json={
                "documents": [], "corpus": preparation,
            }))
            page.route("**/api/v1/topics/*/*/prepare-search", prepare_saved_search)
            page.route("**/api/v1/jobs/*/retry", retry_preparation)
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Topics", exact=True).click()

            agriculture = page.locator(".topic-card").filter(has=page.get_by_role("heading", name="Agriculture"))
            climate = page.locator(".topic-card").filter(has=page.get_by_role("heading", name="Climate Change Mitigation"))
            editing = agriculture.locator(".topic-editing-controls")
            pause = editing.get_by_role("button", name="Pause modifications", exact=True)
            save = editing.get_by_role("button", name="Save", exact=True)
            expect(pause).to_be_visible()
            expect(save).to_be_visible()
            pause_box, save_box = pause.bounding_box(), save.bounding_box()
            assert pause_box is not None and save_box is not None
            assert save_box["x"] > pause_box["x"]
            assert save_box["y"] == pytest.approx(pause_box["y"], abs=1)
            expect(climate.get_by_role("button", name="Pause modifications", exact=True)).to_have_count(0)
            notice = agriculture.get_by_role("status")
            expect(notice).to_contain_text("Work queued")
            expect(notice).to_contain_text("Regular Chat is waiting")
            settings_save = page.locator("#save-knowledge-body")
            expect(save).to_be_disabled()
            expect(settings_save).to_be_disabled()
            expect(notice).to_contain_text("save")
            expect(notice.locator("progress")).to_be_hidden()
            expect(notice).to_have_css("border-top-style", "dashed")
            expect(notice).to_have_css("background-image", re.compile("repeating-linear-gradient"))
            expect(climate.get_by_role("status")).to_have_count(0)
            prepare = climate.get_by_role("button", name="Prepare saved search", exact=True)
            expect(prepare).to_be_visible()
            expect(agriculture.get_by_role("button", name="Prepare saved search")).to_have_count(0)
            with page.expect_response("**/prepare-search") as prepared:
                prepare.click()
            assert prepared.value.request.method == "POST"
            assert unquote(prepared.value.url).endswith(
                f"/{cards[1]['body_id']}/{cards[1]['selected_version_id']}/prepare-search"
            )
            expect(prepare).to_have_count(0)
            checkbox = agriculture.get_by_role("checkbox", name="Agriculture")
            checkbox.check()
            expect(page.get_by_role("button", name="Ask selected topics")).to_be_enabled()

            component = preparation["components"][0]
            component["active_job"].update(state="running", attempt_count=1)
            component["progress"] = {
                "stage": "embedding_passages", "completed_units": 16000, "total_units": 32000,
                "unit": "passages", "percent": 50, "attempt_number": 1,
            }
            preparation["revision"] = 2
            page.clock.fast_forward(5000)
            expect(notice).to_contain_text("Work underway")
            expect(save).to_be_disabled()
            expect(notice).to_contain_text("16,000 of 32,000 passages")
            bar = notice.get_by_role("progressbar", name="Indexing passages")
            expect(bar).to_have_attribute("max", "32000")
            expect(bar).to_have_attribute("value", "16000")
            expect(checkbox).to_be_checked()

            component["progress"]["completed_units"] = 17000
            preparation["revision"] = 3
            page.clock.fast_forward(5000)
            expect(notice).to_contain_text("17,000 of 32,000 passages")
            expect(bar).to_have_attribute("value", "17000")

            other_generation = "corpus-generation:" + "f" * 64
            preparation.update(generation_id=other_generation, revision=4)
            preparation["components"][0]["generation_id"] = other_generation
            page.clock.fast_forward(5000)
            expect(notice).to_be_hidden()
            expect(save).to_be_enabled()

            preparation.update(generation_id=generation, revision=5)
            preparation["components"][0]["generation_id"] = generation
            page.clock.fast_forward(5000)
            expect(notice).to_contain_text("Work underway")
            preparation.update(state="failed", revision=6)
            component.update(state="failed", active_job=None, progress=None)
            page.clock.fast_forward(5000)
            expect(notice).to_contain_text("Preparation failed")
            expect(save).to_be_enabled()
            retry = notice.get_by_role("button", name="Retry preparation")
            expect(retry).to_have_count(0)
            expect(bar).to_have_count(0)

            component["retryable_job"] = {"job_id": "job:topic-preparation", "state": "retryable_failure"}
            preparation["revision"] = 7
            page.clock.fast_forward(5000)
            with page.expect_response("**/api/v1/jobs/*/retry") as retried:
                retry.click()
            assert retried.value.request.method == "POST"
            assert unquote(retried.value.url).endswith("/job:topic-preparation/retry")
            expect(notice).to_contain_text("Work queued")
            expect(retry).to_have_count(0)

            preparation.update(state="ready", percent=100, revision=9)
            component.update(state="ready", active_job=None)
            # Indexing commits a new workspace pointer. Polling for readiness
            # must refresh it even when no terminal event arrives.
            with page.expect_response("**/api/v1/knowledge-bodies", timeout=5000):
                page.clock.fast_forward(5000)
            expect(notice).to_be_hidden()
            expect(save).to_be_enabled()
            expect(settings_save).to_be_enabled()
            expect(checkbox).to_be_checked()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_unchanged_topic_preview_is_not_reloaded_on_a_timer(tmp_path: Path) -> None:
    root = tmp_path / "stable-topic-preview-browser"
    _bootstrap_current_body(root)
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "stable-topic-preview-trash"),
        run_workers=False,
    )
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    topic_requests = 0
    preparation_requests = 0
    learned_readiness_requests = 0

    def topic_library(route: Route) -> None:
        nonlocal topic_requests
        topic_requests += 1
        route.fulfill(
            status=200,
            json={
                "schema_version": "ragi-topic-library.v1",
                "unsaved_work": None,
                "cards": [
                    {
                        "body_id": f"knowledge-body:{'a' * 32}",
                        "selected_version_id": f"knowledge-body-version:{'b' * 32}",
                        "title": "Stable preview",
                        "title_source": "test",
                        "saved_at": "2026-08-29T12:00:00Z",
                        "counts": {
                            "document_count": 1,
                            "wiki_entry_count": 0,
                            "byte_size": 100,
                        },
                        "current_counts": {
                            "document_count": 1,
                            "wiki_entry_count": 13,
                            "byte_size": 100,
                        },
                        "is_active": True,
                        "is_modified": True,
                        "active_version_id": f"knowledge-body-version:{'b' * 32}",
                        "saved_version_count": 1,
                        "preview": {
                            "state": "ready",
                            "reason_code": "preview_ready",
                            "artifact_digest": f"sha256:{'c' * 64}",
                            "resource_path": "/test-topic-preview.svg",
                            "content_type": "image/svg+xml",
                        },
                    }
                ],
            },
        )

    def count_preparation_requests(request: Request) -> None:
        nonlocal learned_readiness_requests, preparation_requests
        if request.url.endswith("/api/v1/preparation"):
            preparation_requests += 1
        if request.url.endswith("/api/v1/learned-retrieval"):
            learned_readiness_requests += 1

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1180, "height": 760})
            page.on("request", count_preparation_requests)
            page.route(re.compile(r".*/api/v1/topics$"), topic_library)
            page.route(
                "**/test-topic-preview.svg",
                lambda route: route.fulfill(
                    status=200,
                    content_type="image/svg+xml",
                    body='<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80"></svg>',
                ),
            )
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Topics", exact=True).click()
            expect(page.locator(".topic-preview")).to_be_visible()
            expect(page.get_by_text("Current working version", exact=True)).to_be_visible()
            expect(page.get_by_text("Last saved version", exact=True)).to_be_visible()
            current_counts = page.locator(
                ".topic-counts-label:has-text('Current working version') + .topic-counts"
            )
            saved_counts = page.locator(
                ".topic-counts-label:has-text('Last saved version') + .topic-counts"
            )
            expect(current_counts).to_contain_text("Wiki entries13")
            expect(saved_counts).to_contain_text("Wiki entries0")
            assert topic_requests == 1
            initial_preparation_requests = preparation_requests
            initial_learned_readiness_requests = learned_readiness_requests
            assert initial_preparation_requests >= 1
            assert initial_learned_readiness_requests == 0
            page.evaluate(
                "window.__ragiTopicPreviewNode = document.querySelector('.topic-preview')"
            )

            page.wait_for_timeout(5_500)

            assert topic_requests == 1
            assert preparation_requests > initial_preparation_requests
            assert learned_readiness_requests == initial_learned_readiness_requests
            assert page.evaluate(
                "window.__ragiTopicPreviewNode === document.querySelector('.topic-preview')"
            )
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_documents_summary_sits_below_active_documents_heading(
    tmp_path: Path,
) -> None:
    root = tmp_path / "documents-summary-browser"
    _bootstrap_current_body(root)
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "documents-summary-browser-trash"),
        run_workers=False,
    )
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            recovery_rows = [
                {
                    "upload_id": "upload:temporary-retry",
                    "original_name": "retry & recover <draft>.pdf",
                    "reason": "Temporary <retry> failure & safe to retry.",
                    "reason_code": "temporary_processing_failure",
                    "retry_available": True,
                    "action_pending": False,
                    "last_attempt_at": "2026-10-15T12:00:00Z",
                },
                {
                    "upload_id": "upload:replacement-only",
                    "original_name": "<unsafe> & replacement.pdf",
                    "reason": "Manual <replacement> required & safe.",
                    "reason_code": "security_rejection",
                    "retry_available": False,
                    "action_pending": False,
                    "last_attempt_at": "2026-10-15T12:01:00Z",
                },
            ]
            recovery_actions: dict[str, list[dict[str, object]]] = {
                "retry": [],
                "replacement": [],
            }
            replacement_network = {
                "post_attempts": 0,
                "followup_get_should_abort": False,
                "followup_get_aborted": 0,
            }

            def recovery_admission(upload_id: str, original_name: str, key: str) -> dict[str, object]:
                return {
                    "upload": {
                        "upload_id": upload_id,
                        "original_name": original_name,
                        "byte_size": SOURCE.stat().st_size,
                        "state": "admitted",
                        "received_at": "2026-10-15T12:02:00Z",
                        "updated_at": "2026-10-15T12:02:00Z",
                        "staging_relative_path": None,
                        "admitted_relative_path": f"inbox/{upload_id.rsplit(':', 1)[-1]}.pdf",
                        "raw_digest": "sha256:" + "a" * 64,
                        "reason_code": None,
                        "idempotency_key": key,
                        "declared_language": None,
                    },
                    "job": {
                        "job_id": f"job:{upload_id.rsplit(':', 1)[-1]}-recovery",
                        "kind": "ingestion",
                        "state": "queued",
                        "created_at": "2026-10-15T12:02:00Z",
                        "updated_at": "2026-10-15T12:02:00Z",
                        "attempt_count": 1,
                        "upload_id": upload_id,
                        "message_id": None,
                        "generation_id": None,
                        "component_profile_digest": None,
                        "idempotency_key": key,
                        "lease_owner": None,
                        "lease_expires_at": None,
                        "ingestion_outcome": None,
                        "chat_outcome": None,
                        "indexing_outcome": None,
                        "result_id": None,
                        "error_code": None,
                        "retryable": False,
                    },
                }

            def recovery_api(route: Route) -> None:
                request = route.request
                path = request.url.split("/api/v1", 1)[-1].split("?", 1)[0]
                if request.method == "GET" and path == "/documents/unprocessed":
                    if replacement_network["followup_get_should_abort"]:
                        replacement_network["followup_get_should_abort"] = False
                        replacement_network["followup_get_aborted"] += 1
                        route.abort("failed")
                        return
                    route.fulfill(
                        status=200,
                        json={
                            "items": recovery_rows,
                            "total_count": len(recovery_rows),
                            "next_cursor": None,
                        },
                    )
                    return
                if request.method == "POST" and path.endswith("/retry"):
                    recovery_actions["retry"].append(
                        {
                            "idempotency_key": request.headers.get("idempotency-key"),
                            "post_data": request.post_data or "",
                        }
                    )
                    route.fulfill(
                        status=202,
                        json=recovery_admission(
                            "upload:temporary-retry",
                            "retry & recover <draft>.pdf",
                            "recovery-retry-response",
                        ),
                    )
                    return
                if request.method == "POST" and path.endswith("/replacement"):
                    recovery_actions["replacement"].append(
                        {
                            "idempotency_key": request.headers.get("idempotency-key"),
                            "content_type": request.headers.get("content-type", ""),
                            "post_data": request.post_data_buffer or b"",
                        }
                    )
                    replacement_network["post_attempts"] += 1
                    if replacement_network["post_attempts"] == 1:
                        replacement_network["followup_get_should_abort"] = True
                        route.abort("failed")
                        return
                    replacement_network["followup_get_should_abort"] = True
                    route.fulfill(
                        status=202,
                        json=recovery_admission(
                            "upload:replacement-only",
                            "<unsafe> & replacement.pdf",
                            "recovery-replacement-response",
                        ),
                    )
                    return
                route.continue_()

            page.route("**/api/v1/documents/unprocessed**", recovery_api)
            page.goto(f"http://127.0.0.1:{port}")
            page.locator("#summary .summary-item").first.wait_for(timeout=10_000)
            missing_documents = page.locator("#summary .summary-item").filter(
                has_text="Not processed"
            )
            expect(missing_documents).to_have_count(1)
            expect(missing_documents.locator("dd")).to_have_text("0")
            expect(page.locator("#summary")).not_to_contain_text("Needs attention")

            assert page.locator("#documents-title").count() == 0
            assert (
                page.get_by_text(
                    "Removing a document keeps its immutable history",
                    exact=False,
                ).count()
                == 0
            )
            for width, height in ((1280, 720), (390, 844)):
                page.set_viewport_size({"width": width, "height": height})
                active_documents_box = page.locator("#document-list-title").bounding_box()
                summary_box = page.locator("#summary").bounding_box()
                assert active_documents_box is not None
                assert summary_box is not None
                assert summary_box["y"] >= (
                    active_documents_box["y"] + active_documents_box["height"]
                )
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

            page.set_viewport_size({"width": 1280, "height": 720})
            recovery_evidence_dir = tmp_path / "recovery-browser-evidence"
            recovery_evidence_dir.mkdir(parents=True, exist_ok=True)
            show_unprocessed = page.locator("#summary [data-action='show-unprocessed']")
            expect(show_unprocessed).to_be_visible()
            show_unprocessed.click()
            recovery_dialog = page.locator("#document-recovery-dialog")
            expect(recovery_dialog).to_be_visible()
            expect(
                page.get_by_role("dialog", name="Not processed documents")
            ).to_be_visible()
            recovery_list = page.locator("#document-recovery-list")
            recovery_articles = recovery_list.locator("article")
            expect(recovery_articles).to_have_count(2)
            expect(recovery_articles.nth(0).locator("h3")).to_have_text(
                "retry & recover <draft>.pdf"
            )
            expect(recovery_articles.nth(0).locator("p.recovery-reason")).to_contain_text(
                "Temporary <retry> failure & safe to retry."
            )
            expect(recovery_articles.nth(1).locator("h3")).to_have_text(
                "<unsafe> & replacement.pdf"
            )
            expect(recovery_articles.nth(1).locator("p.recovery-reason")).to_contain_text(
                "Manual <replacement> required & safe."
            )
            expect(
                recovery_articles.nth(0).get_by_role(
                    "button", name="Retry processing", exact=True
                )
            ).to_have_count(1)
            expect(
                recovery_articles.nth(1).get_by_role(
                    "button", name="Retry processing", exact=True
                )
            ).to_have_count(0)
            expect(
                recovery_list.get_by_role(
                    "button", name="Upload replacement PDF", exact=True
                )
            ).to_have_count(2)
            page.screenshot(
                path=str(recovery_evidence_dir / "document-recovery-desktop-v3.png"),
                full_page=True,
            )

            page.keyboard.press("Escape")
            expect(recovery_dialog).to_be_hidden()
            expect(show_unprocessed).to_be_focused()
            show_unprocessed.click()
            expect(recovery_dialog).to_be_visible()

            retry_button = recovery_articles.nth(0).get_by_role(
                "button", name="Retry processing", exact=True
            )
            retry_button.click()
            recovery_status = page.locator("#document-recovery-status")
            expect(recovery_status).to_have_attribute("role", "status")
            expect(recovery_status).to_contain_text(
                "Another processing attempt is queued."
            )
            assert len(recovery_actions["retry"]) == 1
            assert recovery_actions["retry"][0]["idempotency_key"]

            replacement_button = recovery_articles.nth(1).get_by_role(
                "button", name="Upload replacement PDF", exact=True
            )
            with page.expect_file_chooser() as file_chooser_info:
                replacement_button.click()
            file_chooser_info.value.set_files(str(SOURCE))
            expect(recovery_status).to_contain_text("Could not load the recovery list.")
            assert len(recovery_actions["replacement"]) == 1
            assert replacement_network["followup_get_aborted"] == 1
            expect(replacement_button).to_be_disabled()
            expect(recovery_articles.nth(1).get_by_role(
                "button", name="Upload replacement PDF", exact=True
            )).to_be_disabled()

            baseline_last_attempt = recovery_rows[1]["last_attempt_at"]
            page.locator("#close-document-recovery").click()
            expect(recovery_dialog).to_be_hidden()
            show_unprocessed.click()
            expect(recovery_dialog).to_be_visible()
            expect(recovery_articles.nth(1).locator("h3")).to_have_text(
                "<unsafe> & replacement.pdf"
            )
            replacement_button = recovery_articles.nth(1).get_by_role(
                "button", name="Upload replacement PDF", exact=True
            )
            expect(replacement_button).to_be_enabled()
            expect(replacement_button).to_have_attribute(
                "data-last-attempt", str(baseline_last_attempt)
            )
            with page.expect_file_chooser() as second_file_chooser_info:
                replacement_button.click()
            second_file_chooser_info.value.set_files(str(SOURCE))
            expect(recovery_status).to_contain_text("Could not load the recovery list.")
            assert replacement_network["followup_get_aborted"] == 2
            assert len(recovery_actions["replacement"]) == 2
            assert recovery_actions["replacement"][0]["idempotency_key"]
            assert (
                recovery_actions["replacement"][1]["idempotency_key"]
                == recovery_actions["replacement"][0]["idempotency_key"]
            )
            first_replacement_key = recovery_actions["replacement"][0]["idempotency_key"]
            persisted_intent = page.evaluate(
                """() => {
                  const entries = JSON.parse(
                    sessionStorage.getItem("ragi.documentRecovery.v1") || "[]"
                  );
                  const entry = entries.find(
                    ([identity]) => identity === "upload:replacement-only:replacement"
                  );
                  return entry ? entry[1] : null;
                }"""
            )
            assert persisted_intent["key"] == first_replacement_key
            persisted_file = json.loads(persisted_intent["fileIdentity"])
            assert persisted_file[:2] == [SOURCE.name, SOURCE.stat().st_size]
            assert persisted_intent["lastAttemptAt"] == str(baseline_last_attempt)
            replacement_request = recovery_actions["replacement"][1]
            assert str(replacement_request["content_type"]).startswith(
                "multipart/form-data;"
            )
            assert b'filename="born-digital-simple.pdf"' in replacement_request["post_data"]
            assert b"Content-Type: application/pdf" in replacement_request["post_data"]

            page.reload()
            page.locator("#summary .summary-item").first.wait_for(timeout=10_000)
            persisted_after_reload = page.evaluate(
                """() => {
                  const entries = JSON.parse(
                    sessionStorage.getItem("ragi.documentRecovery.v1") || "[]"
                  );
                  const entry = entries.find(
                    ([identity]) => identity === "upload:replacement-only:replacement"
                  );
                  return entry ? entry[1] : null;
                }"""
            )
            assert persisted_after_reload["key"] == first_replacement_key
            show_unprocessed = page.locator("#summary [data-action='show-unprocessed']")
            show_unprocessed.click()
            expect(recovery_dialog).to_be_visible()
            expect(recovery_articles.nth(1).locator("h3")).to_have_text(
                "<unsafe> & replacement.pdf"
            )
            replacement_button = recovery_articles.nth(1).get_by_role(
                "button", name="Upload replacement PDF", exact=True
            )
            expect(replacement_button).to_be_enabled()
            expect(replacement_button).to_have_attribute(
                "data-last-attempt", str(baseline_last_attempt)
            )
            assert len(recovery_actions["replacement"]) == 2

            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            page.screenshot(
                path=str(recovery_evidence_dir / "document-recovery-mobile-v3.png"),
                full_page=True,
            )
            page.locator("#close-document-recovery").click()
            expect(recovery_dialog).to_be_hidden()

            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_answer_markup_renders_source_bound_markdown_headings_as_sections(
    tmp_path: Path,
) -> None:
    root = tmp_path / "answer-markup-browser"
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "answer-markup-browser-trash"),
        run_workers=False,
    )
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}")
            rendered = page.evaluate(
                """async () => {
                  const {answerMarkupHtml} = await import('/static/answer-markup.js');
                  const host = document.createElement('section');
                  host.innerHTML = answerMarkupHtml(
                    '## Supported sequence\\n\\nEvidence paragraph.\\n\\n'
                    + '### Conditional detail\\n\\n<script>unsafe()</script>'
                  );
                  return {
                    tags: [...host.children].map(node => node.tagName),
                    headings: [...host.querySelectorAll('.answer-section-heading')]
                      .map(node => node.textContent),
                    text: host.textContent,
                    scriptCount: host.querySelectorAll('script').length,
                  };
                }"""
            )
            assert rendered == {
                "tags": ["H4", "P", "H5", "P"],
                "headings": ["Supported sequence", "Conditional detail"],
                "text": (
                    "Supported sequenceEvidence paragraph.Conditional detail"
                    "<script>unsafe()</script>"
                ),
                "scriptCount": 0,
            }
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
@pytest.mark.usefixtures("synthetic_pdf_reconstruction")
def test_selected_wiki_switches_views_and_opens_exact_saved_claim_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from super_rag.library.contracts import QuestionSpec
    from super_rag.ragi import selected_wiki
    from super_rag.ragi.contracts import ChatProjectScope, CitationView, SavedProjectVersion
    from super_rag.ragi.knowledge_body import (
        KnowledgeBodyLineage,
        build_active_body_closure,
        make_knowledge_body_manifest,
        new_body_id,
        new_body_version_id,
    )
    from super_rag.ragi.reviewed_claims import (
        ReviewedAnswerClaims,
        ReviewedClaimBinding,
        saved_citation_digest,
    )
    from super_rag.ragi.saved_project_search import _scoped_leaf_key
    from super_rag.retrieval.contracts import text_digest

    root = tmp_path / "selected-wiki-browser"
    store = _bootstrap_current_body(root)
    library = DocumentLibraryApplication(store, reconstructor=_FixtureReconstructor(), now=_Clock())
    library.initialize()
    (store.inbox / "source.pdf").write_bytes(SOURCE.read_bytes())
    assert library.process_inbox(run_id="selected-wiki-browser:source").ingested_count == 1
    report = library.run_question(
        QuestionSpec(
            question_id="question:active-wiki", question="What is the synthetic source entry?",
            wiki_title="Current working Wiki",
        ),
        session_id="session:active-wiki", run_id="selected-wiki-browser:active",
    )
    wiki_generation = report.final_wiki_generation_id
    snapshot = store.active_snapshot()
    assert wiki_generation is not None and snapshot is not None
    app = create_app(root, project_selection_enabled=True, run_workers=False)
    runtime = app.state.runtime
    database = runtime.database
    closure = build_active_body_closure(store.root)
    active_id = runtime.knowledge_bodies.active_pointer_path.read_bytes()

    def save_topic(title):
        manifest = make_knowledge_body_manifest(
            body_id=new_body_id(), version_id=new_body_version_id(),
            source_working_instance_id=new_body_instance_id(), display_name=title,
            created_at="2026-11-18T10:01:00Z", lineage=KnowledgeBodyLineage(), closure=closure,
            corpus_generation_id=snapshot.generation.generation_id, wiki_generation_id=wiki_generation,
            question_graph_generation_id=None, document_count=1, wiki_entry_count=1,
        )
        package = runtime.knowledge_bodies.publish_package(source_body_root=store.root, manifest=manifest)
        database.project_knowledge_body_package(
            package_path=package, manifest=manifest, projected_at=manifest.created_at,
        )
        return SavedProjectVersion(
            project_id=manifest.body_id, title=title, version_id=manifest.version_id,
            manifest_digest=manifest.digest, corpus_generation_id=manifest.corpus_generation_id,
        ), package

    energy, _ = save_topic("Energy")
    policy, policy_package = save_topic("Policy")
    sources = tuple(
        CitationView(
            evidence_id=f"source-leaf:{_scoped_leaf_key(project, leaf.leaf_id)}",
            document_id=leaf.document_id, document_name="source.pdf", page_index=leaf.page_index,
            source_leaf_id=leaf.leaf_id, content_digest=leaf.content_digest,
            excerpt=leaf.text[:4_000], saved_project=project,
        )
        for project, leaf in zip((energy, policy), snapshot.leaves[:2], strict=True)
    )
    claim_text = "The two saved topics each preserve supporting evidence."
    other_claim = "Energy has an independently retained source."
    question = "How do the two topics support this answer?"
    legacy_question = "An older answer across the same topics"

    def saved_answer(token, question_text, *, reviewed):
        with runtime.body_operation():
            session = runtime.create_session()
            identifier = f"chat:wiki:{token}"
            job = JobRecord(
                job_id=f"job:{identifier}", kind=JobKind.chat, state=JobState.completed,
                message_id=f"message:{identifier}", attempt_count=1,
                result_id=f"request:{identifier}", chat_outcome=TerminalOutcomeKind.completed,
                created_at="2026-11-18T10:03:00Z", updated_at="2026-11-18T10:03:00Z",
            )
            database.create_job(job)
            message_sources = sources if reviewed else sources[:1]
            answer_text = claim_text if reviewed else (
                f"{claim_text} [source.pdf, page {message_sources[0].page_index + 1}]"
            )
            message = database.create_message(ChatMessageView(
                message_id=job.message_id, session_id=session.session_id,
                question=question_text, job=job, created_at=job.created_at,
                request_id=job.result_id, answer_text=answer_text,
                project_scope=ChatProjectScope(projects=(energy, policy), explicit_selection=True),
                evidence_ids=tuple(source.evidence_id for source in message_sources), citations=message_sources,
            ))
            if reviewed:
                claim_record = ReviewedAnswerClaims(
                    request_id=job.result_id, answer_digest=text_digest(claim_text),
                    claims=(
                        ReviewedClaimBinding(
                            claim_alias="C1", claim_text=claim_text, evidence_ids=message.evidence_ids,
                        ),
                        ReviewedClaimBinding(
                            claim_alias="C2", claim_text=other_claim, evidence_ids=(sources[0].evidence_id,),
                        ),
                    ),
                    citation_digests={source.evidence_id: saved_citation_digest(source) for source in sources},
                )
                with database.connect() as connection:
                    connection.execute(
                        "INSERT INTO reviewed_answer_claims VALUES(?, ?)",
                        (message.message_id, claim_record.model_dump_json()),
                    )
            return message

    reviewed = saved_answer("reviewed", question, reviewed=True)
    legacy = saved_answer("legacy", legacy_question, reviewed=False)
    history_before = tuple(database.get_message(m.message_id).model_dump_json() for m in (reviewed, legacy))
    port = _available_port()
    base_url = f"http://127.0.0.1:{port}"

    def start_preview(application):
        server = uvicorn.Server(uvicorn.Config(application, host="127.0.0.1", port=port, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        return server, thread

    def stop_preview(server, thread):
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()

    server, thread = start_preview(app)

    def restart_preview(page, *, enabled, rollback=False):
        nonlocal server, thread
        page.goto("about:blank")
        stop_preview(server, thread)
        server, thread = start_preview(create_app(
            root, project_selection_enabled=enabled, rollback_unified_chat=rollback, run_workers=False,
        ))
        page.goto(base_url)

    versions_after_save = None
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1380, "height": 980})
            requests = []
            errors = []
            page.on("request", lambda request: requests.append((request.method, request.url)))
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(base_url)
            wiki_tab = page.get_by_role("tab", name="Wiki", exact=True)
            topics_tab = page.get_by_role("tab", name="Topics", exact=True)
            chat_tab = page.get_by_role("tab", name="Chat", exact=True)
            active = page.get_by_role("button", name="Active topic", exact=True)
            selected = page.get_by_role("button", name="Selected topics", exact=True)
            panel = page.get_by_role("region", name="Selected topics Wiki")
            page.evaluate("""() => {
                const createGraph = window.cytoscape;
                window.cytoscape = options => {
                    const graph = createGraph(options);
                    if (options.container.id === "selected-wiki-graph") window.selectedWikiFixture = graph;
                    return graph;
                };
            }""")

            def topic_positions():
                return page.evaluate("""() => window.selectedWikiFixture.nodes(":child").map(node => {
                    const centre = node.parent().position();
                    const {x, y} = node.position();
                    return [node.id(), x - centre.x, y - centre.y];
                })""")

            wiki_tab.click()
            expect(active).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#wiki-graph canvas").first).to_be_visible()
            active_graph = page.request.get(f"{base_url}/api/v1/wiki/graph").json()
            unsaved_work = page.request.get(f"{base_url}/api/v1/topics").json()["unsaved_work"]
            assert active_graph["generation_id"] == wiki_generation and unsaved_work
            selected.click()
            expect(panel).to_contain_text("Tick topics on the Topics page")
            panel.get_by_role("button", name="Go to Topics").click()
            expect(topics_tab).to_be_focused()
            page.locator("#documents-tab").click()
            catalogue = page.get_by_role("region", name="Documents in saved topics")
            energy_documents = catalogue.locator("details").filter(has_text="Energy (1)")
            expect(catalogue.get_by_text("source.pdf", exact=True)).to_have_count(0)
            energy_documents.locator("summary").click()
            expect(energy_documents.get_by_text("source.pdf", exact=True)).to_be_visible()
            topics_tab.click()
            energy_box = page.get_by_role("checkbox", name="Energy", exact=True)
            policy_box = page.get_by_role("checkbox", name="Policy", exact=True)
            energy_box.check()
            policy_box.check()

            page.locator("#documents-tab").click()
            saved_documents = page.locator("#selected-topic-documents")
            expect(saved_documents.get_by_role("heading", name="Energy (1)")).to_be_visible()
            expect(saved_documents.get_by_role("heading", name="Policy (1)")).to_be_visible()
            expect(saved_documents.get_by_text("source.pdf", exact=True)).to_have_count(2)
            expect(saved_documents.locator("[data-action='remove-document']")).to_have_count(0)
            topics_tab.click()
            policy_box.uncheck()
            page.locator("#documents-tab").click()
            expect(saved_documents.get_by_text("source.pdf", exact=True)).to_have_count(1)
            expect(saved_documents.get_by_role("heading", name="Policy (1)")).to_have_count(0)
            topics_tab.click()
            policy_box.check()

            wiki_tab.click()
            expect(selected).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#selected-wiki-graph canvas").first).to_be_visible()
            expect(panel.get_by_role("button", name=question, exact=True)).to_be_visible()
            overview_choices = page.locator("#selected-wiki-node option")
            expect(overview_choices.filter(has_text="Topic · Energy")).to_have_count(1)
            expect(overview_choices.filter(has_text="Topic · Policy")).to_have_count(1)
            selected_graph = page.locator("#selected-wiki-graph")
            selected_layout = panel.get_by_role("group", name="Layout", exact=True)
            expect(selected_layout.get_by_role("radio", name="Rings", exact=True)).to_be_checked()
            expect(selected_graph).to_have_attribute("data-layout-mode", "rings")
            ring_positions = topic_positions()
            assert ring_positions
            selected_layout.get_by_role("radio", name="Clouds", exact=True).check()
            expect(selected_graph).to_have_attribute("data-layout-mode", "clouds")
            cloud_positions = topic_positions()
            assert cloud_positions != ring_positions
            selected_layout.get_by_role("radio", name="Semantic constellations", exact=True).check()
            expect(selected_graph).to_have_attribute("data-layout-mode", "semantic")
            expect(selected_graph).to_have_attribute("data-semantic-layout-source", "topology-fallback")
            assert topic_positions() not in (ring_positions, cloud_positions)
            expect(overview_choices.filter(has_text="Topic · Energy")).to_have_count(1)
            expect(overview_choices.filter(has_text="Topic · Policy")).to_have_count(1)
            selected_layout.get_by_role("radio", name="Rings", exact=True).check()
            page.screenshot(path=tmp_path / "selected-wiki-overview.png")

            def shown_nodes():
                return page.evaluate("""() => window.selectedWikiFixture.nodes(":child:visible").map(
                    node => [node.id(), node.parent().data("label"), node.data("nodeType")]
                )""")

            complete = shown_nodes()
            expected = {node for node, _, _ in complete}
            assert len(expected) == len(complete) == len(ring_positions)
            for title in ("Energy", "Policy"):
                assert {kind for _, parent, kind in complete if parent == title} == {
                    "entry", "revision", "claim", "source_leaf",
                }
            panel.locator("[data-wiki-topic]").filter(has_text="Energy").click()
            expect(panel.locator("#selected-wiki-details h3").first).to_have_text("Topic")
            search = panel.get_by_label("Find a node")
            search.fill("claim policy")
            # "Policy" also occurs in the text of some Energy claims.
            chosen = next(node for node, parent, kind in complete if parent == "Policy" and kind == "claim")
            panel.locator("#selected-wiki-node").select_option(chosen)
            expect(panel.locator("#selected-wiki-details h3").first).to_have_text("Claim · Policy")
            panel.locator("[data-wiki-linked]").filter(has_text="Source ·").first.click()
            expect(panel.locator("#selected-wiki-details h3").first).to_have_text("Source · Policy")
            expect(search).to_have_value("")
            search.fill("no-such-node")
            expect(page.locator("#selected-wiki-node")).to_be_disabled()
            search.clear()
            panel.get_by_role("button", name="Fit graph").click()

            # Force the same saved data across two pages. A shared source in
            # two Topics must retain two distinct, selectable identities.
            active.click()
            with monkeypatch.context() as limits:
                limits.setattr(selected_wiki, "MAX_GRAPH_NODES", 3 + len(complete) // 2)
                selected.click()
                expect(page.locator("#selected-wiki-page")).to_have_text("Page 1")
                expect(panel.get_by_role("button", name="Next page")).to_be_visible()
                first = {node for node, _, _ in shown_nodes()}
                assert first and first < expected
                panel.get_by_role("button", name="Next page").click()
                expect(page.locator("#selected-wiki-page")).to_have_text("Page 2")
                assert first | {node for node, _, _ in shown_nodes()} == expected
                expect(panel.get_by_role("button", name="Next page")).to_be_disabled()
                panel.get_by_role("button", name="Previous page").click()
                expect(page.locator("#selected-wiki-page")).to_have_text("Page 1")
                assert {node for node, _, _ in shown_nodes()} == first
            active.click()
            expect(panel).not_to_be_visible()
            expect(page.locator("#wiki-graph canvas").first).to_be_visible()

            # A selected response that arrives after switching to the active
            # Wiki must leave the active graph and focus alone.
            page.evaluate("""() => {
                const fetchOriginal = window.fetch;
                window.fetch = (url, options) => String(url).includes("/wiki/selected-graph?")
                    ? fetchOriginal(url, {...options, signal: undefined})
                    : fetchOriginal(url, options);
            }""")
            held = []
            page.route("**/api/v1/wiki/selected-graph?*", lambda route: held.append(route))
            selected.click()
            expect(panel.get_by_role("status")).to_contain_text("Loading selected topics")
            for _ in range(40):
                if held:
                    break
                page.wait_for_timeout(25)
            assert len(held) == 1
            active.click()
            with page.expect_response(lambda response: "/wiki/selected-graph?" in response.url):
                held.pop().continue_()
            page.unroute("**/api/v1/wiki/selected-graph?*")
            expect(active).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#wiki-graph canvas").first).to_be_visible()
            expect(panel).not_to_be_visible()

            selected.click()
            panel.get_by_role("button", name=question, exact=True).click()
            expect(panel.get_by_role("heading", name=question)).to_be_focused()
            node_picker = panel.get_by_label("Graph nodes")
            node_picker.focus()
            node_picker.select_option(label=f"Claim · {claim_text}")
            expect(panel.get_by_role("heading", name="Sources for this claim")).to_be_focused()
            selected_layout.get_by_role("radio", name="Clouds", exact=True).check()
            expect(selected_graph).to_have_attribute("data-layout-mode", "clouds")
            expect(panel.get_by_role("heading", name="Sources for this claim")).to_be_visible()
            source_panels = panel.locator("details.selected-wiki-source")
            expect(source_panels).to_have_count(2)
            for source_panel, citation in zip(source_panels.all(), sources, strict=True):
                project = citation.saved_project
                assert project is not None
                if source_panel.get_attribute("open") is None:
                    source_panel.locator("summary").focus()
                    source_panel.locator("summary").press("Enter")
                expect(source_panel.locator("summary")).to_have_text(
                    f"{project.title} · source.pdf · Page {citation.page_index + 1}"
                )
                expect(source_panel.locator("code")).to_have_text(project.version_id)
                expect(source_panel.locator("blockquote")).to_have_text(citation.excerpt)
            page.screenshot(path=tmp_path / "selected-wiki-claims.png")
            panel.get_by_role("button", name=other_claim, exact=True).click()
            expect(source_panels).to_have_count(1)

            # The Chat link opens the original scope even after the checkboxes change.
            topics_tab.click()
            expect(energy_box).to_be_checked()
            policy_box.uncheck()
            chat_tab.click()
            page.get_by_role("button", name=f"Open chat: {legacy_question}").click()
            expect(page.locator("#chat-history")).to_contain_text(legacy_question)
            legacy_article = page.locator(f'article[data-message-id="{legacy.message_id}"]')
            marker = legacy_article.get_by_role("link", name="Go to reference 1", exact=True)
            expect(marker).to_have_text("1")
            expect(legacy_article.locator(".answer-reference-unit")).to_have_text(f"{claim_text} [1]")
            marker.click()
            reference = legacy_article.locator(".answer-reference")
            expect(reference).to_be_visible()
            expect(reference).to_contain_text(energy.version_id)
            expect(reference).to_contain_text(sources[0].excerpt)
            expect(page.get_by_role("button", name="View in Wiki")).to_have_count(0)
            page.get_by_role("button", name=f"Open chat: {question}").click()
            page.get_by_role("button", name="View in Wiki").click()
            expect(panel.get_by_role("button", name=claim_text, exact=True)).to_be_visible()
            overview_button = panel.get_by_role("button", name="Back to selected topics")
            overview_button.click()
            expect(panel.get_by_text("No reviewed answers to show for this selection.")).to_be_visible()
            expect(panel.get_by_label("Graph nodes").locator("option").filter(has_text="Topic · Policy")).to_have_count(0)

            # Removing a fixture's old corpus leaves the historical source named,
            # with its exact original version and no substitute excerpt.
            saved_snapshot = (policy_package / "body" /
                              store._snapshot_path(snapshot.generation.generation_id).relative_to(store.root))
            held_snapshot = tmp_path / "original-policy-snapshot.json"
            saved_snapshot.rename(held_snapshot)
            chat_tab.click()
            page.get_by_role("button", name="View in Wiki").click()
            panel.get_by_role("button", name=claim_text, exact=True).click()
            unavailable = source_panels.filter(has_text="Policy ·")
            unavailable.locator("summary").click()
            expect(unavailable).to_contain_text("This passage is unavailable in the original saved version.")
            expect(unavailable.locator("code")).to_have_text(policy.version_id)
            expect(unavailable.locator("blockquote")).to_have_count(0)
            held_snapshot.rename(saved_snapshot)

            newer_store = DocumentLibraryStore(tmp_path / "policy-next-source")
            newer_library = DocumentLibraryApplication(
                newer_store, reconstructor=_FixtureReconstructor(), now=_Clock(),
            )
            newer_library.initialize()
            newer_source = newer_store.inbox / "policy-v2.pdf"
            newer_source.write_bytes(SOURCE.read_bytes() + b"\n% distinct later edition\n")
            assert newer_library.process_document(newer_source, run_id="selected-wiki-browser:new-save").ingested_count == 1
            newer_snapshot = newer_store.active_snapshot()
            assert newer_snapshot is not None
            assert newer_snapshot.generation.generation_id != policy.corpus_generation_id
            newer = make_knowledge_body_manifest(
                body_id=policy.project_id, version_id=new_body_version_id(),
                source_working_instance_id=new_body_instance_id(), display_name=policy.title,
                created_at="2026-11-18T10:04:00Z", lineage=KnowledgeBodyLineage(parent_version_id=policy.version_id),
                closure=build_active_body_closure(newer_store.root),
                corpus_generation_id=newer_snapshot.generation.generation_id, wiki_generation_id=None,
                question_graph_generation_id=None, document_count=1, wiki_entry_count=0,
            )
            newer_package = runtime.knowledge_bodies.publish_package(
                source_body_root=newer_store.root, manifest=newer,
            )
            database.project_knowledge_body_package(
                package_path=newer_package, manifest=newer, projected_at=newer.created_at,
            )
            versions_after_save = database.list_knowledge_body_version_projections()

            def open_saved_chat(name):
                chat_tab.click()
                page.get_by_role("button", name=f"Open chat: {name}").click()
                expect(page.locator("#chat-history")).to_contain_text(name)

            def open_original_answer():
                page.get_by_role("button", name="View in Wiki").click()
                panel.get_by_role("button", name=claim_text, exact=True).click()
                old_policy = source_panels.filter(has_text="Policy ·")
                expect(old_policy.locator("summary")).to_contain_text("source.pdf")
                old_policy.locator("summary").click()
                expect(old_policy.locator("code")).to_have_text(policy.version_id)
                expect(old_policy.locator("blockquote")).to_have_text(sources[1].excerpt)
                expect(panel).not_to_contain_text("policy-v2.pdf")

            def check_working_wiki():
                wiki_tab.click()
                expect(page.locator("#wiki-graph canvas").first).to_be_visible()
                assert page.request.get(f"{base_url}/api/v1/wiki/graph").json() == active_graph
                assert page.request.get(f"{base_url}/api/v1/topics").json()["unsaved_work"] == unsaved_work

            topics_tab.click()
            policy_box.check()
            wiki_tab.click()
            with page.expect_response(lambda response: "/wiki/selected-graph?" in response.url) as refreshed:
                overview_button.click()
            overview = refreshed.value.json()
            current_policy = next(item for item in overview["topics"] if item["project"]["title"] == "Policy")
            assert current_policy["project"]["version_id"] == newer.version_id
            open_saved_chat(question)
            open_original_answer()

            restart_preview(page, enabled=True)
            check_working_wiki()
            topics_tab.click()
            expect(policy_box).to_be_checked()
            energy_box.check()
            policy_box.uncheck()
            open_saved_chat(question)
            open_original_answer()

            restart_preview(page, enabled=False)
            check_working_wiki()
            expect(selected).to_be_hidden()
            assert page.request.get(
                f"{base_url}/api/v1/wiki/selected-graph", params={"project_ids": energy.project_id},
            ).status == 409
            assert page.request.get(f"{base_url}/api/v1/wiki/selected-answers/{reviewed.message_id}").status == 409
            open_saved_chat(question)
            expect(page.get_by_role("button", name="View in Wiki")).to_have_count(0)
            expect(page.locator("#chat-history")).to_contain_text(claim_text)
            old_chat = page.request.get(f"{base_url}/api/v1/chat/messages/{reviewed.message_id}").json()
            assert old_chat["project_scope"] == reviewed.project_scope.model_dump(mode="json")
            assert old_chat["citations"] == [citation.model_dump(mode="json") for citation in sources]
            open_saved_chat(legacy_question)
            expect(page.get_by_role("button", name="View in Wiki")).to_have_count(0)
            assert database.list_knowledge_body_version_projections() == versions_after_save

            restart_preview(page, enabled=True, rollback=True)
            check_working_wiki()
            expect(selected).to_be_visible()
            topics_tab.click()
            expect(energy_box).to_be_visible()
            expect(page.get_by_role("button", name="Ask selected topics")).to_be_hidden()
            open_saved_chat(question)
            expect(page.locator("#chat-effort option[value=thorough]")).to_have_attribute("disabled", "")
            open_original_answer()
            open_saved_chat(legacy_question)
            expect(page.get_by_role("button", name="View in Wiki")).to_have_count(0)

            restart_preview(page, enabled=True)
            check_working_wiki()
            open_saved_chat(question)
            open_original_answer()

            assert not errors, errors
            assert not [(method, url) for method, url in requests if method in {"POST", "PUT", "DELETE"}]
            browser.close()
    finally:
        stop_preview(server, thread)
    assert versions_after_save is not None
    assert database.list_knowledge_body_version_projections() == versions_after_save
    assert runtime.knowledge_bodies.active_pointer_path.read_bytes() == active_id
    assert tuple(database.get_message(m.message_id).model_dump_json() for m in (reviewed, legacy)) == history_before


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_wiki_graph_loads_only_on_first_wiki_visit(
    tmp_path: Path,
) -> None:
    root = tmp_path / "lazy-wiki-browser"
    app = create_app(root, run_workers=False)
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            graph_requests: list[str] = []
            page.on(
                "request",
                lambda request: (
                    graph_requests.append(request.url)
                    if "/api/v1/wiki/graph" in request.url
                    else None
                ),
            )
            page.route(
                "**/api/v1/wiki/graph*",
                lambda route: route.fulfill(
                    status=200,
                    json={
                        "generation_id": "wiki-generation:lazy-browser",
                        "nodes": [],
                        "edges": [],
                        "truncated": False,
                    },
                ),
            )
            page.route(
                "**/api/v1/wiki/entries*",
                lambda route: route.fulfill(
                    status=200,
                    json={
                        "generation_id": "wiki-generation:lazy-browser",
                        "items": [],
                        "next_cursor": None,
                    },
                ),
            )

            page.goto(f"http://127.0.0.1:{port}")
            page.wait_for_timeout(300)
            assert graph_requests == []

            page.get_by_role("tab", name="Wiki", exact=True).click()
            page.wait_for_function("() => Boolean(window.__ragiWikiGraph)")
            expect(page.get_by_role("button", name="Selected topics", exact=True)).to_be_hidden()
            assert len(graph_requests) == 1

            page.get_by_role("tab", name="Documents", exact=True).click()
            page.get_by_role("tab", name="Wiki", exact=True).click()
            page.wait_for_timeout(100)
            assert len(graph_requests) == 1

            page.get_by_role("tab", name="Documents", exact=True).click()
            page.reload()
            page.wait_for_timeout(300)
            assert len(graph_requests) == 1
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_wiki_graph_renders_before_slow_state_and_entry_freshness(
    tmp_path: Path,
) -> None:
    state_started = threading.Event()
    state_release = threading.Event()
    entries_started = threading.Event()
    entries_release = threading.Event()
    semantic_started = threading.Event()
    semantic_release = threading.Event()

    class SlowSecondaryWikiReader:
        def graph(self, **kwargs: object) -> WikiGraphView:
            if kwargs.get("include_semantic_positions"):
                semantic_started.set()
                assert semantic_release.wait(timeout=5)
            return WikiGraphView(
                generation_id="wiki-generation:prompt-graph",
                nodes=(
                    GraphNode(
                        node_id="revision:prompt-graph",
                        node_type="revision",
                        label="Why should the graph appear promptly?",
                        entry_ids=("entry:prompt-graph",),
                    ),
                ),
                edges=(),
            )

        def entries(self, **_kwargs: object) -> WikiEntryPage:
            entries_started.set()
            assert entries_release.wait(timeout=5)
            return WikiEntryPage(
                generation_id="wiki-generation:prompt-graph",
                items=(),
            )

    root = tmp_path / "prompt-wiki-browser"
    _bootstrap_current_body(root)
    app = create_app(
        root,
        wiki_reader=SlowSecondaryWikiReader(),  # type: ignore[arg-type]
        run_workers=False,
    )

    def slow_wiki_state() -> WikiStateBundle:
        state_started.set()
        assert state_release.wait(timeout=5)
        return WikiStateBundle(
            wiki_entry_count=1,
            byte_size=0,
            wiki_generation_id="wiki-generation:prompt-graph",
            question_graph_generation_id="question-graph-generation:prompt-graph",
            inventory_digest="sha256:" + "1" * 64,
        )

    app.state.knowledge_body_lifecycle.inspect_wiki_bundle = slow_wiki_state
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Wiki", exact=True).click()

            try:
                page.wait_for_function("() => Boolean(window.__ragiWikiGraph)", timeout=1_000)
            except Exception as exc:
                raise AssertionError(
                    "graph did not render promptly; "
                    f"status={page.locator('#wiki-status').inner_text()!r}, "
                    f"state_started={state_started.is_set()}, "
                    f"entries_started={entries_started.is_set()}"
                ) from exc
            for _ in range(20):
                if state_started.is_set() and entries_started.is_set():
                    break
                page.wait_for_timeout(25)
            assert state_started.is_set()
            assert entries_started.is_set()
            expect(page.locator("#wiki-graph")).to_have_attribute("aria-busy", "false")
            expect(page.locator("#wiki-entry-list")).to_have_attribute("aria-busy", "true")
            page.get_by_role("radio", name="Semantic constellations", exact=True).check()
            expect(page.locator("#wiki-graph")).to_have_attribute(
                "data-layout-mode", "semantic", timeout=1_000
            )
            expect(page.locator("#wiki-graph")).to_have_attribute(
                "data-semantic-layout-source", "topology-fallback"
            )
            assert semantic_started.wait(timeout=1), "semantic enrichment was not requested"

            state_release.set()
            entries_release.set()
            semantic_release.set()
            expect(page.locator("#wiki-entry-list")).to_have_attribute("aria-busy", "false")
            browser.close()
    finally:
        state_release.set()
        entries_release.set()
        semantic_release.set()
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_topics_show_existing_save_progress_after_reload(tmp_path: Path) -> None:
    root = tmp_path / "topic-save-progress-browser"
    _bootstrap_current_body(root)
    app = create_app(root, run_workers=False)
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 900, "height": 760})
            phase = {"stage": "validating", "status": "running"}
            started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 65))
            page.route(
                "**/api/v1/knowledge-bodies/transactions",
                lambda route: route.fulfill(
                    status=200,
                    json=[
                        {
                            "operation": "save",
                            "stage": phase["stage"],
                            "started_at": started_at,
                            "status": phase["status"],
                            "file_count": 30_000 if phase["stage"] == "copying" else 0,
                            "completed_file_count": 24_000 if phase["stage"] == "copying" else 0,
                            "byte_count": 500_000_000 if phase["stage"] == "copying" else 0,
                            "completed_byte_count": 250_000_000 if phase["stage"] == "copying" else 0,
                        }
                    ],
                ),
            )
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Topics", exact=True).click()

            progress = page.locator("[data-topic-operation-progress]")
            expect(progress).to_be_visible()
            expect(progress).to_contain_text("Saving topic")
            expect(progress).to_contain_text("Checking the topic files")
            expect(progress).to_contain_text("Elapsed 1m")
            expect(progress).not_to_contain_text("0%")
            assert progress.locator("progress").get_attribute("value") is None
            page.screenshot(path=str(tmp_path / "topic-save-checking.png"))
            phase["stage"] = "copying"
            page.reload()
            expect(progress).to_contain_text("Copying topic files")
            expect(progress).to_contain_text("50%")
            expect(progress).to_contain_text("24,000 of 30,000 files")
            expect(progress.locator("progress")).to_have_attribute("value", "250000000")
            page.screenshot(path=str(tmp_path / "topic-save-copying.png"))
            expect(page.get_by_role("button", name="Save as topic")).to_be_disabled()
            phase.update(stage="completed", status="completed")
            page.reload()
            expect(progress).to_be_hidden()
            expect(page.get_by_role("button", name="Save as topic")).to_be_enabled()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_topics_show_existing_load_progress_after_reload(tmp_path: Path) -> None:
    root = tmp_path / "topic-load-progress-browser"
    _bootstrap_current_body(root)
    app = create_app(root, run_workers=False)
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 900, "height": 760})
            page.route(
                "**/api/v1/knowledge-bodies/transactions",
                lambda route: route.fulfill(
                    status=200,
                    json=[
                        {
                            "operation": "load",
                            "stage": "switching",
                            "status": "running",
                            "file_count": 30_894,
                            "completed_file_count": 30_894,
                            "byte_count": 491_832_207,
                            "completed_byte_count": 491_832_207,
                        }
                    ],
                ),
            )
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Topics", exact=True).click()

            progress = page.locator("[data-topic-operation-progress]")
            expect(progress).to_be_visible()
            expect(progress).to_contain_text("Loading topic")
            assert page.locator(".topic-card [data-topic-operation-progress]").count() == 0
            expect(progress).to_contain_text("Finalizing the topic switch")
            expect(progress).to_contain_text("30,894 of 30,894 files")
            expect(progress).not_to_contain_text("100%")
            assert progress.locator("progress").get_attribute("value") is None
            expect(page.get_by_role("button", name="Save as topic")).to_be_disabled()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
@pytest.mark.usefixtures("synthetic_pdf_reconstruction")
def test_agriculture_load_progress_stays_off_climate_topic(tmp_path: Path) -> None:
    root = tmp_path / "saved-topic-switch-progress"
    climate = "Climate Change Mitigation"
    agriculture = "Agriculture"
    _bootstrap_current_body(root)
    app = create_app(root, run_workers=False)
    runtime = app.state.runtime
    pointer = runtime.knowledge_bodies.read_active_pointer()
    assert pointer is not None
    saved_climate = app.state.knowledge_body_lifecycle.save(
        KnowledgeBodyLifecycleCommand(
            idempotency_key="browser-switch-progress:save-climate",
            expected_pointer_digest=pointer.pointer_digest,
            expected_body_id=pointer.body_id,
            expected_working_instance_id=pointer.working_instance_id,
        ),
        display_name=climate,
        updated_at="2026-08-17T16:00:01Z",
    ).saved_version
    assert saved_climate is not None

    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    agriculture_id = "knowledge-body:" + "b" * 32
    agriculture_version = "knowledge-body-version:" + "d" * 32
    switch_started = False
    switch_completed = False

    def topics(route: Route) -> None:
        counts = {"document_count": 1, "wiki_entry_count": 0, "byte_size": 100}
        cards = []
        for title, body_id, version_id, is_active in (
            (climate, saved_climate.body_id, saved_climate.version_id, not switch_completed),
            (agriculture, agriculture_id, agriculture_version, switch_completed),
        ):
            cards.append({
                "title": title,
                "body_id": body_id,
                "selected_version_id": version_id,
                "saved_at": "2026-08-17T16:00:00Z",
                "is_active": is_active,
                "is_modified": False,
                "active_version_id": version_id if is_active else None,
                "counts": counts,
                "current_counts": counts if is_active else None,
                "saved_version_count": 1,
            })
        route.fulfill(json={
            "schema_version": "ragi-topic-library.v1",
            "unsaved_work": None,
            "project_selection_enabled": True,
            "cards": cards,
        })

    def transactions(route: Route) -> None:
        progress = [{
            "operation": "load",
            "stage": "switching",
            "status": "running",
            "file_count": 4,
            "completed_file_count": 4,
            "byte_count": 256,
            "completed_byte_count": 256,
            "cancellable": False,
        }] if switch_started and not switch_completed else []
        route.fulfill(json=progress)

    def hold_load(_route: Route) -> None:
        nonlocal switch_started
        # Keep the request pending. Transaction status persists across navigation.
        switch_started = True

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.route("**/api/v1/topics", topics)
            page.route("**/api/v1/knowledge-bodies/transactions", transactions)
            load_path = "**/api/v1/knowledge-bodies/load"
            page.route(load_path, hold_load)
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Topics", exact=True).click()

            climate_card = page.locator(".topic-card").filter(
                has=page.get_by_role("heading", name=climate, exact=True)
            )
            agriculture_card = page.locator(".topic-card").filter(
                has=page.get_by_role("heading", name=agriculture, exact=True)
            )
            climate_active = climate_card.get_by_role("button", name="End modifications", exact=True)
            expect(climate_active).to_be_visible()
            with page.expect_request(load_path, timeout=5000) as load_request:
                agriculture_card.get_by_role("button", name="Modify topic", exact=True).click()
            payload = load_request.value.post_data_json
            assert payload["body_id"] == agriculture_id
            assert payload["version_id"] == agriculture_version

            progress = page.locator("[data-topic-operation-progress]")
            card_progress = page.locator(".topic-card [data-topic-operation-progress]")
            expect(page.locator("#topics-status")).to_have_text("Loading Agriculture…")
            expect(progress).to_be_visible()
            expect(card_progress).to_have_count(0)

            page.reload()
            expect(climate_active).to_be_visible()
            expect(progress).to_contain_text("Finalizing the topic switch")
            expect(progress).to_contain_text("4 of 4 files")
            expect(card_progress).to_have_count(0)

            switch_completed = True
            page.reload()
            expect(agriculture_card.get_by_role("button", name="End modifications", exact=True)).to_be_visible()
            expect(climate_card.get_by_role("button", name="Modify topic", exact=True)).to_be_enabled()
            expect(progress).to_be_hidden()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_documents_queue_shows_page_progress_failure_and_cleanup(
    tmp_path: Path,
) -> None:
    root = tmp_path / "document-progress-browser"
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "document-progress-trash"),
        run_workers=False,
    )
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    queue_items = [
        {
            "job": {
                "job_id": "job:ingestion:browser-progress",
                "kind": "ingestion",
                "state": "running",
                "attempt_count": 1,
            },
            "upload": {
                "upload_id": "upload:browser-progress",
                "original_name": "four-pages.pdf",
                "byte_size": 4096,
            },
            "acknowledged": False,
            "reason": None,
            "progress": {
                "stage": "reading_pages",
                "status": "running",
                "completed_units": 2,
                "total_units": 4,
                "unit": "pages",
                "percent": 45,
                "attempt_number": 1,
            },
        }
    ]
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 390, "height": 844})
            page.route(
                "**/api/v1/ingestion-queue",
                lambda route: route.fulfill(status=200, json=copy.deepcopy(queue_items)),
            )
            page.goto(f"http://127.0.0.1:{port}")

            progress = page.locator("#queue .document-preparation-progress")
            expect(progress).to_contain_text("Reading pages · 45% · 2 of 4 pages")
            expect(progress.locator("progress")).to_have_attribute("value", "45")

            queue_items[0]["job"]["state"] = "retryable_failure"
            queue_items[0]["reason"] = "The local worker can retry this document."
            queue_items[0].pop("progress")
            page.reload()
            expect(page.get_by_role("button", name="Retry")).to_be_visible()
            expect(page.locator("#queue")).to_contain_text("can retry this document")

            queue_items.clear()
            page.reload()
            expect(page.locator("#queue")).to_contain_text("No active processing jobs.")
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_pr_smoke
@pytest.mark.super_rag_ragi_browser
def test_documents_browser_bounds_parallel_uploads(tmp_path: Path) -> None:
    root = tmp_path / "bounded-upload-library"
    _bootstrap_current_body(root)
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "bounded-upload-trash"),
        run_workers=False,
    )
    active_uploads = 0
    max_active_uploads = 0
    observed_uploads = 0
    summary_requests = 0

    @app.middleware("http")
    async def observe_upload_concurrency(request, call_next):
        nonlocal active_uploads, max_active_uploads, observed_uploads, summary_requests
        if request.url.path == "/api/v1/repository/summary":
            summary_requests += 1
            await asyncio.sleep(0.05)
            return await call_next(request)
        if request.url.path != "/api/v1/uploads":
            return await call_next(request)
        active_uploads += 1
        observed_uploads += 1
        max_active_uploads = max(max_active_uploads, active_uploads)
        try:
            await asyncio.sleep(0.1)
            return await call_next(request)
        finally:
            active_uploads -= 1

    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    uploads: list[str] = []
    for index in range(12):
        upload = tmp_path / f"parallel-{index:02d}.pdf"
        upload.write_bytes(SOURCE.read_bytes() + f"\n% parallel upload {index}\n".encode())
        uploads.append(str(upload))

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}")
            page.wait_for_timeout(500)
            summary_requests = 0
            page.locator("#pdf-file").set_input_files(uploads)

            cards = page.locator(".upload-card")
            expect(cards).to_have_count(12)
            expect(cards.filter(has_text="Uploaded. RAGI will extract")).to_have_count(
                12,
                timeout=30_000,
            )
            assert observed_uploads == 12
            assert max_active_uploads <= 2
            page.wait_for_timeout(500)
            assert summary_requests <= 3
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_pr_smoke
@pytest.mark.super_rag_ragi_browser
def test_answer_limitations_are_visible_in_chat_and_wiki(tmp_path: Path) -> None:
    from super_rag.ragi.contracts import (
        ChatProjectScope,
        ProjectSearchOutcome,
        ProjectSearchStatus,
        SavedProjectVersion,
    )

    root = tmp_path / "visible-answer-limitations"
    _bootstrap_current_body(root)
    limitation = "The available evidence does not quantify the synthetic comparison."
    processing_note = "The draft limit was reached; retained <supported> content."
    now = "2026-08-17T16:00:00Z"
    message_id = "message:visible-answer-limitations"
    job = JobRecord(
        job_id="job:chat:visible-answer-limitations",
        kind=JobKind.chat,
        state=JobState.completed,
        created_at=now,
        updated_at=now,
        attempt_count=1,
        message_id=message_id,
        chat_outcome=TerminalOutcomeKind.completed,
        result_id="run:visible-answer-limitations",
    )
    message = ChatMessageView(
        message_id=message_id,
        session_id="session:visible-answer-limitations",
        question="What can the evidence establish?",
        job=job,
        answer_text="The synthetic evidence supports a bounded answer.",
        evidence_ids=("evidence:visible-answer-limitations",),
        evidence_limitations=(limitation,),
        processing_notes=(processing_note, limitation, processing_note),
        created_at=now,
    )
    processing_only = message.model_copy(
        update={
            "message_id": "message:processing-only-note",
            "job": job.model_copy(
                update={"job_id": "job:chat:processing-only-note", "message_id": "message:processing-only-note"}
            ),
            "evidence_limitations": (),
            "processing_notes": (processing_note,),
        }
    )
    no_notes = message.model_copy(
        update={
            "message_id": "message:no-answer-notes",
            "job": job.model_copy(
                update={"job_id": "job:chat:no-answer-notes", "message_id": "message:no-answer-notes"}
            ),
            "evidence_limitations": (),
            "processing_notes": (),
        }
    )
    partial_message = message.model_copy(
        update={
            "message_id": "message:partial-answer-limitations",
            "job": job.model_copy(update={
                "job_id": "job:chat:partial-answer-limitations",
                "message_id": "message:partial-answer-limitations",
                "chat_outcome": TerminalOutcomeKind.partial_answer,
            }),
            "user_message": "The answer is partial.",
        }
    )
    passage = CitationView(
        evidence_id=message.evidence_ids[0],
        document_id="document:preview",
        document_name="Case notes.pdf",
        page_index=0,
        source_leaf_id="leaf:preview",
        content_digest="sha256:" + "0" * 64,
        excerpt="A different record gives the name <Brant>.",
    )
    no_notes = no_notes.model_copy(update={"citations": (passage,)})
    stop = "The draft did not pass its final check."
    stopped = message.model_copy(
        update={
            "message_id": "message:stopped",
            "job": job.model_copy(update={
                "job_id": "job:chat:stopped", "message_id": "message:stopped",
                "chat_outcome": TerminalOutcomeKind.processing_limited,
            }),
            "answer_text": None,
            "evidence_ids": (),
            "user_message": stop,
            "processing_notes": (stop, processing_note),
            "evidence_limitations": (),
        }
    )
    no_claim = stopped.model_copy(
        update={
            "message_id": "message:no-claim",
            "job": job.model_copy(update={
                "job_id": "job:chat:no-claim", "message_id": "message:no-claim",
                "chat_outcome": TerminalOutcomeKind.insufficient_evidence,
            }),
            "user_message": "No statement was linked to the request.",
            "citations": (passage,),
            "processing_notes": (),
        }
    )
    gaps = ("Field records: unavailable.", "The semantic index was unavailable.")
    def halted_with_gaps(suffix, summary, limits=gaps, evidence=()):
        identifier = f"message:halted-{suffix}"
        return stopped.model_copy(update={
            "message_id": identifier,
            "job": stopped.job.model_copy(update={
                "message_id": identifier, "job_id": f"job:chat:halted-{suffix}",
            }),
            "user_message": summary,
            "limitations": limits + evidence,
            "evidence_limitations": evidence,
        })

    project = SavedProjectVersion(
        project_id="knowledge-body:" + "a" * 32, title="Field records",
        version_id="knowledge-body-version:" + "b" * 32, manifest_digest="sha256:" + "c" * 64,
    )
    missing_record = halted_with_gaps("missing", f"{no_claim.user_message} {gaps[0]}", gaps[:1])
    missing_record = missing_record.model_copy(update={
        "job": missing_record.job.model_copy(update={"chat_outcome": TerminalOutcomeKind.insufficient_evidence}),
        "project_scope": ChatProjectScope(projects=(project,), explicit_selection=True),
        "project_searches": (ProjectSearchStatus(
            project_id=project.project_id, outcome=ProjectSearchOutcome.unavailable,
            search_count=0, admitted_evidence_count=0, cited_evidence_count=0,
        ),),
        "processing_notes": (),
    })
    combined = halted_with_gaps("combined", " ".join((stop, *gaps)))
    single_gap = halted_with_gaps("single", f"{stop} {gaps[0]}", gaps[:1])
    distinct = halted_with_gaps("distinct", " ".join((stop, *gaps)), evidence=(limitation,))
    similar = halted_with_gaps("similar", " ".join((stop, *gaps, "Try again later.")))
    same_qualification = halted_with_gaps("qualification", stop, (), (stop,))
    session = ChatSessionView(
        session_id=message.session_id,
        created_at=now,
        updated_at=now,
        messages=(
            message, processing_only, no_notes, partial_message, stopped, no_claim,
            combined, single_gap, distinct, similar, same_qualification, missing_record,
        ),
    )
    entry_summary = WikiEntrySummary(
        entry_id="wiki-entry:visible-answer-limitations",
        revision_id="wiki-revision:visible-answer-limitations",
        title="Visible evidence limitations",
        verified_at=now,
        expires_at="2027-08-17T16:00:00Z",
        source_revalidation="current",
    )
    entry_view = WikiEntryView(
        entry_id=entry_summary.entry_id,
        revision_id=entry_summary.revision_id,
        title=entry_summary.title,
        answer_text=message.answer_text or "Synthetic answer",
        verified_at=entry_summary.verified_at,
        expires_at=entry_summary.expires_at,
        claim_ids=("claim:visible-answer-limitations",),
        source_leaf_ids=("source-leaf:visible-answer-limitations",),
        source_revalidation="current",
        limitations=(limitation,),
    )
    entry_page = WikiEntryPage(
        generation_id="wiki-generation:visible-answer-limitations",
        items=(entry_summary,),
    )
    app = create_app(root, run_workers=False)
    port = _available_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()

            page.add_init_script(
                f"localStorage.setItem('ragi.activeChatSession.v1', '{session.session_id}');"
            )

            def serve_wiki_entries(route) -> None:
                payload = (
                    entry_view.model_dump(mode="json")
                    if "/api/v1/wiki/entries/" in route.request.url
                    else entry_page.model_dump(mode="json")
                )
                route.fulfill(json=payload)

            page.route(
                "**/api/v1/chat/sessions/*",
                lambda route: route.fulfill(json=session.model_dump(mode="json")),
            )
            page.route(
                "**/api/v1/wiki/graph*",
                lambda route: route.fulfill(
                    json={
                        "generation_id": entry_page.generation_id,
                        "nodes": [],
                        "edges": [],
                        "truncated": False,
                    }
                ),
            )
            page.route("**/api/v1/wiki/entries*", serve_wiki_entries)
            page.route(
                "**/api/v1/wiki/entries/**",
                lambda route: route.fulfill(json=entry_view.model_dump(mode="json")),
            )
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Chat", exact=True).click()
            completed_chat = page.locator(
                f'#chat-history .chat-message[data-message-id="{message_id}"]'
            )
            completed_chat.wait_for(timeout=10_000)
            note = completed_chat.locator(".reference-evidence-note")
            expect(note).to_be_visible()
            expect(note).to_have_count(1)
            expect(note).to_have_text(f"Answer note: [{limitation} {processing_note}]")
            expect(note.locator("supported")).to_have_count(0)
            expect(completed_chat.locator(".answer-limitations, .processing-note")).to_have_count(0)
            processing_chat = page.locator(
                '.chat-message[data-message-id="message:processing-only-note"]'
            )
            expect(processing_chat.locator(".reference-evidence-note")).to_have_text(
                f"Answer note: [{processing_note}]"
            )
            expect(processing_chat.locator(".answer-limitations, .processing-note")).to_have_count(0)
            clean_chat = page.locator(
                '.chat-message[data-message-id="message:no-answer-notes"]'
            )
            expect(clean_chat.locator(".reference-evidence-note")).to_have_count(0)
            expect(clean_chat.locator(".sources > summary")).to_have_text("Sources (1 location)")
            halted = page.locator('.chat-message[data-message-id="message:stopped"]')
            expect(halted.locator(".chat-response > p").first).to_have_text(stop)
            expect(halted.locator(".reference-evidence-note")).to_have_text(
                f"Answer note: [{processing_note}]"
            )
            expect(halted.locator(".sources")).to_have_count(0)
            unavailable = page.locator('.chat-message[data-message-id="message:halted-missing"]')
            expect(unavailable.locator(".chat-response > p").first).to_have_text(missing_record.user_message)
            expect(unavailable.locator(".reference-evidence-note")).to_have_count(0, timeout=1200)
            for suffix, expected, extra in (
                ("combined", " ".join((stop, *gaps)), [processing_note]),
                ("single", f"{stop} {gaps[0]}", [processing_note]),
                ("distinct", " ".join((stop, *gaps)), [limitation, processing_note]),
                ("similar", " ".join((stop, *gaps, "Try again later.")), [*gaps, stop, processing_note]),
                ("qualification", stop, [stop, processing_note]),
            ):
                item = page.locator(f'.chat-message[data-message-id="message:halted-{suffix}"]')
                expect(item.locator(".chat-response > p").first).to_have_text(expected)
                assert item.locator(".reference-evidence-note").text_content() == (
                    f"Answer note: [{' '.join(extra)}]"
                )
            inspected = page.locator('.chat-message[data-message-id="message:no-claim"]')
            expect(inspected.locator(".sources > summary")).to_have_text(
                "Passages for inspection (1 location)"
            )
            inspected.locator(".sources > summary").click()
            expect(inspected.locator(".sources .guidance").first).to_contain_text(
                "These passages may refer to a different subject"
            )
            expect(inspected.locator(".sources")).to_contain_text("<Brant>")
            expect(inspected.locator(".sources brant")).to_have_count(0)
            expect(inspected.locator(".reference-marker")).to_have_count(0)
            page.set_viewport_size({"width": 390, "height": 844})
            expect(inspected.locator(".sources > summary")).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth") <= 390
            page.set_viewport_size({"width": 1280, "height": 900})
            partial_chat = page.locator('.chat-message[data-message-id="message:partial-answer-limitations"]')
            expect(partial_chat.locator(".chat-response > :first-child")).to_have_text(
                f"Answer note: [{limitation}]"
            )
            expect(partial_chat.locator(".reference-evidence-note").last).to_have_text(
                f"Answer note: [{processing_note}]"
            )
            page.get_by_role("tab", name="Wiki", exact=True).click()
            page.get_by_role("button", name="List", exact=True).click()
            entry = page.locator("#wiki-entry-list .entry-button").first
            entry.wait_for(timeout=10_000)
            entry.click()
            wiki_limitations = page.locator("#wiki-drawer .answer-limitations")
            expect(wiki_limitations).to_be_visible()
            expect(wiki_limitations).to_contain_text(
                "What the evidence could not establish"
            )
            expect(wiki_limitations).to_contain_text(limitation)
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_evidence_explorer_shows_early_exact_decision_before_planning(
    tmp_path: Path,
) -> None:
    root = tmp_path / "early-exact-answer-browser"
    _bootstrap_current_body(root)
    now = "2026-09-03T14:00:00Z"
    message_id = "message:early-exact-answer-browser"
    job_id = "job:chat:early-exact-answer-browser"
    job = JobRecord(
        job_id=job_id,
        kind=JobKind.chat,
        state=JobState.completed,
        created_at=now,
        updated_at=now,
        attempt_count=1,
        message_id=message_id,
        chat_outcome=TerminalOutcomeKind.completed,
        result_id="run:early-exact-answer-browser",
    )
    candidate_decision = ExactAnswerCandidateDecision.create(
        outcome=ExactAnswerCandidateOutcome.not_eligible,
        reason_code=ExactAnswerCandidateReason.answer_detail_changed,
        normalized_query_digest=f"sha256:{'1' * 64}",
        requested_answer_detail="expanded",
        logical_body_id="knowledge-body:legacy-development",
        compatibility_identity_digest=f"sha256:{'2' * 64}",
        inspected_revision_count=3,
    )
    message = ChatMessageView(
        message_id=message_id,
        session_id="session:early-exact-answer-browser",
        question="How should a changed-detail request proceed?",
        job=job,
        answer_text="It must create and review a new source-grounded answer.",
        evidence_ids=("evidence:early-exact-answer-browser",),
        exact_answer_candidate_decision=candidate_decision,
        requested_answer_detail=AnswerDetailPreference.expanded,
        effective_answer_detail=AnswerDetailPreference.expanded,
        created_at=now,
    )
    session = ChatSessionView(
        session_id=message.session_id,
        created_at=now,
        updated_at=now,
        messages=(message,),
    )
    event_specs = (
        (
            "understanding_question",
            "completed",
            "The question is bound to the active corpus and access scope.",
        ),
        (
            "checking_exact_answer",
            "started",
            "Checking for the same completed answer contract before planning.",
        ),
        (
            "checking_exact_answer",
            "completed",
            "The wording matches a prior answer, but the requested detail changed, so a new answer must be planned.",
        ),
        (
            "planning_requirements",
            "completed",
            "The answer plan is ready.",
        ),
        (
            "reviewing_answer_contract",
            "completed",
            "The reviewed answer plan is bound to this question.",
        ),
        (
            "checking_memory",
            "completed",
            "Current source evidence from prior work was considered.",
        ),
        (
            "providing_response",
            "completed",
            "The response is ready.",
        ),
    )
    events = tuple(
        JobEvent(
            event_id=index,
            job_id=job_id,
            event_type=f"chat_progress:{stage}:{status}",
            state=JobState.completed,
            occurred_at=now,
            safe_message=safe_message,
        )
        for index, (stage, status, safe_message) in enumerate(event_specs, start=1)
    )
    app = create_app(root, run_workers=False)
    port = _available_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1_280, "height": 900})

            page.add_init_script(
                f"localStorage.setItem('ragi.activeChatSession.v1', {json.dumps(session.session_id)});"
            )
            page.route(
                "**/api/v1/chat/sessions/*",
                lambda route: route.fulfill(json=session.model_dump(mode="json")),
            )
            page.route(
                "**/api/v1/jobs/*/events",
                lambda route: route.fulfill(
                    json={
                        "items": [item.model_dump(mode="json") for item in events],
                        "latest_event_id": events[-1].event_id,
                    }
                ),
            )
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Chat", exact=True).click()
            completed_chat = page.locator(
                '#chat-history .chat-message[data-state="completed"]'
            )
            completed_chat.wait_for(timeout=10_000)
            explorer = completed_chat.locator("details.evidence-explorer-summary")
            explorer.locator(":scope > summary").click()
            feed = completed_chat.locator(".progress-feed")
            expect(feed).to_contain_text("before planning", timeout=10_000)
            expect(feed).to_contain_text("requested detail changed")
            expect(completed_chat.locator(".evidence-working-context")).to_contain_text(
                "RAGI reviewed the answer scope. The details were not saved for this run."
            )
            node_positions = completed_chat.locator(".evidence-network svg").evaluate(
                """svg => Object.fromEntries(
                  ['understanding_question', 'checking_exact_answer', 'planning_requirements', 'checking_memory']
                    .map(id => [id, Number(svg.querySelector(`[data-progress-node="${id}"]`)
                      .getAttribute('transform').match(/translate\\(([-0-9.]+)/)[1])])
                )"""
            )
            assert node_positions["understanding_question"] < node_positions[
                "checking_exact_answer"
            ] < node_positions["planning_requirements"]
            top_row_labels = completed_chat.locator(".evidence-network svg").evaluate(
                """svg => [
                  'question',
                  'understanding_question',
                  'checking_exact_answer',
                  'planning_requirements',
                  'discovering_structure',
                  'reviewing_answer_contract'
                ].map(id => {
                  const text = svg.querySelector(`[data-progress-node="${id}"] text`);
                  const bounds = text.getBoundingClientRect();
                  return {
                    id,
                    lines: [...text.querySelectorAll('tspan')].map(line => line.textContent),
                    left: bounds.left,
                    right: bounds.right
                  };
                })"""
            )
            assert [item["lines"] for item in top_row_labels] == [
                ["Question"],
                ["Bind", "question"],
                ["Check exact", "answer"],
                ["Plan", "answer"],
                ["Find", "sections"],
                ["Review", "answer scope"],
            ]
            assert all(
                current["left"] > previous["right"]
                for previous, current in itertools.pairwise(top_row_labels)
            )
            assert "Check exact answer" in " ".join(
                completed_chat.locator(
                    '[data-progress-node="checking_exact_answer"] tspan'
                ).all_text_contents()
            )
            assert "Reuse prior evidence" in " ".join(
                completed_chat.locator(
                    '[data-progress-node="checking_memory"] tspan'
                ).all_text_contents()
            )

            technical = completed_chat.locator('details[data-disclosure="technical"]')
            technical.locator(":scope > summary").click()
            expect(technical).to_contain_text("answer_detail_changed")
            expect(technical).to_contain_text("wiki-exact-answer-candidate.v1")
            expect(technical).to_contain_text("Wiki revisions inspected")
            expect(technical).to_contain_text("3")
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            page.emulate_media(reduced_motion="reduce")
            page.set_viewport_size({"width": 390, "height": 844})
            expect(
                completed_chat.locator('[data-progress-node="checking_exact_answer"]')
            ).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_pr_smoke
@pytest.mark.super_rag_ragi_browser
def test_documents_browser_multi_upload_invalid_file_and_reload(tmp_path: Path) -> None:
    root = tmp_path / "library"
    store = _bootstrap_current_body(root)
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        reader_variant=ReaderVariant.claim_plan,
        semantic_requirement_grounder=_CountingRequirementGrounder(),
        question_requirement_planner=_SingleRequirementPlanner(),
        retrieval_profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        evidence_lane_profile=QUERY_PLANNED_EVIDENCE_LANES,
        integrated_profile=QUERY_PLANNED_WALKING_SKELETON_PROFILE,
    )
    database = RagiDatabase(root)
    services = DocumentLibraryServices(application)
    structural_recovery = QuestionStructuralRecoveryObservation(
        status="no_eligible_neighbour",
        considered_count=1,
        selected_count=0,
        admitted_count=0,
        rejected_count=0,
        duplicate_count=1,
        omitted_by_limit_count=0,
        reassessment_performed=False,
        second_adjacent_requests_ignored=0,
    )
    answer_question = services.answer_question
    query_gate = threading.Event()

    def answer_question_with_structural_observation(*args, **kwargs):
        assert query_gate.wait(timeout=10), "browser query gate was not released"
        report = answer_question(*args, **kwargs)
        sessions = tuple(
            session.model_copy(
                update={
                    "questions": tuple(
                        question.model_copy(
                            update={
                                "structural_recovery": structural_recovery,
                                "evidence_limitations": (
                                    "RAGI could not safely resolve or follow one material "
                                    "internal document reference. This answer therefore uses "
                                    "only the source evidence that was already admitted.",
                                ),
                            }
                        )
                        for question in session.questions
                    )
                }
            )
            for session in report.sessions
        )
        return report.model_copy(update={"sessions": sessions})

    services.answer_question = answer_question_with_structural_observation  # type: ignore[method-assign]
    runtime = RagiRuntime(
        root,
        database,
        services,
        default_evidence_lane_profile_id=QUERY_PLANNED_EVIDENCE_LANES.profile_id,
    )
    app = create_app(
        root,
        runtime=runtime,
        upload_manager=UploadManager(root, database),
        repository=RepositoryReader(store.root, database),
    )
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    second = tmp_path / "second.pdf"
    second.write_bytes(SOURCE.read_bytes() + b"\n% browser second document\n")
    invalid = tmp_path / "invalid.pdf"
    invalid.write_bytes(b"not a PDF")
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            requested_urls: list[str] = []
            submitted_chat_payloads: list[dict[str, object]] = []

            def record_request(request) -> None:
                requested_urls.append(request.url)
                if (
                    request.method == "POST"
                    and "/api/v1/chat/sessions/" in request.url
                    and request.url.endswith("/messages")
                ):
                    submitted_chat_payloads.append(request.post_data_json)

            page.on("request", record_request)
            page.goto(f"http://127.0.0.1:{port}")
            assert page.title() == "RAGI"
            page.wait_for_timeout(500)
            assert (
                page.get_by_text(
                    "RAG-Wiki for a local, source-grounded document library",
                    exact=True,
                ).count()
                == 0
            )
            assert page.get_by_role("heading", name="Ask the library").count() == 0
            assert not page.locator("#status-drawer").evaluate("element => element.open")
            status_button = page.get_by_role("button", name=re.compile("Status and settings"))
            status_button.click()
            expect(page.locator("#status-drawer")).to_be_visible()
            expect(page.get_by_role("heading", name="Status & Settings")).to_be_visible()
            expect(page.locator("#global-status")).to_contain_text("API ready")
            expect(page.locator("#global-status")).to_contain_text("query worker")
            expect(page.locator("#expert-controls-title")).to_be_visible()
            page.locator("#status-drawer").press("Escape")
            expect(page.locator("#status-drawer")).to_be_hidden()
            assert status_button.evaluate("element => element === document.activeElement")
            page.set_viewport_size({"width": 390, "height": 844})
            status_button.click()
            status_drawer_box = page.locator("#status-drawer").bounding_box()
            assert status_drawer_box is not None
            assert status_drawer_box["x"] >= 0
            assert status_drawer_box["width"] <= 390
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            page.get_by_role("button", name="Close status and settings").click()
            expect(page.locator("#status-drawer")).to_be_hidden()
            assert status_button.evaluate("element => element === document.activeElement")
            page.set_viewport_size({"width": 1280, "height": 720})
            page.evaluate("localStorage.setItem('ragi.answerDetail.v1', 'expanded')")
            page.reload()
            answer_detail_controls = page.locator("#answer-detail-controls")
            expect(answer_detail_controls).to_have_attribute(
                "data-answer-detail-capability",
                "standard-only",
            )
            expect(answer_detail_controls).to_have_attribute(
                "aria-describedby",
                "answer-detail-status",
            )
            answer_detail = page.locator("#answer-detail")
            brief_detail = answer_detail.locator('option[value="brief"]')
            standard_detail = answer_detail.locator('option[value="standard"]')
            expanded_detail = answer_detail.locator('option[value="expanded"]')
            assert brief_detail.is_disabled()
            assert expanded_detail.is_disabled()
            assert standard_detail.is_enabled()
            assert answer_detail.input_value() == "standard"
            assert page.evaluate("localStorage.getItem('ragi.answerDetail.v1')") == "standard"
            assert page.locator("#answer-detail-status").text_content() == (
                "This application profile provides Standard answers only. "
                "Brief and Expanded are available with adaptive profiles."
            )
            page.evaluate(
                """() => {
                  const chooser = document.querySelector('#answer-detail');
                  chooser.value = 'expanded';
                  chooser.dispatchEvent(new Event('change', {bubbles: true}));
                }"""
            )
            assert answer_detail.input_value() == "standard"
            assert page.evaluate("localStorage.getItem('ragi.answerDetail.v1')") == "standard"
            status_button.click()
            page.locator("#expert-controls-title").click()
            graph_toggle = page.locator("#graph-routing-enabled")
            expect(page.locator("#evidence-profile-status")).to_contain_text("Recommended profile")
            selected_profile_status = page.locator("#evidence-profile-status").text_content()
            assert "graph routing on" in selected_profile_status
            page.get_by_role("button", name="Close status and settings").click()
            with database.connect() as connection:
                assert connection.execute("SELECT count(*) FROM chat_sessions").fetchone()[0] == 0
            assert (
                page.get_by_role("tab", name="Documents").get_attribute("aria-selected") == "true"
            )
            data_transfer = page.evaluate_handle(
                """bytes => {
                  const transfer = new DataTransfer();
                  transfer.items.add(new File(
                    [new Uint8Array(bytes)],
                    'dropped.pdf',
                    {type: 'application/pdf'}
                  ));
                  return transfer;
                }""",
                list(SOURCE.read_bytes()),
            )
            page.dispatch_event(
                "#upload-form",
                "drop",
                {"dataTransfer": data_transfer},
            )
            expect(page.locator("#upload-result")).to_contain_text("dropped.pdf")
            page.locator("#document-list tr").first.wait_for(timeout=10_000)
            page.locator("#pdf-file").set_input_files(str(second))
            page.locator("html[data-event-id]").wait_for(timeout=10_000)
            page.locator("#document-list tr").nth(1).wait_for(timeout=10_000)
            documents_metric = page.locator("#summary .summary-item").filter(has_text="Documents")
            expect(documents_metric.locator("dd")).to_have_text("2")
            assert page.locator("#documents-title").count() == 0
            assert (
                page.get_by_text(
                    "Removing a document keeps its immutable history",
                    exact=False,
                ).count()
                == 0
            )
            active_documents_box = page.locator("#document-list-title").bounding_box()
            summary_box = page.locator("#summary").bounding_box()
            assert active_documents_box is not None
            assert summary_box is not None
            assert summary_box["y"] >= (active_documents_box["y"] + active_documents_box["height"])
            expect(page.locator("#queue .queue-card")).to_have_count(0)
            expect(page.locator("#queue")).to_contain_text("No active processing jobs.")
            assert page.get_by_role("button", name="Clear").count() == 0
            assert page.locator("#document-language").count() == 0
            assert page.get_by_role("button", name="Add to processing queue").count() == 0
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.locator("#document-list td[data-label='Name']").first.is_visible()
            assert page.locator(".table-wrap").evaluate(
                "element => element.scrollWidth <= element.clientWidth"
            )
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            page.set_viewport_size({"width": 1280, "height": 720})

            new_session_button = page.get_by_role("button", name="New session")
            expect(new_session_button).to_be_hidden()
            page.get_by_role("tab", name="Chat", exact=True).click()
            expect(new_session_button).to_be_visible()
            expect(page.locator("#chat-history")).to_have_text("")
            for pill_selector in (
                "#status-panel-open",
                "#new-chat-session",
                "#chat-form button[type='submit']",
            ):
                assert (
                    page.locator(pill_selector).evaluate(
                        "element => getComputedStyle(element).borderRadius"
                    )
                    == "999px"
                )
            navigation_box = page.locator("#primary-navigation").bounding_box()
            new_session_box = new_session_button.bounding_box()
            composer_box = page.locator("#question-composer").bounding_box()
            assert navigation_box is not None
            assert new_session_box is not None
            assert composer_box is not None
            navigation_bottom = navigation_box["y"] + navigation_box["height"]
            assert new_session_box["y"] + new_session_box["height"] < navigation_bottom
            assert 20 <= composer_box["y"] - navigation_bottom <= 80
            page.set_viewport_size({"width": 390, "height": 844})
            mobile_navigation_box = page.locator("#primary-navigation").bounding_box()
            mobile_new_session_box = new_session_button.bounding_box()
            mobile_composer_box = page.locator("#question-composer").bounding_box()
            assert mobile_navigation_box is not None
            assert mobile_new_session_box is not None
            assert mobile_composer_box is not None
            mobile_navigation_bottom = mobile_navigation_box["y"] + mobile_navigation_box["height"]
            assert (
                mobile_new_session_box["y"] + mobile_new_session_box["height"]
                < mobile_navigation_bottom
            )
            assert 20 <= mobile_composer_box["y"] - mobile_navigation_bottom <= 80
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            page.set_viewport_size({"width": 1280, "height": 720})
            expect(page.get_by_role("combobox", name="Answer detail")).to_have_attribute(
                "aria-describedby",
                "answer-detail-status",
            )
            page.locator("#question").fill("What is the synthetic source entry?")
            page.get_by_role("button", name="Ask RAGI").click()
            active_controls = page.locator("#active-chat-controls")
            expect(active_controls).to_be_visible(timeout=10_000)
            expect(page.locator("#chat-form")).to_be_hidden()
            expect(page.locator("#question")).to_be_hidden()
            expect(page.locator("#answer-detail-controls")).to_be_hidden()
            assert page.locator("#chat-form .advanced-controls").count() == 0
            expect(active_controls.get_by_role("button", name="Stop")).to_be_visible()
            expect(page.get_by_role("button", name="New session")).to_be_hidden()
            active_chat = page.locator("#chat-history .chat-message").last
            assert active_chat.locator(".outcome-badge").count() == 0
            expect(active_chat).not_to_contain_text(
                "RAGI is checking the verified wiki and document corpus."
            )
            status_button.click()
            expect(page.locator("#evidence-lane-controls")).to_have_attribute(
                "aria-disabled", "true"
            )
            assert all(
                page.locator(selector).is_disabled()
                for selector in (
                    "#answer-memory-enabled",
                    "#graph-routing-enabled",
                    "#fresh-retrieval-enabled",
                    "#exact-memory-shortcut-enabled",
                )
            )
            expect(page.locator("#evidence-profile-lock-status")).to_contain_text(
                "locked while this question is active"
            )
            page.get_by_role("button", name="Close status and settings").click()
            query_gate.set()
            completed_chat = page.locator('#chat-history .chat-message[data-state="completed"]')
            completed_chat.wait_for(timeout=10_000)
            expect(page.locator("#chat-form")).to_be_visible()
            expect(active_controls).to_be_hidden()
            expect(page.get_by_role("button", name="New session")).to_be_visible()
            assert completed_chat.locator(".outcome-badge").count() == 0
            expect(completed_chat).not_to_contain_text("Verified answer")
            assert not page.get_by_role("button", name="New session").is_disabled()
            assert submitted_chat_payloads[-1]["answer_detail"] == "standard"
            assert submitted_chat_payloads[-1]["evidence_lane_profile_id"] == (
                QUERY_PLANNED_EVIDENCE_LANES.profile_id
            )
            status_button.click()
            assert graph_toggle.is_enabled()
            assert graph_toggle.is_checked()
            expect(page.locator("#evidence-profile-status")).to_have_text(selected_profile_status)
            page.get_by_role("button", name="Close status and settings").click()
            assert (
                "Synthetic source entry"
                in completed_chat.locator(".answer-reference-unit").first.text_content()
            )
            references = completed_chat.locator("details.answer-references")
            technical_disclosure = completed_chat.locator('details[data-disclosure="technical"]')
            assert completed_chat.locator('details[data-disclosure="sources"]').count() == 0
            assert not references.evaluate("element => element.open")
            assert not technical_disclosure.evaluate("element => element.open")
            evidence_note = completed_chat.locator(".reference-evidence-note")
            expect(evidence_note).to_be_visible()
            expect(evidence_note).to_have_count(1)
            expect(references.locator(".reference-evidence-note")).to_have_count(0)
            expect(completed_chat.locator(".answer-limitations, .processing-note")).to_have_count(0)
            assert completed_chat.locator(".limitation").count() == 0
            references.locator(":scope > summary").click()
            assert references.evaluate("element => element.open")
            assert not technical_disclosure.evaluate("element => element.open")
            expect(evidence_note).to_be_visible()
            visible_note = evidence_note.evaluate(
                "element => [...element.childNodes]"
                ".filter(node => node.nodeType === Node.TEXT_NODE)"
                ".map(node => node.textContent).join('').trim()"
            )
            assert visible_note.startswith("[")
            assert visible_note.endswith("]")
            assert visible_note == (
                "[One cross-reference in the document could not be checked. This answer "
                "is based on the source passages listed above, but may omit relevant "
                "context from that referenced section.]"
            )
            assert references.locator(".reference-source-details").count() == 0
            citations = references.locator(".citation")
            assert citations.count() >= 1
            assert evidence_note.evaluate("element => getComputedStyle(element).fontSize") == (
                citations.first.locator("pre").evaluate(
                    "element => getComputedStyle(element).fontSize"
                )
            )
            assert all(
                citations.nth(index).evaluate("element => element.open")
                for index in range(citations.count())
            )
            explorer_details = completed_chat.locator("details.evidence-explorer-summary")
            explorer_details.evaluate("element => { element.dataset.persistenceProbe = 'stable'; }")
            explorer_details.locator(":scope > summary").click()
            completed_chat.locator(".evidence-explorer-body").wait_for(state="visible")
            completed_chat.locator(".progress-feed li").first.wait_for()
            page.wait_for_timeout(250)
            expect(explorer_details).to_have_attribute("data-persistence-probe", "stable")
            feed_scroll = completed_chat.locator(".progress-feed").evaluate(
                """element => {
                  element.scrollTop = element.scrollHeight;
                  return {
                    clientHeight: element.clientHeight,
                    scrollHeight: element.scrollHeight,
                    scrollTop: element.scrollTop
                  };
                }"""
            )
            assert feed_scroll["scrollHeight"] > feed_scroll["clientHeight"]
            assert feed_scroll["scrollTop"] > 0
            explorer_details.locator(":scope > summary").click()
            expect(completed_chat.locator(".evidence-explorer-body")).to_be_hidden()
            assert not explorer_details.evaluate("element => element.open")
            explorer_details.locator(":scope > summary").click()
            expect(completed_chat.locator(".evidence-explorer-body")).to_be_visible()
            page.wait_for_timeout(250)
            expect(explorer_details).to_have_attribute("data-persistence-probe", "stable")
            assert (
                completed_chat.locator(".progress-feed").evaluate("element => element.scrollTop")
                > 0
            )
            activity = " ".join(completed_chat.locator(".progress-feed li").all_text_contents())
            assert "Searching paragraph chunks" in activity
            assert "Checking evidence coverage" in activity
            assert "Understanding the question" in activity
            assert "Planned 1 answer requirement" in activity
            assert "Retrieved candidate support for 1 of 1 planned requirements" in activity
            assert "Final answer quality" in activity
            assert "Checking the answer's claims" in activity
            working_context = completed_chat.locator(".evidence-working-context")
            assert working_context.get_by_text("Working understanding", exact=True).count() == 1
            assert "one source-bound sentence" in working_context.text_content()
            assert "the synthetic source entry" in working_context.text_content()
            assert working_context.locator(".research-components li").count() == 1
            assert completed_chat.locator(".evidence-network svg").count() == 1
            assert completed_chat.locator(".evidence-firefly").count() == 0
            assert (
                completed_chat.locator(".evidence-network svg").get_attribute(
                    "data-active-task-count"
                )
                == "0"
            )
            graph_geometry = completed_chat.locator(".evidence-network svg").evaluate(
                """svg => {
                  const direct = svg.querySelector(
                    '[data-progress-edge="validating_sources:checking_evidence"]'
                  );
                  const recovery = svg.querySelector(
                    '[data-progress-edge="corrective_retrieval:validating_sources"]'
                  );
                  const coverageLines = [...svg.querySelectorAll(
                    '[data-progress-node="checking_coverage"] text tspan'
                  )];
                  return {
                    directTag: direct?.tagName.toLowerCase(),
                    recoveryTag: recovery?.tagName.toLowerCase(),
                    directX1: direct?.getAttribute('x1'),
                    directX2: direct?.getAttribute('x2'),
                    recoveryPath: recovery?.getAttribute('d'),
                    recoveryFill: getComputedStyle(recovery).fill,
                    coverageLines: coverageLines.map(line => line.textContent)
                  };
                }"""
            )
            assert graph_geometry["directTag"] == "line"
            assert graph_geometry["recoveryTag"] == "path"
            assert float(graph_geometry["directX1"]) == 700
            assert float(graph_geometry["directX2"]) == 700
            assert graph_geometry["recoveryPath"] == ("M 714 245 C 748 245, 748 58, 714 58")
            assert graph_geometry["recoveryFill"] == "none"
            assert graph_geometry["coverageLines"] == ["Check", "coverage"]
            assert completed_chat.get_by_text("Provide response", exact=True).count() == 1
            assert page.locator("#chat").is_visible()
            expect(completed_chat.locator(".memory-route")).to_have_count(0)
            message_id = completed_chat.get_attribute("data-message-id")
            desktop_layout = page.evaluate(
                """async messageId => {
                  const deadline = performance.now() + 5000;
                  while (performance.now() < deadline) {
                    const message = document.querySelector(
                      `[data-message-id="${CSS.escape(messageId)}"]`
                    );
                    const element = message?.querySelector('details.evidence-explorer');
                    if (element) {
                      element.open = true;
                      const box = selector => {
                        const rect = element.querySelector(selector).getBoundingClientRect();
                        return {x: rect.x, y: rect.y, width: rect.width, height: rect.height};
                      };
                      const layout = {
                        workspaceWidth: element.closest('.chat-workspace').getBoundingClientRect().width,
                        explorer: box('.evidence-explorer-body'),
                        network: box('.evidence-network'),
                        activity: box('.evidence-activity'),
                        context: box('.evidence-working-context'),
                        feed: box('.progress-feed')
                      };
                      if (layout.explorer.width > 0) return layout;
                    }
                    await new Promise(resolve => requestAnimationFrame(resolve));
                  }
                  throw new Error('Evidence Explorer did not reach its desktop layout');
                }""",
                message_id,
            )
            # The saved-chat sidebar has its own column. The explorer should
            # use the remaining workspace and still show two readable panes.
            assert desktop_layout["explorer"]["width"] >= desktop_layout["workspaceWidth"] - 80
            assert desktop_layout["network"]["width"] >= 800
            assert desktop_layout["activity"]["width"] >= 400
            assert desktop_layout["context"]["width"] >= 400
            assert desktop_layout["context"]["x"] >= (
                desktop_layout["activity"]["x"] + desktop_layout["activity"]["width"]
            )
            assert desktop_layout["feed"]["height"] >= 320

            page.set_viewport_size({"width": 960, "height": 900})
            boundary_layout = completed_chat.locator("details.evidence-explorer").evaluate(
                """element => {
                  element.open = true;
                  const box = selector => {
                    const rect = element.querySelector(selector).getBoundingClientRect();
                    return {y: rect.y, height: rect.height};
                  };
                  return {
                    network: box('.evidence-network'),
                    activity: box('.evidence-activity'),
                    context: box('.evidence-working-context')
                  };
                }"""
            )
            assert boundary_layout["activity"]["y"] >= (
                boundary_layout["network"]["y"] + boundary_layout["network"]["height"]
            )
            assert boundary_layout["context"]["y"] >= (
                boundary_layout["activity"]["y"] + boundary_layout["activity"]["height"]
            )
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

            page.set_viewport_size({"width": 640, "height": 900})
            mobile_layout = completed_chat.locator("details.evidence-explorer").evaluate(
                """element => {
                  element.open = true;
                  const box = selector => {
                    const rect = element.querySelector(selector).getBoundingClientRect();
                    return {y: rect.y, height: rect.height};
                  };
                  return {
                    network: box('.evidence-network'),
                    activity: box('.evidence-activity'),
                    context: box('.evidence-working-context')
                  };
                }"""
            )
            assert mobile_layout["activity"]["y"] >= (
                mobile_layout["network"]["y"] + mobile_layout["network"]["height"]
            )
            assert mobile_layout["context"]["y"] >= (
                mobile_layout["activity"]["y"] + mobile_layout["activity"]["height"]
            )
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            page.set_viewport_size({"width": 1280, "height": 720})
            technical_disclosure.locator(":scope > summary").click()
            trace = completed_chat.locator("dl.chat-metadata")
            trace_labels = set(trace.locator("dt").all_text_contents())
            assert {
                "Structural recovery",
                "Structural passages considered",
                "Structural passages admitted",
                "Structural passages rejected",
                "Structural duplicates",
                "Structural reassessment",
                "Integrated profile",
                "Integrated profile digest",
                "Component profiles",
                "Reader variant",
                "Stage breakdown",
                "Retrieval planner calls",
                "Model calls",
                "Model-call breakdown",
                "First token",
                "Input tokens",
                "Output tokens",
                "Peak RSS",
                "Dense index",
                "Prior answer route",
                "Partial evidence reused",
                "Partial evidence invalidated",
                "Partial predecessor",
                "Partial predecessor message",
                "Partial rejection reasons",
                "Saved partial checkpoint",
            } <= trace_labels
            assert (
                trace.get_by_text("Structural recovery", exact=True)
                .locator("xpath=following-sibling::dd")
                .text_content()
                == "no_eligible_neighbour"
            )
            assert (
                trace.get_by_text("Structural duplicates", exact=True)
                .locator("xpath=following-sibling::dd")
                .text_content()
                == "1"
            )
            assert (
                trace.get_by_text("Reader variant", exact=True)
                .locator("xpath=following-sibling::dd")
                .text_content()
                == "claim-plan"
            )
            assert (
                trace.get_by_text("Integrated profile", exact=True)
                .locator("xpath=following-sibling::dd")
                .text_content()
                == QUERY_PLANNED_WALKING_SKELETON_PROFILE.profile_id
            )
            assert (
                trace.get_by_text("First token", exact=True)
                .locator("xpath=following-sibling::dd")
                .text_content()
                == "Not measured"
            )
            assert (
                trace.get_by_text("Dense index", exact=True)
                .locator("xpath=following-sibling::dd")
                .text_content()
                == "Not built"
            )

            def serve_graph_with_legacy_revision_prefix(route) -> None:
                response = route.fetch()
                payload = response.json()
                for node in payload.get("nodes", []):
                    if node.get("node_type") == "revision":
                        node["label"] = f"Revision - {node['label']}"
                route.fulfill(response=response, json=payload)

            page.route(
                "**/api/v1/wiki/graph*",
                serve_graph_with_legacy_revision_prefix,
            )
            page.get_by_role("tab", name="Wiki", exact=True).click()
            page.get_by_role("button", name="List", exact=True).click()
            expect(page.locator(".wiki-filters")).to_be_hidden()
            page.locator("#wiki-entry-list .entry-button").wait_for(timeout=10_000)
            assert (
                "Current sources"
                in page.locator("#wiki-entry-list .entry-button").first.text_content()
            )
            page.get_by_role("button", name="Graph", exact=True).click()
            page.locator("#wiki-graph canvas").first.wait_for()
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-mode", "rings")
            entry_filter = page.get_by_role("checkbox", name="Entries", exact=True)
            revision_filter = page.get_by_role("checkbox", name="Questions", exact=True)
            claim_filter = page.get_by_role("checkbox", name="Claims", exact=True)
            source_filter = page.get_by_role("checkbox", name="Sources", exact=True)
            expect(entry_filter).to_have_count(0)
            expect(revision_filter).to_be_checked()
            expect(claim_filter).to_be_checked()
            expect(source_filter).to_be_checked()
            overview_visible_counts = page.evaluate(
                """() => {
                  const graph = window.__ragiWikiGraph;
                  const types = ['entry', 'revision', 'claim', 'source_leaf'];
                  return Object.fromEntries(types.map(type => [
                    type,
                    graph.nodes(`[nodeType = '${type}']:visible`).length,
                  ]));
                }"""
            )
            assert overview_visible_counts["entry"] == 0
            assert overview_visible_counts["revision"] > 0
            assert overview_visible_counts["claim"] > 0
            assert overview_visible_counts["source_leaf"] > 0
            node_selector_labels = page.locator("#wiki-node-select option").all_text_contents()
            assert not any(label.startswith("entry ·") for label in node_selector_labels)
            assert not any(label.startswith("revision ·") for label in node_selector_labels)
            assert "Question · What is the synthetic source entry?" in node_selector_labels
            node_visuals = page.evaluate(
                """() => window.__ragiWikiGraph.nodes().map(node => ({
                  id: node.id(),
                  nodeType: node.data('nodeType'),
                  nodeColor: node.data('nodeColor'),
                  shape: node.style('shape'),
                }))"""
            )
            colours_by_type: dict[str, set[str]] = {}
            for node in node_visuals:
                assert node["shape"] == "ellipse"
                assert re.fullmatch(r"#[0-9a-fA-F]{6}", node["nodeColor"])
                colours_by_type.setdefault(node["nodeType"], set()).add(node["nodeColor"].lower())
            assert colours_by_type.keys() == {"entry", "revision", "claim", "source_leaf"}
            for first, second in itertools.combinations(colours_by_type.values(), 2):
                assert first.isdisjoint(second)
            hover_label_styles = page.evaluate(
                """() => {
                  const node = window.__ragiWikiGraph
                    .nodes("[nodeType = 'revision']:visible")
                    .first();
                  const before = {
                    fontSize: parseFloat(node.style("font-size")),
                    maxWidth: parseFloat(node.style("text-max-width")),
                    zIndex: parseFloat(node.style("z-index")),
                  };
                  node.emit("mouseover");
                  const during = {
                    fontSize: parseFloat(node.style("font-size")),
                    maxWidth: parseFloat(node.style("text-max-width")),
                    zIndex: parseFloat(node.style("z-index")),
                  };
                  node.emit("mouseout");
                  const after = {
                    fontSize: parseFloat(node.style("font-size")),
                    maxWidth: parseFloat(node.style("text-max-width")),
                    zIndex: parseFloat(node.style("z-index")),
                  };
                  return {before, during, after};
                }"""
            )
            assert hover_label_styles == {
                "before": {"fontSize": 10, "maxWidth": 150, "zIndex": 0},
                "during": {"fontSize": 30, "maxWidth": 450, "zIndex": 9999},
                "after": {"fontSize": 10, "maxWidth": 150, "zIndex": 0},
            }
            initial_node_colours = {node["id"]: node["nodeColor"] for node in node_visuals}
            overview_tiers = page.evaluate(
                """() => {
                  const graph = window.__ragiWikiGraph;
                  const types = ['entry', 'revision', 'claim', 'source_leaf'];
                  return Object.fromEntries(types.map(type => {
                    const nodes = graph.nodes(`[nodeType = '${type}']`);
                    return [type, nodes.map(node => {
                      const point = node.position();
                      return Math.hypot(point.x, point.y);
                    })];
                  }));
                }"""
            )
            assert all(overview_tiers.values())
            assert max(overview_tiers["entry"]) < min(overview_tiers["revision"])
            assert max(overview_tiers["revision"]) < min(overview_tiers["claim"])
            assert max(overview_tiers["claim"]) < min(overview_tiers["source_leaf"])

            ring_layout = page.get_by_role("radio", name="Rings", exact=True)
            cloud_layout = page.get_by_role("radio", name="Clouds", exact=True)
            semantic_layout = page.get_by_role("radio", name="Semantic constellations", exact=True)
            expect(ring_layout).to_be_checked()
            cloud_layout.check()
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-mode", "clouds")
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-animating", "false")
            overview_centres = page.evaluate(
                """() => {
                  const graph = window.__ragiWikiGraph;
                  const types = ['entry', 'revision', 'claim', 'source_leaf'];
                  return Object.fromEntries(types.map(type => {
                    const positions = graph.nodes(`[nodeType = '${type}']`).map(
                      node => node.position()
                    );
                    return [type, positions.reduce(
                      (sum, point) => sum + point.x, 0
                    ) / positions.length];
                  }));
                }"""
            )
            assert (
                overview_centres["entry"]
                < overview_centres["revision"]
                < overview_centres["claim"]
                < overview_centres["source_leaf"]
            )
            semantic_layout.check()
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-mode", "semantic")
            expect(page.locator("#wiki-graph")).to_have_attribute(
                "data-semantic-layout-source", "topology-fallback"
            )
            semantic_positions = page.evaluate(
                """() => window.__ragiWikiGraph.nodes(':visible').map(node => ({
                  id: node.id(), x: node.position('x'), y: node.position('y')
                }))"""
            )
            assert len({(item["x"], item["y"]) for item in semantic_positions}) > 1
            page.get_by_role("button", name="List", exact=True).click()
            page.get_by_role("button", name="Graph", exact=True).click()
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-mode", "semantic")
            ring_layout.check()
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-mode", "rings")
            expect(page.locator("#wiki-status")).to_have_text("")
            wiki_view_button_metrics = page.locator("#wiki-view-switch button").evaluate_all(
                """elements => elements.map(element => ({
                    height: element.getBoundingClientRect().height,
                    fontSize: getComputedStyle(element).fontSize,
                }))"""
            )
            search_button_metrics = page.locator("#wiki-search button").first.evaluate(
                """element => ({
                    height: element.getBoundingClientRect().height,
                    fontSize: getComputedStyle(element).fontSize,
                })"""
            )
            fit_button_metrics = page.locator("#wiki-fit").evaluate(
                """element => ({
                    height: element.getBoundingClientRect().height,
                    fontSize: getComputedStyle(element).fontSize,
                })"""
            )
            assert len(wiki_view_button_metrics) == 2
            assert all(
                24 <= metric["height"] < search_button_metrics["height"]
                for metric in wiki_view_button_metrics
            )
            assert {metric["fontSize"] for metric in wiki_view_button_metrics} == {
                search_button_metrics["fontSize"]
            }
            assert fit_button_metrics["height"] <= search_button_metrics["height"] * 0.65
            assert fit_button_metrics["fontSize"] == search_button_metrics["fontSize"]
            assert page.locator("#wiki-title").count() == 0
            assert (
                page.get_by_text(
                    "The wiki grows only from answers that pass",
                    exact=False,
                ).count()
                == 0
            )
            graph_box = page.locator("#wiki-graph").bounding_box()
            filter_box = page.locator(".wiki-filters").bounding_box()
            keyboard_selector_box = page.locator("#wiki-node-select").bounding_box()
            fit_button_box = page.locator("#wiki-fit").bounding_box()
            search_box = page.locator("#wiki-search").bounding_box()
            assert graph_box is not None
            assert filter_box is not None
            assert keyboard_selector_box is not None
            assert fit_button_box is not None
            assert search_box is not None
            assert graph_box["width"] >= 1_000
            assert graph_box["height"] >= 600
            assert filter_box["x"] >= graph_box["x"] + graph_box["width"]
            assert fit_button_box["y"] >= graph_box["y"] + graph_box["height"]
            assert fit_button_box["x"] >= filter_box["x"]
            assert search_box["y"] >= (keyboard_selector_box["y"] + keyboard_selector_box["height"])
            filter_positions = page.locator(".wiki-filters label").evaluate_all(
                "elements => elements.map(element => element.getBoundingClientRect().y)"
            )
            assert filter_positions == sorted(filter_positions)
            assert len(set(filter_positions)) == 3
            assert page.locator("#wiki #delete-wiki").count() == 0
            status_button.click()
            expect(page.locator("#status-drawer #delete-wiki")).to_be_visible()
            page.get_by_role("button", name="Close status and settings").click()
            page.set_viewport_size({"width": 390, "height": 844})
            mobile_graph_box = page.locator("#wiki-graph").bounding_box()
            mobile_filter_box = page.locator(".wiki-filters").bounding_box()
            assert mobile_graph_box is not None
            assert mobile_filter_box is not None
            assert mobile_graph_box["height"] >= 500
            assert mobile_filter_box["y"] >= (mobile_graph_box["y"] + mobile_graph_box["height"])
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            page.set_viewport_size({"width": 1280, "height": 720})
            clicked_question_node_id = page.evaluate(
                """() => {
                  const node = window.__ragiWikiGraph
                    .nodes("[nodeType = 'revision']:visible")
                    .first();
                  node.emit("mouseover");
                  node.emit("tap");
                  return node.id();
                }"""
            )
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-mode", "focus")
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-animating", "false")
            clicked_question_label = page.evaluate(
                """nodeId => {
                  const node = window.__ragiWikiGraph.getElementById(nodeId);
                  return {
                    isFocused: node.hasClass("is-focused"),
                    label: node.style("label"),
                  };
                }""",
                clicked_question_node_id,
            )
            assert clicked_question_label == {"isFocused": False, "label": ""}
            focused_visible_counts = page.evaluate(
                """() => {
                  const graph = window.__ragiWikiGraph;
                  const types = ['entry', 'revision', 'claim', 'source_leaf'];
                  return Object.fromEntries(types.map(type => [
                    type,
                    graph.nodes(`[nodeType = '${type}']:visible`).length,
                  ]));
                }"""
            )
            assert focused_visible_counts["entry"] == 0
            assert focused_visible_counts["revision"] > 0
            assert focused_visible_counts["claim"] > 0
            assert focused_visible_counts["source_leaf"] > 0
            page.locator("#wiki-drawer:not([hidden])").wait_for()
            expect(page.locator("#drawer-title")).to_have_text(
                "What is the synthetic source entry?"
            )
            page.locator("#wiki-drawer").press("Escape")
            assert page.locator("#wiki-graph").evaluate(
                "element => element === document.activeElement"
            )
            claim_filter.uncheck()
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-animating", "false")
            assert (
                page.evaluate(
                    """window.__ragiWikiGraph.nodes("[nodeType = 'claim']:visible").length"""
                )
                == 0
            )
            assert (
                page.evaluate(
                    """window.__ragiWikiGraph.nodes("[nodeType = 'revision']:visible").length"""
                )
                > 0
            )
            assert (
                page.evaluate(
                    """window.__ragiWikiGraph.nodes("[nodeType = 'source_leaf']:visible").length"""
                )
                > 0
            )
            claim_filter.check()
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-animating", "false")
            assert (
                page.evaluate(
                    """() => Object.fromEntries(
                  window.__ragiWikiGraph.nodes().map(node => [
                    node.id(),
                    node.data('nodeColor'),
                  ])
                )"""
                )
                == initial_node_colours
            )
            focused_tiers = page.evaluate(
                """() => {
                  const graph = window.__ragiWikiGraph;
                  const centre = {x: 0, y: 0};
                  const types = ['revision', 'claim', 'source_leaf'];
                  return Object.fromEntries(types.map(type => {
                    const radii = graph.nodes(`[nodeType = '${type}']:visible`).map(node => {
                      const point = node.position();
                      return Math.hypot(point.x - centre.x, point.y - centre.y);
                    });
                    return [type, radii];
                  }));
                }"""
            )
            assert min(focused_tiers["revision"]) >= 80
            assert min(focused_tiers["claim"]) >= 180
            assert min(focused_tiers["source_leaf"]) >= 300
            assert max(focused_tiers["revision"]) < min(focused_tiers["claim"])
            assert max(focused_tiers["claim"]) < min(focused_tiers["source_leaf"])
            page.evaluate("window.__ragiWikiGraph.emit('tap')")
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-mode", "rings")
            overview_node_id = (
                page.locator("#wiki-node-select option").nth(1).get_attribute("value")
            )
            page.evaluate("window.__ragiWikiGraph.zoom(1)")
            overview_hover_metrics = page.evaluate(
                """nodeId => {
                  const graph = window.__ragiWikiGraph;
                  const node = graph.getElementById(nodeId);
                  node.emit("mouseover");
                  const metrics = {
                    zoom: graph.zoom(),
                    fontSize: parseFloat(node.style("font-size")),
                    maxWidth: parseFloat(node.style("text-max-width")),
                  };
                  node.emit("mouseout");
                  return metrics;
                }""",
                overview_node_id,
            )
            page.locator("#wiki-node-select").select_option(overview_node_id)
            selected_node_id = page.locator("#wiki-node-select").input_value()
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-mode", "node-focus")
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-animating", "false")
            expect(page.locator("#wiki-drawer")).to_be_hidden()
            node_list_focus = page.evaluate(
                """nodeId => {
                  const graph = window.__ragiWikiGraph;
                  const node = graph.getElementById(nodeId);
                  const visibleNodeIds = graph.nodes(":visible").map(item => item.id());
                  const directNodeIds = node.union(node.connectedEdges().connectedNodes())
                    .nodes()
                    .filter(item => item.id() === nodeId || item.visible())
                    .map(item => item.id());
                  return {
                    selectedNodeIds: graph.nodes(":selected").map(item => item.id()),
                    visibleNodeIds,
                    directNodeIds,
                    highlightedEdges: graph.edges(".is-focused-connection").length,
                    unrelatedHighlightedEdges: graph.edges(".is-focused-connection")
                      .filter(edge => edge.source().id() !== nodeId && edge.target().id() !== nodeId)
                      .length,
                  };
                }""",
                selected_node_id,
            )
            assert node_list_focus["selectedNodeIds"] == [selected_node_id]
            assert set(node_list_focus["visibleNodeIds"]) == set(node_list_focus["directNodeIds"])
            assert node_list_focus["highlightedEdges"] > 0
            assert node_list_focus["unrelatedHighlightedEdges"] == 0
            focused_hover_metrics = page.evaluate(
                """nodeId => {
                  const graph = window.__ragiWikiGraph;
                  const node = graph.getElementById(nodeId);
                  node.emit("mouseover");
                  const metrics = {
                    zoom: graph.zoom(),
                    fontSize: parseFloat(node.style("font-size")),
                    maxWidth: parseFloat(node.style("text-max-width")),
                  };
                  node.emit("mouseout");
                  return metrics;
                }""",
                selected_node_id,
            )
            assert focused_hover_metrics["zoom"] > overview_hover_metrics["zoom"]
            assert focused_hover_metrics["fontSize"] < overview_hover_metrics["fontSize"]
            assert (
                focused_hover_metrics["fontSize"] * focused_hover_metrics["zoom"]
            ) == pytest.approx(
                overview_hover_metrics["fontSize"] * overview_hover_metrics["zoom"],
                rel=0.01,
            )
            assert (
                focused_hover_metrics["maxWidth"] * focused_hover_metrics["zoom"]
            ) == pytest.approx(
                overview_hover_metrics["maxWidth"] * overview_hover_metrics["zoom"],
                rel=0.01,
            )
            page.evaluate("window.__ragiWikiGraph.emit('tap')")
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-mode", "rings")
            assert page.locator("#wiki-node-select").input_value() == ""
            cleared_node_list_focus = page.evaluate(
                """() => ({
                  selectedNodes: window.__ragiWikiGraph.nodes(":selected").length,
                  highlightedEdges: window.__ragiWikiGraph.edges(".is-focused-connection").length,
                  highlightedNodes: window.__ragiWikiGraph.nodes(".is-connected").length,
                })"""
            )
            assert cleared_node_list_focus == {
                "selectedNodes": 0,
                "highlightedEdges": 0,
                "highlightedNodes": 0,
            }
            clicked_claim_node = page.evaluate(
                """() => {
                  const node = window.__ragiWikiGraph
                    .nodes("[nodeType = 'claim']:visible")
                    .first();
                  node.emit("tap");
                  return {id: node.id(), label: node.data("label")};
                }"""
            )
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-mode", "node-focus")
            expect(page.locator("#wiki-drawer")).to_be_visible()
            expect(page.locator("#drawer-title")).to_have_text("Claim")
            expect(page.locator("#drawer-content p")).to_have_text(clicked_claim_node["label"])
            expect(page.locator("#drawer-content")).not_to_contain_text("Verified claims")
            assert page.locator("#wiki-node-select").input_value() == clicked_claim_node["id"]
            direct_node_focus = page.evaluate(
                """nodeId => {
                  const graph = window.__ragiWikiGraph;
                  const node = graph.getElementById(nodeId);
                  return {
                    selectedNodeIds: graph.nodes(":selected").map(item => item.id()),
                    highlightedEdges: graph.edges(".is-focused-connection").length,
                    unrelatedHighlightedEdges: graph.edges(".is-focused-connection")
                      .filter(edge => edge.source().id() !== nodeId && edge.target().id() !== nodeId)
                      .length,
                  };
                }""",
                clicked_claim_node["id"],
            )
            assert direct_node_focus["selectedNodeIds"] == [clicked_claim_node["id"]]
            assert direct_node_focus["highlightedEdges"] > 0
            assert direct_node_focus["unrelatedHighlightedEdges"] == 0
            page.evaluate("window.__ragiWikiGraph.emit('tap')")
            expect(page.locator("#wiki-graph")).to_have_attribute("data-layout-mode", "rings")
            expect(page.locator("#wiki-drawer")).to_be_hidden()
            assert page.locator("#wiki-node-select").input_value() == ""

            page.get_by_role("tab", name="Documents", exact=True).click()
            with page.expect_response(lambda response: response.url.endswith("/api/v1/uploads")) as upload:
                page.locator("#pdf-file").set_input_files(str(invalid))
            assert upload.value.status == 422
            assert upload.value.json()["code"] == "invalid_pdf_magic"
            expect(page.locator("#upload-result")).to_contain_text(
                "The selected file does not have a valid PDF header."
            )
            expect(page.locator("#upload-form")).to_have_attribute("aria-busy", "false")

            page.route(
                "**/api/v1/uploads",
                lambda route: route.fulfill(status=500, content_type="text/html", body="Local failure"),
                times=1,
            )
            page.locator("#pdf-file").set_input_files(str(invalid))
            expect(page.locator("#upload-result")).to_contain_text(
                "RAGI could not confirm the upload. Check Documents before retrying."
            )
            expect(page.locator("#upload-form")).to_have_attribute("aria-busy", "false")

            page.reload()
            page.locator("#document-list tr").nth(1).wait_for(timeout=10_000)
            assert page.locator("#document-list tr").count() == 2
            expect(page.locator("#queue .queue-card")).to_have_count(0)
            assert page.get_by_role("tab", name="Documents", exact=True).get_attribute("class") == (
                "nav-button active"
            )
            page.get_by_role("tab", name="Chat", exact=True).click()
            page.locator("#chat-history").get_by_text(
                "What is the synthetic source entry?"
            ).wait_for()
            recovered_chat = page.locator('#chat-history .chat-message[data-state="completed"]')
            recovered_chat.wait_for()
            assert (
                "Synthetic source entry"
                in recovered_chat.locator(".answer-reference-unit").first.text_content()
            )
            numeric_marker = recovered_chat.locator(".reference-marker").first
            expect(numeric_marker).to_have_text("[1]")
            references = recovered_chat.locator("details.answer-references")
            expect(references).to_be_visible()
            expect(references).to_contain_text("References")
            expect(references).not_to_contain_text("paragraph")
            assert not references.evaluate("element => element.open")
            numeric_marker.locator("a").first.click()
            assert references.evaluate("element => element.open")
            expect(recovered_chat.locator(".answer-reference").first).to_be_focused()
            assert references.locator(".reference-source-details").count() == 0
            assert references.locator(".citation").count() >= 1
            assert all(
                references.locator(".citation").nth(index).evaluate("element => element.open")
                for index in range(references.locator(".citation").count())
            )
            recovered_chat.get_by_text("How RAGI built this answer", exact=True).click()
            recovered_chat.locator(".progress-feed li").first.wait_for()
            assert (
                recovered_chat.locator("details.evidence-explorer-summary").evaluate(
                    "element => element.open"
                )
                is True
            )
            assert page.locator("#chat-history details").count() >= 1

            session_id = page.evaluate("localStorage.getItem('ragi.activeChatSession.v1')")
            session_payload = page.evaluate(
                """async sessionId => (
                  await fetch(`/api/v1/chat/sessions/${encodeURIComponent(sessionId)}`)
                ).json()""",
                session_id,
            )
            base_message = session_payload["messages"][0]
            structured_messages: list[dict[str, object]] = []
            for message_index in range(40):
                message = copy.deepcopy(base_message)
                message_id = f"{base_message['message_id']}:profile:{message_index}"
                message["message_id"] = message_id
                message["request_id"] = f"profile-request:{message_index}"
                message["question"] = f"Structured citation profile question {message_index + 1}"
                message["job"]["message_id"] = message_id
                message["job"]["job_id"] = f"profile-job:{message_index}"
                message["job"]["result_id"] = f"profile-result:{message_index}"
                citations: list[dict[str, object]] = []
                evidence_ids: list[str] = []
                references: list[dict[str, object]] = []
                for citation_index in range(25):
                    citation = copy.deepcopy(base_message["citations"][0])
                    suffix = f":profile:{message_index}:{citation_index}"
                    citation["evidence_id"] = f"{citation['evidence_id']}{suffix}"
                    citation["source_leaf_id"] = f"{citation['source_leaf_id']}{suffix}"
                    citation["page_index"] = citation_index
                    citations.append(citation)
                    evidence_ids.append(str(citation["evidence_id"]))
                    references.append(
                        {
                            "reference_number": citation_index + 1,
                            "document_id": citation["document_id"],
                            "document_name": citation["document_name"],
                            "page_index": citation_index,
                            "named_locator": None,
                            "display_text": (
                                f"{citation['document_name']}, p. {citation_index + 1}."
                            ),
                            "evidence_ids": [citation["evidence_id"]],
                            "source_leaf_ids": [citation["source_leaf_id"]],
                        }
                    )
                message["citations"] = citations
                message["evidence_ids"] = evidence_ids
                base_unit = copy.deepcopy(base_message["answer_presentation"]["units"][0])
                base_unit["evidence_ids"] = evidence_ids
                base_unit["reference_numbers"] = list(range(1, 26))
                unit_marker = ", ".join(str(number) for number in range(1, 26))
                reference_lines = "\n".join(
                    f"[{item['reference_number']}] {item['display_text']}" for item in references
                )
                message["answer_presentation"] = {
                    "schema_version": "ragi-answer-presentation.v1",
                    "units": [base_unit],
                    "references": references,
                    "plain_text": (
                        f"{base_unit['text']} [{unit_marker}]\n\nReferences\n{reference_lines}"
                    ),
                }
                structured_messages.append(message)
            structured_session = ChatSessionView.model_validate(
                {**session_payload, "messages": structured_messages}
            ).model_dump(mode="json")
            session_route_pattern = "**/api/v1/chat/sessions/*"

            def serve_structured_session(route) -> None:
                if route.request.method == "GET":
                    route.fulfill(
                        status=200,
                        content_type="application/json",
                        body=json.dumps(structured_session),
                    )
                else:
                    route.continue_()

            page.route(
                session_route_pattern,
                serve_structured_session,
            )
            page.add_init_script(
                """window.__ragiCitationPresentationProfile = {api: [], render: []};
                window.addEventListener('ragi:api-timing', event => {
                  window.__ragiCitationPresentationProfile.api.push(event.detail);
                });
                window.addEventListener('ragi:session-render-timing', event => {
                  window.__ragiCitationPresentationProfile.render.push(event.detail);
                });"""
            )

            page.reload()
            page.get_by_role("tab", name="Chat", exact=True).click()
            expect(page.locator("#chat-session-status")).to_contain_text(
                "40 saved questions in knowledge-body:",
                timeout=30_000,
            )
            page.locator('#chat-history .chat-message[data-state="completed"]').nth(39).wait_for(
                timeout=10_000
            )
            page.wait_for_function(
                """() => window.__ragiCitationPresentationProfile.render.some(
                  item => item.message_count === 40 && item.terminal_observation_ms !== null
                )"""
            )
            citation_browser_profile = page.evaluate(
                """() => {
                  const profile = window.__ragiCitationPresentationProfile;
                  const api = [...profile.api].reverse().find(
                    item => item.path.includes('/api/v1/chat/sessions/')
                  );
                  const render = [...profile.render].reverse().find(
                    item => item.message_count === 40
                  );
                  const history = document.querySelector('#chat-history');
                  return {
                    schema_version: 'super-rag-citation-browser-profile.v2',
                    provider_calls: 0,
                    ...api,
                    ...render,
                    rendered_message_count: history.querySelectorAll('.chat-message').length,
                    rendered_citation_count: history.querySelectorAll('.citation').length,
                    rendered_dom_node_count: history.querySelectorAll('*').length,
                    horizontal_overflow: document.documentElement.scrollWidth > window.innerWidth
                  };
                }"""
            )
            assert citation_browser_profile["rendered_message_count"] == 40
            assert citation_browser_profile["rendered_citation_count"] == 1_000
            assert citation_browser_profile["provider_calls"] == 0
            assert citation_browser_profile["terminal_observation_ms"] < 5_000
            assert citation_browser_profile["horizontal_overflow"] is False
            assert page.locator("#chat-history .pending-error").count() == 0
            reference_disclosures = page.locator("#chat-history details.answer-references")
            assert reference_disclosures.count() == 40
            assert all(
                not reference_disclosures.nth(index).evaluate("element => element.open")
                for index in range(reference_disclosures.count())
            )
            reference_disclosures.first.locator(":scope > summary").click()
            assert reference_disclosures.first.evaluate("element => element.open")
            assert reference_disclosures.first.locator(".reference-source-details").count() == 0
            assert reference_disclosures.first.locator(".citation").count() == 25
            assert all(
                reference_disclosures.first.locator(".citation")
                .nth(index)
                .evaluate("element => element.open")
                for index in range(25)
            )
            profile_output = os.environ.get("RAGI_CITATION_BROWSER_PROFILE_OUTPUT")
            if profile_output:
                output_path = Path(profile_output)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(
                    json.dumps(citation_browser_profile, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                output_path.chmod(0o600)

            page.unroute(session_route_pattern, serve_structured_session)
            page.reload()
            page.get_by_role("tab", name="Chat", exact=True).click()
            page.locator("#chat-history").get_by_text(
                "What is the synthetic source entry?"
            ).wait_for()

            page.get_by_role("tab", name="Documents", exact=True).click()
            remove_buttons = page.locator("button[data-action='remove-document']")
            expect(remove_buttons.first.locator("svg")).to_have_count(1)
            assert remove_buttons.first.text_content().strip() == ""
            page.once("dialog", lambda dialog: dialog.accept())
            remove_buttons.first.click()
            page.locator("#document-list tr").nth(1).wait_for(state="detached", timeout=10_000)
            assert page.locator("#document-list tr").count() == 1
            expect(documents_metric.locator("dd")).to_have_text("1")
            wiki_metric = page.locator("#summary .summary-item").filter(has_text="Wiki entries")
            expect(wiki_metric.locator("dd")).to_have_text("0")
            assert (
                "was removed from the active corpus"
                in page.locator("#corpus-mutation-status").text_content()
            )

            assert page.locator("#documents #reset-corpus").count() == 0
            assert page.locator("#status-drawer #reset-corpus").count() == 1
            page.locator("#status-panel-open").click()
            reset_corpus = page.get_by_role("button", name="Reset corpus")
            expect(reset_corpus).to_be_visible()
            page.once("dialog", lambda dialog: dialog.accept())
            reset_corpus.click()
            page.locator("#document-list tr").wait_for(state="detached", timeout=10_000)
            expect(documents_metric.locator("dd")).to_have_text("0", timeout=10_000)
            assert reset_corpus.is_hidden()
            assert page.locator("#reset-corpus-status").text_content() == (
                "The active corpus is now empty."
            )
            assert all(url.startswith(f"http://127.0.0.1:{port}/") for url in requested_urls)
            browser.close()
    finally:
        query_gate.set()
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_legacy_body_startup_explains_how_to_initialize(tmp_path: Path) -> None:
    root = tmp_path / "legacy-body-browser"
    legacy_documents = root / "filestore" / "documents"
    legacy_documents.mkdir(parents=True)
    (legacy_documents / "legacy.json").write_text("{}", encoding="utf-8")
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "legacy-body-browser-trash"),
        run_workers=False,
    )
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}")

            guidance = page.locator("#knowledge-body-startup-guidance")
            expect(guidance).to_be_visible()
            expect(guidance).to_contain_text(
                "RAGI needs a clean body before it can process documents or questions."
            )
            expect(guidance).to_contain_text(
                "Open Status & Settings and choose Initialize clean body."
            )
            expect(page.locator("#document-empty")).to_contain_text(
                "Open Status & Settings and choose Initialize clean body."
            )
            expect(page.locator("#document-empty")).not_to_contain_text(
                "fresh_initialization_required"
            )
            page.get_by_role("button", name="Open Status & Settings").click()
            expect(page.locator("#status-drawer")).to_be_visible()
            expect(page.get_by_role("button", name="Initialize clean body")).to_be_visible()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_dashboard_keeps_independent_status_visible_when_topic_state_is_unavailable(
    tmp_path: Path,
) -> None:
    root = tmp_path / "degraded-topic-browser"
    _bootstrap_current_body(root)
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "degraded-topic-browser-trash"),
        run_workers=False,
    )
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.route(
                "**/api/v1/knowledge-bodies",
                lambda route: route.fulfill(
                    status=503,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "detail": "knowledge_body_state_unavailable",
                            "code": "knowledge_body_state_unavailable",
                        }
                    ),
                ),
            )
            page.goto(f"http://127.0.0.1:{port}")

            expect(page.locator("#summary .summary-item")).to_have_count(7)
            expect(page.locator("#summary")).to_contain_text("Documents")
            page.get_by_role("button", name=re.compile("Status and settings")).click()
            expect(page.locator("#global-status")).to_contain_text("API ready")
            expect(page.locator("#global-status")).to_contain_text("topic state unavailable")
            expect(page.locator("#knowledge-body-status")).to_have_text(
                "The active topic status could not be read. Other system checks are shown separately."
            )
            expect(page.locator("#knowledge-body-status")).not_to_contain_text(
                "knowledge_body_state_unavailable"
            )
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_knowledge_body_browser_initializes_saves_switches_and_loads(
    tmp_path: Path,
) -> None:
    root = tmp_path / "knowledge-body-browser"
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "knowledge-body-browser-trash"),
        run_workers=False,
    )
    bodies = KnowledgeBodyStore(root)
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}")

            status_button = page.get_by_role("button", name=re.compile("Status and settings"))
            status_button.click()
            expect(page.locator("#knowledge-body-status")).to_have_text(
                "No body of knowledge is active yet."
            )
            with page.expect_navigation(wait_until="domcontentloaded"):
                page.get_by_role("button", name="Initialize clean body").click()

            status_button.click()
            expect(page.locator("#knowledge-body-controls")).to_be_visible()
            expect(page.locator("#knowledge-body-status")).to_contain_text(
                "Unsaved body is active with unsaved changes."
            )
            pre_save_pointer = bodies.read_active_pointer()
            assert pre_save_pointer is not None
            # The default decision on unsaved changes must keep the current drawer and topic.
            page.get_by_role("button", name="New empty body").click()
            expect(page.locator("#knowledge-body-status")).to_contain_text("Switch cancelled")
            assert bodies.read_active_pointer().binding == pre_save_pointer.binding
            bodies.record_active_mutation(
                expected_binding=pre_save_pointer.binding,
                updated_at="2026-08-17T15:00:01Z",
            )
            page.locator("#knowledge-body-name").fill("Attention papers")
            page.get_by_role("button", name="Save body").click()
            expect(page.locator("#knowledge-body-status")).to_have_text(
                "Attention papers is active and matches its saved version."
            )
            attention_option = page.locator(
                "#saved-knowledge-body option", has_text="Attention papers"
            )
            expect(attention_option).to_have_count(1)
            attention_value = attention_option.get_attribute("value")
            assert attention_value

            with page.expect_navigation(wait_until="domcontentloaded"):
                page.get_by_role("button", name="New empty body").click()

            status_button.click()
            expect(page.locator("#knowledge-body-status")).to_contain_text(
                "Unsaved body is active with unsaved changes."
            )
            page.locator("#knowledge-body-name").fill("OCR papers")
            page.get_by_role("button", name="Save body").click()
            expect(page.locator("#knowledge-body-status")).to_have_text(
                "OCR papers is active and matches its saved version."
            )
            expect(
                page.locator("#saved-knowledge-body option", has_text="Attention papers")
            ).to_have_count(1)
            expect(
                page.locator("#saved-knowledge-body option", has_text="OCR papers")
            ).to_have_count(1)

            page.locator("#saved-knowledge-body").select_option(attention_value)
            with page.expect_response(lambda reply: reply.url.endswith("/api/v1/knowledge-bodies")):
                page.evaluate("window.dispatchEvent(new CustomEvent('ragi:wiki-changed'))")
            expect(page.locator("#saved-knowledge-body")).to_have_value(attention_value)
            with page.expect_navigation(wait_until="domcontentloaded"):
                page.get_by_role("button", name="Load selected body").click()

            status_button.click()
            expect(page.locator("#knowledge-body-status")).to_have_text(
                "Attention papers is active and matches its saved version."
            )
            expect(page.locator("#active-knowledge-body")).to_contain_text("Attention papers")
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_learned_retrieval_readiness_and_actions_use_real_browser_boundaries(
    tmp_path: Path,
) -> None:
    root = tmp_path / "learned-controls-library"
    app = create_app(root, run_workers=False)
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    generation_id = "corpus-generation:" + "a" * 64
    dense_profile_digest = "sha256:" + "b" * 64
    reference_profile_digest = "sha256:" + "c" * 64
    readiness: dict[str, object] = {
        "selected": True,
        "retrieval_profile_id": "ragi-hybrid-learned-reference-fixture.v1",
        "overall_state": "not_ready",
        "fusion_profile_id": "ragi-fusion-fixture.v1",
        "provider": {
            "required": True,
            "state": "unchecked",
            "model_profile_id": "ragi-embedding-fixture.v1",
            "model_profile_digest": "sha256:" + "d" * 64,
            "install_name": "qwen3-embedding:8b",
            "output_dimensions": 4096,
            "observed_runtime_version": None,
            "reason_code": None,
        },
        "reranker_provider": {
            "required": False,
            "state": "disabled",
            "model_profile_id": None,
            "model_profile_digest": None,
            "install_name": None,
            "observed_runtime_version": None,
            "reason_code": None,
        },
        "dense_index": {
            "kind": "dense",
            "required": True,
            "state": "not_ready",
            "generation_id": generation_id,
            "component_profile_digest": dense_profile_digest,
            "manifest_digest": None,
            "active_job": None,
            "reason_code": None,
        },
        "internal_references": {
            "kind": "internal_references",
            "required": True,
            "state": "ready",
            "generation_id": generation_id,
            "component_profile_digest": reference_profile_digest,
            "manifest_digest": "sha256:" + "e" * 64,
            "active_job": None,
            "reason_code": None,
        },
        "document_routing_hardening": {
            "schema_version": "ragi-api.v1",
            "activation": "explicit_development_only",
            "overall_state": "not_ready",
            "route_state": "ready",
            "local_retrieval_state": "ready",
            "recovery_state": "unsupported_structure_scope",
            "generation_id": generation_id,
            "access_scope_digest": "sha256:" + "f" * 64,
            "routing_index_profile_digest": "sha256:" + "0" * 64,
            "route_profile_digest": "sha256:" + "1" * 64,
            "local_profile_digest": "sha256:" + "2" * 64,
            "recovery_profile_digest": "sha256:" + "3" * 64,
            "routing_manifest_digest": "sha256:" + "4" * 64,
            "measurement_id": "document-routing-hardening-measurement:browser",
            "rollback_record_id": "document-routing-rollback:browser",
            "measurement": {
                "schema_version": "ragi-api.v1",
                "measurement_id": "document-routing-hardening-measurement:browser",
                "indexing_duration_ms": 12.5,
                "index_byte_size": 2048,
                "dense_matrix_byte_size": 1024,
                "indexed_document_count": 2,
                "route_duration_ms": 1.5,
                "local_query_duration_ms": 2.5,
                "recovery_duration_ms": 3.5,
                "peak_traced_memory_bytes": 4096,
                "routed_document_count": 2,
                "recovery_document_count": 1,
                "route_lexical_candidate_count": 4,
                "route_learned_candidate_count": 4,
                "route_fused_candidate_count": 6,
                "phase4_local_candidate_work_count": 3,
                "phase4_local_candidate_count": 3,
                "phase5_local_candidate_count": 1,
                "pre_assessment_candidate_count": 8,
                "measured_request_count": 1,
                "fallback_count": 0,
                "local_embedding_input_count": 2,
                "local_embedding_computed_count": 2,
                "local_embedding_reused_count": 0,
                "local_embedding_batch_count": 1,
                "query_vector_dispatch_count": 1,
                "query_vector_reuse_count": 2,
                "added_query_vector_dispatch_count": 0,
                "service_semantic_call_count": 0,
                "added_service_semantic_call_count": 0,
                "semantic_input_count": 4,
                "provider_input_token_count": 0,
                "provider_output_token_count": 0,
                "disclosure_count": 4,
                "evidence_count": 4,
                "evidence_pack_character_count": 800,
                "citation_count": 2,
                "claim_count": 2,
                "composition_count": 1,
                "factual_review_count": 1,
                "usefulness_review_count": 1,
            },
            "rollback": {
                "schema_version": "ragi-api.v1",
                "rollback_record_id": "document-routing-rollback:browser",
                "action": "deactivate_explicit_document_routing",
                "retained_index": True,
                "retained_observations": True,
                "ordinary_profile_unchanged": True,
                "baseline_application_profile_digest": "sha256:" + "5" * 64,
                "baseline_retrieval_profile_digest": "sha256:" + "6" * 64,
            },
            "limitation_code": ("document_local_gap_recovery_unsupported_structure_scope"),
        },
        "setup_command": "ollama pull qwen3-embedding:8b",
        "rollback_command": (
            "SUPER_RAG_APPLICATION_PROFILE=ragi-application-codex-semantic-v2 ./run.sh"
        ),
    }
    submitted_actions: list[dict[str, object]] = []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 390, "height": 844})
            page_errors: list[str] = []
            page.on("pageerror", lambda error: page_errors.append(str(error)))

            def serve_health(route) -> None:
                response = route.fetch()
                payload = response.json()
                payload["learned_retrieval"] = copy.deepcopy(readiness)
                payload["reasons"] = [
                    reason
                    for reason in payload.get("reasons", [])
                    if reason != "retrieval_not_ready"
                ] + ["retrieval_not_ready"]
                route.fulfill(response=response, json=payload)

            def serve_preflight(route) -> None:
                provider = readiness["provider"]
                assert isinstance(provider, dict)
                provider["state"] = "ready"
                provider["observed_runtime_version"] = "0.11.8"
                route.fulfill(status=200, json=copy.deepcopy(readiness))

            def serve_readiness(route) -> None:
                route.fulfill(status=200, json=copy.deepcopy(readiness))

            def serve_action(route) -> None:
                submitted_actions.append(route.request.post_data_json)
                dense = readiness["dense_index"]
                assert isinstance(dense, dict)
                dense["state"] = "indexing"
                dense["active_job"] = {
                    "job_id": "job:dense-browser-fixture",
                    "state": "running",
                    "attempt_count": 1,
                }
                dense["progress"] = {
                    "stage": "embedding_passages",
                    "status": "running",
                    "completed_units": 25,
                    "total_units": 100,
                    "unit": "passages",
                    "percent": 27,
                    "attempt_number": 1,
                }
                readiness["overall_state"] = "indexing"
                readiness["preparation"] = {
                    "generation_id": generation_id,
                    "state": "indexing",
                    "percent": 36,
                    "active_stage": "embedding_passages",
                    "components": [
                        copy.deepcopy(dense),
                        copy.deepcopy(readiness["internal_references"]),
                    ],
                    "revision": 12,
                    "explanation": (
                        "Progress measures completed preparation work, not remaining time"
                    ),
                }
                route.fulfill(
                    status=202,
                    json={
                        "action": "build",
                        "kind": "dense",
                        "readiness": copy.deepcopy(readiness),
                        "job": dense["active_job"],
                    },
                )

            page.route("**/api/v1/health", serve_health)
            page.route("**/api/v1/learned-retrieval", serve_readiness)
            page.route("**/api/v1/learned-retrieval/preflight", serve_preflight)
            page.route("**/api/v1/learned-retrieval/actions", serve_action)
            page.route("**/api/v1/preparation", lambda route: route.fulfill(json={
                "generation_id": generation_id,
                "documents": [],
                "corpus": copy.deepcopy(readiness.get("preparation")),
                "readiness_state": readiness["overall_state"],
                "revision": (readiness.get("preparation") or {}).get("revision", 0),
            }))
            page.goto(f"http://127.0.0.1:{port}")

            panel = page.locator("#learned-retrieval-panel")
            summary_items = page.locator("#summary .summary-item")
            expect(summary_items).to_have_count(7)
            expect(summary_items.first).to_be_visible()
            expect(summary_items.first).to_have_css("border-style", "none")
            expect(summary_items.first).to_have_css("background-color", "rgba(0, 0, 0, 0)")
            expect(summary_items.first).to_have_css("padding", "0px")
            expect(panel).to_be_hidden()
            page.get_by_role("button", name=re.compile("Status and settings")).click()
            expect(panel).to_be_visible()
            expect(page.locator("#status-summary .status-summary-item")).to_have_count(7)
            items = panel.locator(".learned-readiness-item")
            expect(items).to_have_count(4)
            expect(
                items.filter(has=page.get_by_text("Local embedding model", exact=True))
            ).to_contain_text("Not checked")
            expect(
                items.filter(has=page.get_by_text("Learned passage index", exact=True))
            ).to_contain_text("Not ready")
            expect(
                items.filter(has=page.get_by_text("Internal-reference map", exact=True))
            ).to_contain_text("Ready")
            reranker = items.filter(has=page.get_by_text("Local reranker", exact=True))
            expect(reranker).to_have_count(0)
            hardening = items.filter(
                has=page.get_by_text(
                    "Document routing and local recovery",
                    exact=True,
                )
            )
            expect(hardening).to_contain_text("Not ready")
            expect(hardening).to_contain_text("unsupported_structure_scope")
            expect(hardening).to_contain_text("2 KB")
            expect(hardening).to_contain_text("dispatch 1 · reuse 2")
            expect(hardening).not_to_contain_text("PRIVATE-PHASE6-SECRET")
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

            panel.locator("summary", has_text="Recovery and diagnostics").click()
            page.get_by_role("button", name="Recheck local models").click()
            expect(page.locator("#learned-retrieval-message")).to_have_text(
                "The selected local retrieval providers are ready."
            )
            expect(
                items.filter(has=page.get_by_text("Local embedding model", exact=True))
            ).to_contain_text("Ready")

            page.get_by_role("button", name="Build learned index").click()
            expect(page.get_by_role("button", name="Cancel index build")).to_be_visible()
            assert not page_errors
            preparation_card = page.locator("#queue .preparation-card")
            expect(preparation_card).to_contain_text("Indexing passages · 36%")
            expect(preparation_card).to_contain_text("Passage index")
            expect(preparation_card).to_contain_text("Reference map")
            expect(preparation_card.locator("progress")).to_have_attribute("value", "36")
            expect(preparation_card.locator("progress")).to_have_attribute("max", "100")
            assert submitted_actions == [{"kind": "dense", "action": "build", "confirmation": None}]
            held_health: list[Route] = []
            page.unroute("**/api/v1/health")
            page.route("**/api/v1/health", lambda route: held_health.append(route))
            page.reload()
            expect(page.locator("#queue .preparation-card")).to_contain_text(
                "Indexing passages · 36%"
            )
            assert held_health
            page.unroute("**/api/v1/health")
            for route in held_health:
                serve_health(route)
            page.route("**/api/v1/health", serve_health)

            dense = readiness["dense_index"]
            assert isinstance(dense, dict)
            dense["state"] = "ready"
            dense["active_job"] = None
            dense["progress"] = None
            dense["manifest_digest"] = "sha256:" + "9" * 64
            readiness["overall_state"] = "ready"
            readiness["preparation"] = {
                "generation_id": generation_id,
                "state": "ready",
                "percent": 100,
                "active_stage": None,
                "components": [
                    copy.deepcopy(dense),
                    copy.deepcopy(readiness["internal_references"]),
                ],
                "revision": 13,
                "explanation": ("Progress measures completed preparation work, not remaining time"),
            }
            page.reload()
            expect(page.locator("#queue .preparation-card")).to_have_count(0)
            expect(page.locator("#queue")).to_contain_text("No active processing jobs.")
            expect(page.locator("#global-status")).to_contain_text("learned retrieval ready")
            expect(panel).to_contain_text("Return to BM25")
            expect(panel).to_contain_text("ragi-application-codex-semantic-v2")
            # A profile that requires the service must expose a real failure and a way to recheck.
            readiness["reranker_provider"].update(
                required=True, state="not_ready", install_name="test-reranker",
                recovery_message="Start the configured local reranker service, then recheck.",
            )
            page.reload()
            page.get_by_role("button", name=re.compile("Status and settings")).click()
            expect(reranker).to_contain_text("Not ready")
            expect(reranker).to_contain_text("test-reranker")
            expect(reranker).to_contain_text("Start the configured local reranker service")
            help_link = reranker.get_by_role("link", name="Local reranker setup instructions")
            expect(help_link).to_be_visible()
            expect(help_link).to_have_attribute("href", "/static/reranker-setup.html")
            with page.expect_popup() as help_tab:
                help_link.click()
            expect(help_tab.value.get_by_role("heading", name="Local reranker setup")).to_be_visible()
            help_tab.value.close()
            readiness["reranker_provider"]["state"] = "ready"
            readiness["reranker_provider"]["recovery_message"] = None
            panel.locator("summary", has_text="Recovery and diagnostics").click()
            page.get_by_role("button", name="Recheck local models").click()
            expect(reranker.locator(".readiness-heading")).to_have_text("Local rerankerReady")
            expect(reranker.get_by_role("link")).to_have_count(0)
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_answer_detail_v2_pending_recovery_retry_and_health_timeout(
    tmp_path: Path,
) -> None:
    root = tmp_path / "standard-only-library"
    store = _bootstrap_current_body(root)
    startup = KnowledgeBodyLifecycleService(
        KnowledgeBodyStore(root),
        FakeRecycleBinAdapter(tmp_path / "standard-only-library-trash"),
    ).classify_startup()
    assert startup.workers_admitted is True
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        reader_variant=ReaderVariant.claim_plan,
        semantic_requirement_grounder=_CountingRequirementGrounder(),
        question_requirement_planner=_SingleRequirementPlanner(),
        retrieval_profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        evidence_lane_profile=QUERY_PLANNED_EVIDENCE_LANES,
        integrated_profile=QUERY_PLANNED_WALKING_SKELETON_PROFILE,
    )
    services = DocumentLibraryServices(application)
    source = store.inbox / "answer-detail-v2-source.pdf"
    source.write_bytes(SOURCE.read_bytes())
    assert services.ingest_document(source, run_id="browser:answer-detail-v2").ingested_count == 1
    database = RagiDatabase(root)
    runtime = RagiRuntime(
        root,
        database,
        services,
        default_evidence_lane_profile_id=QUERY_PLANNED_EVIDENCE_LANES.profile_id,
    )
    app = create_app(
        root,
        runtime=runtime,
        upload_manager=UploadManager(root, database),
        repository=RepositoryReader(store.root, database),
    )
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            submitted_chat_payloads: list[dict[str, object]] = []

            def record_request(request) -> None:
                if (
                    request.method == "POST"
                    and "/api/v1/chat/sessions/" in request.url
                    and request.url.endswith("/messages")
                ):
                    submitted_chat_payloads.append(request.post_data_json)

            page.on("request", record_request)
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Chat", exact=True).click()
            expect(page.locator("#answer-detail-controls")).to_have_attribute(
                "data-answer-detail-capability",
                "standard-only",
            )
            page.locator("#question").fill("What is the synthetic source entry?")
            page.get_by_role("button", name="Ask RAGI").click()
            completed_chat = page.locator('#chat-history .chat-message[data-state="completed"]')
            expect(completed_chat).to_have_count(1, timeout=10_000)
            assert submitted_chat_payloads[-1]["answer_detail"] == "standard"
            session_id = page.evaluate("localStorage.getItem('ragi.activeChatSession.v1')")

            def resubmit_with_standard(rejected_detail: str, question: str, completed_count: int):
                pending = page.locator('[data-local-pending="true"]')
                expect(pending.locator(".pending-error")).to_contain_text(
                    "This profile cannot use the saved answer detail."
                )
                assert submitted_chat_payloads[-1]["answer_detail"] == rejected_detail
                expect(completed_chat).to_have_count(completed_count)
                expect(page.locator("#question")).to_have_value(question)
                pending.get_by_role("button", name="Discard").click()
                expect(page.locator("#question")).to_have_value(question)
                page.get_by_role("button", name="Ask RAGI").click()
                expect(completed_chat).to_have_count(completed_count + 1, timeout=10_000)
                assert submitted_chat_payloads[-1]["answer_detail"] == "standard"
                assert page.evaluate("sessionStorage.getItem('ragi.pendingChatAttempt.v1')") is None


            page.evaluate(
                """({sessionId, profileId}) => {
                  sessionStorage.setItem('ragi.pendingChatAttempt.v1', JSON.stringify({
                    session_id: sessionId,
                    question: 'What is the unsupported recovered question?',
                    profile_id: profileId,
                    answer_detail: 'expanded',
                    idempotency_key: crypto.randomUUID(),
                    status: 'sending'
                  }));
                }""",
                {
                    "sessionId": session_id,
                    "profileId": QUERY_PLANNED_EVIDENCE_LANES.profile_id,
                },
            )
            page.reload()
            page.get_by_role("tab", name="Chat", exact=True).click()
            completed_chat = page.locator('#chat-history .chat-message[data-state="completed"]')
            resubmit_with_standard("expanded", "What is the unsupported recovered question?", 1)

            page.evaluate(
                """({sessionId, profileId}) => {
                  sessionStorage.setItem('ragi.pendingChatAttempt.v1', JSON.stringify({
                    session_id: sessionId,
                    question: 'What is the unsupported failed retry question?',
                    profile_id: profileId,
                    answer_detail: 'brief',
                    idempotency_key: crypto.randomUUID(),
                    status: 'failed',
                    error: 'Test-owned interrupted admission'
                  }));
                }""",
                {
                    "sessionId": session_id,
                    "profileId": QUERY_PLANNED_EVIDENCE_LANES.profile_id,
                },
            )
            page.reload()
            page.get_by_role("tab", name="Chat", exact=True).click()
            page.get_by_role("button", name="Retry", exact=True).click()
            completed_chat = page.locator('#chat-history .chat-message[data-state="completed"]')
            resubmit_with_standard("brief", "What is the unsupported failed retry question?", 2)

            unavailable_page = browser.new_page()
            blocked_payloads: list[dict[str, object]] = []

            def record_blocked_request(request) -> None:
                if (
                    request.method == "POST"
                    and "/api/v1/chat/sessions/" in request.url
                    and request.url.endswith("/messages")
                ):
                    blocked_payloads.append(request.post_data_json)

            unavailable_page.on("request", record_blocked_request)
            unavailable_page.route("**/api/v1/health", lambda route: route.abort())
            unavailable_page.goto(f"http://127.0.0.1:{port}")
            unavailable_page.get_by_role("tab", name="Chat", exact=True).click()
            unavailable_page.locator("#question").fill(
                "Should not submit without a capability decision"
            )
            unavailable_page.get_by_role("button", name="Ask RAGI").click()
            expect(unavailable_page.locator("#chat-session-status")).to_have_text(
                "Answer detail options could not be confirmed. "
                "Check the application status and try again.",
                timeout=6_000,
            )
            assert blocked_payloads == []
            assert unavailable_page.get_by_role("button", name="Ask RAGI").is_enabled()
            assert (
                unavailable_page.evaluate("sessionStorage.getItem('ragi.pendingChatAttempt.v1')")
                is None
            )
            unavailable_page.close()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_answer_detail_supported_profile_persists_submits_and_reports_bounding(
    tmp_path: Path,
) -> None:
    root = tmp_path / "supported-library"
    store = _bootstrap_current_body(root)
    application = DocumentLibraryApplication(
        store,
        reconstructor=_FixtureReconstructor(),
        now=_Clock(),
        reader_variant=ReaderVariant.claim_plan,
        semantic_requirement_grounder=_CountingRequirementGrounder(),
        question_requirement_planner=_SingleRequirementPlanner(),
        retrieval_profile=RAGI_PARAGRAPH_CHILD_PARENT_PROFILE,
        evidence_lane_profile=QUERY_PLANNED_EVIDENCE_LANES,
        integrated_profile=QUERY_PLANNED_WALKING_SKELETON_PROFILE,
    )
    services = DocumentLibraryServices(application)
    source = store.inbox / "answer-detail-source.pdf"
    source.write_bytes(SOURCE.read_bytes())
    assert services.ingest_document(source, run_id="browser:answer-detail").ingested_count == 1
    answer_question = services.answer_question

    def answer_question_with_bounded_detail(*args, **kwargs):
        report = answer_question(*args, **kwargs)
        sessions = tuple(
            session.model_copy(
                update={
                    "questions": tuple(
                        question.model_copy(
                            update={
                                "requested_answer_detail": question.requested_answer_detail,
                                "effective_answer_detail": (
                                    AnswerDetailPreference.standard
                                    if question.requested_answer_detail
                                    == AnswerDetailPreference.expanded
                                    else question.requested_answer_detail
                                ),
                                "answer_detail_policy_id": (
                                    "ragi-answer-detail-standard.v1"
                                    if question.requested_answer_detail
                                    == AnswerDetailPreference.expanded
                                    else (
                                        "ragi-answer-detail-"
                                        f"{question.requested_answer_detail.value}.v1"
                                    )
                                ),
                                "answer_detail_resolution_reason": (
                                    "The available evidence supported a bounded Standard answer."
                                    if question.requested_answer_detail
                                    == AnswerDetailPreference.expanded
                                    else None
                                ),
                            }
                        )
                        for question in session.questions
                    )
                }
            )
            for session in report.sessions
        )
        return report.model_copy(update={"sessions": sessions})

    services.answer_question = answer_question_with_bounded_detail  # type: ignore[method-assign]
    database = RagiDatabase(root)
    runtime = RagiRuntime(
        root,
        database,
        services,
        default_evidence_lane_profile_id=QUERY_PLANNED_EVIDENCE_LANES.profile_id,
        answer_detail_supported=True,
    )
    app = create_app(
        root,
        runtime=runtime,
        upload_manager=UploadManager(root, database),
        repository=RepositoryReader(store.root, database),
    )
    health_ready = threading.Event()

    @app.middleware("http")
    async def delay_initial_health(request, call_next):
        if request.url.path == "/api/v1/health":
            assert await asyncio.to_thread(health_ready.wait, 15)
        return await call_next(request)

    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            submitted_chat_payloads: list[dict[str, object]] = []

            def record_request(request) -> None:
                if (
                    request.method == "POST"
                    and "/api/v1/chat/sessions/" in request.url
                    and request.url.endswith("/messages")
                ):
                    submitted_chat_payloads.append(request.post_data_json)

            page.on("request", record_request)
            page.add_init_script("localStorage.setItem('ragi.answerDetail.v1', 'expanded')")
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Chat", exact=True).click()
            controls = page.locator("#answer-detail-controls")
            answer_detail = page.locator("#answer-detail")
            expanded = answer_detail.locator('option[value="expanded"]')
            expect(controls).to_have_attribute(
                "data-answer-detail-capability",
                "loading",
            )
            assert answer_detail.input_value() == "expanded"
            assert answer_detail.is_disabled()
            assert expanded.is_disabled()
            page.locator("#question").fill("What is the synthetic source entry?")
            page.get_by_role("button", name="Ask RAGI").click()
            expect(page.locator("#chat-session-status")).to_have_text(
                "Confirming the available answer detail options…"
            )
            assert submitted_chat_payloads == []
            assert page.evaluate("localStorage.getItem('ragi.answerDetail.v1')") == "expanded"
            health_ready.set()
            expect(controls).to_have_attribute(
                "data-answer-detail-capability",
                "adaptive",
            )
            brief = answer_detail.locator('option[value="brief"]')
            standard = answer_detail.locator('option[value="standard"]')
            assert answer_detail.is_enabled()
            assert brief.is_enabled()
            assert standard.is_enabled()
            assert expanded.is_enabled()
            expect(page.locator("#answer-detail-status")).to_have_text("")
            completed_chat = page.locator('#chat-history .chat-message[data-state="completed"]')
            expect(completed_chat).to_have_count(1, timeout=10_000)
            assert submitted_chat_payloads[-1]["answer_detail"] == "expanded"
            expect(completed_chat.get_by_role("button", name="Expand answer")).to_have_count(0)
            assert answer_detail.input_value() == "expanded"
            assert page.evaluate("localStorage.getItem('ragi.answerDetail.v1')") == "expanded"

            composer = page.locator("#question-composer")
            expect(composer).to_be_visible()
            page.locator("#question").focus()
            assert composer.evaluate("element => getComputedStyle(element).outlineStyle") == "none"
            assert (
                page.locator("#question").evaluate(
                    "element => getComputedStyle(element).outlineStyle"
                )
                == "none"
            )
            assert (
                page.locator("#question").evaluate("element => element.parentElement.id")
                == "question-composer"
            )
            assert controls.evaluate("element => element.parentElement.className") == (
                "question-composer-footer"
            )
            ask_button = composer.get_by_role("button", name="Ask RAGI")
            assert ask_button.evaluate("element => element.parentElement.className") == (
                "chat-actions"
            )
            # Read both controls together because updating the history above can move the composer.
            composer_geometry = """element => {
              const controls = element.querySelector('#answer-detail-controls');
              const chooser = controls.querySelector('select');
              const ask = element.querySelector('button[type="submit"]');
              return {
                controls: controls.getBoundingClientRect().toJSON(),
                ask: ask.getBoundingClientRect().toJSON(),
                chooserWidth: chooser.getBoundingClientRect().width,
                fits: controls.scrollWidth <= controls.clientWidth,
              };
            }"""
            desktop_layout = composer.evaluate(composer_geometry)
            assert desktop_layout["ask"]["left"] >= desktop_layout["controls"]["right"]
            assert desktop_layout["ask"]["top"] >= desktop_layout["controls"]["top"]
            assert desktop_layout["ask"]["bottom"] <= desktop_layout["controls"]["bottom"]
            assert 0 < desktop_layout["chooserWidth"] <= 360
            assert desktop_layout["ask"]["height"] > 0
            assert controls.locator("label").get_attribute("class") == "visually-hidden"
            assert answer_detail.get_attribute("aria-label") is None

            page.set_viewport_size({"width": 390, "height": 844})
            compact_layout = composer.evaluate(composer_geometry)
            assert compact_layout["fits"] is True
            assert 0 < compact_layout["chooserWidth"] <= 358
            assert compact_layout["ask"]["height"] > 0
            assert compact_layout["ask"]["top"] >= compact_layout["controls"]["bottom"]
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            page.set_viewport_size({"width": 1280, "height": 720})

            resolution = completed_chat.locator(".answer-detail-resolution")
            expect(resolution).to_contain_text("Requested Expanded")
            expect(resolution).to_contain_text("delivered Standard")
            expect(resolution).to_contain_text(
                "The available evidence supported a bounded Standard answer."
            )
            technical = completed_chat.locator('details[data-disclosure="technical"]')
            technical.locator(":scope > summary").click()
            trace = technical.locator("dl.chat-metadata")
            assert (
                trace.get_by_text("Requested detail", exact=True)
                .locator("xpath=following-sibling::dd")
                .text_content()
                == "expanded"
            )
            assert (
                trace.get_by_text("Effective detail", exact=True)
                .locator("xpath=following-sibling::dd")
                .text_content()
                == "standard"
            )
            assert (
                trace.get_by_text("Detail resolution", exact=True)
                .locator("xpath=following-sibling::dd")
                .text_content()
                == "The available evidence supported a bounded Standard answer."
            )

            page.get_by_role("button", name="New session").click()
            answer_detail.select_option("brief")
            assert answer_detail.input_value() == "brief"
            assert page.evaluate("localStorage.getItem('ragi.answerDetail.v1')") == "brief"
            status_button = page.get_by_role("button", name=re.compile("Status and settings"))
            status_button.click()
            page.locator("#expert-controls-title").click()
            graph_toggle = page.locator("#graph-routing-enabled")
            page.locator("#exact-memory-shortcut-enabled").check()
            graph_toggle.uncheck()
            non_default_profile = evaluation_lane_profile(
                answer_memory_enabled=True,
                graph_routing_enabled=False,
                fresh_retrieval_enabled=True,
            )
            expect(page.locator("#evidence-profile-status")).to_contain_text("Evaluation profile")
            page.get_by_role("button", name="Close status and settings").click()
            page.locator("#question").fill("What is the synthetic source entry?")
            page.get_by_role("button", name="Ask RAGI").click()
            completed_chat = page.locator('#chat-history .chat-message[data-state="completed"]')
            expect(completed_chat).to_have_count(1, timeout=10_000)
            assert submitted_chat_payloads[-1]["answer_detail"] == "brief"
            assert submitted_chat_payloads[-1]["evidence_lane_profile_id"] == (
                non_default_profile.profile_id
            )
            brief_message_id = completed_chat.get_attribute("data-message-id")
            expand_button = completed_chat.get_by_role("button", name="Expand answer")
            expand_description = completed_chat.locator(".expand-answer p")
            expand_button_box = expand_button.bounding_box()
            expand_description_box = expand_description.bounding_box()
            assert expand_button_box is not None
            assert expand_description_box is not None
            assert expand_button_box["height"] <= 24
            assert (
                abs(
                    expand_button_box["y"]
                    + expand_button_box["height"] / 2
                    - expand_description_box["y"]
                    - expand_description_box["height"] / 2
                )
                <= 1
            )
            expand_button.click()
            expect(completed_chat).to_have_count(2, timeout=10_000)
            assert submitted_chat_payloads[-1]["answer_detail"] == "standard"
            assert submitted_chat_payloads[-1]["expand_from_message_id"] == brief_message_id
            assert submitted_chat_payloads[-1]["evidence_lane_profile_id"] == (
                non_default_profile.profile_id
            )

            status_button.click()
            page.get_by_role("button", name="Restore recommended settings").click()
            assert graph_toggle.is_checked()
            expect(page.locator("#evidence-profile-status")).to_contain_text("Recommended profile")
            page.get_by_role("button", name="Close status and settings").click()

            page.get_by_role("button", name="New session").click()
            answer_detail.select_option("standard")
            assert answer_detail.input_value() == "standard"
            page.locator("#question").fill("What is the synthetic source entry?")
            page.get_by_role("button", name="Ask RAGI").click()
            completed_chat = page.locator('#chat-history .chat-message[data-state="completed"]')
            expect(completed_chat).to_have_count(1, timeout=10_000)
            assert submitted_chat_payloads[-1]["answer_detail"] == "standard"
            assert submitted_chat_payloads[-1]["expand_from_message_id"] is None
            assert submitted_chat_payloads[-1]["evidence_lane_profile_id"] == (
                QUERY_PLANNED_EVIDENCE_LANES.profile_id
            )

            page.get_by_role("button", name="New session").click()
            expect(page.locator("#chat-history article.chat-message")).to_have_count(0)
            answer_detail.select_option("expanded")
            assert answer_detail.input_value() == "expanded"
            assert page.evaluate("localStorage.getItem('ragi.answerDetail.v1')") == "expanded"
            page.reload()
            page.get_by_role("tab", name="Chat", exact=True).click()
            expect(controls).to_have_attribute(
                "data-answer-detail-capability",
                "adaptive",
            )
            assert answer_detail.input_value() == "expanded"
            page.locator("#question").fill("What is the synthetic source entry?")
            page.get_by_role("button", name="Ask RAGI").click()
            completed_chat = page.locator('#chat-history .chat-message[data-state="completed"]')
            expect(completed_chat).to_have_count(1, timeout=10_000)
            assert submitted_chat_payloads[-1]["answer_detail"] == "expanded"
            adaptive_session_id = page.evaluate("localStorage.getItem('ragi.activeChatSession.v1')")
            page.evaluate(
                """({sessionId, profileId}) => {
                  sessionStorage.setItem('ragi.pendingChatAttempt.v1', JSON.stringify({
                    session_id: sessionId,
                    question: 'What is the recovered adaptive question?',
                    profile_id: profileId,
                    answer_detail: 'expanded',
                    idempotency_key: crypto.randomUUID(),
                    status: 'sending'
                  }));
                }""",
                {
                    "sessionId": adaptive_session_id,
                    "profileId": QUERY_PLANNED_EVIDENCE_LANES.profile_id,
                },
            )
            page.reload()
            page.get_by_role("tab", name="Chat", exact=True).click()
            completed_chat = page.locator('#chat-history .chat-message[data-state="completed"]')
            expect(completed_chat).to_have_count(2, timeout=10_000)
            assert submitted_chat_payloads[-1]["answer_detail"] == "expanded"
            assert page.evaluate("sessionStorage.getItem('ragi.pendingChatAttempt.v1')") is None

            repeated_configuration_mutations = page.evaluate(
                """async () => {
                  const chatUrl = performance.getEntriesByType('resource').find(
                    entry => new URL(entry.name).pathname === '/static/chat.js'
                  ).name;
                  const chat = await import(chatUrl);
                  const controls = document.querySelector('#answer-detail-controls');
                  const status = document.querySelector('#answer-detail-status');
                  const observer = new MutationObserver(() => {});
                  observer.observe(controls, {
                    attributes: true, childList: true, subtree: true, characterData: true
                  });
                  observer.observe(status, {
                    attributes: true, childList: true, subtree: true, characterData: true
                  });
                  chat.configureAnswerDetail({
                    answer_detail_supported: true,
                    answer_detail_modes: ['brief', 'standard', 'expanded']
                  });
                  const count = observer.takeRecords().length;
                  observer.disconnect();
                  return count;
                }"""
            )
            assert repeated_configuration_mutations == 0
            capability_boundaries = page.evaluate(
                """async () => {
                  const chatUrl = performance.getEntriesByType('resource').find(
                    entry => new URL(entry.name).pathname === '/static/chat.js'
                  ).name;
                  const chat = await import(chatUrl);
                  const snapshot = () => ({
                    capability: document.querySelector('#answer-detail-controls')
                      .dataset.answerDetailCapability,
                    saved: localStorage.getItem('ragi.answerDetail.v1'),
                    briefDisabled: document.querySelector(
                      '#answer-detail option[value="brief"]'
                    ).disabled,
                    standardChecked: document.querySelector('#answer-detail').value
                      === 'standard',
                    expandedDisabled: document.querySelector(
                      '#answer-detail option[value="expanded"]'
                    ).disabled,
                    status: document.querySelector('#answer-detail-status').textContent
                  });
                  chat.configureAnswerDetail({
                    answer_detail_supported: true,
                    answer_detail_modes: ['brief', 'standard', 'brief', 'foreign']
                  });
                  const partial = snapshot();
                  chat.configureAnswerDetail({
                    answer_detail_supported: true,
                    answer_detail_modes: 'malformed'
                  });
                  const malformed = snapshot();
                  chat.configureAnswerDetail({answer_detail_supported: true});
                  const missing = snapshot();
                  chat.configureAnswerDetail({
                    answer_detail_supported: true,
                    answer_detail_modes: []
                  });
                  return {partial, malformed, missing, empty: snapshot()};
                }"""
            )
            assert capability_boundaries["partial"] == {
                "capability": "adaptive",
                "saved": "standard",
                "briefDisabled": False,
                "standardChecked": True,
                "expandedDisabled": True,
                "status": (
                    "This profile provides Brief and Standard answers. Expanded is unavailable."
                ),
            }
            assert capability_boundaries["malformed"] == {
                "capability": "standard-only",
                "saved": "standard",
                "briefDisabled": True,
                "standardChecked": True,
                "expandedDisabled": True,
                "status": (
                    "This application profile provides Standard answers only. "
                    "Brief and Expanded are available with adaptive profiles."
                ),
            }
            assert capability_boundaries["missing"] == capability_boundaries["malformed"]
            assert capability_boundaries["empty"] == capability_boundaries["malformed"]
            browser.close()
    finally:
        health_ready.set()
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
@pytest.mark.parametrize(
    "selection", ["configured_default", "settings_failure", "explicit_original"]
)
def test_upload_waits_for_server_extractor_or_an_explicit_selection(
    tmp_path: Path, selection: str
) -> None:
    root = tmp_path / "extractor-race-browser"
    _bootstrap_current_body(root)
    policy = tmp_path / "marker-policy.json"
    policy.write_text('{"files":{}}')
    app = create_app(
        root,
        pdf_extractor="marker",
        marker_policy=policy,
        run_workers=False,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "trash"),
    )
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page()
            settings_routes = []
            uploads = []
            page.route("**/api/v1/ingestion-settings", lambda route: settings_routes.append(route))
            page.on(
                "request",
                lambda request: (
                    uploads.append(request) if request.url.endswith("/api/v1/uploads") else None
                ),
            )
            page.goto(f"http://127.0.0.1:{port}")
            page.locator('.nav-button[data-view="documents"]').click()
            expect(page.locator("#pdf-extractor")).to_have_value("")
            if selection == "explicit_original":
                page.locator("#pdf-extractor").select_option("original")
            page.locator("#pdf-file").set_input_files(SOURCE)
            page.wait_for_timeout(100)
            if selection != "explicit_original":
                assert not uploads
            assert len(settings_routes) == 1
            if selection == "configured_default":
                settings_routes[0].fulfill(
                    status=200,
                    content_type="application/json",
                    body='{"default_extractor":"marker"}',
                )
                expect(page.locator("#upload-result")).to_contain_text("Uploaded.")
            else:
                settings_routes[0].fulfill(
                    status=503, content_type="application/json", body='{"detail":"unavailable"}'
                )
                if selection == "settings_failure":
                    expect(page.locator("body")).to_contain_text("Choose an extractor explicitly")
                    assert not uploads
                else:
                    expect(page.locator("#upload-result")).to_contain_text("Uploaded.")
            if selection != "settings_failure":
                records = app.state.runtime.database.list_jobs()
                assert len(records) == 1
                upload = app.state.runtime.database.get_upload(records[0].upload_id)
                assert upload.preparation.extractor == (
                    "marker" if selection == "configured_default" else "original"
                )
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
@pytest.mark.parametrize("saved_topics", (False, True), ids=("regular-chat", "saved-topics"))
def test_working_understanding_updates_and_reopens_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved_topics: bool,
) -> None:
    from dataclasses import replace

    from super_rag.retrieval.semantic_capabilities import SemanticQuestionPlanner
    from super_rag.runtime.executor import DeterministicRequestRunner
    from super_rag.semantic.profiles import (
        CODEX_SEMANTIC_PROFILE_V62_ID,
        semantic_pipeline_profile_by_id,
    )

    root = tmp_path / "saved-scope-working-understanding"
    store = _bootstrap_current_body(root)
    application = DocumentLibraryApplication(
        store, reconstructor=_FixtureReconstructor(), now=_Clock(), reader_variant=ReaderVariant.claim_plan,
        question_requirement_planner=None if saved_topics else _SingleRequirementPlanner(),
        semantic_requirement_grounder=None if saved_topics else _CountingRequirementGrounder(),
        evidence_lane_profile=QUERY_PLANNED_EVIDENCE_LANES,
        semantic_pipeline_profile=(
            semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V62_ID) if saved_topics else None
        ),
    )
    application.initialize()
    (store.inbox / "source.pdf").write_bytes(SOURCE.read_bytes())
    assert application.process_inbox(run_id="working-understanding:source").ingested_count == 1
    database = RagiDatabase(root)
    runtime = RagiRuntime(
        root, database, DocumentLibraryServices(application),
        default_evidence_lane_profile_id=QUERY_PLANNED_EVIDENCE_LANES.profile_id,
    )
    app = create_app(
        root, runtime=runtime, upload_manager=UploadManager(root, database),
        repository=RepositoryReader(store.root, database), project_selection_enabled=saved_topics,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "working-understanding-trash"), run_workers=False,
    )
    lifecycle = app.state.knowledge_body_lifecycle
    pointer = runtime.knowledge_bodies.read_active_pointer()
    assert pointer is not None
    saved = lifecycle.save(
        KnowledgeBodyLifecycleCommand(
            idempotency_key="topic-for-working-understanding", expected_body_id=pointer.body_id,
            expected_working_instance_id=pointer.working_instance_id,
            expected_pointer_digest=pointer.pointer_digest,
        ),
        display_name="Research topic", updated_at="2026-11-18T13:00:00Z",
    ).saved_version
    assert saved is not None

    def fixture_plan(self, *, user_query, corpus_document_ids, corpus_document_names, **kwargs):
        assert len(corpus_document_ids) == 1
        assert corpus_document_names == ("source.pdf",)
        return _SingleRequirementPlanner().plan(user_query=user_query).model_copy(update={
            "user_goal": "Explain the synthetic source entry.",
            "scope_and_depth": "Use the selected saved edition.",
        })

    monkeypatch.setattr(SemanticQuestionPlanner, "plan", fixture_plan)
    finish_search = threading.Event()
    searching = threading.Event()
    record_progress = database.record_chat_progress

    def pause_after_planning(job_id, update, *, occurred_at):
        event = record_progress(job_id, update, occurred_at=occurred_at)
        if update.working_context is not None:
            searching.set()
            assert finish_search.wait(timeout=30), "test did not release the search"
        return event

    monkeypatch.setattr(database, "record_chat_progress", pause_after_planning)
    real_run = DeterministicRequestRunner.run

    def run_fixture_answer(runner, request):
        local_runner = DeterministicRequestRunner(
            providers=runner.providers, progress=runner.progress, report_retrieval_progress=False,
        )
        return real_run(local_runner, replace(request, semantic_authoritative=False))

    if saved_topics:
        monkeypatch.setattr(DeterministicRequestRunner, "run", run_fixture_answer)
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    question = "What is the synthetic source entry?"
    completed_jobs = []
    worker = threading.Thread(
        target=lambda: completed_jobs.append(runtime.process_one(JobKind.chat)), daemon=True,
    )
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}")
            topics = page.get_by_role("tab", name="Topics", exact=True)
            chat = page.get_by_role("tab", name="Chat", exact=True)
            topics.click()
            if saved_topics:
                page.get_by_role("checkbox", name="Research topic", exact=True).check()
                page.get_by_role("button", name=re.compile(r"^Ask selected (topics|projects)$", re.I)).click()
            else:
                chat.click()
            page.get_by_label("Search effort").select_option("thorough")
            page.get_by_role("textbox", name="Question").fill(question)
            with page.expect_response(lambda response:
                response.request.method == "POST" and response.url.endswith("/messages")
            ) as posted:
                page.get_by_role("button", name="Ask RAGI", exact=True).click()
            assert posted.value.status == 202, posted.value.text()
            sent = posted.value.request.post_data_json
            assert sent["effort"] == "thorough"
            if saved_topics:
                assert sent["project_ids"] == [saved.body_id]
            else:
                assert "project_ids" not in sent
            message_id = posted.value.json()["message_id"]
            policy = database.chat_execution_policy(message_id)
            assert policy is not None and policy.effective_effort == "thorough"
            assert policy.budget.max_retrieval_rounds == 4 and policy.retrieval_depth == 19
            message = page.locator(f'[data-message-id="{message_id}"]')
            panel = message.locator(".evidence-working-context")
            expect(panel).to_contain_text("when the reviewed plan is ready")
            worker.start()
            assert searching.wait(timeout=10), "the chat worker did not finish planning"
            planned = "Use the selected saved edition." if saved_topics else "one source-bound sentence"
            expect(panel).to_contain_text(planned)
            expect(panel.locator(".research-components li")).to_have_text("the synthetic source entry")
            expect(message.get_by_text("RAGI is working", exact=True)).to_be_visible()

            page.reload()
            expect(panel).to_contain_text(planned)
            expect(message.get_by_text("RAGI is working", exact=True)).to_be_visible()
            finish_search.set()
            worker.join(timeout=15)
            assert completed_jobs[0].state == JobState.completed
            expect(message).to_have_attribute("data-state", "completed")
            recorded = database.get_message(message_id)
            assert recorded.answer_text
            assert recorded.citations
            if saved_topics:
                assert recorded.citations[0].saved_project.version_id == saved.version_id
            else:
                assert recorded.citations[0].saved_project is None

            from super_rag.ragi.knowledge_body_lifecycle import DirtyBodyDecision

            current = runtime.knowledge_bodies.read_active_pointer()
            assert current is not None
            lifecycle.new_body(
                KnowledgeBodyLifecycleCommand(
                    idempotency_key="working-understanding-switch",
                    expected_body_id=current.body_id,
                    expected_working_instance_id=current.working_instance_id,
                    expected_pointer_digest=current.pointer_digest,
                    dirty_decision=DirtyBodyDecision.discard_current,
                ),
                updated_at="2026-11-18T13:10:00Z",
            )
            page.reload()
            chat.click()
            page.get_by_role("button", name=f"Open chat: {question}").click()
            expect(page.locator("#chat-session-notice")).to_contain_text("earlier topic or working copy")
            message.get_by_text("How RAGI built this answer", exact=True).click()
            expect(panel).to_contain_text(planned)
            message.get_by_text("Technical details", exact=True).click()
            expect(message.locator("[data-chat-effort-receipt]")).to_have_text("Thorough")
            assert database.get_message(message_id) == recorded
            browser.close()
    finally:
        finish_search.set()
        if worker.ident is not None:
            worker.join(timeout=15)
        server.should_exit = True
        server_thread.join(timeout=10)
        assert not server_thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
@pytest.mark.usefixtures("synthetic_pdf_reconstruction")
def test_saved_project_selection_changes_only_the_next_question(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from super_rag.ragi.contracts import SavedProjectVersion
    from super_rag.ragi.conversation import (
        ConversationContextRole,
        ConversationRelationship,
        ConversationResolutionProposal,
        validate_conversation_resolution,
    )
    from super_rag.ragi.knowledge_body import (
        KnowledgeBodyLineage,
        build_active_body_closure,
        make_knowledge_body_manifest,
        new_body_id,
        new_body_version_id,
    )
    from super_rag.ragi.saved_project_search import prepare_saved_project_index
    from tests.unit import test_super_rag_document_library as fixtures

    template = fixtures.GOLDEN
    source_fixture = json.loads((template / "document-ir.json").read_text())
    fixture_dir = tmp_path / "project-reconstruction"
    fixture_dir.mkdir()
    (fixture_dir / "reconstruction.json").write_bytes((template / "reconstruction.json").read_bytes())
    monkeypatch.setattr(fixtures, "GOLDEN", fixture_dir)

    root = tmp_path / "project-chat-browser"
    _bootstrap_current_body(root)
    app = create_app(root, project_selection_enabled=True, run_workers=False)
    runtime = app.state.runtime
    active_before = runtime.knowledge_bodies.active_pointer_path.read_bytes()
    interpretations = []

    def interpret(*, raw_question, context, **_kwargs):
        previous, = context.turns
        assert previous.binding.role == ConversationContextRole.interpretation_only
        assert previous.answer_text is None
        interpretations.append(previous.binding.message_id)
        return validate_conversation_resolution(
            raw_question=raw_question, context=context,
            proposal=ConversationResolutionProposal.create(
                relationship=ConversationRelationship.elaborate,
                resolved_question="What are the benefits of heat pumps?",
                referenced_message_ids=(previous.binding.message_id,),
                factual_candidate_message_ids=(),
                clarification_question=None, reason_code="fixture_topic_follow_up",
            ),
        )

    monkeypatch.setattr(runtime.services, "resolve_conversation", interpret)
    monkeypatch.setattr(runtime.services, "conversation_resolution_enabled", lambda: True)

    def save_fixture_project(title: str, filename: str, claim: str) -> SavedProjectVersion:
        for element in source_fixture["elements"]:
            if element["element_type"] == "paragraph":
                element["text"] = claim
        (fixture_dir / "document-ir.json").write_text(json.dumps(source_fixture))
        store = DocumentLibraryStore(tmp_path / title)
        library = DocumentLibraryApplication(store, reconstructor=_FixtureReconstructor())
        library.initialize()
        source = store.inbox / filename
        source.write_bytes(SOURCE.read_bytes() + f"\n% {title}\n".encode())
        assert library.process_document(source, run_id=f"inbox:{title}").ingested_count == 1
        snapshot = store.active_snapshot()
        assert snapshot is not None
        manifest = make_knowledge_body_manifest(
            body_id=new_body_id(), version_id=new_body_version_id(),
            source_working_instance_id=new_body_instance_id(), display_name=title,
            created_at="2026-08-17T16:00:00Z", lineage=KnowledgeBodyLineage(),
            closure=build_active_body_closure(store.root),
            corpus_generation_id=snapshot.generation.generation_id,
            wiki_generation_id=None, question_graph_generation_id=None, document_count=1,
        )
        package = runtime.knowledge_bodies.publish_package(source_body_root=store.root, manifest=manifest)
        runtime.database.project_knowledge_body_package(
            package_path=package, manifest=manifest, projected_at=manifest.created_at,
        )
        project = SavedProjectVersion(
            project_id=manifest.body_id, title=title, version_id=manifest.version_id,
            manifest_digest=manifest.digest, corpus_generation_id=manifest.corpus_generation_id,
        )
        prepare_saved_project_index(runtime.knowledge_bodies, project, runtime.saved_search_profile)
        return project

    energy = save_fixture_project(
        "Energy", "energy.pdf", "Heat pumps reduce household emissions when electricity is low carbon."
    )
    policy = save_fixture_project(
        "Policy", "policy.pdf", "Heat pumps have lower installation costs when public grants cover upfront payments."
    )
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1024, "height": 740})
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Topics", exact=True).click()
            working_card = page.get_by_role("article", name="Unsaved work")
            saved_card = page.locator("article.topic-card").filter(
                has=page.get_by_role("heading", name="Energy", exact=True),
            )
            pause_topic = working_card.get_by_role("button", name="Pause modifications", exact=True)
            resume_topic = working_card.get_by_role("button", name="Resume modifications", exact=True)
            expect(saved_card.get_by_role("button", name="Pause modifications", exact=True)).to_have_count(0)
            pause_topic.hover()
            note = working_card.get_by_text("Frees memory used for search", exact=False)
            expect(note).to_be_visible()
            expect(note).to_contain_text("Unsaved edits stay in place.")
            page.keyboard.press("Escape")
            expect(note).to_be_hidden()
            working_card.get_by_role("button", name="End modifications", exact=True).focus()
            page.keyboard.press("Tab")
            expect(pause_topic).to_be_focused()
            expect(note).to_be_visible()

            page.get_by_label("Topic title").fill("Unsaved working title")
            with page.expect_request(lambda request: request.method == "PUT" and request.url.endswith("/pause")) as paused:
                pause_topic.click()
            assert paused.value.post_data_json == {
                "paused": True,
                "expected_body_id": runtime.knowledge_bodies.read_active_pointer().body_id,
            }
            expect(resume_topic).to_be_enabled()
            expect(working_card.get_by_text("Paused", exact=True)).to_be_visible()
            expect(page.get_by_label("Topic title")).to_have_value("Unsaved working title")
            expect(working_card.get_by_role("button", name="Save as topic")).to_be_enabled()
            expect(page.get_by_role("button", name="New topic", exact=True)).to_be_disabled()
            expect(page.locator("#topics-status")).to_contain_text("Modifications paused")
            page.reload()
            expect(resume_topic).to_be_visible()
            expect(saved_card.get_by_role("button", name="Pause modifications", exact=True)).to_have_count(0)
            resume_topic.focus()
            resume_topic.press("Enter")
            expect(pause_topic).to_be_enabled()
            expect(pause_topic).to_be_focused()
            expect(page.get_by_role("button", name="New topic", exact=True)).to_be_enabled()

            count = page.locator("#topic-project-selection-count")
            ask_selected = page.get_by_role("button", name="Ask selected topics", exact=True)
            energy_card = page.locator(".topic-card").filter(has=page.get_by_role("heading", name="Energy", exact=True))
            energy_title = energy_card.get_by_role("heading", name="Energy", exact=True)
            energy_checkbox = energy_title.get_by_role("checkbox", name="Energy", exact=True)
            policy_checkbox = page.get_by_role("checkbox", name="Policy", exact=True)
            expect(count).to_have_text("0 topics selected")
            expect(ask_selected).to_be_disabled()
            expect(page.get_by_text("Your topics", exact=True)).to_have_count(0)
            expect(page.get_by_text("Each topic keeps its documents and Wiki graph together.", exact=True)).to_have_count(0)
            help_button = page.get_by_role("button", name="Help with loading and selecting topics", exact=True)
            for width in (1024, 320):
                page.set_viewport_size({"width": width, "height": 740})
                help_box = help_button.bounding_box()
                count_box = count.bounding_box()
                action_box = ask_selected.bounding_box()
                assert help_box is not None and count_box is not None and action_box is not None
                assert help_box["x"] + help_box["width"] <= count_box["x"]
                assert count_box["x"] + count_box["width"] <= action_box["x"]
                assert action_box["x"] + action_box["width"] <= width - 16
                center = help_box["y"] + help_box["height"] / 2
                assert count_box["y"] + count_box["height"] / 2 == pytest.approx(center, abs=1)
                assert action_box["y"] + action_box["height"] / 2 == pytest.approx(center, abs=1)
            page.set_viewport_size({"width": 1024, "height": 740})
            expect(energy_title).to_have_text("Energy")
            expect(energy_card).to_have_css("background-color", "rgb(255, 255, 255)")
            checkbox_box = energy_checkbox.bounding_box()
            title_box = energy_title.get_by_text("Energy", exact=True).bounding_box()
            assert checkbox_box is not None and title_box is not None
            assert checkbox_box["x"] + checkbox_box["width"] < title_box["x"]
            assert checkbox_box["width"] == pytest.approx(13 * 1.3, abs=0.1)
            assert checkbox_box["height"] == pytest.approx(13 * 1.3, abs=0.1)

            energy_title.get_by_text("Energy", exact=True).click()
            expect(energy_checkbox).to_be_checked()
            expect(count).to_have_text("1 topic selected")
            expect(energy_card).to_have_css("background-color", "rgb(239, 250, 242)")
            energy_checkbox.press("Space")
            expect(energy_checkbox).not_to_be_checked()
            expect(count).to_have_text("0 topics selected")
            expect(energy_card).to_have_css("background-color", "rgb(255, 255, 255)")
            expect(ask_selected).to_be_disabled()

            chat_tab = page.get_by_role("tab", name="Chat", exact=True)
            topics_tab = page.get_by_role("tab", name="Topics", exact=True)
            chat_tab.click()
            expect(page.get_by_role("textbox", name="Question")).to_be_disabled()
            expect(page.get_by_role("button", name="Ask RAGI", exact=True)).to_be_disabled()
            expect(page.locator("#chat-topic-selection-guidance")).to_contain_text("Tick at least one topic")
            # Alternate submit actions must obey the same guard as the disabled button.
            page.locator("#question").evaluate("(field) => { field.value = 'A blocked question'; }")
            page.locator("#chat-form").evaluate("form => form.requestSubmit()")
            expect(page.locator("#chat-session-status")).to_contain_text("Tick at least one topic")
            expect(page.locator("#chat-history article.chat-message")).to_have_count(0)
            topics_tab.click()

            energy_checkbox.check()
            policy_checkbox.check()
            expect(count).to_have_text("2 topics selected")
            chat_tab.click()
            expect(page.locator("#chat-project-selection-summary")).to_have_text("— Energy, Policy")
            expect(page.get_by_role("button", name="Ask RAGI", exact=True)).to_be_enabled()
            topics_tab.click()
            ask_selected.click()
            expect(page.locator("#chat-project-selection-summary")).to_have_text("— Energy, Policy")
            page.get_by_role("textbox", name="Question").fill("What are the benefits of heat pumps?")
            page.reload()
            expect(page.get_by_role("textbox", name="Question")).to_have_value("What are the benefits of heat pumps?")
            expect(page.locator("#chat-project-selection-summary")).to_have_text("— Energy, Policy")

            def is_admission(response) -> bool:
                return response.request.method == "POST" and response.url.endswith("/messages")

            def ask(
                question: str, projects: tuple[SavedProjectVersion, ...], *, expired_session: bool = False,
            ) -> str:
                page.get_by_role("textbox", name="Question").fill(question)
                button = page.get_by_role("button", name="Ask RAGI", exact=True)
                with page.expect_response(
                    lambda response: is_admission(response) and response.status == 202, timeout=8_000,
                ) as posted:
                    if expired_session:
                        with page.expect_response(
                            lambda response: is_admission(response) and response.status == 403,
                        ) as rejected:
                            button.click()
                        assert rejected.value.json()["code"] == "csrf_invalid"
                    else:
                        button.click()
                if expired_session:
                    assert rejected.value.request.post_data_json == posted.value.request.post_data_json
                    assert rejected.value.request.header_value("idempotency-key") == (
                        posted.value.request.header_value("idempotency-key")
                    )
                    assert posted.value.request.post_data_json["project_ids"] == [project.project_id for project in projects]
                message_id = posted.value.json()["message_id"]
                disclosure = page.locator(f'[data-message-id="{message_id}"] details.project-sources')
                summary = disclosure.locator(":scope > summary")
                expect(summary).to_have_text("Selected Topics")
                summary.click()
                expect(disclosure.locator("li strong")).to_have_text([project.title for project in projects])
                expect(disclosure.locator("li code")).to_have_text([project.version_id for project in projects])
                expect(disclosure.locator("li span")).to_have_count(0)
                summary.click()
                assert runtime.process_one(JobKind.chat) is not None
                return message_id

            # Expire the browser cookie with its token still cached, without restarting
            # or replacing the API so the real security gate rejects the first attempt.
            page.evaluate("""async () => {
                const security = performance.getEntriesByType("resource")
                    .find(resource => resource.name.includes("/static/security.js"));
                const {csrfToken} = await import(security.name);
                await csrfToken();
            }""")
            page.context.clear_cookies(name="ragi_session")
            original_id = ask("What are the benefits of heat pumps?", (energy, policy), expired_session=True)
            original = runtime.database.get_message(original_id)
            messages = page.locator("#chat-history article.chat-message")
            first = messages.nth(0)
            expect(first.locator("details.project-sources summary")).to_have_text("Projects used: Energy, Policy")
            first.locator("details.project-sources summary").click()
            expect(first.locator("details.project-sources")).to_contain_text(energy.version_id)
            expect(first.locator("details.project-sources")).to_contain_text(policy.version_id)
            first.get_by_role("link", name="Go to reference 1", exact=True).first.click()
            numbered = first.locator("details.answer-references")
            expect(numbered).to_have_attribute("open", "")
            expect(numbered).to_contain_text("energy.pdf")
            expect(numbered).to_contain_text("policy.pdf")

            page.locator("#chat-project-selection summary").click()
            page.locator("#chat-project-options").get_by_role("checkbox", name="Policy", exact=True).uncheck()
            expect(page.locator("#chat-project-selection-summary")).to_have_text("— Energy")

            page.reload()
            expect(first.locator("details.project-sources summary")).to_have_text("Projects used: Energy, Policy")
            expect(page.locator("#chat-project-selection-summary")).to_have_text("— Energy")
            page.locator("#chat-project-selection summary").click()
            energy_option = page.locator("#chat-project-options").get_by_role("checkbox", name="Energy", exact=True)
            energy_option.uncheck()
            expect(page.get_by_role("button", name="Ask RAGI", exact=True)).to_be_disabled()
            energy_option.check()
            page.get_by_label("Search effort").select_option("thorough")
            follow_up_id = ask("And what are the benefits for households?", (energy,))
            assert interpretations == [original_id]
            assert runtime.database.get_message(original_id) == original
            follow_up = runtime.database.get_message(follow_up_id)
            assert follow_up.resolved_question == "What are the benefits of heat pumps?"
            assert follow_up.citations
            assert all(citation.saved_project == energy for citation in follow_up.citations)
            second = messages.nth(1)
            expect(second.locator("details.project-sources summary")).to_have_text("Projects used: Energy")
            expect(first.locator("details.project-sources summary")).to_have_text("Projects used: Energy, Policy")

            page.reload()
            expect(page.locator("#chat-project-selection-summary")).to_have_text("— Energy")
            expect(first.locator("details.project-sources summary")).to_have_text("Projects used: Energy, Policy")
            expect(second.locator("details.project-sources summary")).to_have_text("Projects used: Energy")
            topics_tab.click()
            expect(energy_checkbox).to_be_checked()
            expect(policy_checkbox).not_to_be_checked()
            energy_checkbox.uncheck()
            chat_tab.click()
            expect(page.get_by_role("button", name="Ask RAGI", exact=True)).to_be_disabled()
            expect(messages).to_have_count(2)
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert runtime.knowledge_bodies.active_pointer_path.read_bytes() == active_before


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
@pytest.mark.parametrize("phase", ["reasoning", "search"])
def test_chat_can_extend_the_same_answer_after_page_reload(tmp_path, monkeypatch, phase):
    from tests.unit.test_super_rag_ragi_api import _client

    app = _client(tmp_path, with_corpus=True, run_workers=True).app
    runtime = app.state.runtime
    original_answer = runtime.services.answer_question
    grants = []

    def paused_answer(*args, cancellation, **kwargs):
        extension = cancellation.time_extension
        if phase == "search":
            assert extension.allow_search(extension.search_clock())
            grants.append(extension.granted_search_ms() // 1000)
        else:
            grants.append(extension.wait(0))
        return original_answer(*args, cancellation=cancellation, **kwargs)

    monkeypatch.setattr(runtime.services, "answer_question", paused_answer)
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}")
            page.get_by_role("tab", name="Chat", exact=True).click()
            page.locator("#question").fill("What does the fixture establish?")
            page.get_by_role("button", name="Ask RAGI").click()
            minutes = page.get_by_role("spinbutton", name="Additional minutes")
            expect(minutes).to_have_value("5")
            expect(minutes).to_be_visible()
            active = page.locator("#chat-history .chat-message").last
            message_id = active.get_attribute("data-message-id")
            page.reload()
            page.get_by_role("tab", name="Chat", exact=True).click()
            expect(minutes).to_be_visible()
            minutes.fill("7")
            label = "Continue searching" if phase == "search" else "Continue answer"
            page.get_by_role("button", name=label).click()
            expect(active).to_have_attribute("data-state", "completed", timeout=10000)
            expect(active).to_have_attribute("data-message-id", message_id)
            expect(active).to_contain_text("The API answer is grounded.")
            expect(minutes).to_be_hidden()
            assert grants == [420]
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_topic_guidance_editor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGI_TOPIC_GUIDANCE", "1")
    root = tmp_path / "guidance"
    _bootstrap_current_body(root)
    app = create_app(
        root,
        run_workers=False,
        project_selection_enabled=True,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "trash"),
    )
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 390, "height": 760})
            page = context.new_page()
            page.goto(f"http://127.0.0.1:{port}")
            topics = page.get_by_role("tab", name="Topics", exact=True)
            topics.click()
            page.get_by_label("Topic title").fill("Climate")
            page.get_by_role("button", name="Save as topic").click()
            page.get_by_role("button", name="Guidance", exact=True).press("Enter")
            other = page.context.new_page()
            other.goto(page.url)
            other.get_by_role("tab", name="Topics", exact=True).click()
            other.get_by_role("button", name="Guidance", exact=True).click()
            other.get_by_label("Subject and scope").fill("Unsaved notes")
            page.get_by_label("Subject and scope").fill("Compare <gross> and net")
            page.get_by_role("button", name="Save guidance").click()
            active = page.get_by_role("button", name="Guidance · On")
            expect(active).to_be_visible()
            other.get_by_role("button", name="Save guidance").click()
            expect(other.locator("dialog [role=alert]")).to_contain_text(
                "changed in another window"
            )
            expect(other.get_by_label("Subject and scope")).to_have_value("Unsaved notes")
            other.close()
            page.reload()
            topics.click()
            active.click()
            expect(page.get_by_label("Subject and scope")).to_have_value("Compare <gross> and net")
            page.get_by_label("Subject and scope").press("Escape")
            page.locator("article.topic-card input[type=checkbox]").check()
            page.get_by_role("button", name="Ask selected topics").click()
            page.get_by_text("View guidance · Climate", exact=False).click()
            expect(page.locator(".guidance-preview")).to_contain_text("Compare <gross> and net")
            page.get_by_label("Disable for this question").check()
            page.locator("#question").fill("What about gross removal?")
            with page.expect_response(
                lambda r: r.request.method == "POST" and r.url.endswith("/messages")
            ) as pending:
                page.get_by_role("button", name="Ask RAGI", exact=True).click()
            assert pending.value.status == 202, pending.value.text()
            assert pending.value.json()["guidance_skipped"]
            expect(page.get_by_label("Disable for this question")).not_to_be_checked()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
