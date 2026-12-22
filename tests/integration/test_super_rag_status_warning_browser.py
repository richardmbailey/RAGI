"""Recovery actions in the Status & Settings drawer."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from urllib.parse import unquote

import pytest
import uvicorn
from playwright.sync_api import Route, expect, sync_playwright

from super_rag.ragi.api import create_app
from tests.integration.test_super_rag_ragi_browser import _available_port, _bootstrap_current_body


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_status_drawer_rechecks_the_api_and_repairs_the_displayed_saved_version(tmp_path: Path) -> None:
    root = tmp_path / "status-drawer"
    _bootstrap_current_body(root)
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(create_app(root, run_workers=False), host="127.0.0.1", port=port))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)

    api_available = False
    card = {
        "title": "Climate measures",
        "body_id": "knowledge-body:" + "b" * 32,
        "selected_version_id": "knowledge-body-version:" + "c" * 32,
        "saved_at": "2026-08-29T12:00:00Z",
        "counts": {"document_count": 1, "wiki_entry_count": 0, "byte_size": 100},
        "is_active": False,
        "is_modified": False,
        "saved_version_count": 1,
        "saved_search_missing": True,
        "saved_search_preparation": "completed",
    }

    def report_health(route: Route) -> None:
        if not api_available:
            route.abort()
            return
        response = route.fetch()
        payload = response.json()
        payload.update(
            ingestion_worker_ready=False,
            query_worker_ready=True,
            reasons=["active_topic_paused", "retrieval_not_ready"],
            wiki_ready=False,
            hierarchical_document_reading={"state": "inactive"},
        )
        payload["learned_retrieval"].update(selected=True, overall_state="indexing")
        route.fulfill(response=response, json=payload)

    def prepare_saved_search(route: Route) -> None:
        assert route.request.method == "POST"
        assert unquote(route.request.url).endswith(f"/{card['body_id']}/{card['selected_version_id']}/prepare-search")
        card["saved_search_preparation"] = "queued"
        route.fulfill(status=204)

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.route("**/api/v1/health", report_health)
            page.route("**/api/v1/pdf-tools", lambda route: route.fulfill(json={"state": "tested", "messages": []}))
            page.route("**/api/v1/topics", lambda route: route.fulfill(json={
                "active_topic_paused": True,
                "project_selection_enabled": True,
                "cards": [card],
            }))
            page.route("**/api/v1/topics/*/*/prepare-search", prepare_saved_search)
            page.goto(f"http://127.0.0.1:{port}")
            header = page.get_by_role("button", name=re.compile("Status and settings"))
            header.click()
            status = page.locator("#global-status")
            warnings = status.locator(".is-degraded")
            expect(warnings).to_have_count(1)
            expect(warnings).to_contain_text("Run ./run.sh again")
            api_available = True
            status.get_by_role("button", name="Check again").click()

            expect(status).to_contain_text("Modifications are paused")
            expect(warnings).to_have_count(1)
            expect(warnings).to_contain_text("Climate measures")
            details = status.get_by_text("Service details", exact=True)
            details.click()
            expect(status.locator("[data-health-row='api']")).to_be_visible()
            expect(status.locator("[data-health-row='saved-library']")).to_contain_text("1 document entry across 1 saved topic")
            expect(status.locator("[data-health-row='corpus']")).to_contain_text("Editing workspace documents")
            status.get_by_role("button", name="Retry saved search for Climate measures").click()
            expect(page.locator("#status-action-feedback")).to_have_text("Saved search preparation queued.")
            expect(status).to_contain_text("Preparing saved search")
            expect(warnings).to_have_count(0)
            expect(header).to_have_attribute("data-state", "ready")
            expect(status.locator(".health-details")).to_have_attribute("open", "")
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_saved_library_settings_distinguish_indexes_models_and_the_editing_workspace(tmp_path: Path) -> None:
    _bootstrap_current_body(tmp_path)
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(create_app(tmp_path, run_workers=False), host="127.0.0.1", port=port))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    closed = True
    topics_available = True
    figures_available = False
    provider_state = "ready"
    installed_ollama = "0.33.2"
    compatibility_profile = "test-profile"
    cards = [
        {
            "title": "Climate measures",
            "body_id": f"topic-{number}",
            "selected_version_id": f"version-{number}",
            "saved_at": "2026-08-29T12:00:00Z",
            "counts": {
                "document_count": 13 if number < 10 else 11,
                "wiki_entry_count": 2,
                "byte_size": 100,
            },
            "is_active": False,
            "is_modified": False,
            "saved_version_count": 2,
        }
        for number in range(11)
    ]

    def report_health(route: Route) -> None:
        response = route.fetch()
        payload = response.json()
        payload.update(
            editing_closed=closed,
            ingestion_worker_ready=not closed,
            query_worker_ready=True,
            corpus_ready=not closed,
            reasons=[],
            wiki_ready=not closed,
            hierarchical_document_reading={"state": "inactive"},
        )
        readiness = payload["learned_retrieval"]
        readiness.update(selected=True, overall_state="corpus_not_ready" if closed else "ready")
        readiness["provider"].update(
            required=True,
            state=provider_state,
            observed_runtime_version=installed_ollama,
            reason_code="runtime_behavior_mismatch" if provider_state == "not_ready" else None,
            recovery_message="Check Ollama compatibility before using semantic search." if provider_state == "not_ready" else None,
        )
        readiness["dense_index"].update(required=True, state="corpus_not_ready" if closed else "ready")
        route.fulfill(response=response, json=payload)

    def report_topics(route: Route) -> None:
        if not topics_available:
            route.abort()
            return
        route.fulfill(json={"editing_closed": closed, "project_selection_enabled": True, "cards": cards})

    def report_figures(route: Route) -> None:
        if not figures_available:
            route.abort()
            return
        response = route.fetch()
        payload = response.json()
        payload.update(document_count=3, wiki_entry_count=1)
        route.fulfill(response=response, json=payload)

    def report_bodies(route: Route) -> None:
        response = route.fetch()
        route.fulfill(response=response, json={
            **response.json(),
            "editing_closed": closed,
            "saved_versions": [
                {
                    "body_id": "topic-0",
                    "version_id": version,
                    "display_name": "Climate measures",
                    "created_at": f"2026-08-{date}T12:00:00Z",
                    "document_count": 13,
                    "wiki_entry_count": 2,
                }
                for version, date in [("version-old", 19), ("version-0", 29)]
            ],
        })

    try:
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)

            def configure(page):
                page.route("**/api/v1/health", report_health)
                page.route("**/api/v1/topics", report_topics)
                page.route("**/api/v1/repository/summary", report_figures)
                page.route("**/api/v1/knowledge-bodies", report_bodies)
                page.route("**/api/v1/pdf-tools", lambda route: route.fulfill(json={"state": "tested", "messages": []}))
                page.route("**/api/v1/wiki/state", lambda route: route.fulfill(json={
                    "wiki_generation_id": "wiki-generation:test",
                    "wiki_entry_count": 1,
                }))
                page.route("**/api/v1/learned-retrieval/ollama-compatibility/status", lambda route: route.fulfill(json={
                    "configured_runtime_version": "0.33.2",
                    "installed_runtime_version": installed_ollama,
                    "accepted_runtime_version": None,
                    "profile_digest": compatibility_profile,
                }))
                page.route("**/api/v1/learned-retrieval/ollama-compatibility/check", lambda route: route.fulfill(json={
                    "configured_runtime_version": "0.33.2",
                    "observed_runtime_version": installed_ollama,
                    "profile_digest": compatibility_profile,
                    "state": "admitted",
                }))

            page = browser.new_page()
            configure(page)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{port}")
            expect(page.get_by_role("tab", name="Topics")).to_have_attribute("aria-selected", "true")
            page.locator("#status-panel-open").click()
            summary = page.locator("#status-summary")
            status = page.locator("#global-status")
            expect(page.get_by_role("heading", name="Saved library summary")).to_be_visible()
            expect(summary.locator("div", has_text="Saved topics")).to_have_text("Saved topics11")
            expect(summary.locator("div", has_text="Documents")).to_have_text("Documents141")
            expect(summary.locator("div", has_text="Wiki entries")).to_have_text("Wiki entries22")
            expect(status.locator("[data-health-row='saved-library']")).to_have_count(0)
            expect(status.locator("[data-health-row='ingestion'].is-degraded")).to_have_count(0)
            expect(page.locator("#wiki-settings")).to_be_hidden()
            expect(page.locator("#corpus-reset-controls")).to_be_hidden()
            expect(page.locator("#topic-version-details")).to_be_hidden()
            expect(page.get_by_role("button", name="Save body")).to_be_hidden()
            page.get_by_text("Open a topic version", exact=True).click()
            page.locator("#saved-knowledge-body").select_option("topic-0|version-old")
            expect(page.get_by_role("button", name="Load selected body")).to_be_enabled()
            expect(page.get_by_role("heading", name="Wiki specialisation")).to_have_count(0)
            expect(page.locator("#learned-retrieval-status")).not_to_contain_text("Waiting for a corpus")
            expect(page.locator("#learned-retrieval-actions button")).to_have_count(0)
            page.get_by_text("Recovery and diagnostics", exact=True).click()
            expect(page.locator("#ollama-compatibility-status")).to_have_text(
                "Ollama 0.33.2 is admitted for embeddings."
            )
            page.get_by_role("button", name="Check installed Ollama").click()
            expect(page.locator("#ollama-compatibility-status")).to_contain_text("already accepted")

            def refresh():
                with page.expect_response("**/api/v1/health"):
                    page.evaluate("window.dispatchEvent(new Event('ragi:wiki-changed'))")

            provider_state = "unchecked"
            installed_ollama = "0.33.3"
            refresh()
            expect(status.locator("[data-health-row='learned']")).to_contain_text("have not been checked")
            expect(status.locator("[data-health-row='learned']")).not_to_have_class(re.compile("is-degraded"))
            expect(page.locator("#ollama-compatibility-status")).to_contain_text("Check whether")
            provider_state = "not_ready"
            installed_ollama = "0.33.2"
            refresh()
            expect(status.locator("[data-health-row='learned'].is-degraded")).to_contain_text(
                "Check Ollama compatibility before using semantic search."
            )
            expect(page.locator("#learned-retrieval-message")).to_contain_text("configured local model is unavailable")
            expect(page.locator("#ollama-compatibility-status")).to_have_text(
                "Check Ollama compatibility before using semantic search."
            )

            topics_available = False
            refresh()
            expect(summary).to_have_text("Library counts are unavailable.")
            expect(status.locator("[data-health-row='topics'].is-degraded")).to_be_visible()

            topics_available = True
            cards.clear()
            provider_state = "ready"
            refresh()
            expect(summary.locator("div", has_text="Saved topics")).to_have_text("Saved topics0")

            closed = False
            figures_available = True
            refresh()
            expect(page.get_by_role("heading", name="Editing workspace summary")).to_be_visible()
            expect(summary.locator("div", has_text=re.compile("^Documents"))).to_have_text("Documents3")
            expect(page.locator("#wiki-settings")).to_be_visible()
            expect(page.locator("#learned-retrieval-status")).to_contain_text("Learned passage index")
            assert not errors

            closed = True
            cards.append({
                "title": "Atmospheric change",
                "body_id": "topic-new",
                "selected_version_id": "version-new",
                "saved_at": "2026-08-29T12:00:00Z",
                "counts": {"document_count": 1, "wiki_entry_count": 0, "byte_size": 100},
                "is_active": False,
                "is_modified": False,
                "saved_version_count": 1,
            })
            remembered = browser.new_page()
            remembered.add_init_script("sessionStorage.setItem('ragi.activeView.v1', 'chat')")
            configure(remembered)
            remembered.goto(f"http://127.0.0.1:{port}")
            expect(remembered.locator("#topic-library-grid")).to_have_attribute("aria-busy", "false")
            expect(remembered.get_by_role("tab", name="Chat")).to_have_attribute("aria-selected", "true")
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()
