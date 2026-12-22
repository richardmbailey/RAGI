"""Exercise the Wiki settings without visiting or mutating a real Wiki."""

import threading
import time

import pytest
import uvicorn
from playwright.sync_api import expect, sync_playwright

from super_rag.ragi.api import create_app
from tests.integration.test_super_rag_ragi_browser import _available_port, _bootstrap_current_body


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_wiki_settings_load_retry_and_report_deletion_outcomes(tmp_path):
    _bootstrap_current_body(tmp_path)
    app = create_app(tmp_path, run_workers=False)
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    state_failed = True
    active_wiki = True
    entry_count = 2
    delete_outcomes = iter(("cancelled", "recovery_required", "completed"))
    submitted_counts = []
    graph_requests = []

    def wiki_state(route):
        nonlocal active_wiki, state_failed
        if route.request.method == "DELETE":
            submitted_counts.append(route.request.post_data_json["expected_entry_count"])
            outcome = next(delete_outcomes)
            if outcome == "completed":
                active_wiki = False
            route.fulfill(json={"status": outcome})
        elif state_failed:
            state_failed = False
            route.abort()
        else:
            route.fulfill(json={
                "wiki_entry_count": entry_count if active_wiki else 0,
                "wiki_generation_id": "wiki-generation:test" if active_wiki else None,
                "question_graph_generation_id": None,
            })

    try:
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.add_init_script("""
                window.wikiChangeCount = 0;
                window.addEventListener('ragi:wiki-changed', () => window.wikiChangeCount++);
            """)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("request", lambda request: (
                graph_requests.append(request.url) if "/api/v1/wiki/graph" in request.url else None
            ))
            page.route("**/api/v1/wiki/state", wiki_state)
            with page.expect_response("**/api/v1/knowledge-bodies"):
                page.goto(f"http://127.0.0.1:{port}")
            page.locator("#status-panel-open").click()
            status = page.locator("#wiki-delete-status")
            delete = page.get_by_role("button", name="Delete Wiki")
            expect(status).to_contain_text("could not check the active Wiki")
            page.get_by_role("button", name="Check Wiki status again").click()
            expect(delete).to_be_enabled()
            entry_count = 3

            page.route("**/api/v1/knowledge-bodies", lambda route: route.abort(), times=1)
            delete.click()
            expect(status).to_contain_text("Choose Delete Wiki again to retry")
            assert not submitted_counts

            confirmations = []

            def confirm(dialog):
                confirmations.append(dialog.message)
                dialog.accept()

            page.on("dialog", confirm)
            delete.click()
            expect(status).to_contain_text("The Wiki is still active")
            delete.click()
            expect(status).to_contain_text("could not confirm Wiki deletion")
            expect(delete).to_be_hidden()
            page.get_by_role("button", name="Close status and settings").click()
            page.locator("#status-panel-open").click()
            delete.click()
            expect(status).to_contain_text("were sent to the Recycle Bin")
            expect(delete).to_be_hidden()
            assert submitted_counts == [3, 3, 3]
            assert all("3 Wiki entries" in message for message in confirmations)
            assert page.evaluate("window.wikiChangeCount") == 2
            assert not graph_requests
            assert not errors
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()
