"""Use the settings drawer and the same saved budgets through two browser tabs."""

import threading
import time

import pytest
import uvicorn
from playwright.sync_api import expect, sync_playwright

from tests.integration.test_super_rag_ragi_browser import _available_port
from tests.unit.test_super_rag_ragi_api import _client


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_answer_budget_editor_saves_reloads_resets_and_detects_stale_edits(tmp_path):
    app = _client(tmp_path, run_workers=False).app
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
            context = browser.new_context(viewport={"width": 390, "height": 780})
            page = context.new_page()
            second = context.new_page()
            url = f"http://127.0.0.1:{port}"
            for tab in (page, second):
                tab.goto(url)
                tab.locator("#status-panel-open").click()
                expect(tab.locator("#time-budget-settings input")).to_have_count(6)
                expect(tab.locator("#time-budget-settings fieldset")).to_be_enabled()
            input_name = "Expanded answer, thorough search, minutes"
            field = page.get_by_role("spinbutton", name=input_name)
            field.fill("32")
            page.get_by_role("button", name="Save time budgets").click()
            expect(page.locator("#time-budget-settings [role=status]")).to_have_text("Time budgets saved for new questions.")
            assert page.request.get(url + "/api/v1/chat/time-budgets").json()["overrides"]["expanded"] == {"thorough": 32}
            second.get_by_role("spinbutton", name=input_name).fill("12")
            second.get_by_role("button", name="Save time budgets").click()
            expect(second.locator("#time-budget-settings [role=status]")).to_contain_text("Another window")
            second.get_by_role("button", name="Reload saved values").click()
            expect(second.get_by_role("spinbutton", name=input_name)).to_have_value("32")
            page.reload()
            page.locator("#status-panel-open").click()
            expect(field).to_have_value("32")
            assert page.locator("#status-drawer").evaluate("el => el.scrollWidth <= el.clientWidth")
            page.get_by_role("button", name="Use profile defaults").click()
            page.get_by_role("button", name="Save time budgets").click()
            expect(field).to_have_value("")
            expect(page.locator("#time-budget-settings [role=status]")).to_have_text("Time budgets saved for new questions.")
            assert not any(page.request.get(url + "/api/v1/chat/time-budgets").json()["overrides"].values())
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
