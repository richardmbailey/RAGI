"""Exercise model selection through the real browser, API and persisted settings."""

import threading
import time

import pytest
import uvicorn
from playwright.sync_api import expect, sync_playwright

from tests.integration.test_super_rag_ragi_browser import _available_port
from tests.unit.test_super_rag_compatible_reasoning import KEY
from tests.unit.test_super_rag_compatible_reasoning import endpoint as endpoint
from tests.unit.test_super_rag_reasoning_settings import application_client, fake_ollama


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_browser_rechecks_sign_in_without_submitting_or_losing_the_draft(tmp_path, monkeypatch):
    login = ["codex_sign_in_required"]
    client = application_client(tmp_path, monkeypatch, login=lambda: login[0])
    response = client.post(
        "/api/v1/knowledge-bodies/initialize",
        json={"command": {"idempotency_key": "browser-sign-in"}},
    )
    assert response.status_code == 200
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(client.app, host="127.0.0.1", port=port, log_level="error"))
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
            posts = []
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("request", lambda req: posts.append(req.url)
                    if req.method == "POST" and req.url.endswith("/messages") else None)
            page.goto(f"http://127.0.0.1:{port}")
            page.locator("#chat-tab").click()
            question = page.locator("#question")
            ask = page.get_by_role("button", name="Ask RAGI", exact=True)
            draft = "Which population does the denominator describe?"
            question.fill(draft)
            expect(page.locator("#chat-model-notice")).to_contain_text("codex login")
            expect(ask).to_be_disabled()
            question.press("Control+Enter")
            page.locator("#status-panel-open").click()
            active = page.locator("#reasoning-current")
            expect(active).to_contain_text("compatible")
            expect(active).to_contain_text("codex login")
            expect(active).not_to_contain_text("Ready.")
            login[0] = "codex_sign_in_unknown"
            page.locator("#reasoning-retry-settings").click()
            expect(active).to_contain_text("could not confirm")
            # Checking the active provider must also refresh Chat. A successful
            # compatibility test alone cannot authorise a later change of model.
            login[0] = None
            page.locator("#reasoning-check").click()
            expect(page.locator("#reasoning-status")).to_contain_text("signed in")
            expect(active).to_contain_text("Signed in")
            expect(page.locator("#reasoning-retry-settings")).to_be_hidden()
            expect(page.locator("#reasoning-apply")).to_be_enabled()
            login[0] = "codex_sign_in_required"
            page.locator("#reasoning-apply").click()
            expect(active).to_contain_text("signed out")
            expect(page.locator("#reasoning-apply")).to_be_disabled()
            page.locator("#status-drawer-close").click()
            expect(question).to_have_value(draft)
            expect(ask).to_be_disabled()
            page.route("**/api/v1/reasoning-model", lambda route: route.abort(), times=1)
            page.locator("#chat-model-recheck").click()
            expect(page.locator("#chat-model-notice")).to_contain_text("could not recheck")
            expect(ask).to_be_disabled()
            page.locator("#chat-model-recheck").click()
            expect(page.locator("#chat-model-notice")).to_contain_text("codex login")
            expect(ask).to_be_disabled()
            login[0] = None
            page.locator("#chat-model-recheck").click()
            expect(ask).to_be_enabled()
            expect(page.locator("#chat-model-notice")).to_be_hidden()
            expect(question).to_have_value(draft)
            page.locator("#status-panel-open").click()
            expect(active).to_contain_text("Signed in")
            expect(active).to_contain_text("when you ask")
            page.locator("#status-drawer-close").click()
            assert not posts and not errors
            # An account can sign out between the last status poll and the click.
            login[0] = "codex_sign_in_required"
            ask.click()
            expect(ask).to_be_disabled()
            expect(page.locator("#chat-model-notice")).to_contain_text("codex login")
            expect(question).to_have_value(draft)
            login[0] = None
            page.locator("#chat-model-recheck").click()
            expect(ask).to_be_enabled()
            expect(question).to_have_value(draft)
            assert len(posts) == 1 and not errors
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_select_local_reasoning_model_in_browser(tmp_path, monkeypatch, endpoint):
    from super_rag.ragi import reasoning_settings
    from super_rag.semantic import ollama

    monkeypatch.setattr(ollama, "_request_json", fake_ollama)
    monkeypatch.setattr(reasoning_settings, "_request_json", fake_ollama)
    app = application_client(tmp_path, monkeypatch).app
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
            page = browser.new_page(viewport={"width": 1280, "height": 1000})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{port}")
            page.route("**/api/v1/reasoning-model", lambda route: route.abort(), times=1)
            page.locator("#status-panel-open").click()
            expect(page.locator("#reasoning-settings")).to_be_visible()
            expect(page.locator("#reasoning-current")).to_contain_text("could not read the active model")
            expect(page.get_by_role("button", name="Check model")).to_be_disabled()
            page.get_by_role("button", name="Reload model settings").click()
            expect(page.locator("#reasoning-current")).to_contain_text("Signed in")
            expect(page.locator("#reasoning-status")).to_be_empty()
            expect(page.locator("#reasoning-privacy")).to_contain_text("all permitted extracted text")
            page.get_by_label("Provider", exact=True).select_option("ollama")
            expect(page.locator("#reasoning-status")).to_contain_text("before applying")
            expect(page.locator("#reasoning-privacy")).to_contain_text("will not fall back")
            expect(page.locator("#reasoning-privacy")).to_contain_text("Full-text Chat requires")
            page.get_by_label("Model", exact=True).fill("example:8b")
            page.get_by_label("Context capacity").select_option("8192")
            page.get_by_label("Output format").select_option("prompt_json")
            expect(page.get_by_role("button", name="Apply model")).to_be_disabled()
            page.get_by_role("button", name="Check model").click()
            expect(page.locator("#reasoning-status")).to_contain_text("Compatibility check passed")
            page.get_by_label("Output format").select_option("schema")
            expect(page.get_by_role("button", name="Apply model")).to_be_disabled()
            page.get_by_label("Output format").select_option("prompt_json")
            page.get_by_role("button", name="Check model").click()
            expect(page.locator("#reasoning-status")).to_contain_text("Compatibility check passed")
            page.get_by_role("button", name="Close status and settings").click()
            stale_responses = []

            def hold_old_settings(route):
                stale_responses.append((route, route.fetch()))

            page.route("**/api/v1/reasoning-model", hold_old_settings, times=1)
            with page.expect_request("**/api/v1/reasoning-model"):
                page.locator("#status-panel-open").click()
            expect(page.get_by_label("Provider", exact=True)).to_have_value("ollama")
            expect(page.get_by_label("Model", exact=True)).to_have_value("example:8b")
            expect(page.get_by_role("button", name="Apply model")).to_be_enabled()
            page.get_by_role("button", name="Apply model").click()
            expect(page.locator("#reasoning-current")).to_contain_text(
                "Ollama (local) — example:8b"
            )
            expect(page.locator("#reasoning-status")).to_contain_text("Model applied")
            route, response = stale_responses.pop()
            route.fulfill(response=response)
            expect(page.locator("#reasoning-settings")).to_have_attribute("aria-busy", "false")
            expect(page.locator("#reasoning-current")).to_contain_text("Ollama (local) — example:8b")
            page.screenshot(path=tmp_path / "ragi-reasoning-settings.png", full_page=True)
            page.reload()
            page.locator("#status-panel-open").click()
            expect(page.get_by_label("Provider", exact=True)).to_have_value("ollama")
            expect(page.get_by_label("Context capacity")).to_have_value("8192")
            expect(page.get_by_label("Output format")).to_have_value("prompt_json")
            expect(page.locator("#reasoning-current")).to_contain_text("JSON instructed in prompt")
            expect(page.locator("#reasoning-current")).to_contain_text("example:8b")

            config, sent, _ = endpoint
            provider = page.locator("#reasoning-provider")
            model = page.locator("#reasoning-model")
            address = page.locator("#reasoning-api-base")
            key = page.get_by_label("API key", exact=True)
            check = page.get_by_role("button", name="Check model")
            apply = page.get_by_role("button", name="Apply model")
            provider.select_option("openai-compatible")
            expect(key).to_have_attribute("type", "password")
            expect(page.locator("#reasoning-privacy")).to_contain_text("Even a local server can forward")
            page.get_by_role("button", name="Use localhost").click()
            expect(address).to_have_value("http://127.0.0.1:1234/v1")
            key.fill(KEY)
            page.get_by_role("button", name="Use OpenAI").click()
            expect(address).to_have_value("https://api.openai.com/v1")
            expect(key).to_have_value("")
            address.fill(config["endpoint"])
            key.fill(KEY)
            model.fill(config["model"])
            expect(key).to_have_value("")
            key.fill(KEY)
            check.click()
            expect(apply).to_be_enabled()
            expect(key).to_have_value("")
            expect(page.locator("#reasoning-status")).to_contain_text("test-model-01")
            assert sent[-1][1] == "Bearer " + KEY
            address.fill(config["endpoint"] + "/")
            expect(apply).to_be_disabled()
            key.fill(KEY)
            check.click()
            expect(apply).to_be_enabled()
            apply.click()
            expect(page.locator("#reasoning-current")).to_contain_text(config["endpoint"])
            expect(page.locator("#reasoning-status")).to_contain_text("Model applied")
            assert KEY not in page.content()
            assert KEY not in page.evaluate("JSON.stringify([localStorage,sessionStorage])")
            page.reload()
            page.locator("#status-panel-open").click()
            expect(provider).to_have_value("openai-compatible")
            expect(address).to_have_value(config["endpoint"])
            expect(key).to_have_value("")
            check.click()
            expect(apply).to_be_enabled()
            assert sent[-1][1] is None
            assert errors == []
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()


@pytest.mark.integration
def test_ollama_transport_refuses_redirects_and_ignores_ambient_proxies(monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from super_rag.semantic.ollama import _request_json
    from super_rag.semantic.providers import SemanticProviderUnavailableError

    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/must-not-follow")
                self.end_headers()
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"models":[]}')

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    endpoint = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    monkeypatch.setenv("NO_PROXY", "")
    try:
        assert _request_json(endpoint + "/api/tags", None, 3) == {"models": []}
        with pytest.raises(SemanticProviderUnavailableError, match="redirect_not_allowed"):
            _request_json(endpoint + "/redirect", None, 3)
        assert paths == ["/api/tags", "/redirect"]
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=3)
