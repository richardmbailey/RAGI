"""Check that the installed CLI and Chromium operate on the same RAGI state."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI
from playwright.sync_api import Page, expect, sync_playwright

from super_rag.ragi import reasoning_settings
from super_rag.ragi.api import create_app
from super_rag.ragi.contracts import JobKind, JobState
from super_rag.ragi.recycle_bin import FakeRecycleBinAdapter
from super_rag.retrieval.citation_windows import CITATION_EXCERPT_SEPARATOR
from super_rag.semantic import ollama
from tests.fixtures.display import evaluation_packet
from tests.integration.test_super_rag_ragi_browser import (
    _available_port,
    _bootstrap_current_body,
)
from tests.unit.test_super_rag_document_library import SOURCE, _FixtureReconstructor
from tests.unit.test_super_rag_reasoning_settings import application_client, fake_ollama

pytestmark = [pytest.mark.integration, pytest.mark.super_rag_ragi_browser]


@contextmanager
def _open_browser(app: FastAPI) -> Iterator[tuple[Page, str]]:
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline, "RAGI did not start"
            time.sleep(0.02)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            try:
                url = f"http://127.0.0.1:{port}"
                page = browser.new_page(viewport={"width": 1280, "height": 900})
                page.goto(url)
                yield page, url
            finally:
                browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive(), "RAGI did not stop"


@pytest.mark.parametrize("first", ["topics", "evidence-lane-profiles"])
def test_chat_waits_for_topics_and_search_settings_before_accepting_a_question(tmp_path, first):
    from tests.unit.test_super_rag_ragi_api import _client

    with _open_browser(_client(tmp_path, with_corpus=True, run_workers=True).app) as (page, _):
        submitted = []

        def track(request):
            if request.method == "POST" and request.url.endswith("/messages"):
                submitted.append(request.post_data_json["question"])

        page.on("request", track)
        # Hold *all* responses for each resource, including competing refreshes.
        page.add_init_script("""(() => {
            const fetch = window.fetch.bind(window);
            const gates = new Map();
            window.release = {};
            const waiting = new Set();
            for (const name of ["topics", "evidence-lane-profiles"]) {
                gates.set("/api/v1/" + name, new Promise(resolve => window.release[name] = resolve));
            }
            window.fetch = async (url, ...args) => {
                const response = await fetch(url, ...args);
                const path = new URL(response.url).pathname;
                if (gates.has(path)) {
                    waiting.add(path);
                    document.documentElement.dataset.heldResources = String(waiting.size);
                    await gates.get(path);
                }
                return response;
            };
        })()""")
        page.reload()
        page.get_by_role("tab", name="Chat", exact=True).click()
        expect(page.locator("html")).to_have_attribute("data-held-resources", "2")
        ask = page.get_by_role("button", name="Ask RAGI", exact=True)
        assert ask.is_disabled()
        page.evaluate("name => window.release[name]()", first)
        if first == "topics":
            expect(page.locator("#question")).to_be_enabled()
        else:
            expect(page.locator("#evidence-profile-status")).to_contain_text("Recommended")
        assert ask.is_disabled()
        assert not submitted
        page.evaluate("Object.values(window.release).forEach(release => release())")
        expect(ask).to_be_enabled()
        question = "What does the fixture establish?"
        page.locator("#question").fill(question)
        with page.expect_response("**/messages"):
            ask.click()
        expect(page.locator("#chat-history .chat-message").last).to_contain_text("The API answer is grounded.")
        assert submitted == [question]


def _cli(url: str, *args: str) -> subprocess.CompletedProcess[str]:
    entry_point = Path(sys.executable).with_name("super-rag-ragi")
    return subprocess.run(
        [str(entry_point), "gui", "--url", url, *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )


def _json_output(url: str, *args: str):
    result = _cli(url, *args)
    assert result.returncode == 0, result.stderr or result.stdout
    return json.loads(result.stdout)


def test_browser_and_cli_share_the_saved_reasoning_model(tmp_path, monkeypatch):
    monkeypatch.setattr(ollama, "_request_json", fake_ollama)
    monkeypatch.setattr(reasoning_settings, "_request_json", fake_ollama)
    app = application_client(tmp_path, monkeypatch).app

    with _open_browser(app) as (page, url):
        model_route = "/api/v1/reasoning-model"
        page.locator("#status-panel-open").click()
        page.get_by_label("Provider", exact=True).select_option("ollama")
        page.get_by_label("Model", exact=True).fill("example:8b")
        page.get_by_label("Context capacity").select_option("8192")
        page.get_by_label("Output format").select_option("prompt_json")
        page.get_by_role("button", name="Check model").click()
        apply = page.get_by_role("button", name="Apply model")
        expect(apply).to_be_enabled()
        apply.click()
        expect(page.locator("#reasoning-status")).to_contain_text("Model applied")

        after_browser = _json_output(url, "call", "GET", model_route)
        selection = after_browser["selection"]
        assert (selection["provider"], selection["model"]) == ("ollama", "example:8b")
        assert (selection["context_tokens"], selection["output_mode"]) == (8192, "prompt_json")

        rejected = _cli(url, "call", "PUT", model_route, "--json", '{"check_id":"missing"}')
        assert rejected.returncode != 0
        error = json.loads(rejected.stderr)
        assert (error["status"], error["response"]["code"]) == (409, "reasoning_check_required")
        assert _json_output(url, "call", "GET", model_route) == after_browser

        check = _json_output(
            url, "call", "POST", f"{model_route}/check", "--json",
            json.dumps({**selection, "context_tokens": 16384}),
        )
        applied = _json_output(
            url, "call", "PUT", model_route, "--json", json.dumps({"check_id": check["check_id"]}),
        )
        assert applied["selection"]["context_tokens"] == 16384
        persisted = reasoning_settings.load_selection(tmp_path)
        assert persisted is not None and persisted.context_tokens == 16384

        # Use a fresh browser session to verify that the change is server-side.
        browser = page.context.browser
        assert browser is not None
        fresh = browser.new_page()
        fresh.goto(url)
        fresh.locator("#status-panel-open").click()
        expect(fresh.get_by_label("Context capacity")).to_have_value("16384")
        expect(fresh.get_by_label("Output format")).to_have_value("prompt_json")


def test_browser_and_cli_share_upload_topic_chat_and_citations(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "super_rag.ragi.api.ContainedPdfReconstructor", lambda **_kwargs: _FixtureReconstructor(),
    )
    root = tmp_path / "library"
    _bootstrap_current_body(root)
    app = create_app(
        root,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "trash"),
        project_selection_enabled=True,
        run_workers=False,
    )
    runtime = app.state.runtime
    source = tmp_path / "parity-source.pdf"
    source.write_bytes(SOURCE.read_bytes())

    with _open_browser(app) as (page, url):
        upload_args = ("upload", str(source), "--extractor", "original", "--idempotency-key", "cli-parity-upload")
        upload = _json_output(url, *upload_args)
        assert upload["upload"]["original_name"] == source.name
        assert _json_output(url, *upload_args)["job"]["job_id"] == upload["job"]["job_id"]
        ingestion = runtime.process_one(JobKind.ingestion)
        assert ingestion is not None and ingestion.state == JobState.completed, ingestion

        page.get_by_role("tab", name="Documents", exact=True).click()
        expect(page.get_by_text(source.name, exact=True)).to_be_visible()
        documents = _json_output(url, "call", "GET", "/api/v1/documents", "--query", "limit=1")
        assert [document["original_name"] for document in documents["items"]] == [source.name]

        page.get_by_role("tab", name="Topics", exact=True).click()
        title = "CLI parity research"
        page.get_by_label("Topic title").fill(title)
        page.get_by_role("button", name="Save as topic").click()
        expect(page.get_by_role("heading", name=title, exact=True)).to_be_visible()
        topic, = _json_output(url, "call", "GET", "/api/v1/topics")["cards"]
        assert topic["title"] == title and topic["counts"]["document_count"] == 1

        preferences_route = "/api/v1/chat/preferences"
        settings = _json_output(
            url, "call", "PATCH", preferences_route, "--json", '{"effort":"thorough"}',
        )
        assert settings["effort"] == "thorough"
        page.reload()
        page.get_by_role("tab", name="Chat", exact=True).click()
        effort = page.get_by_label("Search effort")
        expect(effort).to_have_value("thorough")
        with page.expect_response(
            lambda response: response.request.method == "PATCH" and response.url.endswith(preferences_route),
        ) as saved_effort:
            effort.select_option("standard")
        assert saved_effort.value.ok, saved_effort.value.text()
        assert _json_output(url, "call", "GET", preferences_route)["effort"] == "standard"

        question = "What is the synthetic source entry?"
        admitted = _json_output(url, "ask", question, "--topic", title, "--saved", "--no-wait")
        assert admitted["question"] == question
        assert admitted["project_scope"]["projects"][0]["version_id"] == topic["selected_version_id"]
        message_id = admitted["message_id"]
        message_route = f"/api/v1/chat/messages/{message_id}"
        policy = _json_output(url, "call", "GET", f"{message_route}/execution-policy")
        assert policy["effective_effort"] == "standard"
        chat = runtime.process_one(JobKind.chat)
        assert chat is not None and chat.state == JobState.completed, chat
        answer = _json_output(url, "resume", message_id, "--timeout", "5")
        assert answer["answer_text"]
        citation = answer["citations"][0]
        assert citation["saved_project"]["version_id"] == topic["selected_version_id"]

        page.reload()
        page.get_by_role("tab", name="Chat", exact=True).click()
        opened = page.get_by_role("button", name=f"Open chat: {question}")
        opened.click()
        message = page.locator(f'[data-message-id="{message_id}"]')
        expect(message).to_have_attribute("data-state", "completed")
        references = message.locator("details.answer-references")
        references.locator(":scope > summary").click()
        expect(references).to_contain_text(source.name)
        excerpt = references.locator(".citation").get_by_text(citation["excerpt"], exact=True)
        expect(excerpt.first).to_be_visible()

        session_route = f"/api/v1/chat/sessions/{admitted['session_id']}"
        restored, = _json_output(url, "call", "GET", session_route)["messages"]
        packet = evaluation_packet(
            {"status": "answered", "question": question, "answer": restored["answer_text"],
             "message": restored},
            item="blind-parity",
            reference={"published_answers": [], "published_evidence": []},
        )
        displayed = packet["citations"][0]
        assert displayed["title"] == citation["document_name"]
        excerpt = displayed["passage"]
        if isinstance(excerpt, list):
            excerpt = CITATION_EXCERPT_SEPARATOR.join(excerpt)
        assert excerpt == citation["excerpt"]
        if "reviewed_context" in displayed:
            assert displayed["reviewed_context"] == restored["citations"][0]["reviewed_context"]
        if citation["page_index"] is not None:
            assert displayed["source_location"] == f"Page {citation['page_index'] + 1}"
        assert "source_leaf_id" not in displayed

        delete = page.get_by_role("button", name=f"Delete chat: {question}")
        delete.click()
        expect(page.locator("#delete-chat-dialog")).to_be_visible()
        page.locator("#cancel-delete-chat").click()
        assert _json_output(url, "call", "GET", session_route)["messages"][0]["message_id"] == message_id
        delete.click()
        page.locator("#confirm-delete-chat").click()
        expect(opened).to_have_count(0)
        missing = _cli(url, "call", "GET", session_route)
        assert missing.returncode != 0
        error = json.loads(missing.stderr)
        assert (error["status"], error["response"]["code"]) == (404, "session_not_found")

        settings = _json_output(
            url, "call", "PATCH", preferences_route, "--json", '{"effort":"thorough"}',
        )
        assert settings["effort"] == "thorough"
        browser = page.context.browser
        assert browser is not None
        page = browser.new_page()
        page.goto(url)
        page.get_by_role("tab", name="Topics", exact=True).click()
        page.get_by_role("checkbox", name=title, exact=True).check()
        page.get_by_role("button", name="Ask selected topics", exact=True).click()
        expect(page.get_by_label("Search effort")).to_have_value("thorough")
        _json_output(url, "call", "PATCH", preferences_route, "--json", '{"effort":"standard"}')
        browser_question = "What does the synthetic source entry describe?"
        page.get_by_role("textbox", name="Question").fill(browser_question)
        with page.expect_response(
            lambda response: response.request.method == "POST" and response.url.endswith("/messages"),
        ) as posted:
            page.get_by_role("button", name="Ask RAGI", exact=True).click()
        assert posted.value.status == 202, posted.value.text()
        assert posted.value.request.post_data_json["effort"] == "standard"
        expect(page.get_by_label("Search effort")).to_have_value("standard")
        browser_message_id = posted.value.json()["message_id"]
        browser_chat = runtime.process_one(JobKind.chat)
        assert browser_chat is not None and browser_chat.state == JobState.completed, browser_chat
        browser_answer = _json_output(url, "call", "GET", f"/api/v1/chat/messages/{browser_message_id}")
        assert browser_answer["question"] == browser_question
        assert browser_answer["citations"][0]["saved_project"]["version_id"] == topic["selected_version_id"]

        # A second independent chat uses the same question, topic version and saved settings.
        paired = _json_output(url, "ask", browser_question, "--topic", title, "--saved", "--no-wait")
        assert paired["session_id"] != browser_answer["session_id"]
        cli_chat = runtime.process_one(JobKind.chat)
        assert cli_chat is not None and cli_chat.state == JobState.completed
        cli_answer = _json_output(url, "resume", paired["message_id"])
        assert cli_answer["answer_text"] == browser_answer["answer_text"]
        assert cli_answer["effective_answer_detail"] == browser_answer["effective_answer_detail"]
        assert cli_answer["job"]["chat_outcome"] == browser_answer["job"]["chat_outcome"]
        citation_fields = ("source_leaf_id", "content_digest", "page_index", "excerpt", "saved_project")
        assert [[c[field] for field in citation_fields] for c in cli_answer["citations"]] == [
            [c[field] for field in citation_fields] for c in browser_answer["citations"]
        ]


def test_single_chat_visible_saved_default_and_edit_choice(tmp_path, monkeypatch):
    from super_rag.library.services import DocumentLibraryServices
    from super_rag.library.workflow import DocumentLibraryApplication
    from tests.unit.test_super_rag_ragi_api import _client

    client = _client(tmp_path, with_corpus=True, project_selection_enabled=True, run_workers=False)
    runtime = client.app.state.runtime
    runtime.single_chat_enabled = True
    app = DocumentLibraryApplication(runtime.store, reconstructor=_FixtureReconstructor(run_scoped=True))
    runtime.services = DocumentLibraryServices(app)
    pointer = runtime.knowledge_bodies.read_active_pointer()
    saved = client.post("/api/v1/knowledge-bodies/save",json={
        "command":{"idempotency_key":"browser-save","expected_body_id":pointer.body_id,
            "expected_working_instance_id":pointer.working_instance_id,
            "expected_pointer_digest":pointer.pointer_digest},
        "display_name":"Browser trial"})
    assert saved.status_code == 200, saved.text
    original = saved.json()["saved_version"]
    doc = runtime.store.inbox / "working-extra.pdf"
    doc.write_bytes(SOURCE.read_bytes()+b"\n% another edition\n")
    assert app.process_document(doc,run_id="fixture:browser").ingested_count == 1
    with _open_browser(client.app) as (page,url):
        page.get_by_role("tab",name="Chat",exact=True).click()
        summary = page.locator("#chat-project-selection-summary")
        expect(summary).to_contain_text("Browser trial")
        summary.click()
        selected = page.locator("[data-chat-project]")
        expect(selected).to_be_checked()
        edits = page.get_by_role("checkbox",name="Include my edits")
        expect(edits).not_to_be_checked()
        expect(page.locator("#chat-project-selection")).to_contain_text("Unsaved edits excluded")
        selected.uncheck()
        page.reload()
        page.get_by_role("tab",name="Chat",exact=True).click()
        expect(summary).to_contain_text("no topics selected")
        summary.click()
        selected.check()
        edits.focus()
        page.keyboard.press("Space")
        expect(edits).to_be_checked()
        page.locator("#sidebar-new-chat").click()
        expect(summary).to_contain_text("Unsaved edits excluded")
        if not edits.is_visible():
            summary.click()
        expect(edits).not_to_be_checked()
        edits.check()
        question = "What is the synthetic source entry?"
        page.get_by_role("textbox", name="Question").fill(question)
        with page.expect_response(lambda reply: reply.request.method == "POST" and reply.url.endswith("/messages")) as sent:
            page.get_by_role("button", name="Ask RAGI", exact=True).click()
        assert sent.value.status == 202, sent.value.text()
        posted = sent.value.request.post_data_json["selection"]
        assert posted["topics"][0]["working_pointer_digest"]
        scope = sent.value.json()["project_scope"]
        assert scope["projects"][0]["version_id"] != original["version_id"]
        expect(summary).to_contain_text("Unsaved edits excluded")
        assert runtime.process_one(JobKind.chat).state == JobState.completed
        cli = _json_output(url,"ask",question,"--include-edits","--no-wait")
        assert cli["project_scope"] == scope
        assert runtime.process_one(JobKind.chat).state == JobState.completed
        default = _json_output(url,"ask",question,"--no-wait")
        assert default["project_scope"]["projects"][0]["version_id"] == original["version_id"]
        assert runtime.process_one(JobKind.chat).state == JobState.completed
    client.close()


def test_guidance_cli_selection_and_override(tmp_path, monkeypatch):
    from tests.unit.test_super_rag_ragi_api import _client

    monkeypatch.setenv("RAGI_TOPIC_GUIDANCE", "1")
    client = _client(tmp_path, with_corpus=True, project_selection_enabled=True, run_workers=False)
    pointer = client.app.state.runtime.knowledge_bodies.read_active_pointer()
    topic = client.post(
        "/api/v1/knowledge-bodies/save",
        json={
            "command": {
                "idempotency_key": "guidance-parity",
                "expected_body_id": pointer.body_id,
                "expected_working_instance_id": pointer.working_instance_id,
                "expected_pointer_digest": pointer.pointer_digest,
            },
            "display_name": "Trial",
        },
    ).json()["saved_version"]["body_id"]
    assert (
        client.put(
            f"/api/v1/topics/{topic}/guidance",
            json={
                "expected_revision": 0,
                "sections": {"other": "Private marker"},
                "enabled": True,
            },
        ).status_code
        == 200
    )
    with _open_browser(client.app) as (_page, url):
        assert any(item["name"] == "get-guidance" for item in _json_output(url, "operations"))
        args = ("ask", "What is the entry?", "--topic", "Trial", "--no-wait")
        active = _json_output(url, *args)
        assert active["guidance_applied"] == {topic: 1}
        assert "Private marker" not in str(active)
        bypass = _json_output(url, *args, "--without-guidance")
        assert bypass["guidance_skipped"] and "guidance_applied" not in bypass
    client.close()


def test_damaged_guidance_does_not_block_other_topics(tmp_path, monkeypatch):
    from tests.integration.test_super_rag_topic_guidance import clone_topic
    from tests.unit.test_super_rag_ragi_api import _client

    monkeypatch.setenv("RAGI_TOPIC_GUIDANCE", "1")
    client = _client(tmp_path, with_corpus=True, project_selection_enabled=True, run_workers=False)
    runtime = client.app.state.runtime
    damaged = clone_topic(runtime, "Damaged")
    healthy = clone_topic(runtime, "Healthy")
    assert client.put(
        f"/api/v1/topics/{damaged}/guidance",
        json={"expected_revision": 0, "enabled": True, "sections": {"other": "Private marker"}},
    ).status_code == 200
    with runtime.database.connect() as db:
        db.execute("UPDATE topic_guidance SET digest='broken' WHERE body_id=?", (damaged,))
    with _open_browser(client.app) as (page, url):
        page.get_by_role("tab", name="Topics", exact=True).click()
        card = page.locator("article.topic-card").filter(has_text="Damaged")
        expect(card).to_contain_text("Guidance could not be verified")
        expect(card).not_to_contain_text("Private marker")
        expect(page.get_by_role("button", name="Guidance", exact=True)).to_have_count(1)
        card.get_by_role("checkbox").check()
        expect(page.get_by_role("button", name="Ask selected topics")).to_be_disabled()
        page.get_by_role("tab", name="Chat", exact=True).click()
        expect(page.locator("#chat-topic-selection-guidance")).to_be_visible()
        expect(page.locator("#chat-topic-selection-guidance")).to_contain_text("Deselect")
        expect(page.get_by_role("button", name="Ask RAGI", exact=True)).to_be_disabled()
        page.locator("#chat-project-selection summary").click()
        page.get_by_role("checkbox", name="Damaged").uncheck()
        page.get_by_role("checkbox", name="Healthy").check()
        expect(page.get_by_role("button", name="Ask RAGI", exact=True)).to_be_enabled()
        args = ("ask", "Which entry?", "--no-wait", "--topic")
        failure = _cli(url, *args, "Damaged", "--without-guidance")
        assert failure.returncode and "could not be verified" in failure.stderr + failure.stdout
        result = _json_output(url, *args, "Healthy")
        assert result["project_scope"]["projects"][0]["project_id"] == healthy
    client.close()


def test_guidance_mixed_working_and_saved(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from super_rag.library.services import DocumentLibraryServices
    from super_rag.library.workflow import DocumentLibraryApplication
    from tests.integration.test_super_rag_single_chat import QUESTION
    from tests.integration.test_super_rag_topic_guidance import clone_topic, guided_reader
    from tests.unit.test_super_rag_ragi_api import _client

    monkeypatch.setenv("RAGI_TOPIC_GUIDANCE", "1")
    client = _client(tmp_path, with_corpus=True, project_selection_enabled=True, run_workers=False)
    runtime = client.app.state.runtime
    runtime.single_chat_enabled = True
    app = DocumentLibraryApplication(
        runtime.store, reconstructor=_FixtureReconstructor(run_scoped=True)
    )
    runtime.services = DocumentLibraryServices(app)
    pointer = runtime.knowledge_bodies.read_active_pointer()
    saved = client.post(
        "/api/v1/knowledge-bodies/save",
        json={
            "command": {
                "idempotency_key": "mixed",
                "expected_body_id": pointer.body_id,
                "expected_working_instance_id": pointer.working_instance_id,
                "expected_pointer_digest": pointer.pointer_digest,
            },
            "display_name": "Trial",
        },
    )
    first = saved.json()["saved_version"]["body_id"]
    second = clone_topic(runtime, "Other")
    for topic, enabled in [(first, True), (second, False)]:
        assert (
            client.put(
                f"/api/v1/topics/{topic}/guidance",
                json={
                    "expected_revision": 0,
                    "sections": {"scope": "Private " + topic},
                    "enabled": enabled,
                },
            ).status_code
            == 200
        )
    doc = runtime.store.inbox / "working-extra.pdf"
    doc.write_bytes(SOURCE.read_bytes() + b"\n% another edition\n")
    assert app.process_document(doc, run_id="fixture:mixed").ingested_count == 1
    calls = guided_reader(SimpleNamespace(runtime=runtime), monkeypatch, hybrid=False)
    with _open_browser(client.app) as (page, url):
        page.get_by_role("tab", name="Chat", exact=True).click()
        page.locator("#chat-project-selection-summary").click()
        page.locator(f'[data-chat-project="{second}"]').check()
        page.get_by_role("checkbox", name="Include my edits").check()
        expect(page.get_by_text("View guidance · Trial", exact=False)).to_be_visible()
        expect(page.get_by_text("View guidance · Other", exact=False)).to_have_count(0)
        page.get_by_role("textbox", name="Question").fill(QUESTION)
        with page.expect_response(
            lambda r: r.request.method == "POST" and r.url.endswith("/messages")
        ) as sent:
            page.get_by_role("button", name="Ask RAGI", exact=True).click()
        assert sent.value.status == 202, sent.value.text()
        assert sent.value.request.post_data_json["guidance_revisions"] == {first: 1, second: 1}
        browser = sent.value.json()
        assert browser["guidance_applied"] == {first: 1}
        assert runtime.process_one(JobKind.chat).state == JobState.completed
        cli = _json_output(
            url,
            "ask",
            QUESTION,
            "--topic",
            "Other",
            "--topic",
            "Trial",
            "--include-edits",
            "--no-wait",
        )
        assert cli["guidance_fingerprint"] == browser["guidance_fingerprint"]

        def projects(item):
            return {p["project_id"]: p["version_id"] for p in item["project_scope"]["projects"]}

        assert projects(browser) == projects(cli)
        assert projects(browser)[first] != saved.json()["saved_version"]["version_id"]
        assert runtime.process_one(JobKind.chat).state == JobState.completed
        assert (
            sum("Private " + first in prompt for kind, prompt in calls if kind == "question-plan")
            == 2
        )
        assert all("Private " + second not in prompt for kind, prompt in calls)
        for item in (browser, cli):
            restored = runtime.database.get_message(item["message_id"])
            assert restored.answer_text and restored.citations, restored.user_message
    client.close()
