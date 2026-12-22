"""Test Chat itself against a disposable library with a recorded synthetic answer."""

import json
import threading
import time
from contextlib import contextmanager

import pytest
import uvicorn
from playwright.sync_api import expect, sync_playwright

from tests.integration.test_super_rag_partial_follow_up import (
    SECRET_REASON,
    UNRESOLVED,
    first_answer,
)
from tests.integration.test_super_rag_ragi_browser import _available_port
from tests.integration.test_super_rag_single_chat import chat as chat

DRAFT = "Please keep this unrelated question in the main editor."
EDITED = "When was item <em>one</em> revised? Cite its recorded date."


@contextmanager
def live_chat(chat, original, width):
    port = _available_port()
    config = uvicorn.Config(
        chat.client.app, host="127.0.0.1", port=port, log_level="error", lifespan="off"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": width, "height": 860})
            page.set_default_timeout(6400)
            requests, errors = [], []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on(
                "request",
                lambda r: (
                    requests.append(r)
                    if r.method == "POST" and r.url.endswith("/messages")
                    else None
                ),
            )
            page.add_init_script(
                f"localStorage.setItem('ragi.activeChatSession.v1', {json.dumps(original['session_id'])});"
                "sessionStorage.setItem('ragi.activeView.v1', 'chat');"
            )
            page.goto(f"http://127.0.0.1:{port}")
            page.locator("#chat-tab").click()
            page.locator("#question").fill(DRAFT)
            assert not errors
            yield page, requests
            browser.close()
            assert not errors
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


def control(card, label):
    return card.get_by_role("button", name=label, exact=True)


@pytest.mark.parametrize("width", [1280, 390])
def test_follow_up_is_optional_and_uses_an_independent_editable_question(chat, monkeypatch, width):
    original, _, calls = first_answer(chat, monkeypatch, "versioned")
    offer = original["follow_up_offer"]
    before = len(calls)
    with live_chat(chat, original, width) as (page, requests):
        card = page.get_by_role("region", name="Optional follow-up")
        expect(card).to_be_visible()
        expect(card.get_by_role("heading")).to_have_count(0)
        expect(card).to_contain_text(offer["purpose"])
        assert SECRET_REASON not in card.inner_text() and UNRESOLVED not in card.inner_text()
        control(card, "Keep this answer").click()
        control(card, "Show the option again").click()
        control(card, "Prepare a follow-up").click()
        editor = card.get_by_role("textbox", name="What would you like RAGI to check?")
        expect(editor).to_be_focused()
        expect(editor).to_have_value(offer["question"])
        editor.fill("  ")
        control(card, "Review the question").click()
        expect(editor).to_be_focused()
        control(card, "Restore suggestion").click()
        expect(editor).to_have_value(offer["question"])
        editor.fill(EDITED)
        control(card, "Cancel").click()
        expect(page.locator("#question")).to_have_value(DRAFT)
        control(card, "Prepare a follow-up").click()
        expect(editor).to_have_value(EDITED)
        control(card, "Review the question").click()
        expect(card).to_contain_text("Trial")
        expect(card).to_contain_text(EDITED)
        expect(card.locator("em")).to_have_count(0)
        control(card, "Edit question").click()
        expect(editor).to_have_value(EDITED)
        editor.press("Enter")
        control(card, "Review the question").click()
        assert card.evaluate("e => e.scrollWidth <= e.clientWidth + 1")
        assert not requests and len(calls) == before
        with page.expect_response(
            lambda r: r.request.method == "POST" and r.url.endswith("/messages")
        ) as submitted:
            control(card, "Ask follow-up").click()
        assert submitted.value.status == 202, submitted.value.text()
        assert len(requests) == 1 and len(calls) == before
        body = requests[0].post_data_json
        assert body["question"] == EDITED and body["follow_up_to"] == offer["reference"]
        assert body["selection"]["topics"][0]["version_id"] == chat.project.version_id
        assert not body.get("expand_from_message_id")
        expect(page.locator("#chat-history .chat-message:not(.pending-message)")).to_have_count(2)
        expect(page.locator("#question")).to_have_value(DRAFT)
        expect(page.locator("#chat-history .chat-message").first).to_contain_text(
            original["question"]
        )
        page.reload()
        expect(page.locator("#chat-history .chat-message")).to_have_count(2)
        expect(page.locator("#question")).to_have_value(DRAFT)
        assert len(requests) == 1
        history = chat.runtime.database.get_session(original["session_id"]).messages
        assert history[0].answer_text == original["answer_text"] and history[1].question == EDITED


def test_keyboard_review_across_narrow_layouts_never_submits_implicitly(chat, monkeypatch):
    original, _, calls = first_answer(chat, monkeypatch, "versioned")
    before = len(calls)
    offer = original["follow_up_offer"]
    with live_chat(chat, original, 820) as (page, requests):
        card = page.get_by_role("region", name="Optional follow-up")
        purpose = card.locator(".follow-up-purpose")
        expect(purpose).to_have_text(offer["purpose"])
        expect(card.get_by_role("heading")).to_have_count(0)
        control(card, "Prepare a follow-up").press("Enter")
        editor = card.get_by_role("textbox")
        expect(editor).to_be_focused()
        editor.fill("Check this reference. " + "x" * 385 + "\nDoes that date apply?")
        control(card, "Review the question").press("Enter")
        expect(card).to_contain_text("Does that date apply?")
        for width in (820, 390, 320):
            page.set_viewport_size({"width": width, "height": 821})
            assert card.evaluate("e => e.scrollWidth <= e.clientWidth + 1")
        control(card, "Edit question").press("Enter")
        expect(editor).to_be_focused()
        control(card, "Restore suggestion").press("Space")
        expect(editor).to_have_value(offer["question"])
        control(card, "Cancel").press("Enter")
        expect(control(card, "Prepare a follow-up")).to_be_focused()
        control(card, "Keep this answer").press("Enter")
        expect(purpose).to_be_hidden()
        control(card, "Show the option again").press("Enter")
        expect(purpose).to_be_visible()
        expect(page.locator("#question")).to_have_value(DRAFT)
        assert not requests and len(calls) == before


def test_settings_change_and_failed_submission_do_not_damage_either_draft(chat, monkeypatch):
    original, _, calls = first_answer(chat, monkeypatch, "versioned")
    before = len(calls)
    with live_chat(chat, original, 1140) as (page, requests):
        card = page.get_by_role("region", name="Optional follow-up")
        control(card, "Prepare a follow-up").click()
        editor = card.get_by_role("textbox")
        editor.fill(EDITED)
        control(card, "Review the question").click()
        ask = control(card, "Ask follow-up")
        page.locator("#chat-effort").select_option("thorough")
        expect(ask).to_be_disabled()
        expect(card).to_contain_text("settings changed")
        control(card, "Edit question").click()
        control(card, "Review the question").click()
        expect(card).to_contain_text("thorough")
        page.locator("#chat-project-selection").evaluate("e => e.open = true")
        topic = page.locator("[data-chat-project]").first
        topic.uncheck()
        expect(ask).to_be_disabled()
        topic.check()
        expect(ask).to_be_enabled()
        assert not requests

        package = chat.runtime.knowledge_bodies._package_path(
            chat.project.project_id, chat.project.version_id
        )
        package.rename(package.with_name("withdrawn"))
        ask.click()
        retry = page.locator("button[data-pending-action='retry']")
        expect(retry).to_be_visible()
        expect(page.locator(".pending-error")).to_contain_text("original answer or sources")
        expect(page.locator("#question")).to_have_value(DRAFT)
        retry.click()
        discard = page.locator("button[data-pending-action='discard']")
        expect(discard).to_be_visible()
        assert len(requests) == 2
        assert requests[0].headers["idempotency-key"] == requests[1].headers["idempotency-key"]
        assert requests[0].post_data_json == requests[1].post_data_json
        discard.click()
        expect(editor).to_have_value(EDITED)
        expect(page.locator("#question")).to_have_value(DRAFT)
        assert len(calls) == before
        assert len(chat.runtime.database.get_session(original["session_id"]).messages) == 1


@pytest.mark.parametrize("mode", ["working", "edits"])
def test_follow_up_reuses_the_working_copy_only_after_review(chat, monkeypatch, mode):
    original, _, calls = first_answer(chat, monkeypatch, mode)
    before = len(calls)
    with live_chat(chat, original, 1080) as (page, requests):
        card = page.get_by_role("region", name="Optional follow-up")
        control(card, "Prepare a follow-up").click()
        page.locator("#chat-project-selection").evaluate("e => e.open = true")
        include = page.locator("[data-include-edits]")
        expect(include).to_be_visible()
        control(card, "Review the question").click()
        expect(card).to_contain_text("Include my edits")
        include.check()
        control(card, "Review the question").click()
        expect(card).to_contain_text("working copy")
        include.uncheck()
        expect(control(card, "Ask follow-up")).to_be_disabled()
        include.check()
        assert not requests
        with page.expect_response(
            lambda r: r.request.method == "POST" and r.url.endswith("/messages")
        ) as submitted:
            control(card, "Ask follow-up").dblclick()
        assert submitted.value.status == 202, submitted.value.text()
        expect(page.locator("#chat-history .chat-message:not(.pending-message)")).to_have_count(2)
        assert len(requests) == 1 and len(calls) == before
        request = requests[0].post_data_json
        if mode == "working":
            assert request["working_topic_id"] == chat.project.project_id
        else:
            pointer = chat.runtime.knowledge_bodies.read_active_pointer()
            assert (
                request["selection"]["topics"][0]["working_pointer_digest"]
                == pointer.pointer_digest
            )
        expect(page.locator("#question")).to_have_value(DRAFT)


def test_a_failed_worker_returns_to_the_follow_up_review_without_resubmitting(chat, monkeypatch):
    from super_rag.ragi.contracts import JobKind
    from super_rag.semantic import profiles
    from super_rag.semantic.providers import SemanticProviderUnavailableError
    from tests.integration.test_super_rag_partial_follow_up import submit

    original, payload, _ = first_answer(chat, monkeypatch, "versioned")
    sid = original["session_id"]
    attempted = submit(chat, sid, "unavailable", dict(payload, question=EDITED))
    assert attempted.status_code == 202

    def unavailable(*args, **kwargs):
        raise SemanticProviderUnavailableError("offline")

    monkeypatch.setattr(profiles.CodexCliSemanticProvider, "invoke", unavailable)
    job = chat.runtime.process_one(JobKind.chat)
    assert job.chat_outcome in ("provider_unavailable", "timeout"), job
    with live_chat(chat, original, 1140) as (page, requests):
        control(page, "Review follow-up again").click()
        card = page.get_by_role("region", name="Optional follow-up")
        expect(card.get_by_role("textbox")).to_have_value(EDITED)
        expect(page.locator("#question")).to_have_value(DRAFT)
        control(card, "Review the question").click()
        assert not requests
        with page.expect_response(
            lambda r: r.request.method == "POST" and r.url.endswith("/messages")
        ) as submitted:
            control(card, "Ask follow-up").click()
        assert submitted.value.status == 202, submitted.value.text()
        assert len(requests) == 1
        assert requests[0].post_data_json["follow_up_to"] == payload["follow_up_to"]
        assert requests[0].post_data_json["question"] == EDITED
        expect(page.locator("#question")).to_have_value(DRAFT)


def test_inherited_selection_still_uses_the_original_versions(chat, monkeypatch):
    original, _, _ = first_answer(chat, monkeypatch, "inherited")
    assert original["project_scope"]["explicit_selection"] is False
    with live_chat(chat, original, 1140) as (page, requests):
        card = page.get_by_role("region", name="Optional follow-up")
        control(card, "Prepare a follow-up").click()
        control(card, "Review the question").click()
        with page.expect_response(
            lambda r: r.request.method == "POST" and r.url.endswith("/messages")
        ) as submitted:
            control(card, "Ask follow-up").click()
        assert submitted.value.status == 202, submitted.value.text()
        assert len(requests) == 1
        assert submitted.value.json()["project_scope"] == original["project_scope"]


@pytest.mark.parametrize("skip", [True, False])
def test_guidance_is_reviewed_without_exposing_its_text_in_the_offer(monkeypatch, request, skip):
    from tests.integration.test_super_rag_topic_guidance import save

    monkeypatch.setenv("RAGI_TOPIC_GUIDANCE", "1")
    chat = request.getfixturevalue("chat")
    project = chat.project.project_id
    assert save(chat, "PRIVATE_MARKER use careful terms").status_code == 200
    original, _, calls = first_answer(
        chat,
        monkeypatch,
        "versioned",
        guidance_revisions={project: 1},
        disable_guidance=skip,
    )
    before = len(calls)
    with live_chat(chat, original, 1140) as (page, requests):
        card = page.get_by_role("region", name="Optional follow-up")
        control(card, "Prepare a follow-up").click()
        control(card, "Review the question").click()
        expect(card).to_contain_text("guidance skipped" if skip else "guidance revision 1")
        assert "PRIVATE_MARKER" not in card.inner_text()
        if not skip:
            omit = page.locator("#omit-guidance")
            omit.check()
            expect(control(card, "Ask follow-up")).to_be_disabled()
            omit.uncheck()
        assert not requests and len(calls) == before
        with page.expect_response(
            lambda r: r.request.method == "POST" and r.url.endswith("/messages")
        ) as posted:
            control(card, "Ask follow-up").click()
        assert posted.value.status == 202, posted.value.text()
        body = requests[0].post_data_json
        assert body["guidance_revisions"] == {project: 1} and body["disable_guidance"] is skip
        assert "PRIVATE_MARKER" not in body["question"]
        assert len(requests) == 1 and len(calls) == before
