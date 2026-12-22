"""Change review questions in Settings and follow a real Chat submission to publication."""

import pytest
from playwright.sync_api import expect

from super_rag.ragi.contracts import JobKind
from tests.integration.test_additional_scientific_review import PATH, PLAN
from tests.integration.test_super_rag_follow_up_browser import live_chat
from tests.integration.test_super_rag_full_text_guidance import (
    PREFERENCE,
    answer,
    finish,
    roles,
    submit,
)
from tests.integration.test_super_rag_full_text_guidance import chat as chat
from tests.integration.test_super_rag_full_text_guidance import direct as direct
from tests.integration.test_super_rag_full_text_guidance import playback as playback
from tests.integration.test_super_rag_full_text_guidance import reader as reader
from tests.integration.test_super_rag_full_text_guidance import tmp_path as tmp_path
from tests.integration.test_super_rag_primary_text import ENTRY
from tests.integration.test_super_rag_single_chat import QUESTION

pytestmark = [
    pytest.mark.integration, pytest.mark.super_rag_ragi_browser,
    pytest.mark.parametrize("reader", ["default"], indirect=True),
]


def setting(page):
    page.locator("#status-panel-open").click()
    control = page.get_by_role("switch", name="Additional scientific review", exact=True)
    expect(control).to_be_enabled()
    return control


def seed(chat, reader):
    reader["respond"] = lambda kind, prompt: PLAN if kind.endswith("-plan") else answer(kind, prompt)
    first = finish(chat, submit(chat, 1))
    assert first["answer_text"] == ENTRY
    reader["calls"].clear()
    return first


@pytest.mark.parametrize("width", [390, 1350])
def test_switch_graph_and_saved_answer_agree_with_reviewers_actual_input(chat, reader, width):
    first = seed(chat, reader)
    with live_chat(chat, first, width) as (page, requests):
        graph = page.locator("section.evidence-explorer")
        seen = []
        original = reader["respond"]

        def observe(kind, prompt):
            role = kind.rsplit("-", 1)[-1]
            seen.append(role)
            if role == "plan":
                step = graph.locator('.is-active[data-progress-node="planning_requirements"]')
                expect(step).to_be_visible()
                expect(step).to_contain_text("Prepare questions")
                expect(graph).not_to_contain_text(PREFERENCE)
            return original(kind, prompt)

        reader["respond"] = observe
        for enabled in (True, False):
            control = setting(page)
            expect(control).to_be_checked()
            if not enabled:
                control.press("Space")
                expect(control).not_to_be_checked()
                expect(page.locator("#additional-scientific-review-status")).to_contain_text("Off")
            assert not page.locator("#status-drawer").evaluate("d => d.scrollWidth > d.clientWidth + 1")
            page.locator("#status-drawer-close").click()
            page.locator("#question").fill(QUESTION)
            with page.expect_response(
                lambda r: r.request.method == "POST" and r.url.endswith("/messages")
            ) as response:
                page.get_by_role("button", name="Ask RAGI", exact=True).click()
            assert response.value.status == 202
            message = response.value.json()
            chat.runtime.process_one(JobKind.chat)
            expect(page.locator("#question")).to_be_enabled()
            assert seen == roles(reader) == (["write", "plan", "review", "coverage"] if enabled
                                            else ["write", "review", "coverage"])
            for role, (_, prompt) in zip(seen, reader["calls"], strict=True):
                assert (PREFERENCE in prompt) == (role in ("write", "coverage"))
                assert (PLAN["parts"][0]["question"] in prompt) == (enabled and role == "review")
            card = page.locator(f'[data-message-id="{message["message_id"]}"]')
            expect(card).to_contain_text(ENTRY)
            history = card.locator("details.evidence-explorer-summary")
            history.locator("summary").click()
            expect(history.locator('[data-progress-node="providing_response"].is-complete')).to_be_visible()
            expect(history.locator('[data-progress-node="planning_requirements"]')).to_have_count(int(enabled))
            expect(history.locator('[data-progress-node="checking_factual_support"]')).to_have_count(1)
            seen.clear()
            reader["calls"].clear()

        assert len(requests) == 2
        page.reload()
        page.locator("#chat-tab").click()
        control = setting(page)
        expect(control).not_to_be_checked()
        control.click()
        expect(page.locator("#additional-scientific-review-status")).to_contain_text("On")
        page.locator("#status-drawer-close").click()
        for index, saved in ((-2, "On"), (-1, "Off")):
            details = page.locator('details[data-disclosure="technical"]').nth(index)
            details.locator(":scope > summary").click()
            expect(details.locator("[data-review-setting]")).to_have_text(saved)
        assert chat.client.get(PATH).json()["enabled"] is True


def test_a_stale_window_cannot_overwrite_the_saved_choice(chat, reader):
    first = seed(chat, reader)
    with live_chat(chat, first, 1200) as (page, _):
        control = setting(page)
        expect(control).to_be_checked()
        assert chat.client.patch(PATH, json=dict(enabled=False, expected_enabled=True)).status_code == 200
        control.click()
        expect(page.locator("#additional-scientific-review-status")).to_contain_text("Another window")
        expect(control).to_be_disabled()
        page.locator("#reload-additional-scientific-review").click()
        expect(control).to_be_enabled()
        expect(control).not_to_be_checked()
        expect(page.get_by_role("switch", name="Passage-informed search")).not_to_be_checked()
