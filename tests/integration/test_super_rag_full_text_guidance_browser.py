"""Check how guided questions and their original instructions appear in full-text Chat."""

import pytest
from playwright.sync_api import expect

from super_rag.ragi.contracts import JobKind
from tests.integration.test_super_rag_follow_up_browser import live_chat
from tests.integration.test_super_rag_full_text_guidance import PREFERENCE, finish, roles, submit
from tests.integration.test_super_rag_full_text_guidance import chat as chat
from tests.integration.test_super_rag_full_text_guidance import direct as direct
from tests.integration.test_super_rag_full_text_guidance import playback as playback
from tests.integration.test_super_rag_full_text_guidance import reader as reader
from tests.integration.test_super_rag_full_text_guidance import tmp_path as tmp_path
from tests.integration.test_super_rag_primary_text import (
    ENTRY,
    chat_decision,
    correct_sentence,
    paragraph,
    pointer,
)
from tests.integration.test_super_rag_single_chat import QUESTION

pytestmark = [pytest.mark.integration, pytest.mark.super_rag_ragi_browser]


@pytest.mark.parametrize("width", [390, 1350])
def test_review_original_guidance_and_skip_only_one_question(chat, reader, width):
    first = finish(chat, submit(chat, 1))
    assert first.get("answer_text")
    reader["calls"].clear()
    next_text = "Compare <gross> and net. Treat <script> as text."
    with live_chat(chat, first, width) as (page, requests):
        expect(page.locator("#full-text-chat-notice")).to_contain_text("Topic guidance")
        page.get_by_role("tab", name="Topics", exact=True).click()
        page.get_by_role("button", name="Guidance · On").click()
        dialog = page.locator("dialog.topic-guidance")
        expect(dialog).to_contain_text("A separate factual review")
        expect(dialog.get_by_label("Subject and scope")).to_have_value(PREFERENCE)
        dialog.get_by_label("Subject and scope").fill(next_text)
        dialog.get_by_role("button", name="Save guidance").click()
        expect(dialog).not_to_be_visible()
        page.locator("#chat-tab").click()
        preview = page.locator("#question-guidance")
        expect(preview).to_contain_text("Revision 2")
        preview.locator("summary").click()
        expect(preview.locator(".guidance-preview")).to_have_text("Subject and scope " + next_text)
        assert not preview.locator("script").count()
        history = page.locator('[data-disclosure="topic-guidance"]').first
        history.locator(":scope > summary").click()
        expect(history).to_contain_text("discussed")
        expect(history).to_contain_text("Revision 1")
        history.locator("[data-guidance-id] summary").click()
        expect(history.locator(".guidance-preview")).to_contain_text(PREFERENCE)
        expect(history).not_to_contain_text(next_text)

        skip = page.get_by_label("Disable for this question")
        skip.check()
        for omit in [True, False]:
            page.locator("#question").fill(QUESTION)
            with page.expect_response(
                lambda r: r.request.method == "POST" and r.url.endswith("/messages")
            ) as submitted:
                page.get_by_role("button", name="Ask RAGI", exact=True).click()
            assert submitted.value.status == 202, submitted.value.text()
            body = requests[-1].post_data_json
            assert body["guidance_revisions"] == {chat.project.project_id: 2}
            assert body["disable_guidance"] is omit and next_text not in str(body)
            chat.runtime.process_one(JobKind.chat)
            expect(page.locator("#question")).to_be_enabled()
            expect(skip).not_to_be_checked()
            expect(page.get_by_role("button", name="Ask RAGI", exact=True)).to_be_visible()
            expect(page.locator("#chat-history")).to_contain_text("Guidance disabled for this question")
        expect(page.locator('[data-disclosure="topic-guidance"]').last).to_contain_text("Revision 2")
        assert roles(reader) == ["write", "review", "write", "review", "coverage"]
        assert all(PREFERENCE not in text for _, text in reader["calls"])
        assert [next_text in text for _, text in reader["calls"]] == [False, False, True, False, True]
        assert len(requests) == 2


@pytest.mark.parametrize("width,guided", [(390, False), (1350, True)])
def test_working_graph_follows_actual_reader_then_reopens(chat, reader, width, guided):
    first = finish(chat, submit(chat, 1))
    original = reader["respond"]
    stages = {
        "write": "producing_answer", "review": "checking_factual_support",
        "coverage": "checking_usefulness",
    }
    seen = []
    with live_chat(chat, first, width) as (page, requests):
        graph = page.locator("section.evidence-explorer")

        def respond(kind, prompt):
            role = kind.rsplit("-", 1)[-1]
            expect(graph).to_be_visible()
            expect(graph.locator(".is-active[data-progress-node]")).to_have_count(1)
            expect(graph.locator(f'.is-active[data-progress-node="{stages[role]}"]')).to_be_visible()
            expect(graph).not_to_contain_text("Explore knowledge graph")
            expect(graph).not_to_contain_text("reviewed plan")
            expect(graph).not_to_contain_text(PREFERENCE)
            assert not graph.evaluate("g => g.scrollWidth > g.clientWidth + 1")
            seen.append(role)
            return original(kind, prompt)

        reader["respond"] = respond
        if not guided:
            page.get_by_label("Disable for this question").check()
        page.locator("#question").fill(QUESTION)
        with page.expect_response(
            lambda r: r.request.method == "POST" and r.url.endswith("/messages")
        ) as submitted:
            page.get_by_role("button", name="Ask RAGI", exact=True).click()
        assert submitted.value.status == 202
        chat.runtime.process_one(JobKind.chat)
        assert seen == (["write", "review", "coverage"] if guided else ["write", "review"])
        expect(graph).to_have_count(0)
        page.reload()
        page.locator("#chat-tab").click()
        saved = page.locator("details.evidence-explorer-summary").last
        saved.locator("summary").click()
        expect(saved.locator('[data-progress-node="providing_response"].is-complete')).to_be_visible()
        expect(saved.locator('[data-progress-node="checking_usefulness"]')).to_have_count(int(guided))
        expect(saved.locator(".is-active[data-progress-node]")).to_have_count(0)
        assert len(requests) == 1


def test_saved_text_readiness_message_prevents_an_unusable_question(chat, reader, monkeypatch):
    from super_rag.ragi import saved_project_search

    first = finish(chat, submit(chat, 1))
    with live_chat(chat, first, 1150) as (page, requests):
        original = saved_project_search.saved_project_index_missing
        monkeypatch.setattr(saved_project_search, "saved_project_index_missing", lambda *_: True)
        page.reload()
        page.locator("#chat-tab").click()
        expect(page.locator("#chat-topic-selection-guidance")).to_contain_text("Topics")
        expect(page.get_by_role("button", name="Ask RAGI", exact=True)).to_be_disabled()
        monkeypatch.setattr(saved_project_search, "saved_project_index_missing", original)
        page.reload()
        page.locator("#chat-tab").click()
        expect(page.locator("#question")).to_be_enabled()
        expect(page.locator("#chat-topic-selection-guidance")).to_be_hidden()
        assert not requests


@pytest.mark.parametrize("withheld", [True, False])
def test_progress_distinguishes_review_from_approval_and_records_repeated_visits(chat, reader, withheld):
    first = finish(chat, submit(chat, 1))
    original = reader["respond"]
    visits = []
    with live_chat(chat, first, 1350) as (page, requests):
        graph = page.locator("section.evidence-explorer")
        review = '[data-progress-node="checking_factual_support"]'

        def respond(kind, prompt):
            role = kind.rsplit("-", 1)[-1]
            visits.append(role)
            if role == "write":
                return dict(paragraphs=[paragraph(pointer(prompt), "The entry was misread.")], request=None)
            if role == "review" and "correct" not in visits:
                if withheld:
                    return chat_decision(kind, "withhold")
                return chat_decision(kind, "revise", issues=[dict(
                    paragraph=1, kind="support", consequence="The interpretation lacks support.",
                    correction="Identify the entry.",
                )])
            if role == "correct":
                expect(graph.locator('[data-progress-node="revising_answer"].is-active')).to_be_visible()
                expect(graph.locator(review + ".is-pending")).to_contain_text("Review 2")
                page.set_viewport_size({"width": 390, "height": 844})
                expect(graph.locator("svg")).to_have_attribute("width", "312")
                return correct_sentence(ENTRY, "Use the source words.")
            return original(kind, prompt)

        reader["respond"] = respond
        page.locator("#question").fill(QUESTION)
        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/messages")):
            page.get_by_role("button", name="Ask RAGI", exact=True).click()
        chat.runtime.process_one(JobKind.chat)
        expect(page.locator("details.evidence-explorer-summary")).to_have_count(2)
        saved = page.locator("details.evidence-explorer-summary").last
        saved.locator("summary").click()
        if withheld:
            expect(saved).to_contain_text("No answer")
            expect(saved.locator('[data-progress-node="providing_response"].is-complete')).to_have_count(0)
            expect(saved.locator('[data-progress-node="checking_usefulness"]')).to_have_count(0)
        else:
            expect(saved.locator(review + ".is-complete")).to_have_count(2)
            expect(saved.locator('[data-progress-node="providing_response"].is-complete')).to_be_visible()
            assert visits == ["write", "review", "correct", "review", "coverage"]
        assert len(requests) == 1


def test_reference_retry_then_local_edit_is_rechecked_and_survives_reload(chat, reader):
    first = finish(chat, submit(chat, 1))
    reader["calls"].clear()
    private = "Unsupported draft text."
    normal = reader["respond"]

    def respond(kind, prompt):
        if kind.endswith("-write"):
            return dict(
                paragraphs=[dict(text=private, references=[pointer(prompt), "A99999999"])],
                request=None,
            )
        if kind.endswith("-links"):
            return dict(changes=[])
        if kind.endswith("-correct"):
            return dict(changes=[dict(paragraph=1, replacement=[paragraph(pointer(prompt))])],
                        reason="Identify only the supported entry.")
        return normal(kind, prompt)

    reader["respond"] = respond
    with live_chat(chat, first, 1300) as (page, requests):
        page.locator("#question").fill(QUESTION)
        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/messages")):
            page.get_by_role("button", name="Ask RAGI", exact=True).click()
        chat.runtime.process_one(JobKind.chat)
        assert roles(reader) == ["write", "links", "links", "correct", "review", "coverage"]
        expect(page.locator("details.evidence-explorer-summary")).to_have_count(2)
        page.reload()
        page.locator("#chat-tab").click()
        saved = page.locator("details.evidence-explorer-summary").last
        saved.locator("summary").click()
        expect(saved).to_contain_text("Retrying reference correction (1 invalid reference)")
        expect(saved).to_contain_text("changing references alone")
        expect(saved).not_to_contain_text(private)
        expect(saved).not_to_contain_text("A99999999")
        steps = saved.locator("[data-progress-node]")
        expect(steps).to_have_count(10)
        assert steps.evaluate_all("ns => ns.map(n => n.dataset.progressNode)") == [
            "question", "reading_document_scopes", "producing_answer", "checking_answer",
            "checking_answer", "revising_answer", "checking_factual_support",
            "checking_usefulness", "final_checks", "providing_response",
        ]
        expect(saved.locator('[data-progress-node="providing_response"].is-complete')).to_be_visible()
        assert len(requests) == 1


def test_reference_failure_after_revision_is_visible_without_disclosing_the_draft(chat, reader):
    first = finish(chat, submit(chat, 1))
    reader["calls"].clear()
    private = "Unverified revised interpretation."

    def respond(kind, prompt):
        if kind.endswith("-write"):
            return dict(paragraphs=[paragraph(pointer(prompt))], request=None)
        if kind.endswith("-review"):
            return chat_decision(kind, "revise", structural=True, issues=[dict(
                paragraph=1, kind="support", consequence="Missing condition.",
                correction="Add the condition with its source.",
            )])
        if kind.endswith("-correct"):
            return dict(changes=[dict(paragraph=1, edits=[], add=[], remove=[],
                                      restructure=[paragraph("Z42", private)])],
                        request=[], reason="Supply the condition.")
        assert kind.endswith("-links")
        return dict(changes=[dict(paragraph=1, references=["Z42"])])

    reader["respond"] = respond
    with live_chat(chat, first, 1300) as (page, requests):
        page.locator("#question").fill(QUESTION)
        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/messages")):
            page.get_by_role("button", name="Ask RAGI", exact=True).click()
        chat.runtime.process_one(JobKind.chat)
        assert roles(reader) == ["write", "review", "correct", "links", "links"]
        expect(page.locator("details.evidence-explorer-summary")).to_have_count(2)
        saved = page.locator("details.evidence-explorer-summary").last
        saved.locator("summary").click()
        expect(saved.locator('[data-progress-node="checking_answer"]')).to_have_count(2)
        expect(saved.locator('[data-progress-node="checking_answer"].is-failed')).to_have_count(1)
        expect(saved).to_contain_text(
            "could not verify the references after correction (1 invalid reference). "
            "A revised paragraph is affected."
        )
        expect(saved).to_contain_text("No answer")
        expect(saved).not_to_contain_text(private)
        expect(saved).not_to_contain_text("Z42")
        assert len(requests) == 1


def test_graph_preserves_the_order_of_a_long_guided_answer_after_reload(chat, reader):
    """Repeat the sequence observed in the urban comparison, using invented text only."""
    first = finish(chat, submit(chat, 1))
    original = reader["respond"]
    reader["calls"].clear()
    issues = ("support", "omission", "misleading")
    with live_chat(chat, first, 1350) as (page, requests):
        graph = page.locator("section.evidence-explorer")

        def respond(kind, prompt):
            if kind.endswith("-write"):
                return dict(paragraphs=[paragraph("Z42", "Unverified entry.")], request=None)
            if kind.endswith("-links"):
                return dict(changes=[dict(paragraph=1, references=[pointer(prompt)])])
            edits = roles(reader).count("correct")
            if kind.endswith("-review") and edits < len(issues):
                return chat_decision(kind, "revise", issues=[dict(
                    paragraph=1, kind=issues[edits], consequence="Ambiguous original wording.",
                    correction="Use the wording of the source.",
                )])
            if kind.endswith("-correct"):
                text = ENTRY
                if edits < len(issues):
                    text = ("An ambiguous description.", "An incomplete description.")[edits - 1]
                return correct_sentence(text, "Clarify.")
            if kind.endswith("-coverage"):
                expect(graph.locator(".is-active[data-progress-node]")).to_contain_text("Guidance")
                expect(graph.locator('[data-progress-node="checking_factual_support"]')).to_have_count(4)
                expect(graph).to_contain_text("Review 4")
                expect(graph).to_contain_text("Revise 3")
                assert not graph.evaluate("g => g.scrollWidth > g.clientWidth + 1")
            return original(kind, prompt)

        reader["respond"] = respond
        page.locator("#question").fill(QUESTION)
        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/messages")):
            page.get_by_role("button", name="Ask RAGI", exact=True).click()
        chat.runtime.process_one(JobKind.chat)
        assert roles(reader) == ["write", "links", "review", *(["correct", "review"] * 3), "coverage"]
        page.set_viewport_size({"width": 390, "height": 844})
        page.reload()
        page.locator("#chat-tab").click()
        expect(page.locator("details.evidence-explorer-summary")).to_have_count(2)
        saved = page.locator("details.evidence-explorer-summary").last
        saved.locator("summary").click()
        nodes = saved.locator("[data-progress-node].is-complete")
        expect(nodes).to_have_count(14)
        assert nodes.evaluate_all("ns => ns.map(n => n.dataset.progressNode)") == [
            "question", "reading_document_scopes", "producing_answer", "checking_answer",
            "checking_factual_support", *(["revising_answer", "checking_factual_support"] * 3),
            "checking_usefulness", "final_checks", "providing_response",
        ]
        expect(saved.locator(".is-active[data-progress-node]")).to_have_count(0)
        assert not saved.evaluate("g => g.scrollWidth > g.clientWidth + 1")
        assert len(requests) == 1

@pytest.mark.parametrize("stop", [False, True])
def test_user_can_continue_at_the_call_limit_without_restarting(chat, reader, monkeypatch, stop):
    from concurrent.futures import ThreadPoolExecutor

    from super_rag.retrieval.direct_scientific_answers import decisions

    first = finish(chat, submit(chat, 1))
    reader["calls"].clear()
    assert decisions.CHAT_CALLS == 16
    monkeypatch.setattr(decisions, "CHAT_CALLS", 1)
    with live_chat(chat, first, 390 if stop else 1350) as (page, requests):
        page.locator("#question").fill(QUESTION)
        with page.expect_response(
            lambda r: r.request.method == "POST" and r.url.endswith("/messages")
        ) as response:
            page.get_by_role("button", name="Ask RAGI", exact=True).click()
        message = response.value.json()
        job = message["job"]["job_id"]
        url = "/api/v1/jobs/" + job
        with ThreadPoolExecutor(max_workers=1) as workers:
            future = workers.submit(chat.runtime.process_one, JobKind.chat)
            try:
                expect(page.locator("#chat-work-heading")).to_contain_text("Continue checking")
                expect(page.locator("#active-chat-message")).to_contain_text("4 more model calls")
                expect(page.locator("#extra-chat-minutes")).not_to_be_visible()
                assert roles(reader) == ["write"]
                prompt = chat.runtime.pending_time_extension(job)
                assert prompt.phase == "calls" and prompt.additional_calls == 4
                grant = {"request_id": prompt.request_id, "continue_answer": True}
                assert chat.client.post(url + "/extend-time", json={
                    "request_id": prompt.request_id, "minutes": 5,
                }).status_code == 409
                assert chat.client.post(url + "/extend-time", json={
                    **grant, "request_id": "0" * 32,
                }).status_code == 409
                assert chat.runtime.pending_time_extension(job) == prompt
                if stop:
                    page.locator("#cancel-chat-job").click()
                else:
                    page.locator("#extend-chat-time button").click()
                future.result(timeout=10)
                assert chat.client.post(url + "/extend-time", json=grant).status_code == 409
            finally:
                if not future.done():
                    chat.client.post(url + "/cancel")
        expect(page.locator("#question")).to_be_enabled()
        assert len(requests) == 1
        result = chat.client.get("/api/v1/chat/messages/" + message["message_id"]).json()
        assert result["job"]["chat_outcome"] == ("cancelled" if stop else "completed")
        assert bool(result.get("answer_text")) != stop
        assert roles(reader) == (["write"] if stop else ["write", "review", "coverage"])
        assert not result.get("time_extension")


def test_ask_selected_waits_for_saved_version_and_opens_on_the_first_click(chat, reader):
    first = finish(chat, submit(chat, 1))
    with live_chat(chat, first, 1150) as (page, requests):
        preparing = True

        def topics(route):
            response = route.fetch()
            library = response.json()
            if preparing:
                for card in library["cards"]:
                    card.update(saved_search_missing=True, saved_search_preparation="queued")
            route.fulfill(response=response, json=library)

        page.route("**/api/v1/topics", topics)
        page.reload()
        page.locator("#topics-tab").click()
        selected = page.locator("input[data-topic-project]").first
        selected.check()
        ask = page.locator("#ask-selected-projects")
        expect(page.locator("#topic-library-grid")).to_contain_text("Preparing saved search")
        expect(ask).to_be_disabled(timeout=3000)
        expect(page.locator("#topic-project-selection-count")).to_contain_text("preparing")
        preparing = False
        # No worker event or page reload. The selected version becomes available.
        expect(ask).to_be_enabled(timeout=14000)
        expect(selected).to_be_checked()
        ask.click()
        expect(page.locator("#full-text-chat-notice")).to_be_visible()
        expect(page.locator("#question")).to_be_enabled()
        assert not requests


@pytest.mark.parametrize("delay_history", [False, True])
def test_saved_topics_show_their_wiki_without_requesting_a_nonexistent_working_copy(
    chat, reader, delay_history,
):
    first = finish(chat, submit(chat, 1))
    with live_chat(chat, first, 1150) as (page, _):
        active_requests = []

        def topics(route):
            response = route.fetch()
            library = response.json()
            library.update(editing_closed=True, unsaved_work=None, selected_wiki_enabled=True)
            for card in library["cards"]:
                card.update(is_active=False, is_modified=False)
            route.fulfill(response=response, json=library)

        page.route("**/api/v1/topics", topics)
        page.route("**/api/v1/wiki/graph*", lambda route: (
            active_requests.append(route.request.url), route.fulfill(status=503),
        ))
        # Keep a checked Topic across reload. A late response for the remembered
        # chat must not undo a choice made on the Topics page while it loads.
        history = []
        if delay_history:
            page.locator("#topics-tab").click()
            page.locator("input[data-topic-project]").first.check()
            page.route("**/api/v1/chat/sessions/*", lambda route: history.append(route))
        page.reload()
        page.locator("#topics-tab").click()
        box = page.locator("input[data-topic-project]").first
        message = page.locator("#chat-history [data-message-id]").first
        if delay_history:
            expect(box).to_be_checked()
        else:
            expect(message).to_be_attached()
        box.uncheck()
        if delay_history:
            assert len(history) == 1
            history[0].continue_()
            expect(message).to_be_attached()
        expect(box).not_to_be_checked()
        expect(page.locator("#topic-project-selection-count")).to_have_text("0 topics selected")
        page.locator("#wiki-tab").click()
        expect(page.locator("#selected-wiki")).to_be_visible(timeout=3000)
        expect(page.locator("#selected-wiki-status")).to_contain_text("Tick topics")
        expect(page.locator('[data-wiki-scope="active"]')).to_be_disabled()
        page.locator("#topics-tab").click()
        box.check()
        with page.expect_request("**/api/v1/wiki/selected-graph?*"):
            page.locator("#wiki-tab").click()
        expect(page.locator('[data-wiki-scope="selected"]')).to_have_attribute("aria-pressed", "true")
        assert not active_requests

        expect(box).to_be_checked()


def test_topic_change_while_opening_chat_keeps_the_latest_selection(chat, reader):
    first = finish(chat, submit(chat, 1))
    with live_chat(chat, first, 1150) as (page, questions):
        page.locator("#topics-tab").click()
        box = page.locator("input[data-topic-project]").first
        box.check()
        pending = []

        def delay_new_chat(route):
            if route.request.method == "POST":
                pending.append(route)
            else:
                route.continue_()

        page.route("**/api/v1/chat/sessions", delay_new_chat)
        with page.expect_request(
            lambda r: r.method == "POST" and r.url.endswith("/chat/sessions")
        ):
            page.locator("#ask-selected-projects").click()
        box.uncheck()
        assert len(pending) == 1
        pending[0].continue_()
        expect(page.locator("#topics-status")).to_contain_text("Topic selection changed")
        expect(page.locator("#topics-tab")).to_have_attribute("aria-selected", "true")
        expect(box).not_to_be_checked()
        expect(page.locator("#ask-selected-projects")).to_be_disabled()
        assert not questions
