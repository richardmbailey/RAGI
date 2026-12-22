"""The large Topic search and its record are visible in saved Chat on phone and desktop."""

import pytest

from tests.integration.test_super_rag_full_text_chat import (
    chat as chat,
)
from tests.integration.test_super_rag_full_text_chat import (
    direct as direct,
)
from tests.integration.test_super_rag_full_text_chat import (
    main_reader as main_reader,
)
from tests.integration.test_super_rag_full_text_chat import (
    omit_entry,
    run,
)
from tests.integration.test_super_rag_full_text_chat import (
    playback as playback,
)
from tests.integration.test_super_rag_full_text_chat import (
    tmp_path as tmp_path,
)


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
@pytest.mark.parametrize("width", [390, 1350])
def test_large_topic_shows_search_then_reading_and_cited_pages(chat, main_reader, monkeypatch, width):
    from playwright.sync_api import expect

    from super_rag.ragi import topic_retrieval
    from tests.integration.test_super_rag_follow_up_browser import live_chat

    chat.hybrid()
    monkeypatch.setattr(topic_retrieval, "too_large", lambda *args: True)
    message = run(chat)
    report = message["project_searches"][0]["reading"]
    with live_chat(chat, message, width) as (page, _):
        scope = page.locator("details.reading-scope")
        expect(scope.locator("summary")).to_contain_text(f"Searched {report['indexed_documents']}")
        expect(scope.locator("summary")).to_contain_text("Cited 1")
        scope.locator("summary").click()
        expect(scope.locator("li")).to_have_count(len(report["papers"]))
        cited = scope.locator("li").filter(has=page.locator("b"))
        expect(cited).to_contain_text(message["citations"][0]["document_name"])
        expect(cited).to_contain_text("Page")
        expect(scope).to_contain_text("may have been missed")
        graph = page.locator("details.evidence-explorer-summary")
        graph.locator("summary").click()
        steps = graph.locator("[data-progress-node]")
        expect(steps).to_have_count(10)
        assert steps.evaluate_all("nodes => nodes.map(n => n.dataset.progressNode)") == [
            "question", "validating_sources", "searching_dense_index", "searching_documents",
            "assembling_evidence_pack",
            "reading_document_scopes", "producing_answer", "checking_factual_support",
            "final_checks", "providing_response",
        ]
        expect(graph.locator('[data-progress-node="validating_sources"].is-complete')).to_be_visible()
        expect(graph.locator('[data-progress-node="searching_dense_index"].is-complete')).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
@pytest.mark.parametrize("width", [390, 1350])
def test_search_for_a_missing_detail_is_visible_after_reload(chat, main_reader, monkeypatch, width):
    from playwright.sync_api import expect

    from tests.integration.test_super_rag_follow_up_browser import live_chat

    omit_entry(chat, monkeypatch)
    answer = main_reader["respond"]

    def reader(kind, prompt):
        if kind.endswith("-gaps"):
            return dict(needs=[dict(
                article="A", question="Which reference gives the synthetic source entry?",
                importance="Unverified working note.",
            )])
        return answer(kind, prompt)

    main_reader["respond"] = reader
    message = run(chat)
    assert message.get("answer_text")
    with live_chat(chat, message, width) as (page, _):
        scope = page.locator("details.reading-scope")
        scope.locator("summary").click()
        receipt = scope.locator(".reading-follow-ups")
        expect(receipt).to_contain_text("Before drafting")
        expect(receipt).to_contain_text(message["citations"][0]["document_name"])
        expect(receipt).to_contain_text("added 1 source line")
        expect(page.locator("body")).not_to_contain_text("Unverified working note.")
        graph = page.locator("details.evidence-explorer-summary")
        graph.locator("summary").click()
        expect(graph.locator('[data-progress-node="checking_coverage"].is-complete')).to_be_visible()
        expect(graph.locator('[data-progress-node="searching_requirements"].is-complete')).to_be_visible()
        # A numbered repeat of each search should still fit inside its box.
        cramped = graph.locator("g.text-step").evaluate_all(
            """nodes => nodes.filter(node => {
              const box = node.querySelector("rect").getBBox();
              return [...node.querySelectorAll("text")].some(label => {
                const b = label.getBBox();
                return b.x < box.x + 5 || b.x + b.width > box.x + box.width - 5;
              });
            }).map(node => node.textContent.trim())"""
        )
        assert not cramped
        order = graph.locator("[data-progress-node]").evaluate_all(
            "nodes => nodes.map(n => n.dataset.progressNode)"
        )
        start = order.index("checking_coverage")
        assert order[start:start + 7] == [
            "checking_coverage", "searching_dense_index", "searching_documents",
            "searching_requirements", "reading_document_scopes",
            "producing_answer", "checking_factual_support",
        ]
        assert order.count("searching_requirements") == 1
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
