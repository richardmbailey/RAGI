"""A question can resume only on the current grant, with the original draft and limits."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from super_rag.retrieval.direct_scientific_answers import decisions, science, transport
from super_rag.runtime.time_extension import CALL_INCREMENT, QuestionTimeExtension

from .test_super_rag_text_decisions import answer, checked, preferences
from .test_super_rag_text_manuscript import fixture


def test_call_grants_are_one_shot_and_independent_of_time():
    cancellation = Event()
    pending = Event()
    reports = []

    def notify(phase, amount):
        reports.append((phase, amount))
        if amount is None:
            pending.set()

    extension = QuestionTimeExtension(cancellation, report=notify)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            previous = ""
            for _ in range(2):
                pending.clear()
                waiting = pool.submit(extension.wait_for_calls)
                assert pending.wait(2)
                token, _, phase = extension.pending()
                assert phase == "calls" and token != previous
                now = extension.active_clock_ns()
                assert not extension.grant_calls(previous)
                assert not extension.grant(token, 5)
                assert now == extension.active_clock_ns()
                assert not waiting.done()
                assert extension.grant_calls(token)
                assert waiting.result(timeout=2) == CALL_INCREMENT == 4
                assert extension.granted_search_ms() == 0 and extension.pending() is None
                assert not extension.grant_calls(token)
                previous = token
            pending.clear()
            waiting = pool.submit(extension.wait, 90)
            assert pending.wait(2)
            token, minimum, phase = extension.pending()
            assert minimum == 2 and phase == "reasoning"
            assert not extension.grant_calls(token)
            assert extension.grant(token, 2)
            assert waiting.result(timeout=2) == 120
        finally:
            cancellation.set()
    assert reports == [("calls", None), ("calls", 4)] * 2 + [
        ("reasoning", None),
        ("reasoning", 120),
    ]


def test_no_pause_for_an_optional_improvement(monkeypatch):
    monkeypatch.setattr(decisions, "CHAT_CALLS", 2)
    book, anchors = fixture()
    replies = iter([answer(), checked()])
    result = decisions.decide(
        "How many?",
        book,
        book,
        anchors,
        lambda _: next(replies),
        lambda *_: None,
        full_text_chat=True,
        guidance=preferences("Consider the reference group."),
        request_calls=lambda: pytest.fail("no pause for optional coverage"),
    )
    assert result.shown and result.decision == "complete"


def test_noninteractive_question_stops_at_the_new_limit():
    book, anchors = fixture()
    q = decisions._Question(
        "How many?",
        book,
        book,
        anchors,
        lambda _: checked(),
        lambda *_: None,
        full_text_chat=True,
        calls=15,
    )
    assert q.limit == 16
    assert q.ensure_room() and not q.ensure_room(2)
    q.calls = 16
    assert not q.ensure_room()
    assert decisions.MAX_CALLS == 14


def test_call_17_requires_a_grant_in_both_the_decision_and_transport():
    book, anchors = fixture()
    counts = []
    q = decisions._Question(
        "How many?",
        book,
        book,
        anchors,
        lambda _: answer(),
        lambda *_: None,
        full_text_chat=True,
        calls=16,
        request_calls=lambda: counts.append(1) or 4,
    )
    task = science.write(q.question, book, full_text_chat=True)
    scope = {a.document_id: "scoped:" + a.document_id for a in anchors.values()}
    with pytest.raises(ValueError):
        transport.invocation(task, scope, "x", "g", Event(), 17, chat_limit=q.limit)
    assert q.ask(task, science.Draft) == answer()
    assert counts == [1] and q.limit == 20 and q.calls == 17
    assert transport.invocation(task, scope, "x", "g", Event(), 17, chat_limit=q.limit)
    q.calls = 20
    with pytest.raises(decisions._StopError, match="repeated"):
        q.ask(task, science.Draft)
    assert counts == [1]
    assert q.ensure_room() and q.limit == 24 and counts == [1, 1]
