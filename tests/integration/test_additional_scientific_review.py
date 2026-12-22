"""Exercise optional planning through ordinary Chat with a recorded provider."""

import pytest

from super_rag.ragi import topic_retrieval
from super_rag.retrieval.direct_scientific_answers import review_questions as i
from tests.integration.test_super_rag_full_text_chat import (
    ENTRY,
    chat_decision,
    paragraph,
    pointer,
    run,
)
from tests.integration.test_super_rag_full_text_chat import chat as chat
from tests.integration.test_super_rag_full_text_chat import direct as direct
from tests.integration.test_super_rag_full_text_chat import main_reader as main_reader
from tests.integration.test_super_rag_full_text_chat import playback as playback
from tests.integration.test_super_rag_full_text_chat import tmp_path as tmp_path
from tests.integration.test_super_rag_single_chat import QUESTION

pytestmark = pytest.mark.parametrize("main_reader", ["default"], indirect=True)
PATH = "/api/v1/chat/additional-scientific-review"

PLAN = {"parts": [{
    "question": "What does the list identify?",
    "reason": "Different categories may have the same label.",
    "importance": "essential",
    "search": "named category list of examples",
    "challenge": "A different section might use this label in another sense.",
}]}

def record(main_reader, plan=PLAN):
    def reply(kind, prompt):
        if kind.endswith("-plan"):
            assert prompt == i.prompt(QUESTION) and ENTRY not in prompt and ".pdf" not in prompt
            return plan
        if kind.endswith("-gaps"):
            return {"needs": []}
        if kind.endswith("-write"):
            return {"paragraphs": [paragraph(pointer(prompt))], "request": None}
        assert kind.endswith("-review") and "[1]" in prompt
        return chat_decision(kind)

    main_reader["respond"] = reply


def roles(main_reader):
    return [k.rsplit("-", 1)[-1] for k, _ in main_reader["calls"]]


@pytest.mark.parametrize("case", ["valid", "schema", "semantic", "empty", "no_spare_call"])
def test_review_only_questions_follow_the_writer_and_preserve_mandatory_review(
    chat, main_reader, monkeypatch, case,
):
    from super_rag.ragi.primary_text import decisions, transport

    record(main_reader, {
        "schema": "{}", "semantic": {"parts": PLAN["parts"] * 2}, "empty": {"parts": []},
    }.get(case, PLAN))
    if case == "no_spare_call":
        monkeypatch.setattr(decisions, "CHAT_CALLS", 2)
    counts = []
    send = transport.send

    def inspect(session, full, scope, call, number):
        counts.append((number, session.runtime.completed_call_count, session.runtime.input_token_count))
        return send(session, full, scope, call, number)

    monkeypatch.setattr(transport, "send", inspect)
    message = run(chat, working=False)
    assert message.get("answer_text") == ENTRY, (message["job"], roles(main_reader))
    planned = case != "no_spare_call"
    assert roles(main_reader) == (["write", "plan", "review"] if planned else ["write", "review"])
    receipts = 1 + int(case not in {"no_spare_call", "schema"})
    assert counts == [(1, 0, 0), (receipts + 1, 1 + int(planned), 350 * (1 + int(planned)))]
    assert [r["calls"] for k, r in main_reader["events"] if k == "primary_decision"] == [2 + planned]
    assert any(k == "primary_plan_rejected" for k, _ in main_reader["events"]) == (
        case in {"schema", "semantic"}
    )
    part = PLAN["parts"][0]
    assert part["question"] not in main_reader["calls"][0][1]
    prompt = main_reader["calls"][-1][1]
    assert (part["question"] in prompt) == (case == "valid")
    assert all(part[k] not in prompt for k in ("reason", "challenge", "search"))


def test_review_only_mode_keeps_the_ordinary_search_and_pre_draft_gap_check(
    chat, main_reader, monkeypatch,
):
    from tests.integration.test_super_rag_full_text_chat import FOLLOW_QUERY, omit_entry

    omit_entry(chat, monkeypatch)
    queried = []
    rank = topic_retrieval.rank

    def capture(search, index, queries, documents):
        queried.append((queries, documents))
        return rank(search, index, queries, documents)

    monkeypatch.setattr(topic_retrieval, "rank", capture)
    record(main_reader)
    reply = main_reader["respond"]

    def respond(kind, prompt):
        if kind.endswith("-gaps"):
            assert kind.endswith("v3-gaps") and ENTRY not in prompt
            assert "provisional_plan" not in prompt and PLAN["parts"][0]["question"] not in prompt
            return dict(needs=[dict(
                article="A", question=FOLLOW_QUERY, importance="Restore the omitted source name.",
            )])
        return reply(kind, prompt)

    main_reader["respond"] = respond
    message = run(chat, working=False)
    assert message.get("answer_text") == ENTRY, (message["job"], roles(main_reader))
    assert roles(main_reader) == ["gaps", "write", "plan", "review"]
    assert queried == [((QUESTION,), queried[0][1]), ((FOLLOW_QUERY,), queried[0][1])]
    report = message["project_searches"][0]["reading"]
    assert "component_queries" not in report and report["questions"] == 2
    assert PLAN["parts"][0]["question"] not in main_reader["calls"][1][1]
    assert PLAN["parts"][0]["question"] in main_reader["calls"][-1][1]


@pytest.mark.parametrize("fault", [
    "lost_receipt", "cancel", "reregister", "repeat", "early", "overwritten", "removed_pair",
])
def test_review_only_mode_never_authorises_a_changed_or_mistimed_call(
    chat, main_reader, monkeypatch, fault,
):
    from super_rag.ragi.primary_text import transport

    record(main_reader)
    plan, send = transport.plan, transport.send

    def checked(session):
        if fault == "reregister":
            session.additional_scientific_review = False
        output = plan(session)
        if fault == "lost_receipt":
            session.raw_responses.clear()
        if fault in {"overwritten", "removed_pair"}:
            key = next(k for k in session.raw_responses if ":primary:write:" in k)
            if fault == "overwritten":
                session.raw_responses[key] = "{}"
            else:
                del session.raw_responses[key]
                del session.writers[key]
        if fault == "cancel":
            session.cancellation.set()
        if fault == "repeat":
            return plan(session)
        return output

    def premature(session, *args, **kwargs):
        plan(session)
        return send(session, *args, **kwargs)

    monkeypatch.setattr(transport, "plan", checked)
    if fault == "early":
        monkeypatch.setattr(transport, "send", premature)
    message = run(chat, working=False)
    assert not message.get("answer_text") and not message.get("citations")
    assert roles(main_reader) == {
        "early": [], "reregister": ["write"],
    }.get(fault, ["write", "plan"])



@pytest.mark.parametrize("resource", ["maximum_attempts", "maximum_completed_calls", "maximum_input_tokens"])
def test_last_runtime_slot_is_for_review_even_with_chat_calls_left(
    chat, main_reader, monkeypatch, resource,
):
    from super_rag.ragi.primary_text import transport

    record(main_reader)
    send = transport.send

    def restrict(session, full, scope, call, number):
        response = send(session, full, scope, call, number)
        if call.role == "write":
            rt = session.runtime
            limit = rt.input_token_count + 110_000 if resource == "maximum_input_tokens" else 2
            rt.budget = rt.budget.model_copy(update={resource: limit})
        return response

    monkeypatch.setattr(transport, "send", restrict)
    message = run(chat, working=False)
    assert roles(main_reader) == ["write", "review"]
    assert message.get("answer_text") == ENTRY
    assert any(k == "primary_advice_omitted" for k, _ in main_reader["events"])


def test_first_reference_repair_receives_no_questions_and_precedes_planning(
    chat, main_reader, monkeypatch,
):
    record(main_reader)
    reply = main_reader["respond"]

    def fix(kind, prompt):
        if kind.endswith("-write"):
            return dict(paragraphs=[paragraph("X8888")], request=None)
        if kind.endswith("-links"):
            assert PLAN["parts"][0]["question"] not in prompt
            return dict(changes=[dict(paragraph=1, references=[pointer(prompt)])])
        return reply(kind, prompt)

    main_reader["respond"] = fix
    message = run(chat, working=False)
    assert roles(main_reader) == ["write", "links", "plan", "review"]
    assert message.get("answer_text") == ENTRY and message["citations"]
    assert PLAN["parts"][0]["question"] in main_reader["calls"][-1][1]


def test_new_review_setting_defaults_to_on_and_rejects_ambiguous_updates(chat, main_reader):
    def get():
        return chat.client.get(PATH).json()

    # A missing file means the documented default. Reading must not materialise one.
    path = chat.runtime.application_root / "state" / "chat-additional-scientific-review.json"
    assert get()["enabled"] is True and not path.exists()
    for bad in ({"enabled": False}, {"enabled": 1, "expected_enabled": True},
                {"enabled": True, "expected_enabled": "no"},
                {"enabled": False, "expected_enabled": True, "override": True}):
        assert chat.client.patch(PATH, json=bad).status_code == 422
    off = dict(enabled=False, expected_enabled=True)
    assert chat.client.patch(PATH, json=off).json()["enabled"] is False
    assert get()["enabled"] is False and path.stat().st_mode & 0o777 == 0o600
    assert chat.client.patch(PATH, json=off).status_code == 409
    assert chat.client.get("/api/v1/chat/passage-search").json()["enabled"] is False
    assert chat.client.patch(PATH, json=dict(enabled=True, expected_enabled=False)).status_code == 200
    assert get()["enabled"] is True


@pytest.mark.parametrize("initial", [True, False])
def test_review_choice_is_frozen_at_submission_including_idempotent_retries(chat, main_reader, initial):
    from super_rag.ragi.contracts import JobKind
    from tests.integration.test_super_rag_associative_evidence_history import submit

    def switch(enabled):
        response = chat.client.patch(PATH, json=dict(enabled=enabled, expected_enabled=not enabled))
        assert response.status_code == 200

    if not initial:
        switch(False)
    record(main_reader)
    queued = submit(chat, "same-request").json()
    switch(not initial)
    retry = submit(chat, "same-request", session=queued["session_id"]).json()
    assert queued["message_id"] == retry["message_id"]
    chat.runtime.process_one(JobKind.chat)
    endpoint = "/api/v1/chat/messages/" + queued["message_id"]
    actual = chat.client.get(endpoint + "/execution-policy").json()
    assert actual["additional_scientific_review"] is initial and actual["answer_verification"]
    assert chat.client.get(endpoint).json().get("answer_text") == ENTRY
    assert roles(main_reader) == (["write", "plan", "review"] if initial else ["write", "review"])
    assert ("provisional_questions" in main_reader["calls"][-1][1]) == initial


@pytest.mark.parametrize("content", ['{"enabled":"yes"}', '{"enabled":true,"enabled":false}',
                                     '[]', "symlink", " " * 4097])
def test_unreadable_preference_only_disables_extra_questions(chat, main_reader, content):
    path = chat.runtime.application_root / "state" / "chat-additional-scientific-review.json"
    if content == "symlink":
        real = path.with_name("other-setting.json")
        real.write_text('{"enabled":true}')
        path.symlink_to(real)
    else:
        path.write_text(content)
    assert chat.client.get(PATH).status_code == 503
    assert chat.client.patch(PATH, json=dict(enabled=False, expected_enabled=True)).status_code == 503
    record(main_reader)
    msg = run(chat)
    assert msg.get("answer_text") == ENTRY and roles(main_reader) == ["write", "review"]
    assert chat.runtime.database.chat_execution_policy(msg["message_id"]).additional_scientific_review is None
    if content == "symlink":
        assert path.is_symlink() and real.read_text() == '{"enabled":true}'


@pytest.mark.parametrize("usage", [
    {}, {"input_tokens": 2, "output_tokens": 4, "usage_is_estimated": True},
    {"input_tokens": 10_000_000, "output_tokens": 1},
])
def test_unknown_or_excess_planning_usage_cannot_be_treated_as_an_empty_list(
    chat, main_reader, playback, usage,
):
    from super_rag.semantic.providers import SemanticProviderUsage

    record(main_reader, "{}")
    dispatch = playback["verify"]

    def uncertain(provider, binding, prompt, **kwargs):
        response = dispatch(provider, binding, prompt, **kwargs)
        if binding.task_contract_version.endswith("-plan"):
            return response.model_copy(update={"usage": SemanticProviderUsage(**usage)})
        return response

    playback["verify"] = uncertain
    message = run(chat)
    assert roles(main_reader) == ["write", "plan"]
    assert not message.get("answer_text") and not message.get("citations")


def test_an_older_answer_never_inherits_the_new_default(chat, main_reader):
    from super_rag.runtime.profiles import ChatExecutionPolicy

    record(main_reader)
    message = run(chat)
    policy = chat.runtime.database.chat_execution_policy(message["message_id"])
    assert policy.additional_scientific_review is True
    prior = policy.model_dump_json(exclude={"additional_scientific_review"})
    restored = ChatExecutionPolicy.model_validate_json(prior)
    assert restored.additional_scientific_review is None
    assert restored.model_dump_json() == prior


def test_restart_preserves_an_explicit_off_independently_of_passage_search(chat, main_reader):
    from tests.unit.test_super_rag_chat_preferences import client_for

    passage = "/api/v1/chat/passage-search"
    assert chat.client.patch(passage, json=dict(enabled=True, expected_enabled=False)).status_code == 200
    assert chat.client.patch(PATH, json=dict(enabled=False, expected_enabled=True)).status_code == 200
    with client_for(chat.runtime.application_root) as restarted:
        assert restarted.get(PATH).json()["enabled"] is False
        assert restarted.get(passage).json()["enabled"] is True
    record(main_reader)
    message = run(chat)
    assert roles(main_reader) == ["write", "review"]
    assert message["answer_text"] == ENTRY
