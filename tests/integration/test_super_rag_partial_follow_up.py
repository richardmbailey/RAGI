"""Exercise the real Chat worker and persistence using only synthetic local test data."""

import json

import pytest

from super_rag.ragi.contracts import JobKind
from super_rag.semantic import profiles
from super_rag.semantic.providers import SemanticProviderResponse, SemanticProviderUsage
from tests.integration.test_super_rag_context_review_chat import reader
from tests.integration.test_super_rag_single_chat import PRODUCTION, QUESTION
from tests.integration.test_super_rag_single_chat import chat as chat

SECOND = "Which synthetic source entry is named in the selected record?"
SECRET_REASON = "The unpublished query is registry code 90154."
UNRESOLVED = "When was the synthetic entry last revised?"


def transport(chat, monkeypatch, *, guided=False):
    from tests.integration.test_super_rag_topic_guidance import guided_reader

    calls = guided_reader(chat, monkeypatch) if guided else reader(chat, monkeypatch, context=False)
    invoke = profiles.CodexCliSemanticProvider.invoke

    def review(self, *, binding, prompt, **kwargs):
        if binding.task_kind.value == "follow-up":
            calls.append(("follow-up", prompt))
            return SemanticProviderResponse(
                output_json=json.dumps(
                    dict(
                        action="stop",
                        query=None,
                        requirement_ids=[],
                        queries=[],
                        reasons=["No further lead."],
                    )
                ),
                usage=SemanticProviderUsage(input_tokens=400, output_tokens=160),
            )
        output = invoke(self, binding=binding, prompt=prompt, **kwargs)
        if binding.task_kind.value != "factual-review":
            return output
        body = json.loads(output.output_json)
        use = body["usefulness_review"]
        use.update(
            action="retrieve_named_gap",
            gap_classification="new_retrieval",
            missing_requirement_aliases=["R1"],
            reasons=[SECRET_REASON],
        )
        use["requirement_findings"][0].update(
            decision="partly_fulfilled", unresolved_question=UNRESOLVED
        )
        return output.model_copy(update={"output_json": json.dumps(body)})

    monkeypatch.setattr(profiles.CodexCliSemanticProvider, "invoke", review)
    return calls


def selection(chat, mode):
    project = chat.project
    if mode == "working":
        return dict(working_topic_id=project.project_id)
    if mode == "saved":
        return dict(project_ids=[project.project_id])
    choice = dict(project_id=project.project_id, version_id=project.version_id)
    if mode == "edits":
        pointer = chat.runtime.knowledge_bodies.read_active_pointer()
        choice["working_pointer_digest"] = pointer.pointer_digest
    return dict(selection=dict(version=2, topics=[choice]))


def submit(chat, sid, key, payload):
    return chat.client.post(
        f"/api/v1/chat/sessions/{sid}/messages",
        json=dict(evidence_lane_profile_id=PRODUCTION.profile_id, **payload),
        headers={"Idempotency-Key": key},
    )


def first_answer(chat, monkeypatch, mode="saved", **choices):
    calls = transport(
        chat,
        monkeypatch,
        guided=bool(choices.get("guidance_revisions") and not choices.get("disable_guidance")),
    )
    sid = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
    if mode == "inherited":
        anchor = submit(
            chat, sid, "anchor", dict(question="Start.", **selection(chat, "saved"))
        ).json()
        assert (
            chat.client.post("/api/v1/jobs/" + anchor["job"]["job_id"] + "/cancel").status_code
            == 202
        )
        scoped = choices
    else:
        scoped = selection(chat, mode) | choices
    response = submit(chat, sid, "source", dict(question=QUESTION, **scoped))
    assert response.status_code == 202, response.text
    job = chat.runtime.process_one(JobKind.chat)
    origin = response.json()["message_id"]
    count = len(calls)
    reply = chat.client.get(f"/api/v1/chat/messages/{origin}").json()
    assert job.chat_outcome == "partial_answer", (reply.get("user_message"), [k for k, _ in calls])
    assert reply["citations"] and reply["answer_text"]
    assert "follow_up_offer" in reply, (reply["answer_shortfalls"], reply["evidence_limitations"])
    offer = reply["follow_up_offer"]
    assert SECRET_REASON not in json.dumps(offer)
    assert UNRESOLVED in offer["question"] and UNRESOLVED not in offer["purpose"]
    assert offer["reference"]["message_id"] == origin
    assert offer["scope"]["projects"][0]["project_id"] == chat.project.project_id
    assert offer["working_topic_id"] == (
        chat.project.project_id if mode in ("working", "edits") else None
    )
    assert (
        chat.client.get(f"/api/v1/chat/sessions/{sid}").json()["messages"][-1]["follow_up_offer"]
        == offer
    )
    assert chat.runtime.database.get_message(origin).follow_up_offer is None
    assert len(calls) == count
    return reply, dict(question=SECOND, follow_up_to=offer["reference"], **scoped), calls


@pytest.mark.parametrize("mode", ["saved", "working", "edits", "versioned"])
def test_focused_question_admits_only_the_users_edited_text_once(chat, monkeypatch, mode):
    original, payload, calls = first_answer(chat, monkeypatch, mode)
    sid = original["session_id"]
    count = len(calls)
    second = submit(chat, sid, "chosen", payload)
    assert second.status_code == 202, second.text
    message = second.json()
    assert message["question"] == SECOND
    assert message["follow_up_to"] == payload["follow_up_to"]
    assert message["expansion_predecessor_message_id"] is None
    assert submit(chat, sid, "chosen", payload).json()["message_id"] == message["message_id"]
    assert len(calls) == count
    assert (
        submit(chat, sid, "chosen", dict(payload, question="Another question")).status_code == 409
    )
    assert (
        submit(
            chat, sid, "chosen", {k: v for k, v in payload.items() if k != "follow_up_to"}
        ).status_code
        == 409
    )
    assert (
        chat.runtime.database.get_message(original["message_id"]).answer_text
        == original["answer_text"]
    )
    assert len(chat.runtime.database.get_session(sid).messages) == 2


def test_new_answer_uses_the_reviewed_question_with_fresh_work_and_keeps_the_first(
    chat, monkeypatch
):
    from tests.integration import test_super_rag_passage_chat as responses

    original, body, calls = first_answer(chat, monkeypatch)
    sid = original["session_id"]
    posted = submit(chat, sid, "read-again", body)
    assert posted.status_code == 202, posted.text
    child = posted.json()["message_id"]
    context = chat.runtime.database.get_conversation_context_binding(child)
    assert context and not context.predecessor_message_ids
    monkeypatch.setattr(responses, "QUESTION", SECOND)
    subsequent = responses.recorded_reader(
        monkeypatch,
        chat.runtime,
        profiles.CODEX_SEMANTIC_PROFILE_V62,
        no_lead=True,
        writer="approved-claims.v5",
    )
    count = len(calls)
    job = chat.runtime.process_one(JobKind.chat)
    actual = chat.runtime.database.get_message(child)
    assert job.chat_outcome == "completed", (actual.user_message, [k for k, _ in subsequent])
    assert actual.citations and actual.answer_text
    assert actual.follow_up_to.model_dump() == body["follow_up_to"]
    assert SECOND in dict(subsequent)["question-plan"]
    assert all(SECRET_REASON not in prompt for _, prompt in subsequent)
    assert len(calls) == count
    history = chat.client.get(f"/api/v1/chat/sessions/{sid}").json()["messages"]
    assert len(history) == 2 and history[0]["answer_text"] == original["answer_text"]
    assert history[0]["evidence_limitations"] == original["evidence_limitations"]
    assert history[1]["question"] == SECOND
    assert "follow_up_offer" not in history[1]


def test_invalid_or_changed_authority_creates_no_job(chat, monkeypatch):
    from super_rag.runtime.profiles import ChatStudyOptions

    original, body, calls = first_answer(chat, monkeypatch, "versioned")
    sid = original["session_id"]
    count = len(calls)
    wrong = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
    bad = dict(body["follow_up_to"], digest="sha256:" + "0" * 64)
    assert submit(chat, wrong, "wrong", body).status_code == 409
    assert submit(chat, sid, "altered", dict(body, follow_up_to=bad)).status_code == 409
    assert (
        submit(
            chat, sid, "mixed", dict(body, expand_from_message_id=original["message_id"])
        ).status_code
        == 422
    )
    for q in (" ", "a" * 20_001):
        assert submit(chat, sid, "blank", dict(body, question=q)).status_code == 422
    working = dict(body, **selection(chat, "edits"))
    assert submit(chat, sid, "working", working).status_code == 409
    version = {**body["selection"]["topics"][0], "version_id": "knowledge-body-version:" + "0" * 32}
    other = dict(body, selection=dict(version=2, topics=[version]))
    assert submit(chat, sid, "other", other).status_code == 409
    chat.runtime.chat_study_options = ChatStudyOptions(answer_verification=True)
    assert submit(chat, sid, "research", body).status_code == 409
    assert (
        "follow_up_offer"
        not in chat.client.get(f"/api/v1/chat/messages/{original['message_id']}").json()
    )
    assert len(chat.runtime.database.get_session(sid).messages) == 1
    assert not chat.runtime.database.get_session(wrong).messages
    assert len(calls) == count


def test_cancel_a_follow_up_keeps_the_original_partial_in_history(chat, monkeypatch):
    original, body, calls = first_answer(chat, monkeypatch)
    count = len(calls)
    sid = original["session_id"]
    queued = submit(chat, sid, "cancel", body).json()
    assert (
        chat.client.post("/api/v1/jobs/" + queued["job"]["job_id"] + "/cancel").status_code == 202
    )
    second = chat.runtime.database.get_message(queued["message_id"])
    assert second.job.state == "terminal_failure" and second.job.error_code == "cancelled"
    assert not second.answer_text and not second.citations
    assert submit(chat, sid, "cancel", body).json()["message_id"] == queued["message_id"]
    assert (
        chat.runtime.database.get_message(original["message_id"]).answer_text
        == original["answer_text"]
    )
    assert len(calls) == count


def test_guidance_cannot_silently_change_during_preparation(monkeypatch, request):
    from tests.integration.test_super_rag_topic_guidance import save

    monkeypatch.setenv("RAGI_TOPIC_GUIDANCE", "1")
    chat = request.getfixturevalue("chat")
    project = chat.project.project_id
    assert save(chat, "Use the synthetic register.").status_code == 200
    original, body, calls = first_answer(
        chat, monkeypatch, "saved", guidance_revisions={project: 1}, disable_guidance=True
    )
    count = len(calls)
    sid = original["session_id"]
    assert original["guidance_skipped"]
    assert submit(chat, sid, "changed", dict(body, disable_guidance=False)).status_code == 409
    assert save(chat, "Focus on the revision date.", 1).status_code == 200
    assert submit(chat, sid, "old", body).status_code == 409
    assert submit(chat, sid, "new", dict(body, guidance_revisions={project: 2})).status_code == 409
    assert len(chat.runtime.database.get_session(sid).messages) == 1 and len(calls) == count


def test_replaying_a_parent_with_withdrawn_sources_cannot_revive_the_offer(chat, monkeypatch):
    original, body, calls = first_answer(chat, monkeypatch, "versioned")
    sid = original["session_id"]
    payload = dict(question=QUESTION, **selection(chat, "versioned"))
    count = len(calls)
    assert (
        submit(chat, sid, "source", payload).json()["follow_up_offer"]
        == original["follow_up_offer"]
    )
    package = chat.runtime.knowledge_bodies._package_path(
        chat.project.project_id, chat.project.version_id
    )
    package.rename(package.with_name("withdrawn"))
    current = chat.client.get("/api/v1/chat/messages/" + original["message_id"]).json()
    replay = submit(chat, sid, "source", payload)
    assert replay.status_code == 202
    assert "follow_up_offer" not in current and "follow_up_offer" not in replay.json()
    assert not any(c["current"] for c in replay.json()["citations"])
    assert submit(chat, sid, "focus", body).status_code == 409
    assert len(chat.runtime.database.get_session(sid).messages) == 1 and len(calls) == count


def test_active_guidance_is_kept_without_copying_it_into_the_draft(monkeypatch, request):
    from tests.integration.test_super_rag_topic_guidance import save

    monkeypatch.setenv("RAGI_TOPIC_GUIDANCE", "1")
    chat = request.getfixturevalue("chat")
    project = chat.project.project_id
    secret = "PRIVATE_MARKER use careful terms"
    assert save(chat, secret).status_code == 200
    original, payload, calls = first_answer(
        chat, monkeypatch, "versioned", guidance_revisions={project: 1}
    )
    count = len(calls)
    sid = original["session_id"]
    assert original["guidance_applied"] == {project: 1}
    assert "PRIVATE_MARKER" not in json.dumps(original["follow_up_offer"])
    assert submit(chat, sid, "off", dict(payload, disable_guidance=True)).status_code == 409
    posted = submit(chat, sid, "on", payload)
    assert posted.status_code == 202, posted.text
    assert posted.json()["guidance_applied"] == original["guidance_applied"]
    assert len(calls) == count


def test_a_legacy_display_is_still_bound_to_the_stored_answer(chat, monkeypatch):
    original, body, _ = first_answer(chat, monkeypatch, "versioned")
    db = chat.runtime.database
    message = db.get_message(original["message_id"])
    assert message.answer_presentation
    db.replace_message(message.model_copy(update={"answer_presentation": None}))
    presented = chat.client.get("/api/v1/chat/messages/" + message.message_id).json()
    assert presented["answer_presentation"]
    body["follow_up_to"] = presented["follow_up_offer"]["reference"]
    posted = submit(chat, message.session_id, "legacy", body)
    assert posted.status_code == 202, posted.text
