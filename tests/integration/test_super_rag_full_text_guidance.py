"""Exercise Topic preferences through normal Chat with invented text and a recorded reader."""

import json
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from super_rag.ragi.api import create_app
from super_rag.ragi.contracts import JobKind
from super_rag.retrieval.associative_evidence.transport import _active
from super_rag.runtime.profiles import ChatStudyOptions
from tests.integration.test_super_rag_primary_text import (
    ENTRY,
    chat_decision,
    correct_sentence,
    paragraph,
    pointer,
)
from tests.integration.test_super_rag_primary_text import chat as chat
from tests.integration.test_super_rag_primary_text import direct as direct
from tests.integration.test_super_rag_primary_text import playback as playback
from tests.integration.test_super_rag_primary_text import tmp_path as tmp_path
from tests.integration.test_super_rag_single_chat import QUESTION
from tests.integration.test_super_rag_topic_guidance import save, submit

PREFERENCE = "Distinguish the catalogue entry from its invented interpretation of 9791."
REVISED = "Look for a different topic next time."


@pytest.fixture
def reader(chat, direct, monkeypatch, request):
    monkeypatch.delenv("RAGI_TOPIC_GUIDANCE", raising=False)
    worker = chat.runtime
    # These scripts assert the exact sequence without the optional planning call.
    # The additional review tests also exercise an untouched preference file.
    if getattr(request, "param", None) != "default":
        setting = worker.application_root / "state" / "chat-additional-scientific-review.json"
        setting.write_text('{"enabled":false}')
    worker.chat_study_options = ChatStudyOptions()
    worker.services.application.semantic_disclosure_authority = None
    app = create_app(
        worker.application_root,
        runtime=worker,
        project_selection_enabled=True,
        full_text_chat=True,
        run_workers=False,
    )
    with TestClient(app) as client:
        token = client.get("/api/v1/browser-session").json()["csrf_token"]
        client.headers.update({"Origin": "http://testserver", "X-CSRF-Token": token})
        monkeypatch.setattr(chat, "client", client)
        assert client.get("/api/v1/topics").json()["cards"][0]["guidance_available"]
        assert save(chat, PREFERENCE).status_code == 200
        direct["respond"] = answer
        token_study = _active.set(None)
        try:
            yield direct
        finally:
            _active.reset(token_study)


def answer(kind, prompt):
    if kind.endswith("-write"):
        return dict(paragraphs=[paragraph(pointer(prompt))], request=None)
    if kind.endswith("-coverage"):
        return coverage("discussed")
    assert kind.endswith("-review")
    return chat_decision(kind)


def coverage(status, addition=None):
    return dict(checks=[dict(section="scope", status=status)], addition=addition)


def finish(chat, submission):
    assert submission.status_code == 202, submission.text
    chat.runtime.process_one(JobKind.chat)
    return chat.client.get("/api/v1/chat/messages/" + submission.json()["message_id"]).json()


def roles(reader):
    return [kind.rsplit("-", 1)[-1] for kind, prompt in reader["calls"]]


def activity(chat, message):
    job = message["job"]["job_id"]
    events = chat.client.get(f"/api/v1/jobs/{job}/events").json()["items"]
    assert PREFERENCE not in str(events) and ENTRY not in str(events)
    return [
        (e["progress_stage"], e["progress_status"])
        for e in events if e.get("progress_stage")
    ]


@pytest.mark.parametrize("scope", ["saved", "working"])
@pytest.mark.parametrize("skip", [False, True])
def test_full_text_progress_records_real_work_only(chat, reader, scope, skip):
    message = finish(chat, submit(chat, 1, scope=scope, skip=skip))
    assert message.get("answer_text") == ENTRY
    stages = ["reading_document_scopes", "producing_answer", "checking_factual_support"]
    if not skip:
        stages.append("checking_usefulness")
    stages.append("final_checks")
    expected = [(stage, status) for stage in stages for status in ("started", "completed")]
    assert activity(chat, message) == [*expected, ("providing_response", "completed")]
    assert message["full_text_chat"]


@pytest.mark.parametrize("skip", [False, True])
def test_new_reference_problems_after_edit_are_identified_together_and_rechecked(chat, reader, skip):
    repairs = []
    reviews = []

    def respond(kind, prompt):
        valid = pointer(prompt)
        if kind.endswith("-write"):
            return dict(paragraphs=[paragraph("Z42", "A preliminary interpretation.")], request=None)
        if kind.endswith("-links"):
            assert PREFERENCE not in prompt
            data = json.loads(prompt.split("\n\nWorking material\n")[1].split("\n\nOriginal texts\n")[0])
            repairs.append(data["issues"]["1"])
            # A reader capable of fixing only the locations it is told about.
            unresolved = [
                ref for ref in data["draft"]["paragraphs"][0]["references"]
                if ref != valid and ref not in repairs[-1]
            ]
            return dict(changes=[dict(paragraph=1, references=[valid, *unresolved])])
        if kind.endswith("-review"):
            assert PREFERENCE not in prompt
            reviews.append(prompt)
            if len(reviews) == 1:
                return chat_decision(kind, "revise", structural=True, issues=[dict(
                    paragraph=1, kind="support", consequence="No identification.",
                    correction="Identify the entry.",
                )])
            return chat_decision(kind)
        if kind.endswith("-correct"):
            revised = dict(text=ENTRY, references=[valid, "A99999999", "Z43", "A01"])
            return dict(changes=[dict(paragraph=1, edits=[], add=[], remove=[], restructure=[revised])],
                        request=[], reason="Identify it.")
        assert kind.endswith("-coverage")
        return coverage("discussed")

    reader["respond"] = respond
    message = finish(chat, submit(chat, 1, skip=skip))
    assert message.get("answer_text") == ENTRY, (repairs, roles(reader))
    assert roles(reader) == [
        "write", "links", "review", "correct", "links", "review", *([] if skip else ["coverage"])
    ]
    assert all(x in repairs[1] for x in ("A99999999", "Z43", "A01"))
    assert len(reviews) == 2 and ENTRY in reviews[1]
    assert activity(chat, message).count(("checking_answer", "started")) == 2
    job = message["job"]["job_id"]
    events = chat.client.get(f"/api/v1/jobs/{job}/events").json()["items"]
    assert not any(x in str(events) for x in ("A99999999", "Z43", "Z42", "preliminary interpretation"))
    notices = [e["safe_message"] for e in events if e.get("progress_stage") == "checking_answer"
               and e["progress_status"] == "started"]
    assert "revised paragraph" not in notices[0]
    assert "3 invalid references" in notices[1] and "revised paragraph" in notices[1]


def test_response_is_timestamped_after_the_display_check(chat, reader, monkeypatch):
    from super_rag.ragi.primary_text import Display

    now = chat.runtime.now()
    check = Display.check

    def delayed(self, *args):
        nonlocal now
        check(self, *args)
        now += timedelta(seconds=2)

    monkeypatch.setattr(Display, "check", delayed)
    monkeypatch.setattr(chat.runtime, "now", lambda: now)
    message = finish(chat, submit(chat, 1))
    assert message.get("answer_text") == ENTRY
    job = message["job"]["job_id"]
    events = chat.client.get(f"/api/v1/jobs/{job}/events").json()["items"]
    times = [e["occurred_at"] for e in events if e.get("progress_stage")]
    assert times[-2] > times[0]
    assert times == sorted(times)
    assert times[-1] == message["job"]["updated_at"]


def test_unprepared_saved_version_is_blocked_without_blocking_a_working_copy(
    chat, reader, monkeypatch
):
    from super_rag.ragi import saved_project_search

    monkeypatch.setattr(saved_project_search, "saved_project_index_missing", lambda *_: True)
    response = submit(chat, 1)
    assert response.status_code == 409 and "saved_text_not_ready" in response.text
    assert not reader["calls"]
    assert finish(chat, submit(chat, 1, key="edits", scope="working"))["answer_text"] == ENTRY


@pytest.mark.parametrize("scope", ["saved", "working"])
def test_guided_full_text_preserves_question_and_independent_review(chat, reader, scope):
    assert submit(chat, None, scope=scope).status_code == 409
    assert submit(chat, 0, scope=scope).status_code == 409
    pending = submit(chat, 1, scope=scope)
    assert pending.status_code == 202, pending.text
    assert save(chat, REVISED, 1).status_code == 200
    message = finish(chat, pending)
    assert message.get("answer_text") == ENTRY, (message["job"], roles(reader))
    assert message["question"] == QUESTION
    assert message["guidance_applied"] == {chat.project.project_id: 1}
    assert "discussed" in message["guidance_notes"][0]
    assert PREFERENCE not in str(message) and REVISED not in str(message)
    assert roles(reader) == ["write", "review", "coverage"]
    for kind, prompt in reader["calls"]:
        assert "\nQuestion\n" + QUESTION + "\n\n" in prompt
        assert (PREFERENCE in prompt) == (not kind.endswith("-review"))
        assert REVISED not in prompt
        assert PREFERENCE not in prompt.split("\nOriginal texts\n")[-1]
        assert ENTRY in prompt
        if not kind.endswith("-write"):
            assert "[1]" in prompt
    assert ENTRY in message["citations"][0]["reviewed_context"]


def test_guidance_in_review_prompt_is_blocked_before_the_reviewer_is_called(chat, reader, monkeypatch):
    from dataclasses import replace

    from super_rag.retrieval.direct_scientific_answers import science

    build_review = science.review
    attempts = []

    def misdirected_review(*args, **kwargs):
        call = build_review(*args, **kwargs)
        attempts.append(call.role)
        # Simulate a caller copying the writer's guidance into the review while
        # correctly omitting the guidance metadata and requesting a new seal.
        writer = reader["calls"][0][1]
        start = "\nQuestion\n" + QUESTION
        question_and_notes = writer[writer.index(start):writer.index("\n\nWorking material\n")]
        assert PREFERENCE in question_and_notes
        prompt = call.prompt.replace(start, question_and_notes, 1)
        return replace(call, prompt=prompt, fingerprint="").sealed()

    monkeypatch.setattr(science, "review", misdirected_review)
    message = finish(chat, submit(chat, 1))
    assert attempts == ["review"] and roles(reader) == ["write"]
    assert not message.get("answer_text") and PREFERENCE not in str(message)


def test_large_topic_guidance_is_separate_from_search_and_scientific_review(chat, reader, monkeypatch):
    from super_rag.ragi import topic_retrieval
    from super_rag.retrieval.direct_scientific_answers.reading import SEARCH_NOTE

    chat.hybrid()
    monkeypatch.setattr(topic_retrieval, "too_large", lambda *args: True)
    message = finish(chat, submit(chat, 1))
    assert message.get("answer_text") == ENTRY, message["job"]
    assert message["project_searches"][0]["reading"]["questions"] == 1
    assert roles(reader) == ["write", "review", "coverage"]
    assert len({text.split("\nOriginal texts\n")[-1] for _, text in reader["calls"]}) == 1
    for kind, prompt in reader["calls"]:
        assert SEARCH_NOTE in prompt
        assert (PREFERENCE in prompt) == (not kind.endswith("-review"))
    assert activity(chat, message)[:10] == [
        (stage, status)
        for stage in ("validating_sources", "searching_dense_index", "searching_documents",
                      "assembling_evidence_pack", "reading_document_scopes")
        for status in ("started", "completed")
    ]


@pytest.mark.parametrize("skip", [False, True])
def test_guidance_after_a_targeted_search_keeps_the_scientific_review_independent(
    chat, reader, monkeypatch, skip,
):
    from tests.integration.test_super_rag_full_text_chat import FOLLOW_QUERY, omit_entry

    omit_entry(chat, monkeypatch)
    reason = "Check whether the name belongs to the item under discussion."

    def respond(kind, prompt):
        material = prompt.split("Original texts\n")[-1]
        if kind.endswith("-gaps"):
            assert ENTRY not in material and PREFERENCE not in prompt
            return dict(needs=[dict(article="A", question=FOLLOW_QUERY, importance=reason)])
        assert ENTRY in material
        if kind.endswith("-review"):
            assert PREFERENCE not in prompt
            # Guided review also excludes all earlier search explanations.
            # Ordinary review may see the history of unguided searches.
            if not skip:
                assert reason not in prompt and FOLLOW_QUERY not in prompt
        elif kind.endswith("-write"):
            assert (PREFERENCE in prompt) != skip
        else:
            assert not skip and kind.endswith("-coverage") and PREFERENCE in prompt
        return answer(kind, prompt)

    reader["respond"] = respond
    message = finish(chat, submit(chat, 1, skip=skip))
    assert message.get("answer_text") == ENTRY, roles(reader)
    assert roles(reader) == ["gaps", "write", "review"] + ([] if skip else ["coverage"])
    if skip:
        assert message["guidance_skipped"] and not message.get("guidance_notes")
    else:
        assert "discussed" in message["guidance_notes"][0]
    (follow_up,) = message["project_searches"][0]["reading"]["follow_ups"]
    assert follow_up["added_lines"] == 1 and follow_up["by"] == "reader"
    assert message["citations"][0]["document_id"] == follow_up["document_id"]
    assert all(note not in str(message) for note in (PREFERENCE, reason, FOLLOW_QUERY))
    assert reason not in str(activity(chat, message))


def test_skip_once_then_reenable_then_disable_for_topic(chat, reader):
    skipped = finish(chat, submit(chat, 1, skip=True))
    assert skipped["guidance_skipped"] and skipped["answer_text"] == ENTRY
    assert roles(reader) == ["write", "review"]
    assert all(PREFERENCE not in prompt for _, prompt in reader["calls"])
    assert finish(chat, submit(chat, 1, key="second"))["guidance_notes"]
    assert roles(reader)[-3:] == ["write", "review", "coverage"]
    assert save(chat, PREFERENCE, 1, enabled=False).status_code == 200
    reader["calls"].clear()
    disabled = finish(chat, submit(chat, 2, key="third"))
    assert disabled["answer_text"] == ENTRY and not disabled.get("guidance_applied")
    assert roles(reader) == ["write", "review"]
    assert all(PREFERENCE not in prompt for _, prompt in reader["calls"])


@pytest.mark.parametrize("scope", ["saved", "working"])
@pytest.mark.parametrize("skip", [True, False])
def test_first_and_last_paragraphs_are_reviewed_and_published_in_order(chat, reader, scope, skip):
    opening = "The entry is synthetic."
    explanation = "The catalogue describes it as a synthetic source entry."
    extra = "The entry gives no count of actual observations."
    conclusion = "The label identifies an example and gives no observed result."
    reviewed = []

    def respond(kind, prompt):
        if kind.endswith("-write"):
            assert "first sentence" in prompt and "final paragraph" in prompt
            return dict(
                paragraphs=[paragraph(pointer(prompt), t) for t in (opening, explanation, conclusion)],
                request=None,
            )
        material = json.loads(prompt.split("\nWorking material\n")[1].split("\n\nOriginal texts\n")[0])
        if kind.endswith("-coverage"):
            if extra in material["shown"]:
                return coverage("discussed")
            assert "before the concluding paragraph" in prompt
            return coverage("omitted", paragraph(pointer(prompt), extra))
        assert kind.endswith("-review") and "opening and conclusion" in prompt
        assert PREFERENCE not in prompt
        reviewed.append(material["shown"])
        return chat_decision(kind)

    reader["respond"] = respond
    result = finish(chat, submit(chat, 1, skip=skip, scope=scope))
    shown = result["answer_presentation"]
    expected = [opening, explanation, *([] if skip else [extra]), conclusion]
    assert [p["text"] for p in shown["units"]] == expected
    assert all(p["reference_numbers"] == [1] for p in shown["units"])
    assert shown["plain_text"] == reviewed[-1]
    assert roles(reader) == ["write", "review", *([] if skip else ["coverage", "review", "coverage"])]
    reopened = chat.client.get("/api/v1/chat/messages/" + result["message_id"]).json()
    assert reopened["answer_presentation"] == shown


def test_guided_correction_rereads_without_leaking_writer_preferences_into_review(chat, reader):
    incorrect = "The entry is an observation of 9791 cases."
    writer_note = "Private hypothesis about the experiment"

    def respond(kind, prompt):
        label = pointer(prompt)
        if kind.endswith("-write"):
            return dict(
                paragraphs=[paragraph(label, incorrect)],
                request=dict(article="all", question=writer_note, importance=PREFERENCE),
            )
        if kind.endswith("-read"):
            return dict(groups=[dict(why=writer_note, locations=[label])])
        if kind.endswith("-correct"):
            assert PREFERENCE in prompt
            return correct_sentence(ENTRY, PREFERENCE)
        if kind.endswith("-review"):
            assert writer_note not in prompt and PREFERENCE not in prompt
            if incorrect in prompt:
                return chat_decision(kind, "revise", issues=[dict(
                    paragraph=1, kind="support", consequence="Unreported number of cases.",
                    correction="Identify the entry only.",
                )])
            assert "9791" not in prompt
        if kind.endswith("-coverage"):
            return coverage("evidence_gap")
        return answer(kind, prompt)

    reader["respond"] = respond
    message = finish(chat, submit(chat, 1))
    assert message.get("answer_text") == ENTRY, roles(reader)
    assert "gap in the evidence" in message["guidance_notes"][0]
    assert roles(reader) == ["write", "read", "review", "correct", "review", "coverage"]
    assert incorrect not in str(message) and PREFERENCE not in str(message)
    assert [s for s, status in activity(chat, message) if status == "started"] == [
        "reading_document_scopes", "producing_answer", "corrective_retrieval",
        "checking_factual_support", "revising_answer", "checking_factual_support",
        "checking_usefulness", "final_checks",
    ]


@pytest.mark.parametrize("failure", [
    None, "unbound", "unsupported", "number", "missed", "downgrade", "bad_review", "bad_check",
])
def test_only_a_supported_independently_verified_addition_can_replace_an_answer(chat, reader, failure):
    extra = "The entry is synthetic."
    if failure == "number":
        extra = "There were 9791 cases."

    def respond(kind, prompt):
        if kind.endswith("-coverage") and extra not in prompt:
            assert "follow the opening" in prompt and "end with a direct answer" in prompt
            return coverage("omitted", paragraph("Z888" if failure == "unbound" else pointer(prompt), extra))
        if kind.endswith("-review") and extra in prompt:
            assert PREFERENCE not in prompt and ENTRY in prompt and "[1]" in prompt
            if failure == "unsupported":
                return chat_decision(kind, "withhold")
            if failure == "downgrade":
                return chat_decision(kind, "partial")
            if failure == "bad_review":
                return "invalid"
        if kind.endswith("-coverage") and extra in prompt:
            if failure == "bad_check":
                return "invalid"
            return coverage("omitted" if failure == "missed" else "discussed")
        return answer(kind, prompt)

    reader["respond"] = respond
    message = finish(chat, submit(chat, 1))
    assert message.get("answer_text"), (message["job"], roles(reader))
    assert message["job"]["chat_outcome"] == "completed"
    assert len(message["citations"]) == 1 and ENTRY in message["citations"][0]["reviewed_context"]
    if failure:
        assert message["answer_text"] == ENTRY
        assert "missing" in message["guidance_notes"][0]
        assert extra not in str(message["answer_presentation"])
    else:
        assert message["answer_text"] == ENTRY + "\n\n" + extra
        assert "discussed" in message["guidance_notes"][0]
    expected = ["write", "review", "coverage"]
    if failure != "unbound":
        expected.append("review")
    if failure in (None, "missed", "bad_check"):
        expected.append("coverage")
    assert roles(reader) == expected


@pytest.mark.parametrize("error", ["malformed", "duplicate", "unknown", "timeout", "unavailable"])
def test_optional_coverage_failure_keeps_verified_partial_and_reports_uncertainty(chat, reader, error):
    from super_rag.semantic.providers import (
        SemanticProviderTimeoutError,
        SemanticProviderUnavailableError,
    )

    def respond(kind, prompt):
        if kind.endswith("-review"):
            return chat_decision(kind, "partial")
        if kind.endswith("-coverage"):
            if error == "timeout":
                raise SemanticProviderTimeoutError("private")
            if error == "unavailable":
                raise SemanticProviderUnavailableError("private")
            if error == "malformed":
                return "private"
            result = coverage("discussed")
            if error == "duplicate":
                result["checks"] *= 2
            else:
                result["checks"][0]["section"] = "private"
            return result
        return answer(kind, prompt)

    reader["respond"] = respond
    message = finish(chat, submit(chat, 1))
    assert message.get("answer_text") == ENTRY, (message["job"], roles(reader))
    assert message["job"]["chat_outcome"] == "partial_answer"
    assert "could not confirm" in message["guidance_notes"][0]
    assert "private" not in str(message)
    assert roles(reader) == ["write", "review", "coverage"]


@pytest.mark.parametrize("when", ["before", "during", "coverage", "cancel", "receipt"])
def test_invalid_or_withdrawn_authority_blocks_even_a_previously_approved_answer(
    chat, reader, when, monkeypatch
):
    from super_rag.ragi import primary_text

    def damage():
        with chat.runtime.database.connect() as db:
            db.execute("DELETE FROM guidance_bindings")

    original = primary_text.transport.send

    def send(session, book, scope, call, number):
        response = original(session, book, scope, call, number)
        if when == "during" and call.role == "write":
            damage()
        if call.role == "coverage":
            if when == "coverage":
                damage()
            if when == "cancel":
                session.cancellation.set()
            if when == "receipt":
                session.raw_responses.clear()
        return response

    monkeypatch.setattr(primary_text.transport, "send", send)
    pending = submit(chat, 1)
    if when == "before":
        damage()
    message = finish(chat, pending)
    assert not message.get("answer_text") and not message.get("citations")
    assert not message.get("guidance_notes")
    assert not any(name == "display" for name, _ in reader["events"])
    assert len(reader["calls"]) == {"before": 0, "during": 1}.get(when, 3)


def test_coverage_cannot_approve_an_unsupported_answer(chat, reader):
    def respond(kind, prompt):
        if kind.endswith("-review"):
            return chat_decision(kind, "withhold")
        return answer(kind, prompt)

    reader["respond"] = respond
    message = finish(chat, submit(chat, 1))
    assert message["job"]["chat_outcome"] == "insufficient_evidence"
    assert not message.get("answer_text") and not message.get("guidance_notes")
    assert roles(reader) == ["write", "review"]
    assert not any(s in {"checking_usefulness", "final_checks"} for s, _ in activity(chat, message))


def test_display_must_match_original_topic_revision_and_verified_coverage(chat, reader, monkeypatch):
    from super_rag.ragi.chat_sources import SelectionChangedError

    original = chat.runtime._finalize_saved_chat
    tested = []

    def check(running, publication, **kwargs):
        for change in (
            dict(guidance_applied={chat.project.project_id: 3}),
            dict(guidance_working_topic=chat.project.project_id),
            dict(guidance_skipped=True),
            dict(guidance_notes=("The subject is proven.",)),
            dict(full_text_chat=False),
        ):
            altered = publication.message.model_copy(update=change)
            with pytest.raises(SelectionChangedError):
                original(running, publication.model_copy(update={"message": altered}), **kwargs)
            tested.append(change)
        return original(running, publication, **kwargs)

    monkeypatch.setattr(chat.runtime, "_finalize_saved_chat", check)
    message = finish(chat, submit(chat, 1))
    assert len(tested) == 5 and message.get("answer_text") == ENTRY
    assert "discussed" in message["guidance_notes"][0]
    assert "proven" not in str(message)
