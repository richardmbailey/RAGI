"""Exercise the main Chat path without a live library, model or experimental permit."""

import json

import pytest

from super_rag.ragi.contracts import JobKind
from super_rag.ragi.saved_project_search import SavedProjectSearch
from super_rag.retrieval.associative_evidence.transport import _active
from super_rag.runtime.profiles import ChatStudyOptions
from tests.integration.test_super_rag_associative_evidence_history import submit
from tests.integration.test_super_rag_primary_text import (
    ENTRY,
    chat_decision,
    correct_sentence,
    paragraph,
    pointer,
    run,
)
from tests.integration.test_super_rag_primary_text import (
    chat as chat,
)
from tests.integration.test_super_rag_primary_text import (
    direct as direct,
)
from tests.integration.test_super_rag_primary_text import (
    playback as playback,
)
from tests.integration.test_super_rag_primary_text import (
    tmp_path as tmp_path,
)


@pytest.fixture
def main_reader(chat, direct, monkeypatch, request):
    worker = chat.runtime
    # These scripts assert the exact sequence without the optional planning call.
    # The additional review tests also exercise an untouched preference file.
    if getattr(request, "param", None) != "default":
        setting = worker.application_root / "state" / "chat-additional-scientific-review.json"
        setting.write_text('{"enabled":false}')
    worker.services.application.semantic_disclosure_authority = None
    worker.chat_study_options = ChatStudyOptions()
    worker.enable_full_text_chat()

    def answer(kind, prompt):
        if kind.endswith("-write"):
            return dict(paragraphs=[paragraph(pointer(prompt))], request=None)
        assert kind.endswith("-review") and "[1]" in prompt
        return chat_decision(kind)

    direct["respond"] = answer

    def reject(*args, **kwargs):
        pytest.fail("ordinary retrieval cannot substitute for the approved reading")

    monkeypatch.setattr(SavedProjectSearch, "_search", reject)
    token = _active.set(None)
    try:
        yield direct
    finally:
        _active.reset(token)


@pytest.mark.parametrize("working", [True, False])
def test_application_reads_the_selected_text_without_a_study_permit(chat, main_reader, working):
    message = run(chat, working=working)
    assert message.get("answer_text") == ENTRY, message["job"]
    assert [c[0].rsplit("-", 1)[-1] for c in main_reader["calls"]] == ["write", "review"]
    assert ENTRY in message["citations"][0]["reviewed_context"]
    policy = chat.runtime.database.chat_execution_policy(message["message_id"])
    assert policy.full_text_chat and policy.direct_answer == "primary"
    assert policy.answer_verification and not policy.passage_informed_search
    assert policy.semantic_wall_seconds == 3600
    assert policy.budget.total_ms == 3_600_000
    assert policy.configured_search_methods == ("full_text",)


def test_capacity_cannot_trigger_truncation_or_ranked_fallback(chat, main_reader, monkeypatch):
    from super_rag.ragi import primary_text

    def over(*args, **kwargs):
        raise primary_text.reading.ReadingCapacityError("private input")

    monkeypatch.setattr(primary_text, "originals", over)
    message = run(chat)
    assert not message.get("answer_text") and not main_reader["calls"]
    assert "smaller" in message["user_message"] and "private input" not in message["user_message"]


@pytest.mark.parametrize("working", [True, False])
def test_selected_text_survives_review_publication_and_reload(chat, main_reader, monkeypatch, working):
    """Exercise the real local indexes with recorded embeddings and a small routing threshold."""
    from super_rag.ragi import topic_retrieval
    from super_rag.retrieval.direct_scientific_answers.reading import SEARCH_NOTE

    chat.hybrid()
    monkeypatch.setattr(topic_retrieval, "too_large", lambda *args: True)
    message = run(chat, working=working)
    assert message.get("answer_text") == ENTRY, message["job"]
    assert len(main_reader["calls"]) == 2
    assert all(SEARCH_NOTE.strip() in text for _, text in main_reader["calls"])
    policy = chat.runtime.database.chat_execution_policy(message["message_id"])
    assert set(policy.configured_search_methods) == {"full_text", "learned_dense", "bm25"}
    saved = chat.client.get("/api/v1/chat/messages/" + message["message_id"]).json()
    (project,) = saved["project_searches"]
    report = project["reading"]
    assert report["method"] == "semantic_and_keyword.v1"
    assert report["indexed_documents"] == report["eligible_documents"] > 0
    assert report["indexed_paragraphs"] >= len(report["papers"])
    assert 0 < report["source_characters"] <= 180_000
    (citation,) = saved["citations"]
    paper = next(p for p in report["papers"] if p["document_id"] == citation["document_id"])
    assert citation["page_index"] + 1 in paper["pages"]
    assert 0 < paper["included"] <= paper["available"]
    assert ENTRY in citation["reviewed_context"]


def add_reports(chat, tmp_path, monkeypatch, count):
    import json

    from super_rag.library.workflow import DocumentLibraryApplication
    from tests.unit import test_super_rag_document_library as fixtures

    original = fixtures.GOLDEN
    content = json.loads((original / "document-ir.json").read_text())
    distractors = tmp_path / "distractors"
    distractors.mkdir()
    (distractors / "reconstruction.json").write_bytes((original / "reconstruction.json").read_bytes())
    monkeypatch.setattr(fixtures, "GOLDEN", distractors)
    store = chat.runtime.store
    (target,) = store.active_snapshot().documents
    importer = DocumentLibraryApplication(store, reconstructor=fixtures._FixtureReconstructor(run_scoped=True))
    for i in range(count):
        for element in content["elements"]:
            if element.get("text"):
                element["text"] = f"River survey {i}. The recorder inspected the bank."
        (distractors / "document-ir.json").write_text(json.dumps(content))
        doc = store.inbox / f"river-{i}.pdf"
        doc.write_bytes(fixtures.SOURCE.read_bytes() + f"\n% river {i}\n".encode())
        assert importer.process_document(doc, run_id=f"fixture:river-{i}").ingested_count == 1

    return target


def test_chat_finds_one_source_among_27_short_documents(chat, main_reader, tmp_path, monkeypatch):
    """Cross the real label limit in an edited Topic. Only the original has the requested entry."""
    target = add_reports(chat, tmp_path, monkeypatch, 26)
    # All recorded query and passage vectors are tied. The keyword match must survive.
    chat.hybrid()
    message = run(chat, working=True)
    assert message.get("answer_text") == ENTRY, message["job"]
    report = message["project_searches"][0]["reading"]
    assert report["indexed_documents"] == report["eligible_documents"] == 27
    assert 1 <= len(report["papers"]) <= 26
    assert {c["document_name"] for c in message["citations"]} == {target.original_name}
    assert len(main_reader["calls"]) == 2


@pytest.mark.parametrize("whole", [False, True])
def test_new_paper_before_the_first_in_source_order_cannot_take_its_label(
    chat, main_reader, tmp_path, monkeypatch, whole,
):
    import json
    import re

    from super_rag.ragi import topic_retrieval
    from tests.integration.test_super_rag_single_chat import RELATED

    add_reports(chat, tmp_path, monkeypatch, 1)
    chat.hybrid()
    monkeypatch.setattr(topic_retrieval, "too_large", lambda *args: True)
    original = {}

    def select_last(index, *args, **kwargs):
        last = max(index.snapshot.leaves, key=lambda x: x.source_order)
        original.update(title=index.documents[last.document_id].original_name, text=last.text)
        if whole:
            return frozenset(x.leaf_id for x in index.snapshot.leaves if x.document_id == last.document_id)
        return frozenset({last.leaf_id})

    def answer(kind, prompt):
        material = prompt.split("Original texts\n")[-1]
        names = {k: json.loads(t) for k, t in re.findall(r'(?m)^([A-Z]) (".*") · Page', material)}
        assert names["A"] == original["title"]
        need = dict(article="all", question=RELATED, importance="Find a comparison.")
        if kind.endswith("-gaps"):
            assert len(names) == 1 and not whole
            return dict(needs=[need])
        if whole and len(names) == 1:
            assert kind.endswith("-write") and "other_indexed_documents" in prompt
            return dict(paragraphs=[], request=need)
        assert len(names) == 2
        if kind.endswith("-write"):
            key, text = next((k, json.loads(t)) for k, t in re.findall(
                r'(?m)^(B[0-9]+) (".*")$', material
            ))
            original.update(added=names["B"], support=text)
            return dict(paragraphs=[paragraph(key, text)], request=None)
        return chat_decision(kind)

    monkeypatch.setattr(topic_retrieval, "select", select_last)
    main_reader["respond"] = answer
    message = run(chat, working=True)
    assert message.get("answer_text") == original.get("support") and original.get("support")
    (source,) = message["citations"]
    assert source["document_name"] == original["added"] != original["title"]
    assert source["reviewed_context"] == original["support"]
    report = message["project_searches"][0]["reading"]
    assert [p["name"] for p in report["papers"]] == [original["title"], original["added"]]
    assert report["follow_ups"][0]["document_id"] is None
    assert report["follow_ups"][0]["by"] == ("writer" if whole else "reader")


def test_changed_selection_cannot_reach_the_reader(chat, main_reader, monkeypatch):
    from super_rag.ragi import primary_text, topic_retrieval

    chat.hybrid()
    monkeypatch.setattr(topic_retrieval, "too_large", lambda *args: True)
    originals = primary_text.originals
    changed = []

    def tamper(search, *args):
        admitted = originals(search, *args)
        assert search.reading_report is not None
        search.reading_report = None
        changed.append(True)
        return admitted

    monkeypatch.setattr(primary_text, "originals", tamper)
    result = run(chat)
    assert changed and not result.get("answer_text")
    assert not main_reader["calls"]


FOLLOW_QUERY = "Which reference gives the synthetic source entry?"


def omit_entry(chat, monkeypatch):
    """Reproduce a partial paper. Only the initial selection is controlled."""
    from super_rag.ragi import topic_retrieval
    from tests.integration import test_super_rag_single_chat

    # Register the distinct follow-up query with the recorded embedding provider.
    monkeypatch.setattr(test_super_rag_single_chat, "RELATED", FOLLOW_QUERY)
    chat.hybrid()
    monkeypatch.setattr(topic_retrieval, "too_large", lambda *args: True)

    def omit(index, *args, **kwargs):
        return frozenset(x.leaf_id for x in index.snapshot.leaves if ENTRY not in x.text)

    monkeypatch.setattr(topic_retrieval, "select", omit)


@pytest.mark.parametrize("by", ["reader", "writer", "reviewer"])
def test_missing_entry_is_searched_locally_then_reviewed_and_cited(chat, main_reader, monkeypatch, by):
    import re

    omit_entry(chat, monkeypatch)
    need = dict(article="A", question=FOLLOW_QUERY,
                importance="The name distinguishes the cited source from the list item.")
    searched = []
    from super_rag.ragi import topic_retrieval

    rank = topic_retrieval.rank

    def capture(search, index, queries, documents):
        searched.append((queries, documents))
        return rank(search, index, queries, documents)

    monkeypatch.setattr(topic_retrieval, "rank", capture)
    first = "Synthetic list item"
    reviews = []
    superseded = []

    def respond(kind, prompt):
        material = prompt.split("Original texts\n")[-1]
        available = ENTRY in material
        if kind.endswith("-gaps"):
            assert not available
            return dict(needs=[need] if by == "reader" else [])
        if kind.endswith("-write"):
            assert available == (by == "reader")
            if available:
                return dict(paragraphs=[paragraph(pointer(prompt))], request=None)
            label = next(k for k, line in re.findall(r'(?m)^([A-Z][0-9]+) (".*")$', material)
                         if first in line)
            superseded.append(label)
            return dict(paragraphs=[paragraph(label, first)], request=need if by == "writer" else None)
        if kind.endswith("-correct"):
            assert available
            return correct_sentence(
                ENTRY, "The restored line establishes the name.", add=[pointer(prompt)],
                remove=superseded,
            )
        assert kind.endswith("-review")
        reviews.append(available)
        if by != "reader" and not any(x.endswith("-correct") for x, _ in main_reader["calls"]):
            return chat_decision(kind, "revise", remove=superseded, request=None if available else need, issues=[dict(
                paragraph=1, kind="omission", consequence="The item omits the name.",
                correction="Use the referenced source name.",
            )])
        return chat_decision(kind)

    main_reader["respond"] = respond
    message = run(chat)
    assert message.get("answer_text") == ENTRY, (message["job"], main_reader["events"][-2:])
    assert len(searched) == 2 and searched[1] == ((need["question"],), searched[0][1])
    assert reviews == {"reader": [True], "writer": [True, True], "reviewer": [False, True, True]}[by]
    saved = chat.client.get("/api/v1/chat/messages/" + message["message_id"]).json()
    assert saved["project_searches"] == message["project_searches"]
    (status,) = saved["project_searches"]
    assert status["search_count"] == 2
    assert saved["corrective_retrieval_count"] == 1
    (extra,) = status["reading"]["follow_ups"]
    (citation,) = saved["citations"]
    assert extra == dict(
        schema_version=status["schema_version"], by=by, added_lines=1,
        document_id=citation["document_id"],
    )
    assert ENTRY in citation["reviewed_context"]
    assert status["admitted_evidence_count"] == status["reading"]["papers"][0]["available"]


@pytest.mark.parametrize("choice", ["continue", "stop", "unattended"])
@pytest.mark.parametrize("limit", ["calls", "input", "output"])
def test_final_review_at_the_real_call_limit_after_a_search(
    chat, playback, main_reader, monkeypatch, choice, limit,
):
    """The last permitted edit cannot substitute for a review of the changed answer."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    from super_rag.semantic.providers import SemanticProviderUsage

    omit_entry(chat, monkeypatch)
    roles = []
    send = playback["verify"]

    def report_usage(*args, **kwargs):
        response = send(*args, **kwargs)
        # A long reading can exhaust the separate token allowance on
        # call 15, before the ordinary 16-call prompt would appear.
        if limit == "calls":
            return response
        usage = SemanticProviderUsage(
            input_tokens=(80_000 if len(roles) <= 14 else 85_000) if limit == "input" else 400,
            output_tokens=6_500 if limit == "output" else 60,
        )
        return response.model_copy(update={"usage": usage})

    playback["verify"] = report_usage

    def respond(kind, prompt):
        role = kind.rsplit("-", 1)[-1]
        roles.append(role)
        if role == "gaps":
            return dict(needs=[dict(article="A", question=FOLLOW_QUERY, importance="Identify the source.")])
        label = pointer(prompt)
        if role == "write":
            return dict(paragraphs=[paragraph(label, "A list item.")], request=None)
        if role == "correct":
            # Use distinct fixture text so an unchanged candidate cannot cause a stop.
            text = ENTRY if len(roles) == 16 else "The list item is labelled " + chr(64 + len(roles)) + "."
            return correct_sentence(text, "Use the label in the source.")
        assert role == "review" and label in prompt and "[1]" in prompt
        if len(roles) == 17:
            assert ENTRY in prompt.split("Original texts")[0]
            return chat_decision(kind)
        return chat_decision(kind, "revise", issues=[dict(
            paragraph=1, kind="omission" if len(roles) % 4 == 3 else "misleading",
            consequence="The name does not identify the source.", correction="Give the exact name.",
        )])

    main_reader["respond"] = respond
    response = submit(chat, "review-after-search", interactive_time_budget=choice != "unattended")
    start = response.json()
    job = start["job"]["job_id"]
    url = "/api/v1/jobs/" + job
    path = "/api/v1/chat/messages/" + start["message_id"]
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(chat.runtime.process_one, JobKind.chat)
        try:
            deadline = time.monotonic() + 20
            while not future.done() and time.monotonic() < deadline:
                if chat.runtime.pending_time_extension(job):
                    break
                time.sleep(0.025)
            if choice != "unattended":
                pending = chat.client.get(path).json()
                assert not pending.get("answer_text")
                assert len(roles) == (16 if limit == "calls" else 14), pending["job"]
                prompt = pending["time_extension"]
                assert prompt["phase"] == "calls" and prompt["additional_calls"] == 4
                if choice == "continue":
                    assert chat.client.post(url + "/extend-time", json=dict(
                        request_id=prompt["request_id"], continue_answer=True,
                    )).is_success
                else:
                    assert chat.client.post(url + "/cancel").is_success
            future.result(timeout=20)
        finally:
            if not future.done():
                chat.client.post(url + "/cancel")
    message = chat.client.get(path).json()
    expected = ["gaps", "write", *(["review", "correct"] * 7)]
    assert roles[:16] == expected[:len(roles)]
    if choice == "continue":
        assert roles[16:] == ["review"] and message["answer_text"] == ENTRY
        assert ENTRY in message["citations"][0]["reviewed_context"]
        (extra,) = message["project_searches"][0]["reading"]["follow_ups"]
        assert extra["by"] == "reader" and extra["added_lines"] == 1
    else:
        assert not message.get("answer_text") and not message.get("citations")
        if limit == "calls":
            assert len(roles) == 16
        elif choice == "unattended":
            assert len(roles) == 15
            assert message["job"]["state"] == "terminal_failure"
            assert message["job"]["error_code"] == "semantic_budget_exhausted"
            assert chat.runtime.process_one(JobKind.chat) is None
        else:
            assert len(roles) == 14


@pytest.mark.parametrize("problem", ["document", "old citation", "search record", "shrink", "cancel"])
def test_changed_source_or_cancellation_during_search_stops_before_writing(
    chat, main_reader, monkeypatch, problem,
):
    from dataclasses import replace

    from super_rag.ragi import topic_follow_up

    omit_entry(chat, monkeypatch)
    touched = []
    original = topic_follow_up.expand

    def after(search, index, request, selection, *args):
        change = original(search, index, request, selection, *args)
        assert selection.ids < change.ids
        touched.append(problem)
        if problem == "document":
            index.project = index.project.model_copy(update={"version_id": "changed"})
        elif problem == "old citation":
            name = next(iter(search.citations))
            search.citations[name] = search.citations[name].model_copy(update={"current": False})
        elif problem == "search record":
            search.reading_report = None
        elif problem == "shrink":
            change = replace(change, ids=change.ids - selection.ids)
        else:
            request.cancellation.event.set()
        return change

    monkeypatch.setattr(topic_follow_up, "expand", after)
    main_reader["respond"] = lambda *_: dict(needs=[
        dict(article="A", question=FOLLOW_QUERY, importance="Identify the original entry.")
    ])
    message = run(chat)
    assert touched == [problem] and not message.get("answer_text")
    assert [k.rsplit("-", 1)[-1] for k, _ in main_reader["calls"]] == ["gaps"]


def test_repeated_requests_and_unknown_documents_do_not_broaden_the_search(
    chat, main_reader, monkeypatch,
):
    omit_entry(chat, monkeypatch)
    original = main_reader["respond"]
    request = dict(article="A", question=FOLLOW_QUERY, importance="Identify the entry.")

    def answer(kind, prompt):
        if kind.endswith("-gaps"):
            return dict(needs=[
                dict(request, article="https://example.invalid/"),
                dict(request, article="Z"), dict(request, question=""),
                dict(request, importance=" "), dict(request, question="x" * 501),
                request, dict(request, question="  " + FOLLOW_QUERY.upper()),
            ])
        return original(kind, prompt)

    main_reader["respond"] = answer
    message = run(chat)
    assert message.get("answer_text") == ENTRY
    (status,) = message["project_searches"]
    assert status["search_count"] == 2
    (one,) = status["reading"]["follow_ups"]
    assert one["by"] == "reader" and one["document_id"] == message["citations"][0]["document_id"]


def test_unproductive_search_preserves_a_supported_partial_and_explains_its_scope(
    chat, main_reader, monkeypatch,
):
    import re

    from super_rag.ragi import topic_follow_up

    omit_entry(chat, monkeypatch)
    select = topic_follow_up.additions

    def no_more_room(*args, **kwargs):
        # Run the real selector when the existing reading consumes the allowance.
        kwargs["characters"] = 1
        return select(*args, **kwargs)

    monkeypatch.setattr(topic_follow_up, "additions", no_more_room)

    def answer(kind, prompt):
        if kind.endswith("-gaps"):
            return dict(needs=[dict(article="all", question=FOLLOW_QUERY, importance="Check the name.")])
        if kind.endswith("-write"):
            assert '"new_lines":0' in prompt.replace(" ", "")
            label = next(k for k, t in re.findall(r'(?m)^([A-Z][0-9]+) (".*")$', prompt)
                         if "Synthetic list item" in t)
            return dict(paragraphs=[paragraph(label, "The text includes a list item.")], request=None)
        return chat_decision(kind, "partial")

    main_reader["respond"] = answer
    message = run(chat)
    assert message.get("answer_text") == "The text includes a list item."
    assert message["job"]["chat_outcome"] == "partial_answer"
    report = message["project_searches"][0]["reading"]
    (search,) = report["follow_ups"]
    assert search["document_id"] is None and search["added_lines"] == 0
    assert message["corrective_retrieval_count"] == 1
    assert [k.rsplit("-", 1)[-1] for k, _ in main_reader["calls"]] == ["gaps", "write", "review"]


@pytest.mark.parametrize("invalid", ["gaps", "review"])
def test_malformed_search_suggestion_cannot_remove_or_bypass_review(
    chat, main_reader, monkeypatch, invalid,
):
    import re

    omit_entry(chat, monkeypatch)

    def answer(kind, prompt):
        if kind.endswith("-" + invalid):
            return {"unusable": "Not a search request or an assessment"}
        if kind.endswith("-gaps"):
            return dict(needs=[])
        if kind.endswith("-write"):
            assert ENTRY not in prompt and "unusable" not in prompt
            label = next(k for k, t in re.findall(r'(?m)^([A-Z][0-9]+) (".*")$', prompt)
                         if "Synthetic list item" in t)
            return dict(paragraphs=[paragraph(label, "Synthetic list item")], request=None)
        assert kind.endswith("-review")
        return chat_decision(kind, "partial")

    main_reader["respond"] = answer
    message = run(chat)
    assert [k.rsplit("-", 1)[-1] for k, _ in main_reader["calls"]] == ["gaps", "write", "review"]
    if invalid == "review":
        assert not message.get("answer_text")
    else:
        assert message.get("answer_text") == "Synthetic list item", message["job"]
        assert message["job"]["chat_outcome"] == "partial_answer"
        assert not message["corrective_retrieval_count"]
        assert not message["project_searches"][0]["reading"].get("follow_ups")


def test_small_hybrid_topic_still_reads_everything(chat, main_reader, monkeypatch):
    from super_rag.ragi import topic_retrieval

    chat.hybrid()
    monkeypatch.setattr(topic_retrieval, "rank", lambda *a: pytest.fail("unnecessary search"))
    answer = run(chat)
    assert answer.get("answer_text") == ENTRY
    assert not answer["project_searches"][0].get("reading")


def test_large_topic_with_no_usable_semantic_search_cannot_send_text(chat, main_reader, monkeypatch):
    from super_rag.ragi import topic_retrieval

    chat.hybrid()
    monkeypatch.setattr(topic_retrieval, "too_large", lambda *args: True)
    index_for = SavedProjectSearch._index

    def without_dense(search, project):
        result = index_for(search, project)
        result.hybrid_provider.learned_dense_runtime = None
        return result

    monkeypatch.setattr(SavedProjectSearch, "_index", without_dense)
    answer = run(chat)
    assert not answer.get("answer_text") and not main_reader["calls"]


def test_production_permission_cannot_replace_experiment_permission(chat, main_reader):
    from tests.fixtures.controlled import study_permit

    chat.runtime.services.application.semantic_disclosure_authority = study_permit(
        "invented", "wrong"
    )
    response = submit(chat, "different")
    assert response.status_code in {409, 422}
    assert not main_reader["calls"]


def test_no_call_after_pinned_reader_is_changed(chat, main_reader):
    response = submit(chat, "pinned")
    assert response.status_code == 202, response.text
    app = chat.runtime.services.application
    p = app.semantic_pipeline_profile
    app.semantic_pipeline_profile = p.model_copy(update={"task_reasoning_effort_override": "low"})
    chat.runtime.process_one(JobKind.chat)
    message = chat.client.get("/api/v1/chat/messages/" + response.json()["message_id"]).json()
    assert not message.get("answer_text") and not main_reader["calls"]


def test_main_server_selects_versioned_chat_and_exposes_the_time_even_without_a_study(chat, direct):
    from fastapi.testclient import TestClient

    from super_rag.ragi.api import create_app

    worker = chat.runtime
    worker.chat_study_options = ChatStudyOptions()
    worker.services.application.semantic_disclosure_authority = None
    worker.single_chat_enabled = False
    app = create_app(
        worker.application_root,
        runtime=worker,
        project_selection_enabled=True,
        full_text_chat=True,
        run_workers=False,
    )
    assert app.state.runtime.full_text_chat is True
    with TestClient(app) as client:
        topics = client.get("/api/v1/topics")
        assert topics.status_code == 200, topics.text
        assert topics.json()["single_chat_enabled"] and topics.json()["full_text_chat"]
        assert client.get("/api/v1/chat/time-budgets").json()["profile_minutes"] == 60


def test_saved_time_allowance_survives_and_ranked_search_setting_is_inactive(chat, main_reader):
    state = chat.runtime.application_root / "state"
    (state / "chat-time-budgets.json").write_text('{"standard":{"standard":42}}')
    from super_rag.ragi.chat_passage_search import setting_file

    setting_file(chat.runtime.application_root).write_text('{"enabled":true}')
    result = run(chat)
    assert result["answer_text"] == ENTRY
    policy = chat.runtime.database.chat_execution_policy(result["message_id"])
    assert policy.full_text_chat and policy.semantic_wall_seconds == 42 * 60
    assert not policy.passage_informed_search


def test_main_chat_runs_a_new_reading_in_the_same_session(chat, main_reader):
    session = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
    for index in range(2):
        response = submit(chat, "question" + str(index), session=session)
        assert response.status_code == 202, response.text
        chat.runtime.process_one(JobKind.chat)
        mid = response.json()["message_id"]
        answer = chat.client.get("/api/v1/chat/messages/" + mid).json()
        assert answer.get("answer_text") == ENTRY, answer["job"]
    assert len(main_reader["calls"]) == 4


def test_main_chat_rejects_an_injected_study_observer_before_reading(chat, main_reader):
    token = _active.set(lambda: None)
    try:
        message = run(chat)
    finally:
        _active.reset(token)
    assert not message.get("answer_text") and not main_reader["calls"]


@pytest.mark.parametrize("extra", [0, 1])
def test_application_source_allowance_includes_titles(chat, main_reader, monkeypatch, extra):
    """Present a synthetic index exactly at the tested limit, then one character beyond."""
    from super_rag.ragi import primary_text as primary
    from super_rag.retrieval.contracts import text_digest

    answer = primary.answer

    def prepare(search, request, session, bundle):
        index = search._index(search._projects[0])
        leaves = list(index.snapshot.leaves)
        documents = {x.document_id for x in leaves}
        remaining = 180000 + extra - sum(len(index.documents[d].original_name) for d in documents)
        remaining -= sum(len(x.text) for x in leaves)
        assert remaining > 0 and len(leaves) >= 2
        for leaf in leaves:
            count = min(90000 - len(leaf.text), remaining)
            if count:
                text = "x" * count + leaf.text
                index.leaves[leaf.leaf_id] = leaf.model_copy(
                    update={"text": text, "content_digest": text_digest(text)}
                )
                remaining -= count
        assert remaining == 0
        index.snapshot = index.snapshot.model_copy(
            update={"leaves": tuple(index.leaves[leaf.leaf_id] for leaf in leaves)}
        )
        return answer(search, request, session, bundle)

    monkeypatch.setattr(primary, "answer", prepare)
    message = run(chat)
    if extra:
        assert not main_reader["calls"] and "smaller" in message["user_message"]
    else:
        assert message.get("answer_text") == ENTRY, message["job"]
        assert len(main_reader["calls"]) == 2
        assert all(180000 < len(p.encode()) <= 300000 for _, p in main_reader["calls"])


@pytest.mark.parametrize("objection", ["repair", "refuse", "withhold"])
def test_only_an_approved_sentence_correction_reaches_saved_chat(chat, main_reader, objection):
    import json

    before = "The list contains an entry.  Its name is missing. The item is synthetic."
    after = before.replace("Its name is missing.", ENTRY + ".")
    reviews = []
    attempts = []

    def answer(kind, prompt):
        label = pointer(prompt)
        if kind.endswith("-write"):
            return dict(paragraphs=[paragraph(label, before)], request=None)
        data = json.loads(prompt.split("\n\nWorking material\n")[1].split("\n\nOriginal texts\n")[0])
        if kind.endswith("-review"):
            assert kind == "answer-verification-primary.v4-review"
            reviews.append(data["shown"])
            if len(reviews) == 1:
                assert before in reviews[0]
                assert data["sentence_starts"]["1"]["2"] == "Its name is missing."
                verdict = chat_decision(kind, "revise", issues=[dict(
                    paragraph=1, kind="support", consequence="The name is given.",
                    correction="Identify the entry using its name.",
                )])
                verdict["targets"][0]["sentences"] = [2]
                return verdict
            assert after in reviews[1] and "This is the wrong sentence" not in prompt
            assert "private editorial reason" not in prompt
            assert data["links"] == [{"1": [label]}]
            return chat_decision(kind, "withhold" if objection == "withhold" else "partial")
        assert kind == "answer-verification-primary.v4-correct"
        assert data["draft"]["paragraphs"] == [paragraph(label, before)]
        assert data["editable"][0]["sentences"] == {"2": "Its name is missing."}
        attempts.append(prompt)
        if len(attempts) == 1 or objection == "refuse":
            return correct_sentence("This is the wrong sentence.", "private editorial reason")
        edit = correct_sentence(ENTRY + ".", "private editorial reason")
        edit["changes"][0]["edits"][0]["sentence"] = 2
        return edit

    main_reader["respond"] = answer
    message = run(chat)
    saved = chat.client.get("/api/v1/chat/messages/" + message["message_id"]).json()
    assert len(attempts) == 2
    assert len(reviews) == (1 if objection == "refuse" else 2)
    for answer_record in (message, saved):
        if objection == "repair":
            assert answer_record["answer_text"] == after
            assert answer_record["answer_presentation"]["plain_text"] == reviews[-1]
            assert ENTRY in answer_record["citations"][0]["reviewed_context"]
        else:
            assert not answer_record.get("answer_text") and not answer_record.get("citations")


@pytest.mark.parametrize("route", ["loopback", "hosted", "ollama"])
def test_selected_http_reader_writes_and_reviews_the_original_text(chat, monkeypatch, route):
    from pydantic import SecretStr

    from super_rag.library.services import DocumentLibraryServices
    from super_rag.library.workflow import DocumentLibraryApplication
    from super_rag.ragi.reasoning_settings import ReasoningSelection, bind_reasoning_profile
    from super_rag.retrieval.answer_pipeline import ReaderVariant
    from super_rag.semantic import ollama, openai_compatible
    from super_rag.semantic.profiles import CODEX_SEMANTIC_PROFILE_V62
    from tests.unit.test_super_rag_compatible_reasoning import KEY, completion
    from tests.unit.test_super_rag_reasoning_settings import fake_ollama, local_selection

    application = chat.runtime.services.application
    credential = SecretStr(KEY) if route == "hosted" else None
    selection = local_selection(context_tokens=131072) if route == "ollama" else ReasoningSelection(
        provider="openai-compatible",
        endpoint="https://models.example.invalid/v1" if credential else "http://localhost:1234/v1",
        model="test-model", reported_model="test-model-01", api_key_required=credential is not None,
    )
    chat.runtime.services = DocumentLibraryServices(DocumentLibraryApplication(
        chat.runtime.store, retrieval_profile=application.retrieval_profile,
        request_budget=application.request_budget, now=application.now,
        reader_variant=ReaderVariant.claim_plan, writer_input_policy="approved-claims.v5",
        semantic_pipeline_profile=bind_reasoning_profile(CODEX_SEMANTIC_PROFILE_V62, selection, api_key=credential),
    ))
    chat.runtime.enable_full_text_chat()
    setting = chat.runtime.application_root / "state" / "chat-additional-scientific-review.json"
    setting.write_text('{"enabled":false}')
    calls = []

    def respond(prompt, schema):
        calls.append((prompt, schema))
        if len(calls) == 1:
            return json.dumps(dict(paragraphs=[paragraph(pointer(prompt))], request=None))
        assert "[1]" in prompt and ENTRY in prompt
        return json.dumps(chat_decision("answer-verification-primary.v4-review"))

    def compatible(url, key, payload, timeout, cancellation):
        assert route != "ollama" and key == credential and url == selection.endpoint
        assert KEY not in json.dumps(payload) and "tools" not in payload
        assert payload["model"] == selection.model
        schema = payload["response_format"]["json_schema"]["schema"]
        return completion(respond(payload["messages"][0]["content"], schema))

    def native(url, payload, timeout):
        assert route == "ollama"
        if url.endswith("/api/generate"):
            return {**fake_ollama(url, payload, timeout), "response": respond(payload["prompt"], payload["format"])}
        return fake_ollama(url, payload, timeout)

    monkeypatch.setattr(ollama, "_request_json", native)
    monkeypatch.setattr(openai_compatible, "_post", compatible)
    message = run(chat)
    assert message.get("answer_text") == ENTRY, (message["job"], len(calls))
    assert KEY not in json.dumps(message)
    assert len(calls) == 2
    assert "paragraphs" in calls[0][1]["properties"] and "decision" in calls[1][1]["properties"]
    assert ENTRY in message["citations"][0]["reviewed_context"]
    assert message["full_text_chat"] and not message.get("wiki_lane_used")
    assert not message.get("wiki_revision_id") and not message.get("exact_memory_shortcut_used")
    assert chat.runtime.database.get_reviewed_answer_claims(message["message_id"]) is None
