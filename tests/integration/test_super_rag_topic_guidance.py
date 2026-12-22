"""Disposable-library checks for authored Topic guidance."""

import pytest

from tests.integration.test_super_rag_single_chat import chat as chat_fixture  # noqa: F401


@pytest.fixture
def chat(monkeypatch, request):
    monkeypatch.setenv("RAGI_TOPIC_GUIDANCE", "1")
    return request.getfixturevalue("chat_fixture")


def save(chat, text="Compare net removal", prior=0, enabled=True):
    return chat.client.put(
        f"/api/v1/topics/{chat.project.project_id}/guidance",
        json={
            "expected_revision": prior,
            "sections": {"scope": text},
            "enabled": enabled,
        },
    )


def test_revision_lifecycle(chat):
    c = chat.client
    key = chat.project.project_id
    path = f"/api/v1/topics/{key}/guidance"
    assert c.get(path).json()["revision"] == 0
    assert save(chat).json()["revision"] == 1
    chat.runtime.database.rebuild_knowledge_body_package_projections(
        chat.runtime.knowledge_bodies, projected_at="2026-12-14T00:00:00Z"
    )
    assert c.get(path).json()["revision"] == 1
    assert save(chat, prior=1).json()["revision"] == 1
    assert save(chat, "changed").status_code == 409
    assert save(chat, prior=1, enabled=False).json()["revision"] == 2
    assert not save(chat, "", prior=2).json()["enabled"]
    assert save(chat, prior=3).json()["revision"] == 4
    assert save(chat, "🐟" * 4001, 4).status_code == 422
    assert save(chat, "🐟" * 4000, 4).status_code == 200
    assert len(c.get(path + "/history").json()) == 5
    assert c.get(path + "/1").json()["sections"]["scope"] == "Compare net removal"
    assert c.get("/api/v1/topics/invalid/guidance").status_code == 404
    assert (
        c.put(
            path,
            json={"expected_revision": 5, "sections": {}, "enabled": False},
            headers={"origin": "https://invalid.example"},
        ).status_code
        == 403
    )
    overview = c.get("/api/v1/topics")
    assert "Compare net removal" not in overview.text
    assert overview.json()["cards"][0]["guidance_revision"] == 5
    assert chat.runtime.database.latest_saved_projects((key,))[0] == chat.project


def test_schema_upgrade_and_rollback(tmp_path):
    from super_rag.ragi.database import RagiDatabase
    from super_rag.ragi.topic_guidance import initialize

    db = RagiDatabase(tmp_path)
    db.initialize()
    assert not initialize(db, False)
    assert initialize(db, True)
    assert initialize(db, False)
    assert len(list((db.state_root / "backups").glob("before-guidance-*.sqlite3"))) == 1
    with db.connect() as conn:
        conn.execute("DROP TABLE guidance_heads")
    with pytest.raises(ValueError, match="Incomplete"):
        initialize(db, True)


def submit(chat, revision, *, skip=False, key="guide-1", scope="saved"):
    if not hasattr(chat, "session"):
        chat.session = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
    topic = chat.project.project_id
    data = {"question": "What is the synthetic source entry?", "disable_guidance": skip}
    if scope == "saved":
        data["project_ids"] = [topic]
    elif scope == "working":
        data["working_topic_id"] = topic
    if revision is not None:
        data["guidance_revisions"] = {topic: revision}
    return chat.client.post(
        f"/api/v1/chat/sessions/{chat.session}/messages",
        headers={"Idempotency-Key": key},
        json=data,
    )


@pytest.mark.parametrize("scope", ["saved", "working"])
def test_submission_pins_original_revision(chat, scope):
    chat.runtime.single_chat_enabled = False
    save(chat)
    assert submit(chat, None, scope=scope).status_code == 409
    assert submit(chat, 0, scope=scope).status_code == 409
    response = submit(chat, 1, scope=scope)
    assert response.status_code == 202, response.text
    message = response.json()
    assert "Compare net removal" not in response.text
    save(chat, "changed", 1)
    assert submit(chat, 1, scope=scope).json()["message_id"] == message["message_id"]
    assert submit(chat, 2, scope=scope).status_code == 409
    assert submit(chat, 1, skip=True, scope=scope).status_code == 409
    db = chat.runtime.database
    stored = db.get_message(message["message_id"])
    assert db.guidance_for(stored)[0].sections["scope"] == "Compare net removal"
    with db.connect() as c:
        c.execute("DELETE FROM guidance_bindings")
    with pytest.raises(ValueError):
        db.guidance_for(stored)


def guided_reader(chat, monkeypatch, *, invalid=False, hybrid=True, local=False):
    import json

    from super_rag.semantic import profiles
    from tests.integration.test_super_rag_context_review_chat import reader
    from tests.integration.test_super_rag_passage_chat import recorded_reader

    if hybrid:
        calls = reader(chat, monkeypatch, context=False)
    else:
        calls = recorded_reader(
            monkeypatch,
            chat.runtime,
            profiles.OLLAMA_SEMANTIC_PROFILE_V2 if local else profiles.CODEX_SEMANTIC_PROFILE_V62,
            no_lead=True,
            writer=None if local else "approved-claims.v5",
        )
    provider = profiles.OllamaSemanticProvider if local else profiles.CodexCliSemanticProvider
    invoke = provider.invoke

    def reply(self, *, binding, prompt, output_schema, **kwargs):
        result = invoke(self, binding=binding, prompt=prompt, output_schema=output_schema, **kwargs)
        if "guidance_coverage" in output_schema["properties"]:
            data = json.loads(result.output_json)
            if invalid == "missing_coverage":
                return result
            if invalid == "other_key":
                data["extra_unregistered"] = True
            data["guidance_coverage"] = [
                dict(item="G1", status="broken" if invalid == "bad_coverage" else "discussed")
            ]
            return result.model_copy(update={"output_json": json.dumps(data)})
        if (
            binding.task_kind.value == "question-plan"
            and "guidance_actions" in output_schema["properties"]
        ):
            data = json.loads(result.output_json)
            data["guidance_actions"] = [
                dict(
                    item="G99" if invalid == "alias" else "G1",
                    requirement="R1",
                    purpose="distinguish",
                    query="synthetic reference correction",
                )
            ]
            if invalid == "irrelevant":
                data["guidance_actions"] = [
                    dict(item="G1", requirement="", purpose="unrelated", query="")
                ]
            if invalid == "skipped_query":
                data["guidance_actions"][0]["purpose"] = "unrelated"
            if invalid == "missing":
                data["guidance_actions"] = []
            if invalid == "clarify":
                data.update(clarification_required=True, clarification_reason="Compare net removal")
            if invalid == "private":
                data["organization_guidance"] = "Compare net removal"
            if invalid in {"unrelated_prose", "unrelated_search"}:
                data["guidance_actions"] = [
                    dict(item="G1", requirement="", purpose="unrelated", query="")
                ]
                if invalid == "unrelated_prose":
                    data["requirements"][0]["completion_criterion"] = "Please compare NET  removal."
                else:
                    data["retrieval_obligations"][0]["query_expansions"] = ["Compare net removal"]
            if invalid == "shared_synonym":
                data["requirements"][0]["query_expansions"].append("synthetic reference correction")
            if invalid == "query":
                data["retrieval_obligations"][0]["query_expansions"] = [
                    "synthetic reference correction"
                ]
            return result.model_copy(update={"output_json": json.dumps(data)})
        return result

    monkeypatch.setattr(provider, "invoke", reply)
    return calls


@pytest.mark.parametrize(
    "scope,hybrid,candidate",
    [("working", True, False), ("saved", False, False), ("saved", True, True)],
)
def test_guided_prompts_and_no_reuse(chat, monkeypatch, scope, hybrid, candidate):
    from super_rag.ragi.contracts import JobKind

    calls = guided_reader(chat, monkeypatch, hybrid=hybrid)
    chat.runtime.single_chat_enabled = candidate
    save(chat, "PRIVATE_MARKER use careful terms")
    response = submit(chat, 1, scope=scope)
    assert response.status_code == 202, response.text
    msg = response.json()["message_id"]
    save(chat, "NEW_MARKER", prior=1)
    chat.runtime.process_one(JobKind.chat)
    result = chat.client.get(f"/api/v1/chat/messages/{msg}").json()
    assert result["job"]["chat_outcome"] == "completed", (
        result["user_message"],
        [k for k, _ in calls],
    )
    assert result["citations"] and result["guidance_applied"] == {chat.project.project_id: 1}
    assert "PRIVATE_MARKER" not in str(result)
    assert not result["exact_memory_shortcut_used"]
    assert result["graph_publication_status"] != "published"
    assert any("search ran" in s.lower() for s in result["guidance_notes"])
    assert {"question-plan", "answer-draft", "factual-review"} <= {k for k, _ in calls}
    if "usefulness-review" in dict(calls):
        assert "point discussed" in str(result["guidance_notes"])
    for kind, prompt in calls:
        assert "NEW_MARKER" not in prompt
        assert ("PRIVATE_MARKER" in prompt) == (
            kind in {"question-plan", "answer-contract-review", "answer-draft", "usefulness-review"}
        ), kind


@pytest.mark.parametrize("failure", ["rollback", "sources", "guidance"])
def test_queued_request_cannot_drop_guidance(chat, monkeypatch, failure):
    from super_rag.ragi.contracts import JobKind

    calls = guided_reader(chat, monkeypatch, hybrid=False)
    save(chat)
    msg = submit(chat, 1, scope="working").json()["message_id"]
    if failure == "rollback":
        chat.runtime.guidance_enabled = False
    else:
        with chat.runtime.database.connect() as db:
            db.execute(
                "DELETE FROM chat_source_bindings"
                if failure == "sources"
                else "DELETE FROM guidance_bindings"
            )
    chat.runtime.process_one(JobKind.chat)
    result = chat.runtime.database.get_message(msg)
    assert result.job.state.value == "terminal_failure"
    assert "guidance" in result.user_message
    assert not calls and not result.answer_text


@pytest.mark.parametrize("skip", [False, True])
def test_expansion_inherits_guidance_after_edit(chat, monkeypatch, skip):
    from super_rag.ragi.contracts import JobKind
    from super_rag.retrieval.answer_detail import AnswerDetailPreference

    guided_reader(chat, monkeypatch, hybrid=False)
    chat.runtime.single_chat_enabled = False
    save(chat)
    first = submit(chat, 1, skip=skip, scope="working").json()
    chat.runtime.process_one(JobKind.chat)
    old = chat.runtime.database.get_message(first["message_id"])
    assert old.answer_text, old.user_message
    save(chat, "Another instruction", 1)

    def expand(**kwargs):
        return chat.runtime.submit_question(
            chat.session,
            old.question,
            idempotency_key="expand",
            working_topic_id=chat.project.project_id,
            project_selection_enabled=True,
            answer_detail=AnswerDetailPreference.expanded,
            expand_from_message_id=old.message_id,
            **kwargs,
        )

    expanded = expand()
    assert expanded.guidance_skipped == skip
    assert expanded.guidance_fingerprint == old.guidance_fingerprint
    assert expand().message_id == expanded.message_id
    with pytest.raises(ValueError, match="inherits"):
        expand(guidance_revisions={chat.project.project_id: 2})


@pytest.mark.parametrize(
    "invalid", [
        "alias", "private", "query", "clarify", "missing", "skipped_query",
        "unrelated_prose", "unrelated_search", "shared_synonym",
    ]
)
def test_guidance_scope_rejection(chat, monkeypatch, invalid):
    from super_rag.ragi.contracts import JobKind

    calls = guided_reader(chat, monkeypatch, hybrid=False, invalid=invalid)
    save(chat)
    msg = submit(chat, 1).json()["message_id"]
    chat.runtime.process_one(JobKind.chat)
    rejected = chat.runtime.database.get_message(msg)
    assert not rejected.answer_text
    assert "Compare net removal" not in rejected.model_dump_json()
    if invalid == "clarify":
        assert rejected.job.chat_outcome.value == "clarification_required"
    assert calls and all(k in {"question-plan", "answer-contract-review"} for k, _ in calls)
    assert submit(chat, 1, skip=True, key="follow-up").status_code == 202


def clone_topic(r, title, *, body_id=None):
    from super_rag.ragi.knowledge_body import (
        KnowledgeBodyLineage,
        build_active_body_closure,
        make_knowledge_body_manifest,
        new_body_id,
        new_body_instance_id,
        new_body_version_id,
    )
    from super_rag.ragi.saved_project_search import prepare_saved_project_index

    store = r.store
    snapshot = store.active_snapshot()
    manifest = make_knowledge_body_manifest(
        body_id=body_id or new_body_id(),
        version_id=new_body_version_id(),
        source_working_instance_id=new_body_instance_id(),
        display_name=title,
        # The fixture's first API save uses the system clock. Force a later edition.
        created_at="2099-12-14T00:00:00Z" if body_id else "2026-12-14T00:00:00Z",
        lineage=KnowledgeBodyLineage(),
        closure=build_active_body_closure(store.root),
        corpus_generation_id=snapshot.generation.generation_id,
        wiki_generation_id=None,
        question_graph_generation_id=None,
        document_count=len(snapshot.documents),
    )
    package = r.knowledge_bodies.publish_package(source_body_root=store.root, manifest=manifest)
    r.database.project_knowledge_body_package(
        package_path=package, manifest=manifest, projected_at=manifest.created_at
    )
    project = r.database.latest_saved_projects((manifest.body_id,))[0]
    assert project.version_id == manifest.version_id
    prepare_saved_project_index(r.knowledge_bodies, project, r.saved_search_profile)
    return project.project_id


@pytest.mark.parametrize("single_chat", [False, True])
@pytest.mark.parametrize("change", ["topic", "narrow", "version", "bypass", "same"])
def test_guided_conversation_respects_selected_versions(chat, monkeypatch, single_chat, change):
    import json

    from super_rag.ragi.contracts import JobKind
    from super_rag.semantic import profiles
    from super_rag.semantic.providers import SemanticProviderResponse, SemanticProviderUsage
    from tests.integration.test_super_rag_single_chat import QUESTION

    runtime = chat.runtime
    runtime.single_chat_enabled = single_chat
    primary = chat.project.project_id
    other = clone_topic(runtime, "Other")
    assert save(chat).status_code == 200
    revisions = {primary: 1, other: 0}
    if change in {"topic", "bypass"}:
        response = chat.client.put(
            f"/api/v1/topics/{other}/guidance",
            json={"expected_revision": 0, "enabled": True, "sections": {"scope": "Focus on differences"}},
        )
        assert response.status_code == 200
        revisions[other] = 1
    calls = guided_reader(chat, monkeypatch, hybrid=False)
    provider = profiles.CodexCliSemanticProvider
    original = provider.invoke
    received = []

    def record_resolution(self, *, binding, prompt, **kwargs):
        if binding.task_kind.value != "conversation-resolution":
            return original(self, binding=binding, prompt=prompt, **kwargs)
        encoded = prompt.split("ADMITTED UNTRUSTED CONVERSATION DATA\n")[1]
        received.extend(json.JSONDecoder().raw_decode(encoded)[0])
        return SemanticProviderResponse(
            output_json=json.dumps({
                "relationship": "clarify",
                "referenced_message_ids": [received[0]["message_id"]],
                "resolved_question": "Which one?",
                "clarification_question": "Which entry do you mean?",
                "reason_code": "ambiguous",
            }),
            usage=SemanticProviderUsage(input_tokens=400, output_tokens=100),
        )

    monkeypatch.setattr(provider, "invoke", record_resolution)
    session = chat.client.post("/api/v1/chat/sessions").json()["session_id"]

    def ask(question, ids, key, *, skip=False):
        response = chat.client.post(
            f"/api/v1/chat/sessions/{session}/messages",
            headers={"Idempotency-Key": key},
            json={
                "question": question,
                "project_ids": ids,
                "guidance_revisions": {i: revisions[i] for i in ids},
                "disable_guidance": skip,
            },
        )
        assert response.status_code == 202, response.text
        runtime.process_one(JobKind.chat)
        return runtime.database.get_message(response.json()["message_id"])

    first = ask(QUESTION, [primary, other] if change == "narrow" else [primary], "first")
    assert first.answer_text and first.citations
    if change == "version":
        clone_topic(runtime, chat.project.title, body_id=primary)
    calls.clear()
    target = other if change in {"topic", "bypass"} else primary
    second = ask("Which one?", [target], "second", skip=change == "bypass")
    if change == "version":
        assert first.project_scope.projects[0].version_id != second.project_scope.projects[0].version_id
    context = runtime.database.get_conversation_context_binding(second.message_id)
    if change == "same":
        assert second.job.chat_outcome.value == "clarification_required"
        assert context.predecessor_message_ids == (first.message_id,)
        assert len(received) == 1 and received[0]["question"] == QUESTION
        assert received[0]["answer_text"] == first.answer_text
    else:
        assert received == []
        assert context.predecessor_message_ids == ()
        assert calls and all(QUESTION not in prompt for _, prompt in calls)


@pytest.mark.parametrize("note", ["reference entry", "direct", "focused", "R1", "standard"])
def test_unrelated_guidance_can_overlap_ordinary_plan_fields(chat, monkeypatch, note):
    from super_rag.ragi.contracts import JobKind
    from super_rag.ragi.saved_project_search import _ProjectIndex

    calls = guided_reader(chat, monkeypatch, hybrid=False, invalid="irrelevant")
    queries = []
    original = _ProjectIndex.search

    def record(self, query, **kwargs):
        queries.append(query)
        return original(self, query, **kwargs)

    monkeypatch.setattr(_ProjectIndex, "search", record)
    assert save(chat, note).status_code == 200
    message = submit(chat, 1).json()["message_id"]
    chat.runtime.process_one(JobKind.chat)
    result = chat.runtime.database.get_message(message)
    assert result.answer_text and result.citations, result.user_message
    assert "selected no guidance" in str(result.guidance_notes)
    assert queries and note not in queries
    assert "factual-review" in dict(calls)
    if note == "reference entry":
        for stage, prompt in calls:
            if stage not in {"question-plan", "answer-contract-review"}:
                assert '"reference entry"' not in prompt


@pytest.mark.parametrize("damage", ["digest", "json", "head"])
def test_corrupt_guidance_isolated_to_one_topic(chat, tmp_path, monkeypatch, damage):
    from fastapi.testclient import TestClient

    from super_rag.ragi.api import create_app
    from super_rag.ragi.contracts import JobKind
    from super_rag.ragi.recycle_bin import FakeRecycleBinAdapter
    from tests.integration.test_super_rag_single_chat import QUESTION

    primary = chat.project.project_id
    other = clone_topic(chat.runtime, "Unaffected")
    guided_reader(chat, monkeypatch, hybrid=False)
    assert save(chat, "PRIVATE original instructions").status_code == 200
    assert chat.client.put(
        f"/api/v1/topics/{other}/guidance",
        json={"expected_revision": 0, "enabled": True, "sections": {"other": "Use short sentences"}},
    ).status_code == 200
    assert len(chat.client.get("/api/v1/topics").json()["cards"]) == 2
    with chat.runtime.database.connect() as connection:
        statement = {
            "digest": "UPDATE topic_guidance SET digest='damaged' WHERE body_id=?",
            "json": "UPDATE topic_guidance SET record='PRIVATE broken' WHERE body_id=?",
            "head": "DELETE FROM guidance_heads WHERE body_id=?",
        }[damage]
        assert connection.execute(statement, (primary,)).rowcount == 1

    def check_cards(client):
        response = client.get("/api/v1/topics")
        assert response.status_code == 200, response.text
        assert "PRIVATE" not in response.text
        cards = {item["body_id"]: item for item in response.json()["cards"]}
        assert cards[primary]["guidance_damaged"]
        assert not cards[primary].get("guidance_available")
        assert "guidance_revision" not in cards[primary]
        assert cards[other]["guidance_revision"] == 1
        assert not cards[other].get("guidance_damaged")

    check_cards(chat.client)
    for skip in (False, True):
        response = submit(chat, 1, skip=skip)
        assert response.status_code == 422
        assert response.json()["code"] == "guidance_record_damaged"
        assert "PRIVATE" not in response.text
    response = chat.client.post(
        f"/api/v1/chat/sessions/{chat.session}/messages",
        headers={"Idempotency-Key": "healthy"},
        json={"question": QUESTION, "project_ids": [other], "guidance_revisions": {other: 1}},
    )
    assert response.status_code == 202
    chat.runtime.process_one(JobKind.chat)
    result = chat.runtime.database.get_message(response.json()["message_id"])
    assert result.answer_text and result.citations and result.guidance_applied == {other: 1}
    chat.client.close()
    monkeypatch.setenv("RAGI_TOPIC_GUIDANCE", "0")
    app = create_app(
        tmp_path / "library", run_workers=False, project_selection_enabled=True,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "restart-trash"),
    )
    with TestClient(app) as client:
        check_cards(client)


@pytest.mark.parametrize("hybrid", [False, True])
def test_guidance_search_has_one_owner(chat, monkeypatch, hybrid):
    from super_rag.ragi.contracts import JobKind
    from super_rag.ragi.saved_project_search import _ProjectIndex
    from tests.integration.test_super_rag_single_chat import QUESTION

    other = clone_topic(chat.runtime, "Other")
    primary = chat.project.project_id
    save(chat)
    calls = guided_reader(chat, monkeypatch, hybrid=hybrid)
    if hybrid:
        from super_rag.ragi.saved_project_search import prepare_saved_project_index

        r = chat.runtime
        prepare_saved_project_index(
            r.knowledge_bodies,
            r.database.latest_saved_projects((other,))[0],
            r.saved_hybrid_profile,
            embedding_provider=r.saved_embedding_provider,
        )
    search = _ProjectIndex.search
    observed = []

    def track(self, q, **kwargs):
        observed.append((self.project.project_id, q))
        return search(self, q, **kwargs)

    monkeypatch.setattr(_ProjectIndex, "search", track)
    fingerprints = set()
    for ids in ([primary, other], [other, primary]):
        observed.clear()
        session = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
        resp = chat.client.post(
            f"/api/v1/chat/sessions/{session}/messages",
            headers={"Idempotency-Key": "compare"},
            json=dict(
                question=QUESTION, project_ids=ids, guidance_revisions={primary: 1, other: 0}
            ),
        )
        assert resp.status_code == 202, resp.text
        fingerprints.add(resp.json()["guidance_fingerprint"])
        chat.runtime.process_one(JobKind.chat)
        result = chat.runtime.database.get_message(resp.json()["message_id"])
        assert result.answer_text, result.user_message
        assert {k for k, q in observed if q == QUESTION} == set(ids)
        assert [k for k, q in observed if q == "synthetic reference correction"] == [primary]
        assert [k for k, _ in calls].count("question-plan") == 1
        calls.clear()
    assert len(fingerprints) == 1


@pytest.mark.parametrize("rollback", [True, False])
@pytest.mark.parametrize("status", ["enabled", "disabled", "damaged"])
def test_implicit_working_guidance_after_legacy_restart(chat, tmp_path, monkeypatch, rollback, status):
    from fastapi.testclient import TestClient

    from super_rag.ragi.api import create_app
    from super_rag.ragi.contracts import JobKind
    from super_rag.ragi.recycle_bin import FakeRecycleBinAdapter

    assert save(chat, enabled=status != "disabled").status_code == 200
    if status == "damaged":
        with chat.runtime.database.connect() as db:
            db.execute("UPDATE topic_guidance SET digest='damaged'")
    chat.client.close()
    monkeypatch.setenv("RAGI_TOPIC_GUIDANCE", "0")
    app = create_app(
        tmp_path / "library",
        run_workers=False,
        project_selection_enabled=rollback,
        rollback_unified_chat=rollback,
        recycle_bin=FakeRecycleBinAdapter(tmp_path / "restart-trash"),
    )
    with TestClient(app) as client:
        client.headers.update({
            "Origin": "http://testserver",
            "X-CSRF-Token": client.get("/api/v1/browser-session").json()["csrf_token"],
        })
        sid = client.post("/api/v1/chat/sessions").json()["session_id"]
        response = client.post(
            f"/api/v1/chat/sessions/{sid}/messages",
            headers={"Idempotency-Key": "implicit"},
            json={"question": "What was reported?"},
        )
        if status == "disabled":
            assert response.status_code == 202, response.text
        else:
            assert response.status_code == 409, response.text
            assert response.json()["code"] == (
                "guidance_changed" if status == "enabled" else "guidance_record_damaged"
            )
            assert not app.state.runtime.database.get_job_by_idempotency(
                JobKind.chat, f"{sid}:implicit"
            )


def test_restart_paused_and_enabled(chat, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from super_rag.ragi.api import create_app
    from super_rag.ragi.contracts import JobKind
    from super_rag.ragi.recycle_bin import FakeRecycleBinAdapter

    guided_reader(chat, monkeypatch, hybrid=False)
    save(chat)
    key = chat.project.project_id
    msg = submit(chat, 1).json()["message_id"]
    chat.runtime.process_one(JobKind.chat)
    path = f"/api/v1/chat/messages/{msg}"
    old = chat.client.get(path).json()
    assert old["answer_text"] and old["citations"]
    chat.client.close()
    for switch in ("0", "1"):
        monkeypatch.setenv("RAGI_TOPIC_GUIDANCE", switch)
        app = create_app(
            tmp_path / "library",
            run_workers=False,
            project_selection_enabled=True,
            recycle_bin=FakeRecycleBinAdapter(tmp_path / "restart-trash"),
        )
        with TestClient(app) as client:
            client.headers.update(
                {
                    "Origin": "http://testserver",
                    "X-CSRF-Token": client.get("/api/v1/browser-session").json()["csrf_token"],
                }
            )
            chat.client = client
            restored = client.get(path).json()
            assert restored["citations"] == old["citations"]
            assert restored["guidance_applied"] == {key: 1}
            assert restored["answer_text"] == old["answer_text"]
            chat.session = client.post("/api/v1/chat/sessions").json()["session_id"]
            if switch == "0":
                assert submit(chat, 1, key="paused").status_code == 409
                assert submit(chat, 1, skip=True, key="bypass").status_code == 202
            else:
                assert client.get(f"/api/v1/topics/{key}/guidance").json()["revision"] == 1
                assert submit(chat, 1, key="resumed").status_code == 202


def test_multi_topic_budget(chat):
    ids = [
        chat.project.project_id,
        clone_topic(chat.runtime, "Two"),
        clone_topic(chat.runtime, "Three"),
    ]
    for key in ids:
        assert (
            chat.client.put(
                f"/api/v1/topics/{key}/guidance",
                json={"expected_revision": 0, "enabled": True, "sections": {"other": "z" * 3000}},
            ).status_code
            == 200
        )
    session = chat.client.post("/api/v1/chat/sessions").json()["session_id"]

    def ask(scope, skip=False):
        return chat.client.post(
            f"/api/v1/chat/sessions/{session}/messages",
            json=dict(
                question="Which entry?",
                project_ids=scope,
                disable_guidance=skip,
                guidance_revisions={k: 1 for k in ids},
            ),
            headers={"Idempotency-Key": "budget"},
        )

    assert ask(ids[:2]).status_code == 409
    assert "guidance_too_long" in ask(ids).text
    assert ask(ids, True).status_code == 202


@pytest.mark.parametrize("failure", ["none", "withdrawn", "corrupt"])
def test_recovery_rechecks_guided_publication(chat, monkeypatch, failure):
    from super_rag.ragi.contracts import JobKind

    r = chat.runtime
    calls = guided_reader(chat, monkeypatch, hybrid=False)
    save(chat)
    from types import SimpleNamespace

    from super_rag.retrieval.contracts import canonical_digest

    digest = canonical_digest({"fixture": "guided-publication"})
    monkeypatch.setattr(
        r.services,
        "durable_semantic_identity",
        lambda: SimpleNamespace(
            application_profile_id="fixture:app",
            application_profile_digest=digest,
            semantic_profile_id="fixture:semantic",
            semantic_profile_digest=digest,
            disclosure_authority_digest=digest,
        ),
        raising=False,
    )
    prepare = r._prepare_durable_question_execution

    def recorded_transport(**kwargs):
        # Keep the real ledger and publication receipt. Use the in-process model double.
        _, execution = prepare(**kwargs)
        return None, execution

    monkeypatch.setattr(r, "_prepare_durable_question_execution", recorded_transport)
    pending = submit(chat, 1).json()
    msg = pending["message_id"]

    class WorkerExited(BaseException):
        pass

    def crash(*args, **kwargs):
        raise WorkerExited

    with monkeypatch.context() as interrupted:
        interrupted.setattr(r.database, "finalize_chat", crash)
        with pytest.raises(WorkerExited):
            r.process_one(JobKind.chat)
    running = r.database.get_job(pending["job"]["job_id"])
    assert r.invocation_ledger.question_execution_for_job(running.job_id).prepublication_artifact
    assert not r.database.get_message(msg).answer_text
    calls.clear()
    assert save(chat, "Replacement", 1).status_code == 200
    if failure == "withdrawn":
        package = r.knowledge_bodies._package_path(chat.project.project_id, chat.project.version_id)
        package.rename(package.with_name("withdrawn"))
    if failure == "corrupt":
        with r.database.connect() as conn:
            conn.execute("UPDATE topic_guidance SET digest='corrupt' WHERE revision=1")
    recovered = r.recover_saved_chat_publication(running)
    result = r.database.get_message(msg)
    assert not calls and result.guidance_applied == {chat.project.project_id: 1}
    if failure == "none":
        assert recovered.state.value == "completed"
        assert result.answer_text and result.citations
        r.database.delete_session(chat.session, deleted_at="2026-12-14T11:00:00Z")
        assert chat.client.get(f"/api/v1/chat/messages/{msg}").status_code == 404
    else:
        assert recovered.state.value == "terminal_failure"
        assert not result.answer_text


@pytest.mark.parametrize("relevant", [True, False])
def test_separate_review_local(chat, monkeypatch, relevant):
    from super_rag.ragi.contracts import JobKind

    calls = guided_reader(
        chat, monkeypatch, hybrid=False, local=True, invalid=False if relevant else "irrelevant"
    )
    save(chat, "PRIVATE guidance for a narrow lookup")
    msg = submit(chat, 1).json()["message_id"]
    chat.runtime.process_one(JobKind.chat)
    result = chat.runtime.database.get_message(msg)
    assert result.answer_text and result.citations, (result.user_message, [k for k, _ in calls])
    prompts = dict(calls)
    assert "PRIVATE" in prompts["question-plan"]
    assert "PRIVATE" not in prompts["factual-review"]
    assert ("PRIVATE" in prompts["answer-draft"]) == relevant
    assert ("PRIVATE" in prompts["usefulness-review"]) == relevant
    assert ("point discussed" if relevant else "selected no guidance") in str(result.guidance_notes)


def test_changed_guidance_drops_prior_prose_and_avoids_reuse(chat, monkeypatch):
    from super_rag.ragi.contracts import JobKind
    from super_rag.ragi.conversation import build_conversation_context

    calls = guided_reader(chat, monkeypatch, hybrid=False)
    save(chat, "Use the private marker only in this Topic")
    message = submit(chat, 1).json()["message_id"]
    r = chat.runtime
    r.process_one(JobKind.chat)
    first = r.database.get_message(message)
    assert first.answer_text
    assert save(chat, "", 1).status_code == 200
    second = submit(chat, 2, key="repeat").json()
    assert submit(chat, None, key="repeat").status_code == 409
    assert not second.get("guidance_applied")
    current = r.database.get_message(second["message_id"])
    prior = build_conversation_context(
        messages=(first, current),
        current_message_id=current.message_id,
        maximum_turns=2,
        maximum_characters=5000,
    )
    assert prior.turns[0].question == first.question and prior.turns[0].answer_text is None
    calls.clear()
    chat.session = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
    r.process_one(JobKind.chat)
    ordinary = submit(chat, 2, key="ordinary").json()["message_id"]
    calls.clear()
    r.process_one(JobKind.chat)
    new = r.database.get_message(ordinary)
    assert new.answer_text and not new.exact_memory_shortcut_used
    assert "question-plan" in dict(calls)
    assert all("private marker" not in text for _, text in calls)


@pytest.mark.parametrize("invalid", ["missing_coverage", "bad_coverage", "other_key"])
def test_coverage_never_relaxes_or_retries_ordinary_review(chat, monkeypatch, invalid):
    from super_rag.ragi.contracts import JobKind

    calls = guided_reader(chat, monkeypatch, hybrid=False, local=True, invalid=invalid)
    save(chat)
    msg = submit(chat, 1).json()["message_id"]
    chat.runtime.process_one(JobKind.chat)
    result = chat.runtime.database.get_message(msg)
    if invalid == "other_key":
        assert result.job.chat_outcome.value != "completed"
    else:
        assert result.job.chat_outcome.value == "completed" and result.citations
        assert "Coverage unconfirmed" in str(result.guidance_notes)
        assert [kind for kind, _ in calls].count("usefulness-review") == 1
