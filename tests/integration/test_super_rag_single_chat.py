"""Same bytes and questions through both chat entry points, with no live providers."""

import threading
from time import monotonic

import pytest

from super_rag.library.learned_runtime import (
    build_dense_index_for_active_snapshot,
    build_internal_reference_base_for_active_snapshot,
    open_internal_reference_runtime,
    open_learned_dense_runtime,
)
from super_rag.library.provider import RAGI_HYBRID_QWEN3_4B_PROFILE, LocalLibraryProvider
from super_rag.library.services import DocumentLibraryServices
from super_rag.library.workflow import DocumentLibraryApplication
from super_rag.ragi.contracts import JobKind, JobState
from super_rag.ragi.database import RagiDatabase
from super_rag.ragi.saved_project_search import prepare_saved_project_index
from super_rag.retrieval.learned_dense import RecordedEmbeddingProvider
from super_rag.retrieval.learned_index_store import compile_embedding_projection_inputs
from super_rag.retrieval.learned_profiles import learned_index_profile_bundle_by_id
from super_rag.retrieval.learned_retrieval_contracts import (
    project_embedding_passage,
    project_embedding_query,
)
from super_rag.runtime import executor
from super_rag.runtime.budget import RequestBudget
from super_rag.wiki.routing_contracts import (
    UTILITY_SEED_PRODUCTION_EVIDENCE_LANES,
    evaluation_lane_profile,
)
from super_rag.wiki.routing_store import QuestionGraphStore
from tests.unit.test_super_rag_ragi_api import _client, _Clock

QUESTION = "What is the synthetic source entry?"
RELATED = "What does the synthetic policy note contain?"
PRODUCTION = UTILITY_SEED_PRODUCTION_EVIDENCE_LANES
FRESH = evaluation_lane_profile(
    answer_memory_enabled=False, graph_routing_enabled=False, fresh_retrieval_enabled=True
)


def _hybrid_setup(r, app, project):
    store = r.store
    snapshot = store.active_snapshot()
    hp = RAGI_HYBRID_QWEN3_4B_PROFILE
    bundle = learned_index_profile_bundle_by_id(hp.learned_index_profile_id)
    inputs = compile_embedding_projection_inputs(
        snapshot=snapshot,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
        representation_kinds=bundle.projection.representation_kinds,
    )
    vec = (1.0,) + (0.0,) * (bundle.model.output_dimensions - 1)
    vectors = {
        project_embedding_passage(
            source=item, projection_profile=bundle.projection, model_profile=bundle.model
        ).text_digest: vec
        for item in inputs
    }
    for q in (QUESTION, RELATED):
        vectors[
            project_embedding_query(
                query=q, lane_id="retrieval-lane:original", model_profile=bundle.model
            ).text_digest
        ] = vec
    emb = RecordedEmbeddingProvider(bundle.model, vectors_by_text_digest=vectors)
    build_dense_index_for_active_snapshot(
        store, profiles=bundle, provider=emb, cancellation=threading.Event()
    )
    build_internal_reference_base_for_active_snapshot(store)
    prepare_saved_project_index(r.knowledge_bodies, project, hp, embedding_provider=emb)
    r.saved_hybrid_profile = app.retrieval_profile = hp
    r.saved_embedding_provider = emb
    app.retrieval_provider_factory = lambda snapshot, question, question_plan, request_started_ns: (
        LocalLibraryProvider(
            snapshot,
            top_k=question.top_k,
            profile=hp,
            paragraph_bundles=store.load_paragraph_bundles(snapshot),
            question_requirement_plan=question_plan,
            internal_reference_runtime_factory=lambda: open_internal_reference_runtime(
                store, retrieval_profile=hp, resolver_profile_digest=""
            ),
            learned_dense_runtime=open_learned_dense_runtime(
                store, retrieval_profile=hp, provider=emb
            ),
            request_started_ns=request_started_ns,
        )
    )


@pytest.fixture
def chat(tmp_path, monkeypatch):
    root = tmp_path
    c = _client(root, with_corpus=True, run_workers=False, project_selection_enabled=True)
    r = c.app.state.runtime
    r.single_chat_enabled = True
    app = DocumentLibraryApplication(
        r.store,
        retrieval_profile=r.saved_search_profile,
        request_budget=RequestBudget(total_ms=1200000, synthesis_reserve_ms=600000),
        now=_Clock(),
    )
    r.services = DocumentLibraryServices(app)
    p = r.knowledge_bodies.read_active_pointer()
    resp = c.post(
        "/api/v1/knowledge-bodies/save",
        json={
            "command": {
                "idempotency_key": "save-effort-fixture",
                "expected_body_id": p.body_id,
                "expected_working_instance_id": p.working_instance_id,
                "expected_pointer_digest": p.pointer_digest,
            },
            "display_name": "Trial",
        },
    )
    assert resp.status_code == 200, resp.text
    v = resp.json()["saved_version"]

    local = []
    writer = []
    original = LocalLibraryProvider.retrieve
    finalize = executor.finalize_answer

    def capture_local(self, q, **kwargs):
        result = original(self, q, **kwargs)
        candidates = set(result.candidate_source_leaf_ids)
        local.append(
            [
                (
                    x.leaf_id,
                    x.content_digest,
                    x.leaf_id in candidates,
                    tuple(self.exact_constituent_ids(result, x)),
                )
                for x in result.source_leaves
            ]
        )
        return result

    def capture_writer(**kwargs):
        writer.append(
            [(x.source_leaf.leaf_id, x.source_leaf.content_digest) for x in kwargs["evidence"]]
        )
        return finalize(**kwargs)

    monkeypatch.setattr(LocalLibraryProvider, "retrieve", capture_local)
    monkeypatch.setattr(executor, "finalize_answer", capture_writer)

    def ask(scope, q=QUESTION, eff="standard", profile=PRODUCTION):
        local.clear()
        writer.clear()
        i = ask.count
        ask.count += 1
        session = c.post("/api/v1/chat/sessions").json()
        body = {
            "question": q,
            "effort": eff,
            "evidence_lane_profile_id": profile.profile_id,
            **(
                {"project_ids": [v["body_id"]]}
                if scope == "S"
                else {"working_topic_id": v["body_id"]}
            ),
        }
        if scope == "E":
            body.pop("working_topic_id")
            body["selection"] = {
                "version": 2,
                "topics": [
                    {
                        "project_id": ask.project.project_id,
                        "version_id": ask.project.version_id,
                        "working_pointer_digest": r.knowledge_bodies.read_active_pointer().pointer_digest,
                    }
                ],
            }
        resp = c.post(
            "/api/v1/chat/sessions/" + session["session_id"] + "/messages",
            json=body,
            headers={"Idempotency-Key": "synthetic-route-" + str(i)},
        )
        assert resp.status_code == 202, resp.text
        msg = resp.json()["message_id"]
        policy = c.get(f"/api/v1/chat/messages/{msg}/execution-policy").json()

        start = monotonic()
        r.process_one(JobKind.chat)
        a = c.get(f"/api/v1/chat/messages/{msg}").json()
        assert a["job"]["chat_outcome"] == "completed", a.get("user_message")
        reopened = RagiDatabase(r.application_root).get_message(msg)
        assert [cit.model_dump(mode="json") for cit in reopened.citations] == a["citations"]
        cited = [(item["source_leaf_id"], item["content_digest"]) for item in a["citations"]]
        assert cited
        print(
            scope,
            eff,
            a["candidate_lanes_ran"],
            len(local),
            list(map(len, writer)),
            len(cited),
            a["graph_publication_status"],
            round(monotonic() - start, 2),
        )
        return dict(
            message=a, local=local.copy(), writer=writer.copy(), citations=cited, policy=policy
        )

    ask.count = 0
    ask.client = c
    ask.runtime = r
    ask.project = r.database.latest_saved_projects((v["body_id"],))[0]
    ask.hybrid = lambda: _hybrid_setup(r, app, ask.project)
    yield ask
    c.close()


@pytest.mark.parametrize("hybrid", [False, True])
def test_revisit_after_related_question(chat, hybrid):
    chat.runtime.single_chat_enabled = False
    if hybrid:
        chat.hybrid()
    graph = QuestionGraphStore(chat.runtime.store.question_graph_root)
    a = chat("W")
    b = chat("W", RELATED)
    prior = graph.active_snapshot()
    assert (
        a["message"]["graph_publication_status"]
        == b["message"]["graph_publication_status"]
        == "published"
    )
    assert len(prior.nodes) == 2
    links = {
        (x.source_question_id, x.target_question_id) for x in prior.edges if x.target_question_id
    }
    assert len(links) == 1
    revised = chat("W", eff="thorough")
    updated = graph.active_snapshot()
    repeat = chat("W")
    assert revised["message"]["wiki_admission_status"] == "accepted"
    assert revised["message"]["graph_publication_status"] == "published"
    assert updated.predecessor_generation_id == prior.generation_id
    assert updated == graph.active_snapshot()
    assert {
        (e.source_question_id, e.target_question_id) for e in updated.edges if e.target_question_id
    } == links
    audit = next(
        item
        for item in updated.answer_audits
        if item.revision_id == revised["message"]["wiki_revision_id"]
    )
    assert not audit.graph_seed_question_ids
    assert set(audit.final_used_source_leaf_ids) == {
        e.source_leaf.evidence_id
        for e in updated.edges
        if e.source_question_id == audit.question_id and e.source_leaf
    }
    assert repeat["message"]["exact_memory_shortcut_used"]
    assert not repeat["local"]


@pytest.mark.parametrize("order", ["ES", "SE", "WS", "SW"])
def test_fresh_hybrid_selection(chat, order):
    chat.hybrid()
    chat.runtime.single_chat_enabled = True
    for q in (QUESTION, RELATED):
        pair = {k: chat(k, q, profile=FRESH) for k in order}
        working, saved = pair["E" if "E" in pair else "W"], pair["S"]
        for field in ("retrieval_profile_digest", "retrieval_depth"):
            assert working["policy"][field] == saved["policy"][field]
        assert working["local"] == saved["local"]
        assert (
            working["message"]["project_scope"]["projects"]
            == saved["message"]["project_scope"]["projects"]
        )
        assert len(working["local"][0]) == 7
        assert working["writer"] and saved["writer"]
        assert working["writer"] == saved["writer"]
        assert working["message"]["answer_text"] == saved["message"]["answer_text"]
        assert working["message"]["answer_presentation"] == saved["message"]["answer_presentation"]
        assert working["citations"] == saved["citations"]
        assert all(
            any(
                "Reference: Synthetic source entry" in x["excerpt"]
                for x in record["message"]["citations"]
            )
            for record in pair.values()
        )


@pytest.mark.parametrize("order", ["WS", "SW"])
def test_repeat_across_new_chats(chat, order):
    chat.runtime.single_chat_enabled = False
    chat.hybrid()
    first = {k: chat(k) for k in order}
    repeat = {k: chat(k) for k in order}
    assert all(x["local"] for x in first.values())
    assert repeat["W"]["message"]["exact_memory_shortcut_used"] and not repeat["W"]["local"]
    assert not repeat["S"]["message"]["exact_memory_shortcut_used"] and repeat["S"]["local"]
    assert all(repeat[k]["citations"] == first[k]["citations"] for k in order)


def test_keyword_reference(chat):
    chat.runtime.single_chat_enabled = True
    citations = {
        k: [x["excerpt"] for x in chat(k, profile=FRESH)["message"]["citations"]] for k in "WS"
    }
    assert "Reference: Synthetic source entry" in citations["W"]
    assert "Reference: Synthetic source entry" in citations["S"]


@pytest.mark.parametrize("withdraw", [False, True])
def test_compatibility_snapshot(chat, tmp_path, monkeypatch, withdraw):
    """Create a v0.46 history with both kinds of answers and interrupted publication."""
    chat.runtime.single_chat_enabled = False
    import json
    from types import SimpleNamespace

    from super_rag.ragi.reconcile import RagiReconciler
    from super_rag.retrieval.contracts import canonical_digest
    from super_rag.semantic.durability import DurableQuestionExecutionState

    c, r = chat.client, chat.runtime
    history = [chat(k)["message"] for k in "WS"]
    identifier = chat.project.project_id
    active = c.get("/api/v1/wiki/graph")
    selected = c.get("/api/v1/wiki/selected-graph", params={"project_ids": [identifier]})
    assert active.status_code == selected.status_code == 200
    digest = canonical_digest({"synthetic": "checked history"})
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

    def submit(key):
        session = c.post("/api/v1/chat/sessions").json()
        accepted = c.post(
            f"/api/v1/chat/sessions/{session['session_id']}/messages",
            headers={"Idempotency-Key": key},
            json={"project_ids": [identifier], "question": RELATED, "effort": "thorough"},
        )
        assert accepted.status_code == 202, accepted.text
        return accepted.json()

    class WorkerExited(BaseException):
        pass

    def crash(*args, **kwargs):
        raise WorkerExited

    r.single_chat_enabled = withdraw
    pending = submit("interrupt")
    with monkeypatch.context() as interrupt:
        interrupt.setattr(r.database, "finalize_chat", crash)
        with pytest.raises(WorkerExited):
            r.process_one(JobKind.chat)
    execution = r.invocation_ledger.question_execution_for_job(pending["job"]["job_id"])
    assert (
        execution.state == DurableQuestionExecutionState.publishing
        and execution.prepublication_artifact
    )
    queued = submit("queued")
    snapshot = tmp_path / "compatibility"
    snapshot.mkdir()
    # Keep the pre-reconciliation data separate for upgrade/downgrade tests.
    # This test owns all workers and none are running while the copy is made.
    import shutil

    shutil.copytree(r.application_root, snapshot / "library")
    r.database.online_backup(snapshot / "chat.sqlite3")
    (snapshot / "expected.json").write_text(
        json.dumps(
            dict(
                history=history,
                active=active.json(),
                selected=selected.json(),
                publishing=pending,
                queued=queued,
            )
        )
    )
    reconciler = RagiReconciler(
        r.application_root, r.database, c.app.state.upload_manager, now=r.now(), runtime=r
    )
    if withdraw:
        package = r.knowledge_bodies._package_path(identifier, chat.project.version_id)
        package.rename(package.with_name("withdrawn"))
    reconciler.run()
    reconciler.run()
    if withdraw:
        failed = r.database.get_message(pending["message_id"])
        assert failed.job.error_code == "chat_source_unavailable"
        assert not failed.answer_text and not failed.citations and not failed.job.retryable
        retired = r.invocation_ledger.question_execution_for_job(failed.job.job_id)
        assert retired.state == DurableQuestionExecutionState.terminal_failure
        assert retired.prepublication_artifact is None
        assert r.database.get_message(queued["message_id"]).job.state == JobState.queued
        return
    assert r.database.get_message(pending["message_id"]).citations
    for old in history:
        reopened = c.get("/api/v1/chat/messages/" + old["message_id"]).json()
        assert reopened["answer_text"] == old["answer_text"]
        assert reopened["citations"] == old["citations"]
    assert not r.database.get_message(queued["message_id"]).answer_text


def test_distinct_topic_evidence_and_private_edit(chat, tmp_path, monkeypatch):
    import json

    from super_rag.library.store import DocumentLibraryStore
    from super_rag.ragi.knowledge_body import (
        KnowledgeBodyLineage,
        build_active_body_closure,
        make_knowledge_body_manifest,
        new_body_id,
        new_body_instance_id,
        new_body_version_id,
    )
    from tests.unit import test_super_rag_document_library as fixtures

    original = fixtures.GOLDEN
    ir = json.loads((original / "document-ir.json").read_text())
    root = tmp_path / "input"
    root.mkdir()
    (root / "reconstruction.json").write_bytes((original / "reconstruction.json").read_bytes())
    monkeypatch.setattr(fixtures, "GOLDEN", root)
    r = chat.runtime

    def add(store, tag, text):
        first = True
        for element in ir["elements"]:
            if element["element_type"] == "paragraph":
                element["text"] = text if first else "Appendix with administrative notes."
                first = False
        (root / "document-ir.json").write_text(json.dumps(ir))
        doc = store.inbox / f"{tag}.pdf"
        doc.write_bytes(fixtures.SOURCE.read_bytes() + f"\n% {tag}\n".encode())
        app = DocumentLibraryApplication(
            store, reconstructor=fixtures._FixtureReconstructor(run_scoped=True)
        )
        assert (
            app.process_document(doc, run_id=f"fixture:{store.root.name}-{tag}").ingested_count == 1
        )

    def topic(name, tag, claim):
        store = DocumentLibraryStore(tmp_path / name)
        store.initialize()
        add(store, "shared", "The registry uses a common annual census.")
        add(store, tag, claim)
        snap = store.active_snapshot()
        manifest = make_knowledge_body_manifest(
            body_id=new_body_id(),
            version_id=new_body_version_id(),
            source_working_instance_id=new_body_instance_id(),
            display_name=name,
            created_at="2026-11-01T00:00:00Z",
            lineage=KnowledgeBodyLineage(),
            closure=build_active_body_closure(store.root),
            corpus_generation_id=snap.generation.generation_id,
            wiki_generation_id=None,
            question_graph_generation_id=None,
            document_count=2,
        )
        package = r.knowledge_bodies.publish_package(source_body_root=store.root, manifest=manifest)
        r.database.project_knowledge_body_package(
            package_path=package, manifest=manifest, projected_at=manifest.created_at
        )
        project = r.database.latest_saved_projects((manifest.body_id,))[0]
        prepare_saved_project_index(r.knowledge_bodies, project, r.saved_search_profile)
        return project, snap

    north, ns = topic(
        "North", "orchard", "The registry reports 42 trees. Table 1 footnote excludes seedlings."
    )
    south, ss = topic(
        "South", "revision", "The registry corrects the count to 37 trees after storm damage."
    )
    add(r.store, "private", "The private registry edit mentions persimmon99 and 101 trees.")
    assert {d.document_id for d in ns.documents} & {d.document_id for d in ss.documents}
    question = "What does the registry report about trees, seedlings, storm damage and the census?"
    session = chat.client.post("/api/v1/chat/sessions").json()
    res = chat.client.post(
        f"/api/v1/chat/sessions/{session['session_id']}/messages",
        headers={"Idempotency-Key": "multi"},
        json={"project_ids": [north.project_id, south.project_id], "question": question},
    )
    assert res.status_code == 202, res.text
    r.process_one(JobKind.chat)
    result = chat.client.get("/api/v1/chat/messages/" + res.json()["message_id"]).json()
    assert result["job"]["chat_outcome"] == "completed", result.get("user_message")
    expected = {
        (project.version_id, leaf.leaf_id, leaf.content_digest)
        for project, snapshot, phrase in [
            (north, ns, "excludes seedlings"),
            (south, ss, "storm damage"),
        ]
        for leaf in snapshot.leaves
        if phrase in leaf.text
    }
    assert {key[0] for key in expected} == {north.version_id, south.version_id}

    def check(record):
        assert "persimmon99" not in json.dumps(record)
        actual = {
            (cit["saved_project"]["version_id"], cit["source_leaf_id"], cit["content_digest"])
            for cit in record["citations"]
        }
        assert expected <= actual

    check(result)

    # External grading must catch omissions even with all the original claim links.
    def missing_actions(record):
        return [
            action
            for action in ("excludes seedlings", "storm damage")
            if action not in record["answer_text"]
        ]

    assert not missing_actions(result), result["answer_text"]
    omitted = {**result, "answer_text": result["answer_text"].replace("excludes seedlings", "")}
    check(omitted)
    assert missing_actions(omitted) == ["excludes seedlings"]

    reverse = chat.client.post("/api/v1/chat/sessions").json()
    again = chat.client.post(
        f"/api/v1/chat/sessions/{reverse['session_id']}/messages",
        headers={"Idempotency-Key": "reversed"},
        json={"project_ids": [south.project_id, north.project_id], "question": question},
    )
    assert again.status_code == 202, again.text
    r.process_one(JobKind.chat)
    other = chat.client.get("/api/v1/chat/messages/" + again.json()["message_id"]).json()
    check(other)
    assert other["citations"] == result["citations"]
    assert other["answer_text"] == result["answer_text"]
    assert [x["project_id"] for x in other["project_searches"]] == [
        south.project_id,
        north.project_id,
    ]
    with pytest.raises(AssertionError):
        check(
            {
                **result,
                "citations": [
                    x
                    for x in result["citations"]
                    if x["saved_project"]["version_id"] != north.version_id
                ],
            }
        )
    with pytest.raises(AssertionError):
        check({**result, "answer_text": result["answer_text"] + " persimmon99"})

    # Include only the working edition of Trial alongside the saved North topic.
    # These are separate sources. No other version can enter the answer.
    pointer = r.knowledge_bodies.read_active_pointer()
    choices = [
        {
            "project_id": chat.project.project_id,
            "version_id": chat.project.version_id,
            "working_pointer_digest": pointer.pointer_digest,
        },
        {"project_id": north.project_id, "version_id": north.version_id},
    ]
    mixed = _submit_selection(
        chat,
        session["session_id"],
        "with-edits",
        choices,
        question="What does the registry say about persimmon99, trees and seedlings?",
    )
    assert mixed.status_code == 202, mixed.text
    r.process_one(JobKind.chat)
    msg = chat.client.get("/api/v1/chat/messages/" + mixed.json()["message_id"]).json()
    assert msg["job"]["chat_outcome"] == "completed", msg.get("user_message")
    assert "persimmon99" in msg["answer_text"] and "seedlings" in msg["answer_text"]
    assert "storm damage" not in msg["answer_text"]
    assert {item["saved_project"]["project_id"] for item in msg["citations"]} == {
        north.project_id,
        chat.project.project_id,
    }
    assert all(item["current"] for item in msg["citations"])


def _submit_selection(chat, session, key, choices, **extra):
    return chat.client.post(
        f"/api/v1/chat/sessions/{session}/messages",
        headers={"Idempotency-Key": key},
        json={"question": QUESTION, "selection": {"version": 2, "topics": choices}, **extra},
    )


def test_selection_replay_precedes_new_versions_and_edit_checks(chat):
    c, r = chat.client, chat.runtime
    project = chat.project
    choice = {"project_id": project.project_id, "version_id": project.version_id}
    pointer = r.knowledge_bodies.read_active_pointer()
    edited = {**choice, "working_pointer_digest": pointer.pointer_digest}
    session = c.post("/api/v1/chat/sessions").json()["session_id"]

    def submit(key, *choices, **kwargs):
        return _submit_selection(chat, session, key, list(choices), **kwargs)

    for invalid in ([], [choice, choice], [choice, edited]):
        assert submit("invalid", *invalid).status_code == 422
    assert submit("mixed", choice, project_ids=[project.project_id]).status_code == 422
    assert (
        submit("stale", {**choice, "version_id": "knowledge-body-version:" + "1" * 32}).status_code
        == 409
    )
    assert (
        submit("stale", {**edited, "working_pointer_digest": "sha256:" + "1" * 64}).status_code
        == 409
    )
    assert not r.database.list_jobs(kind=JobKind.chat)
    admitted = submit("one", edited)
    assert admitted.status_code == 202, admitted.text
    msg = admitted.json()
    db = RagiDatabase(r.application_root)
    binding = db.chat_source_binding(msg["message_id"])
    assert binding.working.project_id == project.project_id
    assert binding.working.generation_id == r.store.active_snapshot().generation.generation_id
    assert db.get_message(msg["message_id"]).project_scope == binding.scope
    assert db.chat_execution_policy(msg["message_id"]) is not None
    r.active_topic_paused.set()
    assert submit("one", edited).json()["message_id"] == msg["message_id"]
    assert submit("one", choice).status_code == 409
    new = c.post("/api/v1/chat/sessions").json()["session_id"]
    assert _submit_selection(chat, new, "two", [edited]).status_code == 409
    assert _submit_selection(chat, new, "saved", [choice]).status_code == 202
    assert len(db.list_jobs(kind=JobKind.chat)) == 2


def test_selection_binding_is_atomic(chat, monkeypatch):
    r = chat.runtime
    choice = {"project_id": chat.project.project_id, "version_id": chat.project.version_id}
    session = chat.client.post("/api/v1/chat/sessions").json()["session_id"]

    def fault(*args, **kwargs):
        raise ValueError("injected failure during policy binding")

    monkeypatch.setattr(r, "_chat_policy", fault)
    result = _submit_selection(chat, session, "atomic", [choice])
    assert result.status_code == 422
    assert result.json()["code"] == "injected failure during policy binding"
    with r.database.connect() as db:
        for table in ("chat_source_bindings", "chat_messages", "chat_execution_policies"):
            assert not db.execute(f"SELECT 1 FROM {table}").fetchone()
    assert r.database.get_session(session).selected_project_ids is None


def test_selection_versions_are_pinned_and_retries_do_not_reselect(chat):
    from super_rag.ragi.knowledge_body import (
        KnowledgeBodyLineage,
        build_active_body_closure,
        make_knowledge_body_manifest,
        new_body_id,
        new_body_instance_id,
        new_body_version_id,
    )

    r = chat.runtime
    c = chat.client
    project = chat.project

    def save_version(body_id, day):
        manifest = make_knowledge_body_manifest(
            body_id=body_id,
            version_id=new_body_version_id(),
            source_working_instance_id=new_body_instance_id(),
            display_name="Another topic",
            created_at=f"2026-11-{day}T00:00:00Z",
            lineage=KnowledgeBodyLineage(),
            closure=build_active_body_closure(r.store.root),
            corpus_generation_id=project.corpus_generation_id,
            wiki_generation_id=None,
            question_graph_generation_id=None,
            document_count=1,
        )
        package = r.knowledge_bodies.publish_package(
            source_body_root=r.store.root, manifest=manifest
        )
        r.database.project_knowledge_body_package(
            package_path=package, manifest=manifest, projected_at=manifest.created_at
        )
        return {"project_id": manifest.body_id, "version_id": manifest.version_id}

    other = save_version(new_body_id(), 10)
    # Use a genuinely different corpus for the private edition.
    from tests.unit import test_super_rag_document_library as fixtures

    edit = r.store.inbox / "unpublished.pdf"
    edit.write_bytes(fixtures.SOURCE.read_bytes() + b"\n% edited copy\n")
    app = DocumentLibraryApplication(
        r.store, reconstructor=fixtures._FixtureReconstructor(run_scoped=True)
    )
    assert app.process_document(edit, run_id="fixture:new-draft").ingested_count == 1
    pointer = r.knowledge_bodies.read_active_pointer()
    edited = {
        "project_id": project.project_id,
        "version_id": project.version_id,
        "working_pointer_digest": pointer.pointer_digest,
    }
    sid = c.post("/api/v1/chat/sessions").json()["session_id"]
    choices = [other, edited]
    response = _submit_selection(chat, sid, "mixed", choices)
    assert response.status_code == 202, response.text
    msg = response.json()
    binding = r.database.chat_source_binding(msg["message_id"])
    assert binding.scope.projects[0].version_id == other["version_id"]
    assert binding.scope.projects[1].version_id != project.version_id
    assert len(r.knowledge_bodies.discover_package_manifests()) == 2
    saved = save_version(other["project_id"], 11)
    retry = _submit_selection(chat, sid, "mixed", choices[::-1])
    assert retry.status_code == 202 and retry.json()["project_scope"] == msg["project_scope"]
    assert _submit_selection(chat, sid, "mixed", [saved, edited]).status_code == 409
    fresh = c.post("/api/v1/chat/sessions").json()["session_id"]
    assert _submit_selection(chat, fresh, "stale", choices).status_code == 409
    assert (
        _submit_selection(
            chat, fresh, "two", [saved, {**edited, "project_id": new_body_id()}]
        ).status_code
        == 422
    )
    assert (
        _submit_selection(
            chat,
            fresh,
            "dup-edit",
            [edited, {**saved, "working_pointer_digest": pointer.pointer_digest}],
        ).status_code
        == 422
    )
    assert r.database.latest_saved_projects((project.project_id,))[0] == project
    binding.working.verify(r.knowledge_bodies, r.store, paused=False)
    # The immutable generation is still readable from a fresh store after restart.
    from super_rag.library.store import DocumentLibraryStore

    assert (
        DocumentLibraryStore(r.store.root).load_snapshot(binding.working.generation_id)
        == r.store.active_snapshot()
    )
    r.active_topic_paused.set()
    job = r.process_one(JobKind.chat)
    assert job.error_code == "chat_source_unavailable" and not job.retryable
    assert r.database.get_message(msg["message_id"]).answer_text is None


def test_source_binding_rejects_tampering_and_replaced_working_generation(chat, monkeypatch):
    from super_rag.ragi.chat_sources import SelectionChangedError

    c, r = chat.client, chat.runtime
    project = chat.project
    pointer = r.knowledge_bodies.read_active_pointer()
    choice = {
        "project_id": project.project_id,
        "version_id": project.version_id,
        "working_pointer_digest": pointer.pointer_digest,
    }
    session = c.post("/api/v1/chat/sessions").json()["session_id"]
    msg = _submit_selection(chat, session, "bound", [choice]).json()
    binding = r.database.chat_source_binding(msg["message_id"])
    metadata = r.store.active_generation_metadata()
    from dataclasses import replace

    monkeypatch.setattr(
        r.store,
        "active_generation_metadata",
        lambda: replace(metadata, snapshot_digest="sha256:" + "0" * 64),
    )
    with pytest.raises(SelectionChangedError, match="working_generation_changed"):
        binding.working.verify(r.knowledge_bodies, r.store, paused=False)
    with r.database.connect() as db:
        db.execute(
            "UPDATE chat_source_bindings SET record_json = '{}' WHERE message_id=?",
            (msg["message_id"],),
        )
    with pytest.raises(ValueError, match="chat_source_binding_changed"):
        r.database.chat_source_binding(msg["message_id"])


def test_edit_change_before_release_cannot_publish(chat, monkeypatch):
    from super_rag.ragi import saved_project_search
    from tests.unit import test_super_rag_document_library as fixtures

    c, r = chat.client, chat.runtime
    original = saved_project_search.answer_saved_projects

    def change_after_review(*args, **kwargs):
        answer = original(*args, **kwargs)
        assert answer.outcome.answer_text
        doc = r.store.inbox / "later.pdf"
        doc.write_bytes(fixtures.SOURCE.read_bytes() + b"\n% another revision\n")
        app = DocumentLibraryApplication(
            r.store, reconstructor=fixtures._FixtureReconstructor(run_scoped=True)
        )
        assert app.process_document(doc, run_id="fixture:after-review").ingested_count == 1
        return answer

    monkeypatch.setattr(saved_project_search, "answer_saved_projects", change_after_review)
    sid = c.post("/api/v1/chat/sessions").json()["session_id"]
    choice = {
        "project_id": chat.project.project_id,
        "version_id": chat.project.version_id,
        "working_pointer_digest": r.knowledge_bodies.read_active_pointer().pointer_digest,
    }
    response = _submit_selection(chat, sid, "before-release", [choice])
    assert response.status_code == 202, response.text
    job = r.process_one(JobKind.chat)
    assert job.error_code == "chat_source_unavailable" and not job.retryable
    record = r.database.get_message(response.json()["message_id"])
    assert not record.citations and not record.answer_text


@pytest.mark.parametrize("delta", [False, True])
def test_frozen_candidate_and_saved_authority(chat, monkeypatch, delta):
    from super_rag.ragi import saved_project_search

    c, r = chat.client, chat.runtime
    original = saved_project_search.answer_saved_projects
    project = chat.project
    path = r.knowledge_bodies._package_path(project.project_id, project.version_id)

    if delta:
        from super_rag.ragi.knowledge_body import (
            KnowledgeBodyLineage,
            KnowledgeBodyRootScheme,
            build_active_body_closure,
            make_incremental_knowledge_body_manifest,
            make_knowledge_body_manifest,
            new_body_id,
            new_body_instance_id,
            new_body_version_id,
        )

        closure = build_active_body_closure(
            r.store.root, root_scheme=KnowledgeBodyRootScheme.merkle_treap_v2
        )
        r.knowledge_bodies._seed_merkle_inventory(closure)
        parent = make_knowledge_body_manifest(
            body_id=new_body_id(),
            version_id=new_body_version_id(),
            source_working_instance_id=new_body_instance_id(),
            display_name="Incremental",
            created_at="2026-12-11T12:01:00Z",
            lineage=KnowledgeBodyLineage(),
            closure=closure,
            corpus_generation_id=project.corpus_generation_id,
            wiki_generation_id=None,
            question_graph_generation_id=None,
            document_count=1,
        )
        path = r.knowledge_bodies.publish_package(
            source_body_root=r.store.root, manifest=parent, authenticated_closure=closure
        )
        r.database.project_knowledge_body_package(
            package_path=path, manifest=parent, projected_at=parent.created_at
        )
        child = make_incremental_knowledge_body_manifest(
            body_id=parent.body_id,
            version_id=new_body_version_id(),
            source_working_instance_id=new_body_instance_id(),
            display_name="Incremental",
            created_at="2026-12-11T12:03:00Z",
            lineage=KnowledgeBodyLineage(parent_version_id=parent.version_id),
            parent_manifest_digest=parent.digest,
            component_roots=parent.component_roots,
            body_root_digest=parent.body_root_digest,
            files=(),
            removed_paths=(),
            total_bytes=parent.total_bytes,
            corpus_generation_id=project.corpus_generation_id,
            wiki_generation_id=None,
            question_graph_generation_id=None,
            document_count=1,
        )
        package = r.knowledge_bodies.publish_package(
            source_body_root=r.store.root,
            manifest=child,
            authenticated_stored_files=(),
            authenticated_parent_manifest=parent,
        )
        r.database.project_knowledge_body_package(
            package_path=package, manifest=child, projected_at=child.created_at
        )
        project = r.database.latest_saved_projects((parent.body_id,))[0]
        assert project.version_id == child.version_id
        prepare_saved_project_index(r.knowledge_bodies, project, r.saved_search_profile)

    def withdraw_after_review(*args, **kwargs):
        assert kwargs["single_chat"]
        answer = original(*args, **kwargs)
        assert answer.outcome.answer_text
        path.rename(path.with_name("withdrawn"))
        return answer

    monkeypatch.setattr(saved_project_search, "answer_saved_projects", withdraw_after_review)
    sid = c.post("/api/v1/chat/sessions").json()["session_id"]
    choice = {"project_id": project.project_id, "version_id": project.version_id}
    r.single_chat_enabled = False
    assert _submit_selection(chat, sid, "disabled", [choice]).status_code == 422
    r.single_chat_enabled = True
    response = _submit_selection(chat, sid, "withdraw", [choice])
    assert response.status_code == 202, response.text
    r.single_chat_enabled = False
    job = r.process_one(JobKind.chat)
    assert job.error_code == "chat_source_unavailable" and not job.retryable
    record = r.database.get_message(response.json()["message_id"])
    assert not record.citations and not record.answer_text


def test_second_query_timeout_preserves_partial_status(chat, monkeypatch):
    from contextlib import ExitStack

    from super_rag.ragi import saved_project_search as search
    from super_rag.ragi.contracts import ChatProjectScope

    r = chat.runtime
    original = search._ProjectIndex.search

    def timed(self, query, **kwargs):
        if query == RELATED:
            raise search.ProjectSearchBudgetError
        return original(self, query, **kwargs)

    monkeypatch.setattr(search._ProjectIndex, "search", timed)
    with ExitStack() as resources:
        reader = search.SavedProjectSearch(
            r.knowledge_bodies,
            ChatProjectScope(projects=(chat.project,), explicit_selection=True),
            profile=r.saved_search_profile,
            top_k=15,
            budget=RequestBudget(),
            cancellation=executor.CancellationToken(),
            resources=resources,
            single_chat=True,
        )
        assert reader._search(chat.project, (QUESTION, RELATED), frozenset(), corrective=False)
        assert reader.statuses(set(), set())[0].outcome.value == "budget_exhausted"


@pytest.mark.parametrize("first,second", [("S", "W"), ("E", "S")])
def test_candidate_verified_repeat(chat, first, second):
    a = chat(first)
    assert a["message"]["wiki_admission_status"] == "accepted", a["message"]["processing_notes"]
    assert a["message"]["graph_publication_status"] == "published"
    b = chat(second)
    assert b["message"]["exact_memory_shortcut_used"]
    assert b["message"]["full_corpus_search_avoided"]
    # The exact path still performs the deterministic extractive audit. It never
    # calls a generative writer. Only the immutable answer can be released.
    assert not b["local"]
    assert b["message"]["exact_memory_audit"]["passed"]
    assert not any(item["search_count"] for item in b["message"]["project_searches"])
    assert b["message"]["answer_text"] == a["message"]["answer_text"]
    assert b["message"]["citations"] == a["message"]["citations"]
    thorough = chat(second, eff="thorough")
    assert not thorough["message"]["exact_memory_shortcut_used"]
    assert thorough["writer"] and "fresh_retrieval" in thorough["message"]["candidate_lanes_ran"]
    isolated = chat(first, profile=FRESH)
    assert not isolated["message"]["wiki_lane_used"] and isolated["writer"]
    assert isolated["message"]["wiki_admission_status"] is None


def test_related_history_and_readonly_probes(chat):
    from super_rag.ragi.chat_memory import ChatMemory
    from super_rag.ragi.saved_project_search import saved_chat_generation

    seed = chat("S")
    r = chat.runtime
    binding = r.database.chat_source_binding(seed["message"]["message_id"])
    memory = ChatMemory(r.application_root, saved_chat_generation(binding.execution_scope))
    generation = memory.wiki.active_generation_id()
    graph = memory.graph.active_snapshot()
    readonly = evaluation_lane_profile(
        answer_memory_enabled=True,
        graph_routing_enabled=True,
        fresh_retrieval_enabled=True,
        exact_memory_shortcut_enabled=False,
    )
    probe = chat("E", RELATED, profile=readonly)
    msg = probe["message"]
    assert not msg["exact_memory_shortcut_used"]
    assert "fresh_retrieval" in msg["candidate_lanes_ran"]
    assert set(msg["evidence_ids"]) & set(seed["message"]["evidence_ids"])
    assert set(msg["evidence_ids"]) - set(seed["message"]["evidence_ids"])
    assert msg["wiki_contribution"]["routed_surviving_evidence_ids"] or msg["wiki_lane_used"]
    assert memory.wiki.active_generation_id() == generation
    assert memory.graph.active_snapshot() == graph
    assert not chat("W", profile=readonly)["message"]["exact_memory_shortcut_used"]


@pytest.mark.parametrize("effect", ["wiki", "graph"])
def test_candidate_history_recovers_after_effect_before_receipt(chat, monkeypatch, effect):
    from super_rag.ragi.chat_memory import ChatMemory
    from super_rag.ragi.saved_project_search import saved_chat_generation

    r = chat.runtime
    method = "publish_" + effect
    original = getattr(ChatMemory, method)

    def interrupted(*args):
        original(*args)
        raise OSError("crash between publication and acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(ChatMemory, method, interrupted)
        msg = chat("S")["message"]
    assert msg["wiki_admission_status"] == ("pending" if effect == "wiki" else "accepted")
    assert msg["graph_publication_status"] == "pending"
    binding = r.database.chat_source_binding(msg["message_id"])
    memory = ChatMemory(r.application_root, saved_chat_generation(binding.execution_scope))
    generation = memory.wiki.active_generation_id()
    graph = memory.graph.active_snapshot()
    r.recover_chat_memory()
    r.recover_chat_memory()
    finished = r.database.get_message(msg["message_id"])
    assert (
        finished.answer_text == msg["answer_text"] and finished.wiki_admission_status == "accepted"
    )
    assert finished.graph_publication_status == "published"
    assert generation == memory.wiki.active_generation_id()
    if effect == "graph":
        assert graph == memory.graph.active_snapshot()
    assert chat("W")["message"]["exact_memory_shortcut_used"]


def test_candidate_corrupt_history_is_not_evidence(chat):
    from super_rag.ragi.chat_memory import ChatMemory
    from super_rag.ragi.saved_project_search import saved_chat_generation

    msg = chat("S")["message"]
    r = chat.runtime
    binding = r.database.chat_source_binding(msg["message_id"])
    memory = ChatMemory(r.application_root, saved_chat_generation(binding.execution_scope))
    memory.wiki.revision_path(msg["wiki_revision_id"]).write_bytes(b"{}")
    later = chat("E")["message"]
    assert not later["wiki_lane_used"] and "fresh_retrieval" in later["candidate_lanes_ran"]
    assert any("history was unavailable" in note for note in later["processing_notes"])


def test_operator_direction_must_not_reuse(chat):
    first = chat("S", "What is the synthetic source entry > 42?")
    assert first["message"]["wiki_admission_status"] == "accepted"
    other = chat("E", "What is the synthetic source entry < 42?")["message"]
    assert "fresh_retrieval" in other["candidate_lanes_ran"]
    assert not other["exact_memory_shortcut_used"]


@pytest.mark.parametrize("pending", [True, False])
def test_deleted_seed_never_reaches_later_questions(chat, monkeypatch, pending):
    from super_rag.ragi.chat_memory import ChatMemory

    r = chat.runtime
    with monkeypatch.context() as patch:
        if pending:

            def stop(*args):
                raise OSError("no publication")

            patch.setattr(ChatMemory, "publish_wiki", stop)
        msg = chat("S")["message"]
    r.database.delete_session(msg["session_id"], deleted_at=msg["created_at"])
    r.recover_chat_memory()
    if pending:
        assert r.database.get_message(msg["message_id"]).wiki_admission_status == "withdrawn"
    next_run = chat("W")["message"]
    assert not next_run["exact_memory_shortcut_used"]
    assert not next_run["wiki_contribution"]["routed_surviving_evidence_ids"]
    assert chat("S")["message"]["exact_memory_shortcut_used"]


def test_citation_excerpt_tampering_is_withheld(chat):
    import json

    r = chat.runtime
    msg = chat("S")["message"]
    with r.database.connect() as db:
        original = r.database.get_message(msg["message_id"]).model_dump(mode="json")
        original["citations"][0]["excerpt"] = "injected prose"
        db.execute(
            "UPDATE chat_messages SET record_json=? WHERE message_id=?",
            (json.dumps(original), msg["message_id"]),
        )
    sid = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
    result = _submit_selection(
        chat,
        sid,
        "repeat",
        [{"project_id": chat.project.project_id, "version_id": chat.project.version_id}],
        evidence_lane_profile_id=PRODUCTION.profile_id,
    )
    assert result.status_code == 202
    job = r.process_one(JobKind.chat)
    later = r.database.get_message(result.json()["message_id"])
    assert "injected prose" not in later.model_dump_json()
    assert job.error_code == "chat_source_unavailable" or (
        "fresh_retrieval" in later.candidate_lanes_ran and not later.exact_memory_shortcut_used
    )


@pytest.mark.parametrize("landed", [True, False])
def test_graph_recovery_after_successor(chat, monkeypatch, landed):
    from super_rag.ragi.chat_memory import ChatMemory

    r = chat.runtime
    original = ChatMemory.publish_graph
    with monkeypatch.context() as patch:

        def interrupted(*args):
            if landed:
                original(*args)
            raise OSError("interrupted")

        patch.setattr(ChatMemory, "publish_graph", interrupted)
        first = chat("S")["message"]
    later = chat("W", eff="thorough")["message"]
    assert later["graph_publication_status"] == "published"
    r.recover_chat_memory()
    record = r.database.get_message(first["message_id"])
    assert record.graph_publication_status == ("published" if landed else "stale_predecessor")
    assert record.question_graph_generation_id != later["question_graph_generation_id"]


def test_withdrawn_source_at_chat_commit_cannot_seed_an_answer(chat, monkeypatch):
    seed = chat("S")["message"]
    r = chat.runtime
    sid = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
    result = _submit_selection(
        chat, sid, "withdraw-at-commit",
        [{"project_id": chat.project.project_id, "version_id": chat.project.version_id}],
        evidence_lane_profile_id=PRODUCTION.profile_id,
    )
    assert result.status_code == 202
    finalize = r.database.finalize_chat
    withdrawn = []

    def withdraw(job, message, **kwargs):
        if message.exact_memory_shortcut_used:
            r.database.delete_session(seed["session_id"], deleted_at=seed["created_at"])
            withdrawn.append(seed["session_id"])
        return finalize(job, message, **kwargs)

    monkeypatch.setattr(r.database, "finalize_chat", withdraw)
    job = r.process_one(JobKind.chat)
    assert withdrawn == [seed["session_id"]]
    assert job.error_code == "chat_source_unavailable"
    later = r.database.get_message(result.json()["message_id"])
    assert not later.answer_text and not later.citations
    assert not r.database.get_reviewed_answer_claims(later.message_id)


@pytest.mark.parametrize("lost_receipt", [True, False])
def test_wiki_recovery_preserves_a_newer_answer_for_the_same_entry(chat, monkeypatch, lost_receipt):
    from super_rag.ragi.chat_memory import ChatMemory
    from super_rag.ragi.saved_project_search import saved_chat_generation

    r = chat.runtime
    publish = ChatMemory.publish_wiki

    def interrupted(*args):
        raise OSError("interrupted before receipt")

    def after_publish(*args):
        publish(*args)
        raise OSError("lost acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(ChatMemory, "publish_wiki", interrupted)
        first = chat("S")["message"]
    assert first["wiki_admission_status"] == "pending"
    with monkeypatch.context() as patch:
        if lost_receipt:
            patch.setattr(ChatMemory, "publish_wiki", after_publish)
        later = chat("S", eff="thorough")["message"]
    binding = r.database.chat_source_binding(first["message_id"])
    memory = ChatMemory(r.application_root, saved_chat_generation(binding.execution_scope))
    active = memory.wiki.active_generation_id()
    revisions = memory.wiki.load_manifest(active).entry_revision_ids.values()
    assert len(revisions) == 1
    assert memory.wiki.load_revision(next(iter(revisions))).originating_request_id == later["request_id"]
    r.recover_chat_memory()
    r.recover_chat_memory()
    assert memory.wiki.active_generation_id() == active
    old = r.database.get_message(first["message_id"])
    assert old.graph_publication_status == "stale_predecessor"
    assert old.wiki_admission_status == "stale_predecessor"
    assert r.database.get_message(later["message_id"]).wiki_revision_id in revisions
    assert chat("S")["message"]["exact_memory_shortcut_used"]


def test_withdrawn_conversation_stops_before_resolution(chat, monkeypatch):
    seed = chat("S")["message"]
    r = chat.runtime
    path = r.knowledge_bodies._package_path(chat.project.project_id, chat.project.version_id)
    choice = {"project_id": chat.project.project_id, "version_id": chat.project.version_id}
    result = _submit_selection(
        chat, seed["session_id"], "followup", [choice], question="What else?"
    )
    assert result.status_code == 202
    assert r.database.get_conversation_context_binding(
        result.json()["message_id"]
    ).predecessor_message_ids
    path.rename(path.with_name("removed"))
    monkeypatch.setattr(r, "_resolve_chat_context", lambda **kw: pytest.fail("disclosed history"))
    assert r.process_one(JobKind.chat).error_code == "chat_source_unavailable"


def test_corrupt_wiki_index_falls_back_to_permitted_search(chat):
    from super_rag.ragi.chat_memory import ChatMemory
    from super_rag.ragi.saved_project_search import saved_chat_generation

    msg = chat("S")["message"]
    r = chat.runtime
    binding = r.database.chat_source_binding(msg["message_id"])
    memory = ChatMemory(r.application_root, saved_chat_generation(binding.execution_scope))
    manifest = memory.wiki.load_manifest(msg["wiki_generation_id"])
    path = memory.wiki._generation_path(manifest.generation_id) / next(iter(manifest.file_digests))
    path.write_bytes(b"invalid index")
    later = chat("E")["message"]
    assert later["candidate_lanes_ran"] == ["fresh_retrieval"]
    assert "history was unavailable" in later["processing_notes"][0]


def test_mutable_chat_text_cannot_change_exact_identity(chat):
    r = chat.runtime
    first = chat("S", "What is the synthetic source entry > 42?")["message"]
    assert first["wiki_admission_status"] == "accepted"
    opposite = "What is the synthetic source entry < 42?"
    with r.database.connect() as db:
        db.execute(
            "UPDATE chat_messages SET record_json=json_set(record_json,'$.question',?) WHERE message_id=?",
            (opposite, first["message_id"]),
        )
    assert not chat("E", opposite)["message"]["exact_memory_shortcut_used"]


def test_observation_distinguishes_exact_from_fresh_without_text(chat):
    import json

    db = chat.runtime.database
    for mode, expected in (("S", "no_eligible_history"), ("E", "exact")):
        msg = chat(mode)["message"]
        with db.connect() as conn:
            row = conn.execute(
                "SELECT record_json FROM chat_observations WHERE message_id=?", (msg["message_id"],)
            ).fetchone()
        assert QUESTION not in row[0] and msg["answer_text"] not in row[0]
        obs = json.loads(row[0])
        assert obs["reuse"] == expected and obs["terminal"] == "completed"
        assert bool(obs["search_calls"]) == (mode == "S")
        assert set(obs["prior_cited"] if mode == "E" else obs["new_cited"]) == set(
            msg["evidence_ids"]
        )


def test_candidate_selected_wiki_links_one_original_answer(chat):
    first = chat("S")["message"]
    repeat = chat("E")["message"]
    c = chat.client
    for msg in (first, repeat):
        assert msg["reviewed_claims_available"]
        detail = c.get("/api/v1/wiki/selected-answers/" + msg["message_id"])
        assert detail.status_code == 200, detail.text
        assert detail.json()["claims"]
        assert {
            item["evidence_id"] for item in detail.json()["sources"] if item["available"]
        } == set(msg["evidence_ids"])
    graph = c.get("/api/v1/wiki/selected-graph", params={"project_ids": [chat.project.project_id]})
    assert graph.status_code == 200, graph.text
    assert [
        item["message_id"]
        for item in graph.json()["graph"]["nodes"]
        if item["node_type"] == "answer"
    ] == [first["message_id"]]


def test_partial_checkpoint_rebinds_only_authenticated_passages(chat, monkeypatch):
    from contextlib import ExitStack
    from dataclasses import replace
    from types import SimpleNamespace

    from super_rag.library.application_profiles import (
        SELECTED_LEARNED_HYBRID_APPLICATION_PROFILE_ID,
        application_runtime_profile_by_id,
        integrated_profile_for_application,
    )
    from super_rag.ragi import saved_project_search as search
    from super_rag.ragi.chat_continuation import continuation_identity, resume
    from super_rag.retrieval.answer_detail import AnswerDetailPreference
    from super_rag.retrieval.contracts import (
        AnswerRequirement,
        CitationDecision,
        QuestionRequirementPlan,
        RequirementKind,
        TerminalOutcomeKind,
        text_digest,
    )
    from super_rag.semantic.profiles import semantic_pipeline_profile_by_id

    app = application_runtime_profile_by_id(SELECTED_LEARNED_HYBRID_APPLICATION_PROFILE_ID)
    profiles = SimpleNamespace(
        semantic_pipeline_profile=semantic_pipeline_profile_by_id(app.semantic_pipeline_profile_id),
        integrated_profile=integrated_profile_for_application(app),
        application_runtime_profile_id=app.profile_id,
        application_runtime_profile_digest=app.profile_digest,
    )
    plan = QuestionRequirementPlan(
        plan_id="plan:partial-selected",
        query_digest=text_digest(QUESTION),
        answer_shape="Identify the source entry.",
        requirements=[
            AnswerRequirement(
                requirement_id="requirement:source",
                kind=RequirementKind.requested_item,
                query_anchor="source",
                requested_value="Source entry",
                slot=1,
                citation_decision=CitationDecision.required,
            )
        ],
        planner_version="fixture.v1",
        proposal_version="fixture.v1",
        answer_contract_version="fixture.v1",
        answer_contract_digest=text_digest("contract"),
        answer_contract_review_digest=text_digest("review"),
    )
    r = chat.runtime
    sid = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
    admitted = _submit_selection(
        chat,
        sid,
        "partial",
        [{"project_id": chat.project.project_id, "version_id": chat.project.version_id}],
        evidence_lane_profile_id=PRODUCTION.profile_id,
    ).json()
    binding = r.database.chat_source_binding(admitted["message_id"])
    original = search.answer_saved_projects
    with ExitStack() as resources:
        reader = search.SavedProjectSearch(
            r.knowledge_bodies,
            binding.execution_scope,
            profile=r.saved_search_profile,
            top_k=15,
            budget=RequestBudget(),
            cancellation=executor.CancellationToken(),
            resources=resources,
            single_chat=True,
        )
        identity = continuation_identity(
            profiles, reader, QUESTION, AnswerDetailPreference.standard, PRODUCTION.profile_id, plan
        )
        assert identity

        def partial(*args, **kwargs):
            answer = original(*args, **kwargs)
            return replace(
                answer,
                outcome=answer.outcome.model_copy(
                    update={
                        "kind": TerminalOutcomeKind.partial_answer,
                        "user_message": "A qualification remains unresolved.",
                    }
                ),
                plan=plan,
                identity=identity,
                release_checkpoint_digest=text_digest("checked partial"),
                memory_publication=None,
                reviewed_claims=None,
            )

        monkeypatch.setattr(search, "answer_saved_projects", partial)
        job = r.process_one(JobKind.chat)
        assert job.chat_outcome == TerminalOutcomeKind.partial_answer
        db = RagiDatabase(r.application_root)
        msg = db.get_message(admitted["message_id"])
        assert msg.partial_continuation_checkpoint_id and not msg.wiki_revision_id
        selected, reasons = resume(db, reader, identity)
        assert (
            not reasons
            and selected
            and selected.checkpoint_id == msg.partial_continuation_checkpoint_id
        )
        assert set(reader.history_states) == set(msg.evidence_ids)
        assert msg.answer_text not in selected.model_dump_json()
        changed = identity.model_copy(update={"answer_contract_digest": text_digest("other")})
        assert resume(db, reader, changed)[0] is None
        db.delete_session(sid, deleted_at=msg.created_at)
        assert resume(db, reader, identity)[0] is None


def test_concurrent_topic_and_summary_catalogue_writes(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from super_rag.library import store

    destination = tmp_path / "catalogue.json"
    ready = threading.Barrier(2, timeout=4)
    original = store.os.replace

    def simultaneous(path, target):
        if target == destination:
            ready.wait()
        original(path, target)

    monkeypatch.setattr(store.os, "replace", simultaneous)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(store._atomic_write, destination, b"{}") for _ in range(2)]
        for result in results:
            result.result()
    assert destination.read_bytes() == b"{}"
    assert list(tmp_path.iterdir()) == [destination]



def test_audited_repeat_keeps_the_verified_evidence_limits(chat, monkeypatch):
    from super_rag.ragi import chat_memory
    from super_rag.wiki.contracts import wiki_revision_id_for_revision

    original_admit = chat_memory.admit_verified_answer
    caveat = "The figures describe the survey sample only."

    def with_limitation(**kwargs):
        bundle = original_admit(**kwargs)
        revision = bundle.revision.model_copy(update={"limitations": [caveat]})
        identity = wiki_revision_id_for_revision(revision)
        return bundle.model_copy(update={
            "revision": revision.model_copy(update={"revision_id": identity}),
            "decision": bundle.decision.model_copy(update={"revision_id": identity}),
        })

    # Model a qualification recorded at the boundary where a checked answer
    # is archived. Preserve the real storage, lookup, graph and source audits.
    with monkeypatch.context() as setup:
        setup.setattr(chat_memory, "admit_verified_answer", with_limitation)
        seed = chat("S")["message"]
    assert seed["wiki_admission_status"] == "accepted"
    repeated = chat("W")["message"]
    assert repeated["exact_memory_shortcut_used"] and repeated["exact_memory_audit"]["passed"]
    assert repeated["citations"] == seed["citations"]
    assert repeated["answer_text"] == seed["answer_text"]
    assert list(repeated["evidence_limitations"]) == [caveat]
    assert caveat in repeated["limitations"]
    assert caveat not in chat("S", eff="thorough")["message"]["evidence_limitations"]
