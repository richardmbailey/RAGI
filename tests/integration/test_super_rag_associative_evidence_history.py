"""Exercise both Chat selections and history with invented text and a transport double."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from super_rag.ragi.contracts import JobKind
from super_rag.ragi.database import RagiDatabase
from super_rag.retrieval.associative_evidence.policy import study_scope_digest
from super_rag.retrieval.associative_evidence.prompts import ADVICE
from super_rag.retrieval.contracts import canonical_digest
from super_rag.runtime.profiles import ChatStudyOptions
from super_rag.semantic.codex_cli import CodexCliSemanticProvider
from super_rag.semantic.providers import (
    SemanticProviderReadiness,
    SemanticProviderResponse,
    SemanticProviderUsage,
)
from tests.fixtures.controlled import sol_profile, study_permit
from tests.integration.test_super_rag_passage_chat import ENTRY, recorded_reader
from tests.integration.test_super_rag_single_chat import PRODUCTION, QUESTION
from tests.integration.test_super_rag_single_chat import chat as chat


@pytest.fixture
def tmp_path():
    with TemporaryDirectory(prefix="ragi-assoc-") as d:
        yield Path(d).resolve()


@pytest.fixture
def playback(chat, monkeypatch):
    profile = sol_profile()
    runtime = chat.runtime
    calls = recorded_reader(monkeypatch, runtime, profile, writer="approved-claims.v5")
    selection = canonical_digest(dict(projects=[chat.project.model_dump(mode="json")]))
    auth = study_permit("invented", "history")
    runtime.services.application.semantic_disclosure_authority = auth.model_copy(
        update={
            "authority_digest": study_scope_digest(
                runtime.application_root, QUESTION, selection, auth.session_nonce_digest
            )
        }
    )
    runtime.chat_study_options = ChatStudyOptions(associative_mode="fixed")
    state = dict(calls=calls, advice="normal")
    send = CodexCliSemanticProvider.invoke

    def ready(provider):
        provider._identity = provider.identity.model_copy(
            update={"client_digest": "sha256:" + "c" * 64, "client_revision": "test"}
        )
        return SemanticProviderReadiness(
            ready=True,
            execution_identity=provider.identity,
            observed_client_revision="test",
            observed_client_digest=provider.identity.client_digest,
        )

    def play(provider, *, binding, prompt, **kwargs):
        assert binding.reasoning_effort == "high"
        if binding.task_contract_version.startswith("answer-verification-"):
            return state["verify"](provider, binding, prompt, **kwargs)
        if not binding.task_contract_version.startswith("associative-evidence-"):
            if "review" in binding.task_kind.value:
                assert ADVICE not in prompt and "Invented hypothesis" not in prompt
            if state.get("partial") and binding.task_kind.value == "follow-up":
                calls.append(("follow-up", prompt))
                return SemanticProviderResponse(
                    output_json=json.dumps(
                        dict(
                            action="stop",
                            query=None,
                            requirement_ids=[],
                            queries=[],
                            reasons=["No further source."],
                        )
                    ),
                    usage=SemanticProviderUsage(input_tokens=450, output_tokens=80),
                )
            response = send(provider, binding=binding, prompt=prompt, **kwargs)
            if state.get("revise") and binding.task_kind.value == "answer-draft":
                edited = state["revise"](json.loads(response.output_json), prompt)
                return SemanticProviderResponse(
                    output_json=json.dumps(edited), usage=response.usage
                )
            if state.get("partial") and binding.task_kind.value == "answer-draft":
                payload = json.loads(response.output_json)
                payload["limitations"] = ["The entry has no date."]
                return SemanticProviderResponse(
                    output_json=json.dumps(payload), usage=response.usage
                )
            if state.get("partial") and binding.task_kind.value == "factual-review":
                payload = json.loads(response.output_json)
                partial = payload["usefulness_review"]
                partial.update(
                    action="publish_partial",
                    gap_classification="corpus_absent",
                    limitation_findings=[
                        dict(
                            limitation_index=0,
                            kind="material_gap",
                            requirement_aliases=["R1"],
                            claim_aliases=["C1"],
                            reason="No date is given.",
                        )
                    ],
                    missing_requirement_aliases=["R1"],
                    reasons=["The entry does not establish the date."],
                )
                partial["requirement_findings"][0].update(
                    decision="partly_fulfilled",
                    reasons=["The name is supported but a date is missing."],
                )
                return SemanticProviderResponse(
                    output_json=json.dumps(payload), usage=response.usage
                )
            return response
        calls.append(("read", prompt))
        label = re.search(r"(P\d+) in D\d+,[^\n]*Synthetic source entry", prompt)
        assert label
        reply = dict(
            associations=[
                dict(
                    theme="Invented hypothesis",
                    description="The entry might be associated with a later date.",
                    passages=["P999" if state["advice"] == "stale" else label[1]],
                    requirements=["R1"],
                    strength=0.96,
                    relevance=0.75,
                    confidence=0.22,
                    explicit=False,
                    support="No date is established.",
                )
            ],
            leads=[
                dict(
                    requirement="R1",
                    passages=[label[1]],
                    query=wording,
                    gap="Check the date in the synthetic source entry.",
                    challenge=True,
                )
                for wording in state.get("queries", ())
            ],
        )
        if state["advice"] == "empty":
            reply["associations"] = []
        if state["advice"] == "malformed":
            reply = {"incorrect": True}
        if state["advice"] == "changed":
            runtime.chat_study_options = ChatStudyOptions(associative_mode="search")
        return SemanticProviderResponse(
            output_json=json.dumps(reply),
            usage=state.get("usage", SemanticProviderUsage(input_tokens=450, output_tokens=80)),
        )

    monkeypatch.setattr(CodexCliSemanticProvider, "invoke", play)
    monkeypatch.setattr(CodexCliSemanticProvider, "preflight", ready)
    from super_rag.retrieval.associative_evidence.transport import _active

    def double_only():
        assert CodexCliSemanticProvider.invoke is play

    token = _active.set(double_only)
    try:
        yield state
    finally:
        _active.reset(token)


@pytest.mark.parametrize("mode", ["normal", "empty", "stale", "malformed"])
def test_advice_is_optional_and_does_not_enter_the_reviewer(chat, playback, mode):
    playback["advice"] = mode
    answer = chat("W")["message"]
    assert answer["answer_text"].startswith(ENTRY)
    all_calls = playback["calls"]
    assert len([k for k, _ in all_calls if k == "read"]) == 1
    calls = dict(all_calls)
    assert ("Invented hypothesis" in calls["claim-extraction"]) == (mode == "normal")
    assert ("Invented hypothesis" in calls["answer-draft"]) == (mode == "normal")
    assert ENTRY in calls["factual-review"] and ADVICE not in calls["factual-review"]
    no_memory(chat, answer)


def no_memory(chat, *messages):
    db = RagiDatabase(chat.runtime.application_root)
    with db.connect() as connection:
        for message in messages:
            mid = message["message_id"]
            assert not message["exact_memory_shortcut_used"]
            assert not message["wiki_admission_status"] and not message["graph_publication_status"]
            for table in ("chat_memory_publications", "reviewed_answer_claims"):
                assert not connection.execute(
                    f"SELECT 1 FROM {table} WHERE message_id=?", (mid,)
                ).fetchall()
            assert not db.get_session_answer_memory(mid)
            chat.runtime.recover_chat_memory(mid)
            with pytest.raises(ValueError, match="no reusable"):
                chat.runtime._publish_chat_memory(mid)


def submit(chat, key, *, session=None, **extra):
    client = chat.client
    session = session or client.post("/api/v1/chat/sessions").json()["session_id"]
    return client.post(
        f"/api/v1/chat/sessions/{session}/messages",
        json=dict(
            question=extra.pop("question", QUESTION),
            effort="standard",
            project_ids=[chat.project.project_id],
            evidence_lane_profile_id=PRODUCTION.profile_id,
            **extra,
        ),
        headers={"Idempotency-Key": key},
    )


def test_verified_answer_requires_a_fresh_graph_and_cannot_seed_ordinary_memory(chat, playback):
    calls = playback["calls"]
    a = chat("W")["message"]
    assert a["answer_text"].startswith(ENTRY) and "read" in dict(calls)
    calls.clear()
    b = chat("S")["message"]
    assert "read" in dict(calls) and a["session_id"] != b["session_id"]
    assert a["answer_text"] == b["answer_text"] and a["citations"] == b["citations"]
    no_memory(chat, a, b)
    chat.runtime.chat_study_options = ChatStudyOptions()
    calls.clear()
    fresh = chat("W")["message"]
    assert "factual-review" in dict(calls) and "read" not in dict(calls)
    assert not fresh["exact_memory_shortcut_used"] and fresh["wiki_admission_status"] == "accepted"
    calls.clear()
    assert chat("S")["message"]["exact_memory_shortcut_used"] and not calls
    chat.runtime.chat_study_options = ChatStudyOptions(associative_mode="fixed")
    c = chat("S", eff="thorough")["message"]
    assert "read" in dict(calls)
    no_memory(chat, c)


def test_disabling_the_graph_must_also_exclude_its_answer_from_follow_up_context(chat, playback):
    original = chat("S")["message"]
    chat.runtime.chat_study_options = ChatStudyOptions()
    session = original["session_id"]
    response = submit(chat, "normal-question", session=session)
    assert response.status_code == 202, response.text
    mid = response.json()["message_id"]
    db = chat.runtime.database
    context = db.get_conversation_context_binding(mid)
    assert context and original["message_id"] not in context.predecessor_message_ids
    playback["calls"].clear()
    job = chat.runtime.process_one(JobKind.chat)
    assert job.chat_outcome == "completed" and "question-plan" in dict(playback["calls"])


def test_cancelling_at_publication_and_replaying_cannot_create_memory(chat, playback, monkeypatch):
    runtime = chat.runtime
    prepare = runtime.prepare_durable_chat_publication
    attempts = []

    def cancel(job, publication):
        attempts.append(job.job_id)
        assert publication.message.answer_text
        runtime.database.record_cancellation_requested(job.job_id, occurred_at=job.updated_at)
        return prepare(job, publication)

    monkeypatch.setattr(runtime, "prepare_durable_chat_publication", cancel)
    response = submit(chat, "at-publication")
    result = runtime.process_one(JobKind.chat)
    assert result.chat_outcome == "cancelled" and attempts == [result.job_id]
    refused = runtime.database.get_message(response.json()["message_id"])
    assert not refused.answer_text
    assert (
        submit(chat, "at-publication", session=refused.session_id).json()["message_id"]
        == refused.message_id
    )
    assert runtime.process_one(JobKind.chat) is None
    no_memory(chat, refused.model_dump())


def test_answer_expansion_cannot_carry_an_experimental_answer_to_ordinary_chat(chat, playback):
    answer = chat("S")["message"]
    chat.runtime.chat_study_options = ChatStudyOptions()
    response = submit(
        chat,
        "expansion",
        session=answer["session_id"],
        answer_detail="expanded",
        expand_from_message_id=answer["message_id"],
    )
    assert response.status_code in {400, 409, 422}, response.text
    from super_rag.retrieval.answer_detail import AnswerDetailPreference

    with pytest.raises(ValueError, match="fresh question"):
        chat.runtime.submit_question(
            answer["session_id"],
            QUESTION,
            idempotency_key="direct-expansion",
            answer_detail=AnswerDetailPreference.expanded,
            expand_from_message_id=answer["message_id"],
            project_ids=(chat.project.project_id,),
            project_selection_enabled=True,
        )
    no_memory(chat, answer)


@pytest.mark.parametrize("change", ["payload", "rule", "scope", "recovered", "shortcut"])
def test_recheck_at_publication_before_durable_writes(chat, playback, monkeypatch, change):
    from super_rag.ragi.chat_sources import SelectionChangedError
    from super_rag.retrieval.associative_evidence import policy

    runtime = chat.runtime
    final = runtime.database.finalize_chat
    publish = runtime._finalize_saved_chat
    seen = []

    def intercept(job, message, **kw):
        if change == "payload" and message.answer_text:
            with pytest.raises(SelectionChangedError):
                final(job, message, **dict(kw, memory_payload="unexpected memory"))
            seen.append("blocked")
        return final(job, message, **kw)

    def test_publication(job, pub, **kw):
        if change != "payload":
            with monkeypatch.context() as fault:
                other = kw
                altered = pub
                if change == "rule":
                    fault.setattr(policy, "contract_digest", lambda: "changed")
                if change == "scope":
                    fault.setattr(runtime, "chat_study_options", ChatStudyOptions())
                if change == "recovered":
                    other = dict(kw, event_type="repaired_from_receipt")
                if change == "shortcut":
                    altered = pub.model_copy(
                        update={
                            "message": pub.message.model_copy(
                                update={"exact_memory_shortcut_used": True}
                            )
                        }
                    )
                with pytest.raises(SelectionChangedError):
                    publish(job, altered, **other)
                seen.append("blocked")
        return publish(job, pub, **kw)

    monkeypatch.setattr(runtime, "_finalize_saved_chat", test_publication)
    monkeypatch.setattr(runtime.database, "finalize_chat", intercept)
    checked = chat("S")["message"]
    assert seen == ["blocked"] and checked["answer_text"]
    no_memory(chat, checked)


def test_different_mode_before_return_stops_further_use(chat, playback):
    playback["advice"] = "changed"
    response = submit(chat, "new-mode")
    assert response.status_code == 202
    runtime = chat.runtime
    runtime.process_one(JobKind.chat)
    item = runtime.database.get_message(response.json()["message_id"])
    assert not item.answer_text
    assert [k for k, _ in playback["calls"]][-1:] == ["read"]
    no_memory(chat, item.model_dump())


def test_reject_replay_on_other_question_before_sending_anything(chat, playback):
    response = submit(chat, "new-input", question="Who succeeded the original author?")
    assert response.status_code == 422
    assert not playback["calls"]


def test_removing_review_receipt_or_rebinding_source_cannot_publish(chat, playback, monkeypatch):
    from super_rag.retrieval.associative_evidence.session import Session

    original = Session.verify
    failures = []

    def check(self, answer, aliases):
        records = self.reviews
        self.reviews = {}
        with pytest.raises(ValueError, match="ordinary review"):
            original(self, answer, aliases)
        self.reviews = records
        with pytest.raises(ValueError, match="ordinary review"):
            original(self, answer, dict.fromkeys(aliases, "other"))
        failures.append("blocked")
        return original(self, answer, aliases)

    monkeypatch.setattr(Session, "verify", check)
    answer = chat("W")["message"]
    assert answer["answer_text"] and failures
    no_memory(chat, answer)


def test_reserve_keeps_the_ordinary_writer_and_all_its_source_text(chat, playback, monkeypatch):
    from super_rag.semantic.runtime import SemanticRuntime

    check = SemanticRuntime.optional_work_decision
    skipped = []

    def limited(self, *args, **kwargs):
        decision = check(self, *args, **kwargs)
        if getattr(kwargs.get("invocation"), "associative_evidence_task", None):
            skipped.append("protected")
            return decision.model_copy(update={"admitted": False})
        return decision

    monkeypatch.setattr(SemanticRuntime, "optional_work_decision", limited)
    answer = chat("W")["message"]
    assert skipped == ["protected"] and "read" not in dict(playback["calls"])
    assert ENTRY in dict(playback["calls"])["answer-draft"] and answer["answer_text"]
    no_memory(chat, answer)


@pytest.mark.parametrize(
    "usage",
    [
        SemanticProviderUsage(),
        SemanticProviderUsage(input_tokens=10000000, output_tokens=1),
        SemanticProviderUsage(input_tokens=1, output_tokens=1, usage_is_estimated=True),
    ],
)
def test_malformed_optional_message_with_uncertain_or_excess_usage_cannot_resume(
    chat, playback, usage
):
    playback.update(advice="malformed", usage=usage)
    response = submit(chat, "usage")
    assert response.status_code == 202
    chat.runtime.process_one(JobKind.chat)
    message = chat.runtime.database.get_message(response.json()["message_id"])
    assert not message.answer_text and [k for k, _ in playback["calls"]][-1:] == ["read"]
    no_memory(chat, message.model_dump())


def test_malformed_reply_is_charged_once_before_ordinary_answering(chat, playback, monkeypatch):
    from super_rag.semantic.runtime import SemanticRuntime

    playback.update(advice="malformed")
    recorded = []
    book = SemanticRuntime._record_success

    def inspect(self, usage, **kwargs):
        done = book(self, usage, **kwargs)
        recorded.append((usage.input_tokens, usage.output_tokens))
        return done

    monkeypatch.setattr(SemanticRuntime, "_record_success", inspect)
    chat("S")
    assert recorded.count((450, 80)) == 1


def test_absent_observer_stops_before_any_call(chat, playback):
    from super_rag.retrieval.associative_evidence.transport import _active

    token = _active.set(None)
    try:
        response = submit(chat, "no-observer")
        assert response.status_code == 202
        chat.runtime.process_one(JobKind.chat)
        assert not playback["calls"]
        message = chat.runtime.database.get_message(response.json()["message_id"])
        assert not message.answer_text
    finally:
        _active.reset(token)


def test_decline_reading_with_one_failure_left(chat, playback, monkeypatch):
    from super_rag.semantic.runtime import SemanticRuntime

    monkeypatch.setattr(
        SemanticRuntime,
        "failed_attempt_count",
        property(lambda r: r.budget.maximum_failed_attempts - 1),
    )
    response = chat("S")["message"]
    assert response["answer_text"] and "read" not in dict(playback["calls"])
    no_memory(chat, response)


def test_selected_rows_can_arrive_in_another_order_without_changing_the_writer(
    chat, playback, monkeypatch
):
    from super_rag.retrieval.associative_evidence.session import Session

    fit = Session.fit
    checked = []

    def reverse(self, requirements, originals, selected, pack):
        assert len(selected) >= 2
        fit(self, requirements, originals, tuple(reversed(selected)), pack)
        checked.append(tuple(self.aliases.values()))
        assert checked[-1] == pack.evidence_aliases

    monkeypatch.setattr(Session, "fit", reverse)
    assert chat("W")["message"]["answer_text"] and checked


def test_final_ordinary_partial_warning_survives_graph_and_publication_checks(
    chat, playback, monkeypatch
):
    from super_rag.runtime.executor import DeterministicRequestRunner

    original = DeterministicRequestRunner._terminal_rag

    def with_fallback(self, *args, **kwargs):
        if kwargs.get("semantic_answer") is not None:
            kwargs["provider_diagnostics"] = dict(
                kwargs["provider_diagnostics"],
                evidence_size_failure={"previous_assessment_reused": True},
            )
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DeterministicRequestRunner, "_terminal_rag", with_fallback)
    response = submit(chat, "partial")
    assert response.status_code == 202
    chat.runtime.process_one(JobKind.chat)
    item = chat.runtime.database.get_message(response.json()["message_id"])
    assert item.job.chat_outcome == "partial_answer" and item.answer_text
    assert any("assessed" in note for note in item.processing_notes)
    no_memory(chat, item.model_dump())


def test_experimental_selection_keeps_the_ordinary_fresh_union_without_history(
    chat, playback, monkeypatch
):
    from super_rag.wiki.memory import _LaneUnionProvider

    snapshots = []
    initial = _LaneUnionProvider.retrieve

    def observe(self, *args, **kwargs):
        snapshots.append(
            (
                self.fresh_enabled,
                bool(self.continuation_states),
                bool(self.answer_memory.states),
                bool(self.graph_states),
                len(self.fresh_providers),
            )
        )
        return initial(self, *args, **kwargs)

    monkeypatch.setattr(_LaneUnionProvider, "retrieve", observe)
    message = chat("W")["message"]
    assert snapshots == [(True, False, False, False, 1)]
    no_memory(chat, message)


@pytest.mark.parametrize(
    ("wording", "sent"),
    [
        ("synthetic entry date corrections", True),
        ("synthetic source entry", False),
        ("synthetic entry; run command", False),
    ],
)
def test_search_enabled_challenge_on_covered_need_passes_through_chat(
    chat, playback, monkeypatch, wording, sent
):
    from super_rag.ragi.saved_project_search import SavedProjectSearch
    from super_rag.retrieval.associative_evidence import session

    chat.runtime.chat_study_options = ChatStudyOptions(associative_mode="search")
    playback["queries"] = [wording]
    audit = []
    dispatched = []
    monkeypatch.setattr(session, "observe", lambda stage, data: audit.append((stage, data)))
    search = SavedProjectSearch._search

    def record(provider, project, queries, *args, **kwargs):
        dispatched.append(tuple(queries))
        return search(provider, project, queries, *args, **kwargs)

    monkeypatch.setattr(SavedProjectSearch, "_search", record)
    answer = chat("W")["message"]
    assert answer["answer_text"].startswith(ENTRY)
    assert sum(wording in items for items in dispatched[1:]) == int(sent)
    assert [d for stage, d in audit if stage == "reading" and d["for_search"]]
    assert any(
        stage == "search"
        and row["query"] == wording
        and row["status"] == ("returned" if sent else "declined")
        for stage, row in audit
    )
    assert any(stage == "stop" for stage, _ in audit)
    reads = [p for kind, p in playback["calls"] if kind == "read"]
    assert 1 <= len(reads) <= 3
    assert "synthetic source entry" in reads[0].partition("Already searched ")[2].splitlines()[0]
    no_memory(chat, answer)


@pytest.mark.parametrize("end", ["cancel", "authority", "source"])
def test_search_cannot_reuse_a_lead_after_an_access_or_source_change(
    chat, playback, monkeypatch, end
):
    from dataclasses import replace

    from super_rag.ragi.saved_project_search import SavedProjectSearch
    from super_rag.retrieval.associative_evidence import session

    chat.runtime.chat_study_options = ChatStudyOptions(associative_mode="search")
    playback["queries"] = ["synthetic entry date corrections"]
    calls = []
    old = session.Session.plan_discovery
    search = SavedProjectSearch._search

    def record(provider, project, queries, *args, **kwargs):
        calls.append(tuple(queries))
        return search(provider, project, queries, *args, **kwargs)

    monkeypatch.setattr(SavedProjectSearch, "_search", record)

    def invalidate(self, *args, **kwargs):
        if end == "source":
            source = self.resolve
            self.resolve = lambda k: replace(source(k), text="A different record.")
        result = old(self, *args, **kwargs)
        if end == "cancel":
            self.cancellation.set()
        elif end == "authority":
            self.active = lambda: (_ for _ in ()).throw(ValueError("revoked"))
        return result

    monkeypatch.setattr(session.Session, "plan_discovery", invalidate)
    mid = submit(chat, "guard-" + end).json()["message_id"]
    chat.runtime.process_one(JobKind.chat)
    result = chat.client.get(f"/api/v1/chat/messages/{mid}").json()
    assert result["job"]["chat_outcome"] == (
        "cancelled" if end == "cancel" else "processing_limited"
    )
    assert not result["answer_text"]
    assert len(calls) == 1 and not any(
        kind in {"claim-extraction", "answer-draft", "factual-review"}
        for kind, _ in playback["calls"]
    )
    assert ("read" in dict(playback["calls"])) == (end != "source")
    no_memory(chat, result)


@pytest.mark.parametrize("error", [TimeoutError, OSError, ValueError])
def test_failed_search_cannot_count_as_an_empty_success(chat, playback, monkeypatch, error):
    from super_rag.ragi.saved_project_search import _ProjectIndex
    from super_rag.retrieval.associative_evidence import session

    chat.runtime.chat_study_options = ChatStudyOptions(associative_mode="search")
    wording = "synthetic entry date corrections"
    playback["queries"] = [wording]
    observed = []
    lookup = _ProjectIndex.search

    def fail(index, query, **kwargs):
        if query == wording:
            observed.append(len(playback["calls"]))
            raise error("unavailable")
        return lookup(index, query, **kwargs)

    seen = []
    monkeypatch.setattr(session, "observe", lambda step, d: seen.append((step, d)))
    monkeypatch.setattr(_ProjectIndex, "search", fail)
    mid = submit(chat, "failed-search").json()["message_id"]
    chat.runtime.process_one(JobKind.chat)
    result = chat.client.get(f"/api/v1/chat/messages/{mid}").json()
    assert observed == [len(playback["calls"])]
    assert not result["answer_text"] and not result["answer_presentation"]
    assert any(d["status"] == "failed" for s, d in seen if s == "search")
    no_memory(chat, result)


def test_partial_answer_keeps_typed_shortfalls_but_refuses_changed_messages(
    chat, playback, monkeypatch
):
    from super_rag.ragi.associative_evidence import Display
    from super_rag.ragi.chat_sources import SelectionChangedError

    chat.runtime.chat_study_options = ChatStudyOptions(associative_mode="search")
    playback["partial"] = True
    check = Display.review
    tried = []

    def check_shortfall(self, message, gaps, notes):
        assert message.answer_shortfalls
        first = message.answer_shortfalls[0]
        assert first.schema_version == "ragi-api.v1"
        for shortfalls in (
            (),
            (first.model_copy(update={"message": "unreviewed claim"}),),
            (first.model_copy(update={"schema_version": "unrecognised"}),),
        ):
            with pytest.raises(SelectionChangedError, match="graph_answer_changed"):
                check(
                    self, message.model_copy(update={"answer_shortfalls": shortfalls}), gaps, notes
                )
            tried.append(True)
        return check(self, message, gaps, notes)

    monkeypatch.setattr(Display, "review", check_shortfall)
    response = submit(chat, "named-gap")
    assert response.status_code == 202
    chat.runtime.process_one(JobKind.chat)
    item = chat.runtime.database.get_message(response.json()["message_id"])
    assert len(tried) == 3
    assert item.job.chat_outcome == "partial_answer" and item.answer_text
    assert item.answer_shortfalls[0].message in item.evidence_limitations
    no_memory(chat, item.model_dump())


def test_vector_alignment_requires_the_same_generation_and_unambiguous_leaf(monkeypatch):
    import numpy as np

    from super_rag.ragi import associative_evidence as api
    from super_rag.ragi.chat_sources import SelectionChangedError
    from super_rag.retrieval.associative_evidence import dispatch

    # Inspect the index adapter without creating a service reader.
    monkeypatch.setattr(dispatch, "pin_reader", lambda runtime: "test")
    def adapter(*args, verification):
        assert verification is False
        return args[-3:]

    monkeypatch.setattr(api.study, "Session", adapter)
    assignments = ("a",), ("b", "c"), ("d",), ("d",), ("e",)
    rows = SimpleNamespace(
        generation_id="current",
        rows=[
            SimpleNamespace(source_leaf_ids=leaves, row_index=i)
            for i, leaves in enumerate(assignments)
        ],
    )
    project = SimpleNamespace(project_id="test", corpus_generation_id="current")
    matrix = SimpleNamespace(
        row_map=rows, matrix=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [0.9, 0.1]])
    )
    index = SimpleNamespace(
        project=project,
        files=None,
        hybrid_provider=SimpleNamespace(learned_dense_runtime=SimpleNamespace(index=matrix)),
    )
    opened = SimpleNamespace(
        _indexes={"test": index},
        _projects=(project,),
        generation=SimpleNamespace(generation_id="current"),
        citations={k: SimpleNamespace(source_leaf_id=k) for k in "abcde"},
    )
    request = SimpleNamespace(
        user_query="Question",
        generation=opened.generation,
        request_id="one",
        cancellation=SimpleNamespace(event=None),
    )
    resolve, lookup, active = api.connect(
        opened, request, SimpleNamespace(runtime=None), lambda: None, "search"
    )
    active()
    with pytest.raises(SelectionChangedError, match="outside_selection"):
        resolve("unknown")

    def match(key):
        return lookup(SimpleNamespace(topic="test", key=key))

    assert match("a") == [1.0, 0.0] and match("e") == [0.9, 0.1]
    assert all(match(leaf) is None for leaf in "bcd")
    rows.generation_id = "different"
    with pytest.raises(SelectionChangedError, match="index_changed"):
        match("a")
    opened._projects = ()
    with pytest.raises(SelectionChangedError, match="topic_changed"):
        active()
    opened.generation = None
    with pytest.raises(SelectionChangedError, match="scope_changed"):
        active()


def test_nested_service_scope_rechecks_both_and_restores_parent_on_failure():
    from super_rag.semantic.generation_guard import generation_guard, guard_generation

    calls = []

    def parent():
        calls.append("parent")
        raise ValueError("expired")

    assert generation_guard() is None
    with guard_generation(parent):
        with (
            pytest.raises(ValueError, match="expired"),
            guard_generation(lambda: calls.append("child")),
        ):
            generation_guard()()
        assert generation_guard() is parent
    assert calls == ["child", "parent"] and generation_guard() is None


def test_source_checks_cover_occurrences_and_anchors_before_graph_reading(
    chat, playback, monkeypatch
):
    from super_rag.retrieval.associative_evidence.policy import exact_digest
    from super_rag.retrieval.associative_evidence.session import Session

    fit = Session.fit
    checked = []

    def before_read(self, requirements, originals, selected, pack):
        first, *others = selected
        assert len(first.source_text) > 3

        def attempt(row=first, **changes):
            fit(self, requirements, originals, (row, *others), pack.model_copy(update=changes))

        with pytest.raises(ValueError, match="writer input"):
            attempt(question_digest=exact_digest("unrelated"))
        for field in ("citation_label", "document_id", "generation_id"):
            with pytest.raises(ValueError, match="occurrence"):
                attempt(first.model_copy(update={field: "unexpected"}))
        text = first.source_text[1:]
        shortened = first.model_copy(
            update={"source_text": text, "source_digest": exact_digest(text)}
        )
        interval = SimpleNamespace(
            start=1,
            end=len(first.source_text),
            evidence_alias=first.evidence_alias,
            source_digest=first.source_digest,
            retained_digest=first.source_digest,
        )
        with pytest.raises(ValueError, match="excerpt mapping"):
            attempt(shortened, size_adjustment=SimpleNamespace(excerpts=(interval, interval)))
        with pytest.raises(ValueError, match="wrong source interval"):
            attempt(shortened, size_adjustment=SimpleNamespace(excerpts=(interval,)))
        interval.retained_digest = shortened.source_digest
        interval.start = 0
        with pytest.raises(ValueError, match="does not match"):
            attempt(shortened, size_adjustment=SimpleNamespace(excerpts=(interval,)))
        assert not self.readings and not self.packs
        checked.append(True)
        return fit(self, requirements, originals, selected, pack)

    monkeypatch.setattr(Session, "fit", before_read)
    assert chat("W")["message"]["answer_text"] and checked


def test_published_binding_cannot_change_at_the_last_step(chat, playback, monkeypatch):
    from super_rag.ragi.associative_evidence import Display
    from super_rag.ragi.chat_sources import SelectionChangedError

    review = Display.review
    calls = []

    def confirm(self, message, gaps, search_notes):
        original = message.answer_presentation
        altered = original.model_copy(
            update={"plain_text": original.plain_text + " Additional words."}
        )
        with pytest.raises(SelectionChangedError, match="numbering_changed"):
            review(
                self,
                message.model_copy(update={"answer_presentation": altered}),
                gaps,
                search_notes,
            )
        calls.append(True)
        return review(self, message, gaps, search_notes)

    monkeypatch.setattr(Display, "review", confirm)
    assert chat("S")["message"]["answer_text"] and calls


@pytest.mark.parametrize(
    "status",
    [
        "timeout",
        "processing_limited",
        "insufficient_evidence",
        "security_blocked",
        "provider_unavailable",
        "cancelled",
        "no_evidence_lane_enabled",
        "clarification_required",
    ],
)
def test_failure_messages_are_host_owned_and_never_accept_extra_claims(status):
    from super_rag.ragi.associative_evidence import check_withheld
    from super_rag.ragi.chat_sources import SelectionChangedError
    from super_rag.retrieval.associative_evidence.policy import withheld_notice
    from super_rag.retrieval.contracts import TerminalOutcomeKind

    base = SimpleNamespace(
        job=SimpleNamespace(chat_outcome=TerminalOutcomeKind(status)),
        answer_text=None,
        answer_presentation=None,
        user_message=withheld_notice(TerminalOutcomeKind(status)),
        limitations=(),
        evidence_limitations=(),
        processing_notes=(),
        answer_shortfalls=(),
        answer_detail_resolution_reason=None,
        guidance_notes=(),
    )
    check_withheld(base)
    base.processing_notes = ("A proposed answer.",)
    with pytest.raises(SelectionChangedError, match="withdrawal_changed"):
        check_withheld(base)
    base.job.chat_outcome = TerminalOutcomeKind.completed
    with pytest.raises(SelectionChangedError, match="missing_answer"):
        check_withheld(base)


@pytest.mark.parametrize(
    "mode,broken", [("activation", False), ("activation", True), ("search", False)]
)
def test_activation_is_inspectable_optional_and_excluded_from_review_and_memory(
    chat, playback, monkeypatch, mode, broken
):
    from super_rag.retrieval.associative_evidence import session

    records = []

    def observe(stage, data):
        records.append((stage, data))

    def invalid(*args, **kwargs):
        raise ArithmeticError("Unstable priorities")

    monkeypatch.setattr(session, "observe", observe)
    if broken:
        monkeypatch.setattr(session, "propagate", invalid)
    chat.runtime.chat_study_options = ChatStudyOptions(associative_mode=mode)
    answer = chat("W")["message"]
    assert answer["answer_text"].startswith(ENTRY)
    rounds = [d for s, d in records if s == "reading"]
    assert rounds
    if mode == "activation" and not broken:
        for item in rounds:
            steps = item["activation"]
            assert 1 < len(steps) <= 97 and steps[0]["Q"] > 0
            assert all(abs(sum(t.values()) - 1.0) < 1e-12 for t in steps)
    else:
        assert all("activation" not in item for item in rounds)
    assert (
        any(s == "skip" and d.get("reason") == "activation unavailable" for s, d in records)
        == broken
    )
    calls = dict(playback["calls"])
    assert ADVICE in calls["claim-extraction"]
    assert ADVICE in calls["answer-draft"]
    assert ENTRY in calls["factual-review"] and ADVICE not in calls["factual-review"]
    no_memory(chat, answer)
