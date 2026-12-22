"""Local model selection preserves the ordinary workflow and records its identity."""

import json
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from super_rag.library.provider import RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE
from super_rag.ragi.reasoning_settings import (
    ReasoningSelection,
    bind_reasoning_profile,
    load_selection,
    save_selection,
)
from super_rag.semantic.contracts import SemanticProviderKind, SemanticTaskKind
from super_rag.semantic.profiles import CODEX_SEMANTIC_PROFILE_V62, semantic_task_registrations


def fake_ollama(url, payload, timeout):
    if url.endswith("/api/tags"):
        return {"models": [{"name": "example:8b", "digest": "a" * 64, "size": 1234}]}
    if url.endswith("/api/show"):
        return {
            "capabilities": ["completion"],
            "model_info": {
                "general.parameter_count": 8_000_000_000,
                "llama.context_length": 131072,
            },
        }
    if url.endswith("/api/generate"):
        return {
            "response": '{"count":3,"source":"S1"}',
            "done": True,
            "prompt_eval_count": 50,
            "eval_count": 12,
        }
    raise AssertionError(url)


@pytest.fixture
def model_transports(monkeypatch):
    from super_rag.ragi import reasoning_settings
    from super_rag.semantic import ollama

    monkeypatch.setattr(ollama, "_request_json", fake_ollama)
    monkeypatch.setattr(reasoning_settings, "_request_json", fake_ollama)


def application_client(tmp_path, monkeypatch, *, saved=None, login=lambda: None):
    from fastapi.testclient import TestClient

    from super_rag.library.reader_factory import build_reader_assembly
    from super_rag.ragi.api import create_app
    from super_rag.retrieval.answer_pipeline import ReaderVariant
    from super_rag.semantic.codex_cli import CodexCliSemanticProvider
    from super_rag.semantic.providers import SemanticProviderReadiness

    monkeypatch.setattr(
        CodexCliSemanticProvider,
        "preflight",
        lambda self: SemanticProviderReadiness(ready=True, execution_identity=self.identity),
    )
    # Never look at the developer's own login when using the fake binary admission.
    monkeypatch.setattr("super_rag.semantic.codex_cli.codex_login_failure", lambda binary: login())
    if saved:
        save_selection(tmp_path, saved)
    reader = build_reader_assembly(
        reader_variant=ReaderVariant.claim_plan,
        semantic_profile_id=CODEX_SEMANTIC_PROFILE_V62.profile_id,
        defer_preflight=True,
        writer_input_policy="approved-claims.v5",
    )
    reader = replace(
        reader,
        application_runtime_profile_id="ragi-application-v0.42",
        application_runtime_profile_digest="sha256:" + "b" * 64,
    )
    app = create_app(
        tmp_path,
        reader_assembly=reader,
        reasoning_settings_enabled=True,
        run_workers=False,
        retrieval_profile=RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
    )
    client = TestClient(app)
    token = client.get("/api/v1/browser-session").json()["csrf_token"]
    client.headers.update({"Origin": "http://testserver", "X-CSRF-Token": token})
    return client


def local_selection(**updates):
    return ReasoningSelection(
        provider="ollama", model="example:8b", model_digest="sha256:" + "a" * 64, **updates
    )


@pytest.mark.parametrize("problem", ["codex_sign_in_required", "codex_sign_in_unknown"])
def test_codex_sign_in_is_separate_from_client_and_model_access(tmp_path, monkeypatch, problem):
    state = [problem]
    client = application_client(tmp_path, monkeypatch, login=lambda: state[0])
    settings = "/api/v1/reasoning-model"
    active = client.get(settings).json()
    assert active["ready"] is False and active["failure_code"] == problem
    assert active["client_compatible"] is True
    assert active["model_access"] == "unverified"
    health = client.get("/api/v1/health").json()
    assert health["semantic_provider_ready"] is False
    assert health["semantic_provider_failure_code"] == problem
    assert health["semantic_effective_backend"] is None
    assert client.get("/api/v1/topics").status_code == 200
    denied = client.post(settings + "/check", json={"provider": "codex-cli"})
    assert denied.status_code == 409 and denied.json()["code"] == problem

    state[0] = None
    refreshed = client.get(settings).json()
    assert refreshed["ready"] is True and refreshed["failure_code"] is None
    assert refreshed["model_access"] == "unverified"
    assert refreshed["selection"] == active["selection"]
    assert client.get("/api/v1/health").json()["semantic_provider_ready"] is True
    checked = client.post(settings + "/check", json={"provider": "codex-cli"})
    assert checked.status_code == 200
    assert "signed in" in checked.json()["message"]
    state[0] = problem
    applied = client.put(settings, json={"check_id": checked.json()["check_id"]})
    assert applied.status_code == 409 and applied.json()["code"] == problem
    assert not (tmp_path / "state" / "reasoning-model.json").exists()


def test_sign_out_after_opening_blocks_new_question_and_allows_safe_replay(tmp_path, monkeypatch):
    state = [None]
    client = application_client(tmp_path, monkeypatch, login=lambda: state[0])
    assert client.get("/api/v1/reasoning-model").json()["ready"]
    init = client.post(
        "/api/v1/knowledge-bodies/initialize",
        json={"command": {"idempotency_key": "sign-in-test"}},
    )
    assert init.status_code == 200, init.text
    session = client.post("/api/v1/chat/sessions").json()["session_id"]
    url = f"/api/v1/chat/sessions/{session}/messages"
    body = {"question": "How does the design affect the interpretation?"}
    headers = {"Idempotency-Key": "same-question"}
    state[0] = "codex_sign_in_required"
    denied = client.post(url, headers=headers, json=body)
    assert denied.status_code == 409 and denied.json()["code"] == state[0]
    assert not client.get(url).json()["items"]
    state[0] = None
    admitted = client.post(url, headers=headers, json=body)
    assert admitted.status_code == 202, admitted.text
    state[0] = "codex_sign_in_required"
    replay = client.post(url, headers=headers, json=body)
    assert replay.status_code == 202
    assert replay.json()["message_id"] == admitted.json()["message_id"]
    conflict = client.post(url, headers=headers, json={"question": "A different question"})
    assert conflict.status_code == 409 and conflict.json()["code"] == "idempotency_conflict"


def test_selection_preserves_workflow_and_changes_recorded_identity():
    original = CODEX_SEMANTIC_PROFILE_V62
    selected = bind_reasoning_profile(original, local_selection())
    assert selected.enabled_tasks == original.enabled_tasks
    assert SemanticTaskKind.conversation_resolution in selected.enabled_tasks
    assert selected.answer_detail_policy_bundle == original.answer_detail_policy_bundle
    assert selected.compatible_retrieval_profile_ids == original.compatible_retrieval_profile_ids
    assert selected.execution_identity.provider == SemanticProviderKind.ollama
    assert selected.profile_digest != original.profile_digest
    assert selected.profile_id == original.profile_id  # identifies the workflow, not the provider
    before = semantic_task_registrations(original, writer_input_policy="approved-claims.v4")
    after = semantic_task_registrations(selected, writer_input_policy="approved-claims.v4")
    assert [r.binding.prompt_version for r in before] == [r.binding.prompt_version for r in after]


def test_model_changes_preserve_original_profile_and_provenance():
    first = bind_reasoning_profile(CODEX_SEMANTIC_PROFILE_V62, local_selection(context_tokens=8192))
    second = bind_reasoning_profile(
        CODEX_SEMANTIC_PROFILE_V62, local_selection(context_tokens=16384)
    )
    assert first.profile_digest != second.profile_digest
    assert CODEX_SEMANTIC_PROFILE_V62.execution_identity.provider == SemanticProviderKind.codex_cli


@pytest.mark.parametrize("model", [None, "gpt-6.2-sol"])
def test_codex_selection_uses_high_effort_for_every_task(model):
    original = CODEX_SEMANTIC_PROFILE_V62
    before = original.model_dump_json()
    selected = bind_reasoning_profile(original, ReasoningSelection(model=model))
    assert selected.execution_identity.requested_model_id == "gpt-6.2-sol"
    assert selected.execution_identity.reasoning_effort == "high"
    registrations = semantic_task_registrations(selected, writer_input_policy="approved-claims.v4")
    assert registrations
    assert {item.binding.reasoning_effort for item in registrations} == {"high"}
    assert selected.profile_digest != original.profile_digest
    assert original.model_dump_json() == before
    assert "task_reasoning_effort_override" not in original.model_dump()


def test_explicit_other_codex_model_preserves_workflow_efforts():
    original = CODEX_SEMANTIC_PROFILE_V62
    selected = bind_reasoning_profile(original, ReasoningSelection(model="gpt-5.6-sol"))
    assert selected.execution_identity.requested_model_id == "gpt-5.6-sol"
    assert semantic_task_registrations(selected) == semantic_task_registrations(original)


def test_ollama_selection_clears_codex_effort_override():
    codex = bind_reasoning_profile(CODEX_SEMANTIC_PROFILE_V62, ReasoningSelection())
    local = bind_reasoning_profile(codex, local_selection())
    assert local.task_reasoning_effort_override is None
    assert local.execution_identity.reasoning_effort is None


def test_selection_round_trip_and_corrupt_settings_do_not_fall_back(tmp_path: Path):
    assert load_selection(tmp_path) is None
    chosen = local_selection()
    save_selection(tmp_path, chosen)
    assert load_selection(tmp_path) == chosen
    (tmp_path / "state" / "reasoning-model.json").write_text("broken")
    with pytest.raises(ValueError, match="reasoning"):
        load_selection(tmp_path)


@pytest.mark.parametrize(
    "updates",
    [
        {"endpoint": "https://ollama.com"},
        {"endpoint": "http://192.168.1.2:11434"},
        {"endpoint": "http://127.0.0.1:11434/#redirect"},
        {"context_tokens": 100},
        {"model": "example:cloud"},
    ],
)
def test_invalid_or_remote_local_selection_is_rejected(updates):
    data = local_selection().model_dump()
    data.update(updates)
    with pytest.raises(ValueError):
        ReasoningSelection.model_validate(data)


def test_settings_switch_live_and_survive_restart_without_changing_search(
    tmp_path, monkeypatch, model_transports
):
    client = application_client(tmp_path, monkeypatch)
    application = client.app.state.runtime.services.application
    retrieval = application.retrieval_profile
    initial = client.get("/api/v1/reasoning-model").json()
    assert initial["selection"]["provider"] == "codex-cli"
    assert initial["selection"]["model"] == "gpt-6.2-sol"
    assert application.semantic_pipeline_profile.execution_identity.reasoning_effort == "high"
    checked = client.post("/api/v1/reasoning-model/check", json=local_selection().model_dump())
    assert checked.status_code == 200, checked.text
    applied = client.put("/api/v1/reasoning-model", json={"check_id": checked.json()["check_id"]})
    assert applied.status_code == 200, applied.text
    assert applied.json()["local_only"] is True
    assert application.retrieval_profile is retrieval
    assert (
        application.semantic_pipeline_profile.execution_identity.provider
        == SemanticProviderKind.ollama
    )
    assert (
        SemanticTaskKind.conversation_resolution
        in application.semantic_pipeline_profile.enabled_tasks
    )
    assert application.writer_input_policy == "approved-claims.v5"
    assert client.get("/api/v1/health").json()["semantic_requested_model_id"] == "example:8b"
    restarted = application_client(tmp_path, monkeypatch)
    assert restarted.get("/api/v1/reasoning-model").json()["local_only"] is True
    # Return to Codex through the same settings path.
    checked = restarted.post("/api/v1/reasoning-model/check", json={"provider": "codex-cli"})
    assert checked.status_code == 200, checked.text
    assert (
        restarted.put(
            "/api/v1/reasoning-model", json={"check_id": checked.json()["check_id"]}
        ).json()["local_only"]
        is False
    )


def test_settings_require_check_and_csrf(tmp_path, monkeypatch, model_transports):
    client = application_client(tmp_path, monkeypatch)
    assert client.put("/api/v1/reasoning-model", json={"check_id": "missing"}).status_code == 409
    client.headers.pop("X-CSRF-Token")
    assert (
        client.post(
            "/api/v1/reasoning-model/check", json=local_selection().model_dump()
        ).status_code
        == 403
    )
    assert load_selection(tmp_path) is None


def test_local_startup_does_not_fall_back_when_model_missing(
    tmp_path, monkeypatch, model_transports
):
    from super_rag.semantic.codex_cli import CodexCliSemanticProvider

    application_client(tmp_path, monkeypatch, saved=local_selection())
    monkeypatch.setattr(
        CodexCliSemanticProvider, "preflight", lambda self: pytest.fail("must not call Codex")
    )
    from super_rag.semantic import ollama

    monkeypatch.setattr(ollama, "_request_json", lambda *args: {"models": []})
    # Build with the original reader, without a Codex availability check.
    from fastapi.testclient import TestClient

    from super_rag.library.reader_factory import build_reader_assembly
    from super_rag.ragi.api import create_app
    from super_rag.retrieval.answer_pipeline import ReaderVariant

    base = build_reader_assembly(
        reader_variant=ReaderVariant.claim_plan,
        semantic_profile_id=CODEX_SEMANTIC_PROFILE_V62.profile_id,
        defer_preflight=True,
    )
    restarted = TestClient(
        create_app(
            tmp_path,
            reader_assembly=base,
            reasoning_settings_enabled=True,
            run_workers=False,
            retrieval_profile=RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
        )
    )
    state = restarted.get("/api/v1/reasoning-model").json()
    assert state["local_only"] is True and state["ready"] is False
    assert state["failure_code"] == "ollama_model_digest_mismatch"


def test_ollama_durable_output_is_recorded_and_recovered(model_transports):
    from super_rag.semantic.contracts import SemanticDisclosureClass, SemanticTaskBinding
    from super_rag.semantic.ollama import OllamaSemanticProvider
    from super_rag.semantic.profiles import build_semantic_pipeline_session

    profile = bind_reasoning_profile(CODEX_SEMANTIC_PROFILE_V62, local_selection())
    provider = build_semantic_pipeline_session(profile).runtime.provider
    assert isinstance(provider, OllamaSemanticProvider)
    events = []

    class Lifecycle:
        def before_dispatch(self):
            events.append("dispatch")

        def output_received(self, payload, *, exit_code):
            events.append((payload, exit_code))

    binding = SemanticTaskBinding(
        task_kind=SemanticTaskKind.evidence_assessment,
        task_contract_version="test.v1",
        prompt_version="test.v1",
        output_schema_version="test.v1",
        maximum_input_chars=4096,
        maximum_output_chars=1024,
        timeout_seconds=30,
        disclosure_class=SemanticDisclosureClass.synthetic_test,
    )
    response = provider.invoke_durable(
        prompt="synthetic example",
        output_schema={"type": "object"},
        binding=binding,
        cancellation=threading.Event(),
        lifecycle=Lifecycle(),
    )
    assert events[0] == "dispatch"
    assert provider.recover_durable_output(payload=events[1][0], exit_code=0) == response
    assert json.loads(response.output_json)["source"] == "S1"


@pytest.mark.parametrize(
    "bad_show",
    [
        {"remote_model": "hosted-model"},
        {"capabilities": ["embedding"]},
        {"model_info": {}},
    ],
)
def test_local_check_rejects_cloud_or_incompatible_models(bad_show, monkeypatch, model_transports):
    from super_rag.ragi import reasoning_settings
    from super_rag.semantic.providers import SemanticProviderUnavailableError

    def transport(url, payload, timeout):
        data = fake_ollama(url, payload, timeout)
        if url.endswith("/api/show"):
            data.update(bad_show)
        if url.endswith("/api/generate"):
            pytest.fail("must reject before sending a prompt")
        return data

    monkeypatch.setattr(reasoning_settings, "_request_json", transport)
    with pytest.raises(SemanticProviderUnavailableError):
        reasoning_settings.check_local_selection(local_selection())


def test_apply_refuses_queued_work_without_saving_or_changing_model(
    tmp_path, monkeypatch, model_transports
):
    from super_rag.ragi.contracts import (
        ChatMessageView,
        ChatSessionView,
        JobKind,
        JobRecord,
        JobState,
    )

    client = application_client(tmp_path, monkeypatch)
    checked = client.post(
        "/api/v1/reasoning-model/check", json=local_selection().model_dump()
    ).json()
    database = client.app.state.runtime.database
    stamp = "2026-11-20T12:00:00Z"
    database.create_session(
        ChatSessionView(session_id="session:busy", created_at=stamp, updated_at=stamp)
    )
    job = JobRecord(
        job_id="job:busy",
        kind=JobKind.chat,
        state=JobState.queued,
        created_at=stamp,
        updated_at=stamp,
        attempt_count=0,
        message_id="message:busy",
    )
    database.create_chat_submission(
        ChatMessageView(
            message_id="message:busy",
            session_id="session:busy",
            question="Queued question",
            job=job,
            created_at=stamp,
        )
    )
    response = client.put("/api/v1/reasoning-model", json={"check_id": checked["check_id"]})
    assert response.status_code == 409, response.text
    assert response.json()["code"] == "reasoning_model_change_busy"
    assert load_selection(tmp_path) is None
    assert client.get("/api/v1/reasoning-model").json()["local_only"] is False


def test_model_digest_is_rechecked_between_check_and_apply(tmp_path, monkeypatch, model_transports):
    from super_rag.semantic import ollama

    client = application_client(tmp_path, monkeypatch)
    checked = client.post(
        "/api/v1/reasoning-model/check", json=local_selection().model_dump()
    ).json()

    def changed_model(url, payload, timeout):
        data = fake_ollama(url, payload, timeout)
        if url.endswith("/api/tags"):
            data["models"][0]["digest"] = "c" * 64
        return data

    monkeypatch.setattr(ollama, "_request_json", changed_model)
    result = client.put("/api/v1/reasoning-model", json={"check_id": checked["check_id"]})
    assert result.status_code == 409
    assert load_selection(tmp_path) is None


def test_durable_local_model_records_actual_identity_and_does_not_repeat_generation(
    tmp_path, model_transports
):
    from super_rag.ragi.durable_semantic import DurableSemanticAttemptRunner
    from super_rag.ragi.protected_artifacts import ProtectedArtifactStore
    from super_rag.semantic.ollama import OllamaSemanticProvider
    from super_rag.semantic.runtime import SemanticInvocation
    from tests.unit.test_super_rag_invocation_ledger import _binding, _database_and_execution

    database, ledger, execution = _database_and_execution(tmp_path)
    profile = bind_reasoning_profile(CODEX_SEMANTIC_PROFILE_V62, local_selection())
    calls = []

    def transport(url, payload, timeout):
        if url.endswith("/api/generate"):
            calls.append(payload)
        return fake_ollama(url, payload, timeout)

    provider = OllamaSemanticProvider(
        profile.execution_identity, transport=transport, **profile.ollama_options.model_dump()
    )
    runner = DurableSemanticAttemptRunner(
        question_execution=execution,
        ledger=ledger,
        artifacts=ProtectedArtifactStore(database.library_root),
        semantic_profile_id=profile.profile_id,
        semantic_profile_digest=profile.profile_digest,
    )
    invocation = SemanticInvocation(
        request_id="request:local",
        task_id="answer-draft:local",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="Synthetic source",
    )
    arguments = dict(
        invocation=invocation,
        binding=_binding(),
        prompt=invocation.prompt,
        output_schema={"type": "object"},
        provider_retry_ordinal=1,
        provider=provider,
    )
    first = runner.invoke(**arguments)
    runner.complete(first)
    second = runner.invoke(**arguments)
    assert second.reused and second.response == first.response
    assert len(calls) == 1
    stored = ledger.get_invocation(first.semantic_invocation_id)
    from super_rag.retrieval.contracts import canonical_digest

    assert stored.provider_identity_digest == canonical_digest(
        profile.execution_identity.model_dump(mode="json")
    )
    assert stored.semantic_profile_digest == profile.profile_digest


@pytest.mark.parametrize("output_mode", ["schema", "prompt_json"])
def test_oversized_input_is_rejected_before_dispatch(model_transports, output_mode):
    from super_rag.semantic.ollama import OllamaSemanticProvider
    from super_rag.semantic.providers import SemanticProviderUnavailableError
    from tests.unit.test_super_rag_invocation_ledger import _binding

    profile = bind_reasoning_profile(
        CODEX_SEMANTIC_PROFILE_V62, local_selection(context_tokens=8192, output_mode=output_mode)
    )

    def no_generation(url, payload, timeout):
        assert not url.endswith("/api/generate"), "oversized source must never be dispatched"
        return fake_ollama(url, payload, timeout)

    provider = OllamaSemanticProvider(
        profile.execution_identity, transport=no_generation, **profile.ollama_options.model_dump()
    )
    with pytest.raises(SemanticProviderUnavailableError, match="context_capacity"):
        provider.invoke(
            prompt="é" * 5000,
            output_schema={"type": "object"},
            binding=_binding(),
            cancellation=threading.Event(),
        )


@pytest.mark.parametrize("output_mode", ["schema", "prompt_json"])
def test_truncated_generation_is_not_accepted(model_transports, output_mode, caplog):
    import logging

    from super_rag.semantic.ollama import OllamaSemanticProvider
    from super_rag.semantic.providers import SemanticProviderUnavailableError
    from tests.unit.test_super_rag_invocation_ledger import _binding

    profile = bind_reasoning_profile(CODEX_SEMANTIC_PROFILE_V62, local_selection(output_mode=output_mode))
    caplog.set_level(logging.INFO, logger="super_rag.semantic.ollama")

    def truncated(url, payload, timeout):
        data = fake_ollama(url, payload, timeout)
        if url.endswith("/api/generate"):
            data["done_reason"] = "length"
        return data

    provider = OllamaSemanticProvider(
        profile.execution_identity, transport=truncated, **profile.ollama_options.model_dump()
    )
    with pytest.raises(SemanticProviderUnavailableError, match="output_limit"):
        provider.invoke(
            prompt="Synthetic source",
            output_schema={"type": "object"},
            binding=_binding(),
            cancellation=threading.Event(),
        )
    assert '"done_reason": "length"' in caplog.text


@pytest.mark.parametrize("supports_thinking", [True, False])
def test_local_reasoning_requests_thinking_and_passes_only_final_response(supports_thinking):
    from super_rag.semantic.ollama import OllamaSemanticProvider
    from tests.unit.test_super_rag_invocation_ledger import _binding

    requests = []

    def transport(url, payload, timeout):
        data = fake_ollama(url, payload, timeout)
        if url.endswith("/api/show") and supports_thinking:
            data["capabilities"].append("thinking")
        if url.endswith("/api/generate"):
            requests.append(payload)
            data.update(thinking="Private intermediate reasoning", eval_count=250)
        return data

    profile = bind_reasoning_profile(CODEX_SEMANTIC_PROFILE_V62, local_selection())
    provider = OllamaSemanticProvider(
        profile.execution_identity, transport=transport, **profile.ollama_options.model_dump()
    )
    response = provider.invoke(
        prompt="Synthetic source",
        output_schema={"type": "object"},
        binding=_binding(),
        cancellation=threading.Event(),
    )
    assert requests[0]["think"] is supports_thinking
    assert response.output_json == '{"count":3,"source":"S1"}'
    assert response.usage.output_tokens == 250  # includes all generated tokens
    assert profile.ollama_options.thinking is True


def test_current_answer_workflow_uses_ollama_for_claims_draft_and_review(monkeypatch):
    from collections import deque

    from super_rag.retrieval.semantic_answer_slice import (
        SemanticAnswerSlice,
        SemanticAnswerSliceEvidence,
    )
    from super_rag.semantic import ollama
    from super_rag.semantic.codex_cli import CodexCliSemanticProvider
    from super_rag.semantic.profiles import build_semantic_pipeline_session
    from super_rag.semantic.runtime import InMemorySemanticCallRecordSink

    replies = deque(
        [
            {
                "claims": [
                    {
                        "claim_alias": "C1",
                        "source_span_id": "E1S1",
                        "evidence_aliases": ["E1"],
                        "requirement_aliases": ["R1"],
                        "qualifiers": [],
                    }
                ]
            },
            {
                "units": [
                    {
                        "text": "The retained source supports the answer.",
                        "claim_aliases": ["C1"],
                        "requirement_aliases": ["R1"],
                        "unit_kind": "direct_answer",
                    }
                ],
                "limitations": [],
            },
            {
                "factual_review": {
                    "accepted": True,
                    "unsupported_unit_indexes": [],
                    "finding_codes": [],
                    "reasons": ["Supported."],
                    "unit_reviews": [
                        {
                            "unit_index": 0,
                            "decision": "supported",
                            "claim_aliases": ["C1"],
                            "reasons": ["C1 supports the unit."],
                        }
                    ],
                },
                "usefulness_review": {
                    "action": "accept",
                    "missing_requirement_aliases": [],
                    "reasons": ["Complete."],
                },
            },
        ]
    )
    prompts = []

    def transport(url, payload, timeout):
        if url.endswith("/api/generate"):
            prompts.append(payload["prompt"])
            assert payload["model"] == "example:8b"
            return {
                "response": json.dumps(replies.popleft()),
                "done": True,
                "prompt_eval_count": 100,
                "eval_count": 100,
            }
        return fake_ollama(url, payload, timeout)

    monkeypatch.setattr(ollama, "_request_json", transport)
    monkeypatch.setattr(
        CodexCliSemanticProvider,
        "__init__",
        lambda *a, **kw: pytest.fail("local workflow must not construct Codex"),
    )
    profile = bind_reasoning_profile(
        CODEX_SEMANTIC_PROFILE_V62, local_selection(context_tokens=65536)
    )
    sink = InMemorySemanticCallRecordSink()
    session = build_semantic_pipeline_session(
        profile, writer_input_policy="approved-claims.v4", call_record_sink=sink
    )
    answer = SemanticAnswerSlice(
        session.runtime, claim_bound_draft_evidence=True, typed_derived_explanations=True
    ).answer(
        request_id="request:local-answer",
        question="What does the retained source establish?",
        evidence=(
            SemanticAnswerSliceEvidence(
                evidence_alias="E1",
                source_text="The retained source supports the answer.",
                citation_label="[Retained source]",
                source_digest="sha256:" + "1" * 64,
                document_id="document:retained",
                source_artifact_id="evidence:retained",
            ),
        ),
    )
    assert answer.audit_passed is True
    assert answer.answer_text == "The retained source supports the answer. [Retained source]"
    assert len(prompts) == 3
    assert all(record.provider == SemanticProviderKind.ollama for record in sink.records)
    assert all(record.requested_model_id == "example:8b" for record in sink.records)


def test_prompt_json_mode_preserves_validation_and_bounded_retry(caplog):
    import logging

    from super_rag.semantic.ollama import OllamaSemanticProvider
    from super_rag.semantic.runtime import SemanticInvalidOutputError, SemanticInvocation
    from tests.unit.test_super_rag_semantic_runtime import _runtime

    profile = bind_reasoning_profile(
        CODEX_SEMANTIC_PROFILE_V62, local_selection(output_mode="prompt_json")
    )
    assert profile.profile_digest != bind_reasoning_profile(
        CODEX_SEMANTIC_PROFILE_V62, local_selection()
    ).profile_digest
    requests = []
    outputs = iter(['{"wrong":"shape"}', '{"answer":"repaired"}', '{"wrong":"shape"}', '{"wrong":"shape"}'])

    def transport(url, payload, timeout):
        result = fake_ollama(url, payload, timeout)
        if url.endswith('/api/generate'):
            requests.append(payload)
            result.update(response=next(outputs), thinking="PRIVATE THOUGHT", done_reason="stop")
        return result

    provider = OllamaSemanticProvider(
        profile.execution_identity, transport=transport, **profile.ollama_options.model_dump()
    )
    caplog.set_level(logging.INFO, logger="super_rag.semantic.ollama")
    invocation = SemanticInvocation(
        request_id="request:prompt-mode", task_id="task:prompt-mode",
        task_kind=SemanticTaskKind.answer_draft, prompt="PRIVATE SOURCE",
    )
    result = _runtime(provider, retries=1).invoke(invocation)
    assert result.proposal.answer == "repaired"
    assert result.attempt_count == 2
    assert all("format" not in request for request in requests)
    assert '"answer"' in requests[0]["prompt"]
    assert "Return only one JSON object" in requests[0]["prompt"]
    assert "previous response did not match" in requests[1]["prompt"]
    assert "PRIVATE SOURCE" not in caplog.text
    assert "PRIVATE THOUGHT" not in caplog.text
    assert '"output_mode": "prompt_json"' in caplog.text
    assert '"output_tokens": 12' in caplog.text
    assert '"done_reason": "stop"' in caplog.text
    with pytest.raises(SemanticInvalidOutputError):
        _runtime(provider, retries=1).invoke(invocation)
    assert len(requests) == 4


def test_prompt_mode_round_trips_and_legacy_settings_keep_schema_default(tmp_path):
    choice = local_selection(output_mode="prompt_json")
    save_selection(tmp_path, choice)
    assert load_selection(tmp_path) == choice
    old = choice.model_dump(mode="json")
    old.pop("output_mode")
    (tmp_path / "state" / "reasoning-model.json").write_text(json.dumps(old))
    assert load_selection(tmp_path).output_mode == "schema"


@pytest.mark.parametrize("code", ["ollama_context_capacity_exceeded", "ollama_output_limit_reached", "semantic_invalid_output"])
def test_saved_topic_planner_explains_model_failure(monkeypatch, code):
    from dataclasses import dataclass
    from types import SimpleNamespace

    from super_rag.ragi import saved_project_search
    from super_rag.ragi.reasoning_failures import REASONING_FAILURE_MESSAGES
    from super_rag.retrieval.answer_detail import AnswerDetailPreference
    from super_rag.semantic.providers import SemanticProviderUnavailableError
    from super_rag.semantic.runtime import SemanticInvalidOutputError

    @dataclass
    class Request:
        cancellation: object
        user_query: str = "Synthetic question"
        request_id: str = "test:failure"
        planning_terminal_kind: object = None
        planning_terminal_message: object = None

    def fail(*args, **kwargs):
        if code == "semantic_invalid_output":
            raise SemanticInvalidOutputError("private rejected output")
        raise SemanticProviderUnavailableError(code)

    monkeypatch.setattr(
        saved_project_search, "create_semantic_question_planner",
        lambda *a: SimpleNamespace(publication_records_available=False),
    )
    monkeypatch.setattr(saved_project_search, "plan_reviewed_question", fail)
    result = saved_project_search._plan_saved_question(
        Request(SimpleNamespace(event=threading.Event())),
        SimpleNamespace(discover_structure=lambda query: ([], {}), publication_records_available=False),
        SimpleNamespace(profile=CODEX_SEMANTIC_PROFILE_V62),
        detail=AnswerDetailPreference.brief, progress=lambda event: None,
    )
    prefix = "Planning validation failed. " if code == "semantic_invalid_output" else ""
    assert result.planning_terminal_message == prefix + REASONING_FAILURE_MESSAGES[code]
    assert "private rejected output" not in result.planning_terminal_message
