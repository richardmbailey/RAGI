"""Exercise Chat Completions with a disposable endpoint and invented credentials."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from super_rag.ragi.reasoning_settings import ReasoningSelection, load_selection
from super_rag.retrieval.associative_evidence.dispatch import pin_reader, require_reader
from super_rag.retrieval.associative_evidence.policy import reader_digest
from super_rag.semantic.profiles import build_semantic_pipeline_session
from tests.unit.test_super_rag_reasoning_settings import application_client

KEY = "example-session-key-no-value"
SETTINGS = "/api/v1/reasoning-model"
CHECK = SETTINGS + "/check"


def completion(content='{"count":3,"source":"S1"}', model="test-model-01"):
    return {
        "model": model,
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 11, "total_tokens": 41},
    }


@pytest.fixture
def endpoint():
    requests = []
    replies = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            requests.append((self.path, self.headers.get("Authorization"), json.loads(
                self.rfile.read(int(self.headers["Content-Length"]))
            )))
            status, payload = replies.pop(0) if replies else (200, completion())
            self.send_response(status)
            if status == 307:
                self.send_header("Location", "/must-not-follow")
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if callable(payload):
                payload(self)
            else:
                self.wfile.write(json.dumps(payload).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield {
                "provider": "openai-compatible", "endpoint": f"http://127.0.0.1:{server.server_port}/models/v1",
                "model": "test-model",
            }, requests, replies
        finally:
            server.shutdown()
            thread.join(5)


@pytest.mark.parametrize("key", [None, KEY])
def test_check_apply_and_restart_preserve_choice_without_saving_credentials(tmp_path, monkeypatch, endpoint, key):
    selection, requests, _ = endpoint
    client = application_client(tmp_path, monkeypatch)
    initial = client.get(SETTINGS).json()
    assert initial["selection"]["provider"] == "codex-cli"
    check = client.post(CHECK, json={**selection, "api_key": key})
    assert check.status_code == 200, check.text
    assert len(requests) == 1
    path, authorization, payload = requests[0]
    assert path == "/models/v1/chat/completions"
    assert authorization == ("Bearer " + key if key else None)
    assert payload["model"] == "test-model" and not payload["stream"]
    assert "tools" not in payload and "three blue tokens" in str(payload["messages"])
    assert payload["response_format"]["json_schema"]["strict"] is True
    assert client.get(SETTINGS).json() == initial
    token = {"check_id": check.json()["check_id"]}
    result = client.put(SETTINGS, json=token)
    assert result.status_code == 200 and result.json()["ready"]
    assert result.json()["selection"]["reported_model"] == "test-model-01"
    assert client.put(SETTINGS, json=token).status_code == 409
    profile = client.app.state.runtime.services.application.semantic_pipeline_profile
    assert profile.execution_identity.reasoning_effort is None
    assert reader_digest(profile, full_text_chat=True)
    with pytest.raises(ValueError):
        reader_digest(profile)
    runtime = build_semantic_pipeline_session(profile).runtime
    pin = pin_reader(runtime, full_text_chat=True)
    assert require_reader(runtime, pin, full_text_chat=True) is runtime.provider
    assert not any(KEY in item for item in (
        check.text, result.text, client.get(SETTINGS).text, client.get("/api/v1/health").text,
        profile.model_dump_json(), repr(profile), repr(runtime.provider), repr(load_selection(tmp_path)),
        (tmp_path / "state/reasoning-model.json").read_text(), str(payload),
    ))
    restarted = application_client(tmp_path, monkeypatch)
    state = restarted.get(SETTINGS).json()
    assert state["selection"] == result.json()["selection"]
    assert state["profile_digest"] == result.json()["profile_digest"]
    assert state["ready"] is (not key)
    assert len(requests) == 1
    if key:
        assert state["failure_code"] == "compatible_key_required"
        assert restarted.post(
            "/api/v1/knowledge-bodies/initialize", json={"command": {"idempotency_key": "session-test"}},
        ).status_code == 200
        session = restarted.post("/api/v1/chat/sessions").json()["session_id"]
        denied = restarted.post(
            f"/api/v1/chat/sessions/{session}/messages", headers={"Idempotency-Key": "restart"},
            json={"question": "Which measurements were reported?"},
        )
        assert denied.status_code == 409 and denied.json()["code"] == "compatible_key_required"
        assert len(requests) == 1


@pytest.mark.parametrize("bad", [
    {"endpoint": "http://example.org/v1"}, {"endpoint": "http://localhost.example.org:1234/v1"},
    {"endpoint": "http://127.0.0.1:0/v1"}, {"endpoint": "https://user:pw@example.org/v1"},
    {"endpoint": "https://example.org/v1?token=x"}, {"endpoint": "https://example.org/v1#x"},
    {"endpoint": "https://example.org\\@127.0.0.1/v1"}, {"endpoint": "http://127.0.0.1:/v1"},
    {"endpoint": "http://127.0.0.1:1234/v1/../v2"}, {"endpoint": "http://localhost:1234/\nv1"},
    {"endpoint": "https://example.org/v1/chat/completions"}, {"endpoint": "file:///tmp/service"},
    {"model": ""}, {"model": "bad\nmodel"}, {"model_digest": "sha256:" + "a" * 64},
])
def test_compatible_selection_rejects_ambiguous_hosts_and_identities(bad):
    with pytest.raises(ValueError):
        ReasoningSelection.model_validate(dict(
            {"provider": "openai-compatible", "endpoint": "https://example.org/v1", "model": "example"}, **bad
        ))


def test_invalid_requests_and_hosted_key_requirement_fail_before_dispatch(tmp_path, monkeypatch, endpoint):
    local, requests, _ = endpoint
    client = application_client(tmp_path, monkeypatch)
    for bad in [
        {"endpoint": "https://models.example.invalid/v1", "api_key": None},
        {"endpoint": "http://models.example.invalid/v1"},
        {"api_key": KEY + "\r\nforeign: header"}, {"api_key": " "}, {"api_key": {"value": KEY}},
        {"unknown": KEY}, {"model": []}, {"provider": "codex-cli"}, {"provider": "ollama"},
        {"model": KEY}, {"endpoint": local["endpoint"] + "/" + KEY},
    ]:
        response = client.post(CHECK, json={**local, "api_key": KEY, **bad})
        assert response.status_code in (409, 422), response.status_code
        assert KEY not in response.text
    assert not requests
    assert client.get(SETTINGS).json()["selection"]["provider"] == "codex-cli"


def test_a_stale_chat_window_cannot_send_another_provider_the_question(tmp_path, monkeypatch, endpoint):
    local, requests, _ = endpoint
    client = application_client(tmp_path, monkeypatch)
    previous = client.get("/api/v1/health").json()["reasoning_profile_digest"]
    assert client.post("/api/v1/knowledge-bodies/initialize", json={
        "command": {"idempotency_key": "switch-test"},
    }).status_code == 200
    session = client.post("/api/v1/chat/sessions").json()["session_id"]
    check = client.post(CHECK, json=local).json()
    assert client.put(SETTINGS, json={"check_id": check["check_id"]}).status_code == 200
    assert client.get("/api/v1/health").json()["reasoning_endpoint"] == local["endpoint"]
    url = f"/api/v1/chat/sessions/{session}/messages"
    failed = client.post(url, headers={
        "Idempotency-Key": "previous", "X-RAGI-Reasoning-Profile": previous,
    }, json={"question": "What was the result?"})
    assert failed.status_code == 409 and failed.json()["code"] == "reasoning_settings_changed"
    assert client.get(url).json()["items"] == []
    assert len(requests) == 1


@pytest.mark.parametrize("url", [
    "https://models.example.invalid/openai/v1",
    "http://[::1]:8080/v1",
    "http://localhost:11434/v1/",
])
def test_url_classification_and_service_disclosure(url, monkeypatch):
    from pydantic import SecretStr

    from super_rag.ragi.reasoning_settings import bind_reasoning_profile, check_compatible_selection
    from super_rag.semantic import openai_compatible
    from super_rag.semantic.contracts import SemanticDisclosureClass, SemanticLocality
    from super_rag.semantic.profiles import CODEX_SEMANTIC_PROFILE_V62
    from super_rag.semantic.providers import SemanticProviderUnavailableError

    calls = []

    def fake(endpoint, key, payload, timeout, cancellation):
        assert key.get_secret_value() == KEY and KEY not in str(payload)
        calls.append(endpoint)
        return completion()

    monkeypatch.setattr(openai_compatible, "_post", fake)
    hosted = "models.example" in url
    key = SecretStr(KEY)
    selected = check_compatible_selection(ReasoningSelection(
        provider="openai-compatible", endpoint=url, model="alias",
    ), key)
    assert calls == [url.rstrip("/")]
    profile = bind_reasoning_profile(CODEX_SEMANTIC_PROFILE_V62, selected, api_key=key)
    local, service = SemanticDisclosureClass.local_source_text, SemanticDisclosureClass.service_source_text
    identity = profile.execution_identity
    assert identity.locality == (SemanticLocality.service_backed if hosted else SemanticLocality.loopback_local)
    assert profile.disclosure_class == (service if hosted else local)
    with pytest.raises(ValueError):
        reader_digest(profile.model_copy(update={"disclosure_class": local if hosted else service}), full_text_chat=True)
    with pytest.raises(SemanticProviderUnavailableError):
        profile.compatible_options.key_for(identity.model_copy(update={"endpoint": "https://other.invalid/v1"}))
    with pytest.raises(SemanticProviderUnavailableError):
        profile.compatible_options.key_for(identity.model_copy(update={"requested_model_id": "replacement"}))
    assert len(calls) == 1


def test_compatible_failures_never_redirect_or_echo_server_data_or_change_active_model(
    tmp_path, monkeypatch, endpoint, caplog,
):
    local, requests, replies = endpoint
    client = application_client(tmp_path, monkeypatch)
    before = client.get(SETTINGS).json()
    bad = {"error": {"message": KEY + " plus sensitive data"}}
    for index, (status, payload, code) in enumerate((
        (401, bad, "compatible_authentication_failed"),
        (307, bad, "compatible_service_error"),
        (429, bad, "compatible_rate_limit"),
        (200, {**completion(), "model": KEY}, "compatible_model_missing"),
        (200, completion(KEY), "compatible_invalid_response"),
        (200, completion("[" * 2000 + "]" * 2000), "compatible_structured_check_failed"),
        (200, completion('{"count":0,"source":"S1"}'), "compatible_structured_check_failed"),
        (200, {"model": "test", "choices": []}, "compatible_invalid_response"),
        (200, {**completion(), "usage": {"completion_tokens": True}}, "compatible_invalid_response"),
    ), 1):
        replies.append((status, payload))
        result = client.post(CHECK, json={**local, "api_key": KEY})
        assert result.status_code == 409 and result.json()["code"] == code
        assert KEY not in result.text and "sensitive data" not in result.text
        assert len(requests) == index
        assert client.get(SETTINGS).json() == before
    assert KEY not in caplog.text
    assert not (tmp_path / "state/reasoning-model.json").exists()


def test_checked_identity_and_bounded_durable_output(tmp_path, monkeypatch, endpoint):
    from super_rag.semantic.contracts import SemanticTaskKind
    from super_rag.semantic.providers import (
        SemanticProviderCancelledError,
        SemanticProviderUnavailableError,
    )

    local, requests, replies = endpoint
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    client = application_client(tmp_path, monkeypatch)
    candidate = client.post(CHECK, json={**local, "api_key": KEY, "output_mode": "prompt_json"}).json()
    assert client.put(SETTINGS, json={"check_id": candidate["check_id"]}).status_code == 200
    profile = client.app.state.runtime.services.application.semantic_pipeline_profile
    runtime = build_semantic_pipeline_session(profile).runtime
    binding = runtime.registrations[SemanticTaskKind.answer_draft].binding
    observed = []

    class Receipt:
        def before_dispatch(self):
            observed.append("dispatch")

        def output_received(self, payload, *, exit_code):
            observed.append((payload, exit_code))

    event = threading.Event()
    parameters = dict(
        prompt="Invented sample", output_schema={"type": "object"}, binding=binding, cancellation=event,
    )
    replies.append((200, dict(completion(), unused_server_metadata=KEY)))
    provider = runtime.provider
    response = provider.invoke_durable(**parameters, lifecycle=Receipt())
    assert observed[0] == "dispatch" and len(observed) == 2
    raw, code = observed[1]
    assert code == 0 and KEY.encode() not in raw
    assert provider.recover_durable_output(payload=raw, exit_code=0) == response
    assert response.usage.input_tokens == 30 and response.usage.output_tokens == 11
    assert all("response_format" not in body and "schema" in body["messages"][0]["content"] for _, _, body in requests)
    assert all(header == "Bearer " + KEY for _, header, _ in requests)
    with pytest.raises(SemanticProviderUnavailableError):
        provider.recover_durable_output(payload=raw, exit_code=1)
    event.set()
    with pytest.raises(SemanticProviderCancelledError):
        provider.invoke_durable(**parameters, lifecycle=Receipt())
    assert len(requests) == 2 and len(observed) == 2
    event.clear()
    changed = completion(model="different-model")
    incomplete = completion()
    incomplete["choices"][0]["finish_reason"] = "length"
    tool = completion()
    tool["choices"][0]["message"]["tool_calls"] = [{"id": "no"}]
    for payload, reason in (
        (changed, "compatible_model_changed"), (incomplete, "compatible_output_limit"),
        (tool, "compatible_incomplete_response"),
    ):
        replies.append((200, payload))
        observed.clear()
        with pytest.raises(SemanticProviderUnavailableError, match=reason):
            provider.invoke_durable(**parameters, lifecycle=Receipt())
        assert observed == ["dispatch"]


def test_cancel_stops_a_stalled_response_after_the_headers(endpoint):
    from super_rag.semantic.openai_compatible import _post
    from super_rag.semantic.providers import SemanticProviderCancelledError

    local, requests, replies = endpoint
    cancel = threading.Event()
    closed = threading.Event()

    def stall(handler):
        handler.wfile.write(b'{"choices": [')
        handler.connection.settimeout(5)
        cancel.set()
        if not handler.connection.recv(1):
            closed.set()

    replies.append((200, stall))
    with pytest.raises(SemanticProviderCancelledError):
        _post(local["endpoint"], None, {"model": "test"}, 10, cancel)
    assert closed.wait(6) and len(requests) == 1


def test_expired_check_cannot_apply_its_api_key(tmp_path, monkeypatch, endpoint):
    from types import SimpleNamespace

    from super_rag.ragi import reasoning_api

    local, requests, _ = endpoint
    client = application_client(tmp_path, monkeypatch)
    now = 10.0
    monkeypatch.setattr(reasoning_api, "time", SimpleNamespace(monotonic=lambda: now))
    candidate = client.post(CHECK, json={**local, "api_key": KEY}).json()
    now += 601
    result = client.put(SETTINGS, json={"check_id": candidate["check_id"]})
    assert result.status_code == 409 and result.json()["code"] == "reasoning_check_required"
    assert client.get(SETTINGS).json()["selection"]["provider"] == "codex-cli"
    assert len(requests) == 1 and not (tmp_path / "state/reasoning-model.json").exists()
