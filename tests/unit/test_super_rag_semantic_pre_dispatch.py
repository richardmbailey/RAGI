from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticDisclosureClass,
    SemanticLocality,
    SemanticProviderKind,
    SemanticTaskBinding,
    SemanticTaskKind,
)
from super_rag.semantic.providers import SemanticProviderResponse, SemanticProviderUsage
from super_rag.semantic.runtime import (
    InMemorySemanticCallRecordSink,
    SemanticInvocation,
    SemanticPreDispatchContext,
    SemanticPreDispatchRejectedError,
    SemanticRuntime,
    SemanticRuntimeBudget,
    SemanticTaskRegistration,
    bind_semantic_source_disclosures,
)
from super_rag.semantic.serving_disclosure_authority import (
    ServingDisclosureBinding,
    ServingDisclosureDecision,
    ServingDisclosureGrant,
    ServingDisclosureGrantIssuer,
    ServingDisclosureVerifier,
)
from super_rag.semantic.testing import StubSemanticProvider, StubSemanticResponse


class _Output(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    answer: str = Field(min_length=1, max_length=100)


def _identity() -> ModelExecutionIdentity:
    return ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub-model",
        locality=SemanticLocality.in_process_test,
        client_name="semantic-pre-dispatch-test",
        client_revision="1",
        client_digest="sha256:" + "1" * 64,
    )


def _binding(*, retries: int = 0) -> SemanticTaskBinding:
    return SemanticTaskBinding(
        task_kind=SemanticTaskKind.source_scope_reading,
        task_contract_version="source-scope.test.v1",
        prompt_version="source-scope-prompt.test.v1",
        output_schema_version="source-scope-schema.test.v1",
        maximum_input_chars=2_000,
        maximum_output_chars=1_000,
        timeout_seconds=1,
        maximum_retries=retries,
        disclosure_class=SemanticDisclosureClass.service_source_text,
    )


def _invocation() -> SemanticInvocation:
    prompt = "source_scope_json: confidential source text"
    disclosures = bind_semantic_source_disclosures(
        prompt=prompt,
        sources=(
            (
                "document-1",
                "source-artifact-1",
                "evidence_text",
                "confidential source text",
                "confidential source text",
            ),
        ),
    )
    return SemanticInvocation(
        request_id="request-1",
        task_id="task-1",
        task_kind=SemanticTaskKind.source_scope_reading,
        prompt=prompt,
        input_artifact_digests=("sha256:" + "2" * 64,),
        source_disclosures=disclosures,
        cancellation=threading.Event(),
    )


class _RecordingProvider(StubSemanticProvider):
    def __init__(self, events: list[str], responses: tuple[StubSemanticResponse, ...]) -> None:
        super().__init__(identity=_identity(), responses=responses)
        self.events = events

    def invoke(self, **kwargs: Any) -> SemanticProviderResponse:
        self.events.append("provider")
        return super().invoke(**kwargs)


class _TimeoutObservingProvider(_RecordingProvider):
    def __init__(self, events: list[str], responses: tuple[StubSemanticResponse, ...]) -> None:
        super().__init__(events, responses)
        self.timeouts: list[float] = []

    def invoke(self, **kwargs: Any) -> SemanticProviderResponse:
        self.timeouts.append(kwargs["binding"].timeout_seconds)
        return super().invoke(**kwargs)


class _RecordingLease:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def release(self) -> None:
        self.events.append("release")


class _RecordingGovernor:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def acquire(self, **_kwargs: Any) -> _RecordingLease:
        self.events.append("acquire")
        return _RecordingLease(self.events)


def _runtime(
    provider: StubSemanticProvider,
    *,
    retries: int = 0,
    guard=None,
    governor=None,
    durable_attempt_runner=None,
    sink: InMemorySemanticCallRecordSink | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> SemanticRuntime:
    return SemanticRuntime(
        semantic_profile_id="semantic-test-profile.v1",
        provider=provider,
        registrations=(
            SemanticTaskRegistration(binding=_binding(retries=retries), output_model=_Output),
        ),
        budget=SemanticRuntimeBudget(maximum_attempts=4, maximum_completed_calls=2),
        call_record_sink=sink,
        provider_governor=governor,
        pre_dispatch_guard=guard,
        pre_dispatch_context_bindings=(
            ("active_body_digest", "sha256:" + "3" * 64),
            ("generation_id", "generation:test"),
        ),
        durable_attempt_runner=durable_attempt_runner,
        clock=clock,
    )


def _success() -> StubSemanticResponse:
    return StubSemanticResponse(output_json='{"answer":"grounded"}')


def _serving_disclosure_authorizer(
    *,
    binding_updates: dict[str, object] | None = None,
) -> tuple[
    Callable[[SemanticPreDispatchContext], ServingDisclosureDecision],
    ServingDisclosureBinding,
    ServingDisclosureGrant,
    list[ServingDisclosureDecision],
]:
    now = datetime(2026, 9, 23, 12, 0, tzinfo=UTC)
    private_key = Ed25519PrivateKey.generate()
    binding = ServingDisclosureBinding.with_limits(
        session_id="test-session",
        session_nonce_digest="sha256:" + "a" * 64,
        active_generation_id="generation:test",
        active_generation_digest="sha256:" + "b" * 64,
        application_id="test-application",
        application_digest="sha256:" + "c" * 64,
        application_body_digest="sha256:" + "3" * 64,
        feature_id="test-feature",
        feature_digest="sha256:" + "d" * 64,
        semantic_profile_id="semantic-test-profile.v1",
        semantic_profile_digest="sha256:" + "e" * 64,
        retrieval_profile_id="retrieval-test-profile.v1",
        retrieval_profile_digest="sha256:" + "f" * 64,
        provider_id=SemanticProviderKind.test_stub.value,
        model_id="stub-model",
        source_class="evidence_text",
        corpus_digest="sha256:" + "1" * 64,
        access_scope_digest="sha256:" + "2" * 64,
        purpose="provider-free runtime seam test",
        limits={"maximum_source_characters": 10_000},
    )
    if binding_updates:
        binding = binding.model_copy(update=binding_updates)
    issuer = ServingDisclosureGrantIssuer(
        issuer_id="runtime-test-issuer",
        private_key=private_key,
    )
    grant = issuer.issue(
        grant_id="runtime-test-grant",
        binding=binding,
        issued_at=now - timedelta(minutes=1),
        expires_at=now + timedelta(minutes=5),
    )
    verifier = ServingDisclosureVerifier(
        trusted_issuers={issuer.issuer_id: private_key.public_key()},
        revocation_lookup=lambda _issuer_id, _grant_id: False,
    )
    decisions: list[ServingDisclosureDecision] = []

    def authorize(_context: SemanticPreDispatchContext) -> ServingDisclosureDecision:
        decision = verifier.verify(
            grant,
            expected_binding=binding,
            now=now + timedelta(seconds=len(decisions)),
        )
        decisions.append(decision)
        return decision

    return authorize, binding, grant, decisions


def test_guard_receives_frozen_content_free_facts_after_queue_and_before_provider() -> None:
    events: list[str] = []
    contexts: list[SemanticPreDispatchContext] = []
    authorize, _grant_binding, grant, decisions = _serving_disclosure_authorizer()
    sink = InMemorySemanticCallRecordSink()
    provider = _RecordingProvider(events, (_success(),))

    def guard(context: SemanticPreDispatchContext) -> object:
        events.append("guard")
        contexts.append(context)
        return authorize(context)

    _runtime(
        provider,
        guard=guard,
        governor=_RecordingGovernor(events),
        sink=sink,
    ).invoke(_invocation())

    assert events == ["acquire", "guard", "provider", "release"]
    assert len(contexts) == 1
    context = contexts[0]
    assert context.provider_identity == _identity()
    assert context.binding.disclosure_class == SemanticDisclosureClass.service_source_text
    assert context.task_kind == SemanticTaskKind.source_scope_reading
    assert context.attempt_ordinal == 1
    assert context.dispatch_target == "provider"
    assert context.context_bindings == (
        ("active_body_digest", "sha256:" + "3" * 64),
        ("generation_id", "generation:test"),
    )
    assert context.source_disclosures[0].source_digest == (
        "sha256:" + hashlib.sha256(b"confidential source text").hexdigest()
    )
    assert "confidential source text" not in context.model_dump_json()
    with pytest.raises(ValidationError):
        context.request_id = "changed"
    disclosure = sink.records[0].disclosure
    assert disclosure is not None
    assert disclosure.schema_version == "ragi-semantic-call-disclosure.v2"
    assert disclosure.serving_disclosure_grant_digest == grant.grant_digest
    assert disclosure.serving_disclosure_decision_digest == decisions[0].decision_digest


def test_guard_runs_again_before_each_retry_with_the_attempt_prompt_digest() -> None:
    events: list[str] = []
    contexts: list[SemanticPreDispatchContext] = []
    authorize, _grant_binding, grant, decisions = _serving_disclosure_authorizer()
    sink = InMemorySemanticCallRecordSink()
    provider = _RecordingProvider(
        events,
        (
            StubSemanticResponse(output_json='{"wrong":"shape"}'),
            _success(),
        ),
    )

    def guard(context: SemanticPreDispatchContext) -> object:
        events.append("guard")
        contexts.append(context)
        return authorize(context)

    _runtime(
        provider,
        retries=1,
        guard=guard,
        governor=_RecordingGovernor(events),
        sink=sink,
    ).invoke(_invocation())

    assert events == [
        "acquire",
        "guard",
        "provider",
        "release",
        "acquire",
        "guard",
        "provider",
        "release",
    ]
    assert [item.attempt_ordinal for item in contexts] == [1, 2]
    assert contexts[0].attempt_prompt_digest != contexts[1].attempt_prompt_digest
    assert len(sink.records) == len(decisions) == 2
    assert [record.attempt_count for record in sink.records] == [1, 2]
    assert len({decision.decision_digest for decision in decisions}) == 2
    for record, decision in zip(sink.records, decisions, strict=True):
        assert record.disclosure is not None
        assert record.disclosure.schema_version == "ragi-semantic-call-disclosure.v2"
        assert record.disclosure.serving_disclosure_grant_digest == grant.grant_digest
        assert record.disclosure.serving_disclosure_decision_digest == decision.decision_digest


def test_guard_rejection_is_recorded_and_provider_is_never_called() -> None:
    events: list[str] = []
    sink = InMemorySemanticCallRecordSink()
    provider = _RecordingProvider(events, (_success(),))

    def guard(_context: SemanticPreDispatchContext) -> None:
        events.append("guard")
        raise ValueError("grant no longer matches")

    with pytest.raises(SemanticPreDispatchRejectedError):
        _runtime(
            provider,
            guard=guard,
            governor=_RecordingGovernor(events),
            sink=sink,
        ).invoke(_invocation())

    assert events == ["acquire", "guard", "release"]
    assert provider.invocation_count == 0
    assert len(sink.records) == 1
    assert sink.records[0].failure_code == "pre_dispatch_rejected"
    assert sink.records[0].provider_call is False
    assert sink.records[0].disclosure is not None
    assert sink.records[0].disclosure.schema_version == "ragi-semantic-call-disclosure.v1"
    assert "serving_disclosure_grant_digest" not in sink.records[0].disclosure.model_dump(
        mode="json"
    )
    assert "serving_disclosure_decision_digest" not in sink.records[0].disclosure.model_dump(
        mode="json"
    )


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("semantic_profile_id", "another-profile"),
        ("provider_id", "another-provider"),
        ("model_id", "another-model"),
        ("source_class", "document_name"),
        ("application_body_digest", "sha256:" + "9" * 64),
        ("active_generation_id", "another-generation"),
    ),
)
def test_valid_receipt_for_another_runtime_context_is_rejected(
    field: str,
    value: str,
) -> None:
    events: list[str] = []
    authorize, _binding, _grant, _decisions = _serving_disclosure_authorizer(
        binding_updates={field: value}
    )
    sink = InMemorySemanticCallRecordSink()
    provider = _RecordingProvider(events, (_success(),))

    with pytest.raises(SemanticPreDispatchRejectedError):
        _runtime(
            provider,
            guard=authorize,
            sink=sink,
        ).invoke(_invocation())

    assert provider.invocation_count == 0
    assert len(sink.records) == 1
    assert sink.records[0].failure_code == "pre_dispatch_rejected"
    assert sink.records[0].provider_call is False


@pytest.mark.parametrize("guard_result", [None, True, False, ("verified",), object()])
def test_guard_must_return_a_sealed_decision_not_another_success_shape(
    guard_result: object,
) -> None:
    events: list[str] = []
    provider = _RecordingProvider(events, (_success(),))

    def guard(_context: SemanticPreDispatchContext) -> object:
        return guard_result

    with pytest.raises(SemanticPreDispatchRejectedError):
        _runtime(provider, guard=guard).invoke(_invocation())

    assert provider.invocation_count == 0


@dataclass(frozen=True)
class _DurableHandle:
    response: SemanticProviderResponse


class _RecordingDurableRunner:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def invoke(self, **_kwargs: Any) -> _DurableHandle:
        self.events.append("durable")
        return _DurableHandle(
            response=SemanticProviderResponse(
                output_json='{"answer":"grounded"}',
                usage=SemanticProviderUsage(input_tokens=10, output_tokens=5),
            )
        )

    def complete(self, _handle: _DurableHandle) -> None:
        self.events.append("complete")

    def invalid(self, _handle: _DurableHandle, *, reason_code: str) -> None:
        self.events.append(f"invalid:{reason_code}")


def test_guard_runs_before_durable_attempt_runner() -> None:
    events: list[str] = []
    contexts: list[SemanticPreDispatchContext] = []
    authorize, _grant_binding, grant, decisions = _serving_disclosure_authorizer()
    sink = InMemorySemanticCallRecordSink()
    provider = _RecordingProvider(events, ())

    def guard(context: SemanticPreDispatchContext) -> object:
        events.append("guard")
        contexts.append(context)
        return authorize(context)

    _runtime(
        provider,
        guard=guard,
        governor=_RecordingGovernor(events),
        durable_attempt_runner=_RecordingDurableRunner(events),
        sink=sink,
    ).invoke(_invocation())

    assert events == ["acquire", "guard", "durable", "release", "complete"]
    assert contexts[0].dispatch_target == "durable_attempt_runner"
    assert provider.invocation_count == 0
    disclosure = sink.records[0].disclosure
    assert disclosure is not None
    assert disclosure.serving_disclosure_grant_digest == grant.grant_digest
    assert disclosure.serving_disclosure_decision_digest == decisions[0].decision_digest


def test_runtime_without_guard_keeps_the_direct_provider_path() -> None:
    events: list[str] = []
    sink = InMemorySemanticCallRecordSink()
    provider = _RecordingProvider(events, (_success(),))

    result = _runtime(provider, sink=sink).invoke(_invocation())

    assert result.proposal == _Output(answer="grounded")
    assert events == ["provider"]
    assert provider.invocation_count == 1
    disclosure = sink.records[0].disclosure
    assert disclosure is not None
    assert disclosure.schema_version == "ragi-semantic-call-disclosure.v1"
    assert set(disclosure.model_dump(mode="json")) == {
        "schema_version",
        "disclosure_class",
        "authority",
        "provider_invocation_started",
        "count_semantics",
        "call_binding_digest",
        "entries",
        "disclosed_characters",
        "transmitted_characters",
        "disclosure_digest",
    }


def test_guard_duration_is_removed_from_provider_timeout() -> None:
    events: list[str] = []
    current_time = [100.0]
    authorize, _binding, _grant, _decisions = _serving_disclosure_authorizer()
    provider = _TimeoutObservingProvider(events, (_success(),))

    def slow_guard(context: SemanticPreDispatchContext) -> ServingDisclosureDecision:
        current_time[0] += 0.25
        return authorize(context)

    _runtime(
        provider,
        guard=slow_guard,
        clock=lambda: current_time[0],
    ).invoke(_invocation())

    assert provider.timeouts == pytest.approx([0.75])


def test_dispatch_does_not_start_after_guard_exhausts_the_deadline() -> None:
    events: list[str] = []
    current_time = [100.0]
    authorize, _binding, _grant, _decisions = _serving_disclosure_authorizer()
    sink = InMemorySemanticCallRecordSink()
    provider = _TimeoutObservingProvider(events, (_success(),))

    def expired_guard(context: SemanticPreDispatchContext) -> ServingDisclosureDecision:
        decision = authorize(context)
        current_time[0] += 1.01
        return decision

    with pytest.raises(TimeoutError, match="timed out after 1 attempts"):
        _runtime(
            provider,
            guard=expired_guard,
            clock=lambda: current_time[0],
            sink=sink,
        ).invoke(_invocation())

    assert provider.invocation_count == 0
    assert events == []
    assert sink.records[0].failure_code == "timeout"
    assert sink.records[0].disclosure is not None
    assert sink.records[0].disclosure.provider_invocation_started is False
    assert sink.records[0].disclosure.schema_version == "ragi-semantic-call-disclosure.v1"
