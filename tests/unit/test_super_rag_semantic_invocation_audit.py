from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticDisclosureClass,
    SemanticLocality,
    SemanticProviderKind,
    SemanticTaskBinding,
    SemanticTaskKind,
)
from super_rag.semantic.invocation_audit import (
    InMemorySemanticInvocationAuditSink,
    SemanticInvocationAuditLimits,
)
from super_rag.semantic.providers import (
    SemanticProviderCancelledError,
    SemanticProviderResponse,
    SemanticProviderUsage,
)
from super_rag.semantic.runtime import (
    InMemorySemanticCallRecordSink,
    SemanticCancellationError,
    SemanticInvocation,
    SemanticInvocationAuditRefusal,
    SemanticPreDispatchRejectedError,
    SemanticRuntime,
    SemanticRuntimeBudget,
    SemanticTaskRegistration,
    bind_semantic_source_disclosures,
)


class _Output(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    answer: str = Field(min_length=1, max_length=100)


class _Provider:
    def __init__(
        self,
        responses: tuple[str, ...] = ('{"answer":"ok"}',),
        *,
        identity: ModelExecutionIdentity | None = None,
        entered: threading.Event | None = None,
        release: threading.Event | None = None,
        error: BaseException | None = None,
    ) -> None:
        self._identity = identity or _identity()
        self.responses = list(responses)
        self.entered = entered
        self.release = release
        self.error = error
        self.prompts: list[str] = []

    @property
    def identity(self) -> ModelExecutionIdentity:
        return self._identity

    def invoke(self, *, prompt: str, output_schema: dict[str, Any], binding, cancellation):
        del output_schema, binding, cancellation
        self.prompts.append(prompt)
        if self.entered is not None:
            self.entered.set()
        if self.release is not None and not self.release.wait(timeout=3):
            raise TimeoutError("test provider release was not signaled")
        if self.error is not None:
            raise self.error
        if not self.responses:
            raise AssertionError("invented provider has no response remaining")
        return SemanticProviderResponse(
            output_json=self.responses.pop(0),
            usage=SemanticProviderUsage(input_tokens=5, output_tokens=2),
            observed_provider_revision="invented-provider.v1",
        )


class _FailingAuditSink:
    def __init__(self, event_kind: str) -> None:
        self.event_kind = event_kind

    def append(self, event) -> None:
        if event.event_kind == self.event_kind:
            raise OSError("invented audit sink failure")


def _identity() -> ModelExecutionIdentity:
    return ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="invented-model",
        locality=SemanticLocality.in_process_test,
        client_name="invented-provider",
        client_revision="test.v1",
        client_digest="sha256:" + "1" * 64,
    )


def _figure_identity() -> ModelExecutionIdentity:
    return ModelExecutionIdentity(
        provider=SemanticProviderKind.codex_cli,
        requested_model_id="gpt-6-sol",
        locality=SemanticLocality.service_backed,
        client_name="invented-codex-adapter",
        client_revision="test.v1",
        client_digest="sha256:" + "2" * 64,
        reasoning_effort="high",
    )


def _binding(
    *,
    task_kind: SemanticTaskKind = SemanticTaskKind.answer_draft,
    retries: int = 0,
) -> SemanticTaskBinding:
    return SemanticTaskBinding(
        task_kind=task_kind,
        task_contract_version="invented-contract.v1",
        prompt_version="invented-prompt.v1",
        output_schema_version="invented-schema.v1",
        maximum_input_chars=10_000,
        maximum_output_chars=10_000,
        timeout_seconds=2,
        maximum_retries=retries,
        disclosure_class=SemanticDisclosureClass.synthetic_test,
    )


def _runtime(
    provider: _Provider,
    *,
    audit_sink=None,
    audit_limits: SemanticInvocationAuditLimits | None = None,
    retries: int = 0,
    reuse: bool = False,
    task_kind: SemanticTaskKind = SemanticTaskKind.answer_draft,
    allowed_figures: frozenset[str] = frozenset(),
) -> SemanticRuntime:
    return SemanticRuntime(
        semantic_profile_id=(
            "ragi-codex-semantic-pipeline.v86"
            if task_kind == SemanticTaskKind.figure_interpretation
            else "invented-semantic-profile.v1"
        ),
        provider=provider,
        registrations=(
            SemanticTaskRegistration(
                binding=_binding(task_kind=task_kind, retries=retries),
                output_model=_Output,
            ),
        ),
        budget=SemanticRuntimeBudget(
            maximum_attempts=6,
            maximum_completed_calls=4,
            maximum_failed_attempts=4,
            maximum_wall_seconds=20,
            maximum_input_tokens=10_000,
            maximum_output_tokens=10_000,
        ),
        call_record_sink=InMemorySemanticCallRecordSink(),
        enable_exact_in_run_reuse=reuse,
        authorized_figure_document_raw_digests=allowed_figures,
        maximum_figure_images_per_request=3,
        invocation_audit_sink=audit_sink,
        invocation_audit_limits=audit_limits,
    )


def _invocation(prompt: str = "invented question") -> SemanticInvocation:
    return SemanticInvocation(
        request_id="request:invented",
        task_id="task:invented",
        task_kind=SemanticTaskKind.answer_draft,
        prompt=prompt,
    )


def test_default_off_preserves_result_and_does_not_retain_prompt() -> None:
    unaudited_provider = _Provider()
    audited_provider = _Provider()
    sink = InMemorySemanticInvocationAuditSink()
    unaudited = _runtime(unaudited_provider).invoke(_invocation())
    audited = _runtime(audited_provider, audit_sink=sink).invoke(_invocation())

    assert audited.proposal == unaudited.proposal
    assert audited.output_digest == unaudited.output_digest
    assert audited.invocation_digest == unaudited.invocation_digest
    assert audited_provider.prompts == unaudited_provider.prompts == ["invented question"]
    assert all("captured_prompt" not in event for event in sink.snapshot())
    assert sink.private_snapshot()[0]["captured_prompt"] == "invented question"


@pytest.mark.parametrize("consumed", [0, 4])
def test_prompt_capacity_refuses_before_prompt_encoding_or_hashing(monkeypatch, consumed) -> None:
    from super_rag.semantic import runtime as runtime_module

    encoded = []
    hashed = []

    class ObservedPrompt(str):
        def encode(self, *args, **kwargs):
            encoded.append(len(self))
            return super().encode(*args, **kwargs)

    provider = _Provider()
    sink = InMemorySemanticInvocationAuditSink()
    runtime = _runtime(
        provider, audit_sink=sink,
        audit_limits=SemanticInvocationAuditLimits(maximum_prompt_utf8_bytes=consumed + 3),
    )
    if consumed:
        runtime._begin_invocation_audit(_invocation("seed"))
    prompt = ObservedPrompt("🌍" * 9_000)
    original_digest = runtime_module._digest_text
    original_audit_digest = runtime_module._audit_prompt_digest

    def observe_digest(value):
        if value is prompt:
            hashed.append(len(value))
        return original_digest(value)

    def observe_audit_digest(value):
        hashed.append(len(value))
        return original_audit_digest(value)

    monkeypatch.setattr(runtime_module, "_digest_text", observe_digest)
    monkeypatch.setattr(runtime_module, "_audit_prompt_digest", observe_audit_digest)
    invocation = _invocation().model_copy(update={"prompt": prompt})
    before = sink.snapshot()
    with pytest.raises(SemanticInvocationAuditRefusal, match="prompt limit"):
        runtime.invoke(invocation)
    assert encoded == []
    assert hashed == []
    assert provider.prompts == []
    assert sink.snapshot() == before
    assert runtime._invocation_audit_prompt_utf8_bytes == consumed
    assert runtime._invocation_audit_poisoned


def test_audit_prompt_hashes_bounded_chunks_with_exact_utf8_metadata(monkeypatch) -> None:
    from super_rag.semantic import runtime as runtime_module

    prompt = "aé界🌍" * 3_000
    expected_digest = "sha256:" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    updates = []
    encoded_characters = []
    original_sha256 = hashlib.sha256

    class ObservedPrompt(str):
        def __getitem__(self, key):
            return ObservedPrompt(super().__getitem__(key))

        def encode(self, *args, **kwargs):
            encoded_characters.append(len(self))
            return super().encode(*args, **kwargs)

    class ObservedHash:
        def __init__(self, value=b""):
            self.inner = original_sha256(value)

        def update(self, value):
            updates.append(len(value))
            self.inner.update(value)

        def hexdigest(self):
            return self.inner.hexdigest()

    monkeypatch.setattr(runtime_module.hashlib, "sha256", ObservedHash)
    sink = InMemorySemanticInvocationAuditSink()
    runtime = _runtime(_Provider(), audit_sink=sink)
    invocation = _invocation().model_copy(update={"prompt": ObservedPrompt(prompt)})
    runtime._begin_invocation_audit(invocation)
    event = sink.private_snapshot()[0]
    assert encoded_characters and max(encoded_characters) <= 4_096
    assert sum(encoded_characters) == len(prompt)
    assert updates and max(updates) <= 4 * 4_096
    assert sum(updates) == len(prompt.encode("utf-8"))
    assert event["prompt_digest"] == event["base_prompt_digest"] == expected_digest
    assert event["prompt_characters"] == event["base_prompt_characters"] == len(prompt)
    assert event["prompt_utf8_bytes"] == event["base_prompt_utf8_bytes"] == 30_000


def test_audit_prompt_hash_failure_poisons_without_consuming_capacity(monkeypatch) -> None:
    from super_rag.semantic import runtime as runtime_module

    def fail_hash(_):
        raise RuntimeError("invented hash failure")

    monkeypatch.setattr(runtime_module, "_audit_prompt_digest", fail_hash)
    sink = InMemorySemanticInvocationAuditSink()
    runtime = _runtime(_Provider(), audit_sink=sink)
    with pytest.raises(SemanticInvocationAuditRefusal, match="runtime is poisoned"):
        runtime._begin_invocation_audit(_invocation())
    assert sink.snapshot() == ()
    assert runtime._invocation_audit_event_count == 0
    assert runtime._invocation_audit_prompt_utf8_bytes == 0
    assert runtime._next_invocation_audit_event_ordinal == 1
    assert runtime._next_invocation_audit_invocation_ordinal == 1
    assert runtime._invocation_audit_poisoned


def test_invalid_surrogate_prompt_refuses_and_poisons_before_capture() -> None:
    sink = InMemorySemanticInvocationAuditSink()
    runtime = _runtime(_Provider(), audit_sink=sink)
    with pytest.raises(SemanticInvocationAuditRefusal):
        runtime._begin_invocation_audit(_invocation().model_copy(update={"prompt": "invalid \ud800"}))
    assert sink.snapshot() == ()
    assert runtime._invocation_audit_poisoned


def test_concurrent_prompt_capacity_admits_only_one_complete_event() -> None:
    sink = InMemorySemanticInvocationAuditSink()
    runtime = _runtime(
        _Provider(), audit_sink=sink,
        audit_limits=SemanticInvocationAuditLimits(maximum_prompt_utf8_bytes=4),
    )
    barrier = threading.Barrier(2)

    def begin():
        barrier.wait(timeout=3)
        try:
            return runtime._begin_invocation_audit(_invocation("🌍"))
        except SemanticInvocationAuditRefusal:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(begin) for _ in range(2)]
        results = [future.result(timeout=3) for future in futures]
    assert sorted(value for value in results if value is not None) == [1]
    assert len(sink.snapshot()) == 1
    assert runtime._invocation_audit_prompt_utf8_bytes == 4
    assert runtime._invocation_audit_event_count == 1


def test_application_creates_a_distinct_sink_at_each_session_boundary(monkeypatch) -> None:
    from super_rag.library import workflow
    from super_rag.library.contracts import QuestionSpec
    from super_rag.runtime.executor import CancellationToken

    class SessionBoundaryReachedError(Exception):
        pass

    application = workflow.DocumentLibraryApplication.__new__(workflow.DocumentLibraryApplication)
    application.semantic_pipeline_profile = SimpleNamespace(profile_id="invented-profile")
    application.writer_input_policy = "approved-claims.v2"
    application.retrieval_profile = object()
    application.codex_client_admission_policy = "exact-digest"
    application.semantic_provider_governor = None
    application.semantic_disclosure_authority = None
    application.authorized_figure_document_raw_digests = frozenset()
    limits = SemanticInvocationAuditLimits()
    application.semantic_invocation_audit_limits = limits
    sinks = []
    forwarded = []

    def factory():
        sink = InMemorySemanticInvocationAuditSink()
        sinks.append(sink)
        return sink

    def session_boundary(profile, **kwargs):
        assert profile is application.semantic_pipeline_profile
        forwarded.append(kwargs)
        raise SessionBoundaryReachedError

    application.semantic_invocation_audit_sink_factory = factory
    monkeypatch.setattr(workflow, "_question_figure_image_contract", lambda _: (3, "invented"))
    monkeypatch.setattr(workflow, "_caption_discovery_contract", lambda **_: False)
    monkeypatch.setattr(workflow, "build_semantic_pipeline_session", session_boundary)
    question = QuestionSpec(
        question_id="question:audit-sink", question="Where does the sink begin?", wiki_title="Audit sink",
    )
    for _ in range(2):
        with pytest.raises(SessionBoundaryReachedError):
            application._execute_question(
                None, None, None, selected_run_id="invented-run", session_id="invented-session",
                question=question, cancellation=CancellationToken(),
            )
    assert len(sinks) == 2 and sinks[0] is not sinks[1]
    assert [item["invocation_audit_sink"] for item in forwarded] == sinks
    assert all(item["invocation_audit_limits"] is limits for item in forwarded)
    assert all(item["writer_input_policy"] == "approved-claims.v2" for item in forwarded)
    application.semantic_invocation_audit_sink_factory = None
    with pytest.raises(SessionBoundaryReachedError):
        application._execute_question(
            None, None, None, selected_run_id="invented-run", session_id="invented-session",
            question=question, cancellation=CancellationToken(),
        )
    assert len(sinks) == 2 and forwarded[-1]["invocation_audit_sink"] is None


def test_owner_captures_exact_identity_and_complete_call_record() -> None:
    provider = _Provider()
    sink = InMemorySemanticInvocationAuditSink()
    prompt = "Use evidence: invented source fragment."
    disclosures = bind_semantic_source_disclosures(
        prompt=prompt,
        sources=(("doc:invented", "artifact:invented", "evidence_text", "invented source fragment", "invented source fragment"),),
    )
    invocation = _invocation(prompt).model_copy(
        update={
            "input_artifact_digests": ("sha256:" + "a" * 64,),
            "source_disclosures": disclosures,
        }
    )
    runtime = _runtime(provider, audit_sink=sink)

    result = runtime.invoke(invocation)
    events = sink.private_snapshot()
    started = events[0]
    owner_completed = next(event for event in events if event["event_kind"] == "owner_completed")
    attempt_record = next(
        event for event in events if event["event_kind"] == "attempt_record_captured"
    )
    disclosure_identity = json.loads(started["disclosure_identity_json"])

    assert started["ordered_artifact_digests"] == ["sha256:" + "a" * 64]
    assert disclosure_identity["entries"][0]["source_artifact_id"] == "artifact:invented"
    assert "source_text" not in disclosure_identity["entries"][0]
    assert started["provider_identity_json"] == json.dumps(
        provider.identity.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    )
    assert started["registered_binding_json"] is not None
    assert started["strict_output_schema_digest"].startswith("sha256:")
    assert owner_completed["result_invocation_digest"] == result.invocation_digest
    assert attempt_record["call_record_digest"].startswith("sha256:")
    assert json.loads(attempt_record["call_record_json"])["completed"] is True
    assert attempt_record["output_digest"] == result.output_digest
    assert attempt_record["output_characters"] == len('{"answer":"ok"}')
    assert attempt_record["output_utf8_bytes"] == len(b'{"answer":"ok"}')


def test_completed_cache_reuse_keeps_original_owner_link() -> None:
    provider = _Provider()
    sink = InMemorySemanticInvocationAuditSink()
    runtime = _runtime(provider, audit_sink=sink, reuse=True)

    first = runtime.invoke(_invocation())
    second = runtime.invoke(_invocation())
    events = sink.private_snapshot()
    started = [event for event in events if event["event_kind"] == "invocation_started"]
    reuse = next(event for event in events if event["event_kind"] == "completed_cache_reuse")

    assert first.invocation_digest == second.invocation_digest
    assert provider.prompts == ["invented question"]
    assert reuse["invocation_ordinal"] == started[1]["invocation_ordinal"]
    assert reuse["owner_invocation_ordinal"] == started[0]["invocation_ordinal"]


def test_reuse_owner_identity_distinguishes_equal_result_digests() -> None:
    provider = _Provider(('{"answer":"ok"}', '{"answer":"ok"}'))
    sink = InMemorySemanticInvocationAuditSink()
    runtime = _runtime(provider, audit_sink=sink, reuse=True)
    prompt = "Use invented evidence."

    def invocation(document_id: str) -> SemanticInvocation:
        disclosures = bind_semantic_source_disclosures(
            prompt=prompt,
            sources=((document_id, "artifact:invented", "evidence_text", "invented evidence", "invented evidence"),),
        )
        return _invocation(prompt).model_copy(update={"source_disclosures": disclosures})

    first, second = invocation("doc:first"), invocation("doc:second")
    first_result = runtime.invoke(first)
    second_result = runtime.invoke(second)
    assert first_result.invocation_digest == second_result.invocation_digest
    assert runtime._reuse_key(first) != runtime._reuse_key(second)
    runtime.invoke(second)
    runtime.invoke(first)
    events = sink.private_snapshot()
    owners = [event for event in events if event["event_kind"] == "owner_completed"]
    reuses = [event for event in events if event["event_kind"] == "completed_cache_reuse"]
    assert len(owners) == len(reuses) == 2
    assert provider.prompts == [prompt, prompt]
    assert [event["owner_invocation_ordinal"] for event in reuses] == [
        owners[1]["invocation_ordinal"], owners[0]["invocation_ordinal"]
    ]


def test_astral_artifact_metadata_refuses_oversize_before_dispatch() -> None:
    provider = _Provider()
    sink = InMemorySemanticInvocationAuditSink()
    runtime = _runtime(
        provider,
        audit_sink=sink,
        audit_limits=SemanticInvocationAuditLimits(maximum_event_metadata_utf8_bytes=80_000),
    )
    invocation = _invocation().model_copy(update={"input_artifact_digests": ("🌍" * 9_000,)})
    with pytest.raises(SemanticInvocationAuditRefusal, match="metadata limit"):
        runtime.invoke(invocation)
    assert provider.prompts == []
    assert sink.snapshot() == ()


def test_inflight_follower_owner_distinguishes_equal_result_digests() -> None:
    provider = _Provider(('{"answer":"ok"}', '{"answer":"ok"}'))
    sink = InMemorySemanticInvocationAuditSink()
    runtime = _runtime(provider, audit_sink=sink, reuse=True)
    prompt = "Use invented evidence."

    def invocation(document_id: str) -> SemanticInvocation:
        disclosures = bind_semantic_source_disclosures(
            prompt=prompt,
            sources=((document_id, "artifact:invented", "evidence_text", "invented evidence", "invented evidence"),),
        )
        return _invocation(prompt).model_copy(update={"source_disclosures": disclosures})

    first_result = runtime.invoke(invocation("doc:first"))
    entered, release = threading.Event(), threading.Event()
    provider.entered, provider.release = entered, release
    second = invocation("doc:second")
    with ThreadPoolExecutor(max_workers=2) as pool:
        owner_future = pool.submit(runtime.invoke, second)
        try:
            assert entered.wait(timeout=2)
            follower_future = pool.submit(runtime.invoke, second)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                if any(event["event_kind"] == "inflight_follower_joined" for event in sink.snapshot()):
                    break
                time.sleep(0.005)
            else:
                raise AssertionError("distinct-identity follower did not join")
        finally:
            release.set()
        owner, follower = owner_future.result(timeout=2), follower_future.result(timeout=2)
    assert first_result.invocation_digest == owner.invocation_digest == follower.invocation_digest
    events = sink.private_snapshot()
    owners = [event for event in events if event["event_kind"] == "owner_completed"]
    returned = next(event for event in events if event["event_kind"] == "inflight_follower_returned")
    assert len(owners) == 2 and provider.prompts == [prompt, prompt]
    assert returned["owner_invocation_ordinal"] == owners[1]["invocation_ordinal"]
    assert returned["owner_invocation_ordinal"] != owners[0]["invocation_ordinal"]
    assert returned["event_ordinal"] > owners[1]["event_ordinal"]


def test_inflight_follower_is_ordered_after_owner_completion() -> None:
    entered = threading.Event()
    release = threading.Event()
    provider = _Provider(entered=entered, release=release)
    sink = InMemorySemanticInvocationAuditSink()
    runtime = _runtime(provider, audit_sink=sink, reuse=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        owner_future = pool.submit(runtime.invoke, _invocation())
        assert entered.wait(timeout=2)
        follower_future = pool.submit(runtime.invoke, _invocation())
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if any(event["event_kind"] == "inflight_follower_joined" for event in sink.snapshot()):
                break
            time.sleep(0.005)
        else:
            raise AssertionError("follower did not join the active owner")
        release.set()
        owner = owner_future.result(timeout=2)
        follower = follower_future.result(timeout=2)

    events = sink.private_snapshot()
    owner_done = next(event for event in events if event["event_kind"] == "owner_completed")
    follower_returned = next(
        event for event in events if event["event_kind"] == "inflight_follower_returned"
    )
    assert owner.invocation_digest == follower.invocation_digest
    assert provider.prompts == ["invented question"]
    assert owner_done["event_ordinal"] < follower_returned["event_ordinal"]
    assert follower_returned["owner_invocation_ordinal"] == owner_done["invocation_ordinal"]


def test_retry_records_distinct_base_and_actual_attempt_prompts() -> None:
    provider = _Provider(("not json", '{"answer":"recovered"}'))
    sink = InMemorySemanticInvocationAuditSink()
    result = _runtime(provider, audit_sink=sink, retries=1).invoke(_invocation())
    events = sink.private_snapshot()
    starts = [event for event in events if event["event_kind"] == "invocation_started"]
    prompts = [event for event in events if event["event_kind"] == "attempt_prompt_prepared"]
    records = [event for event in events if event["event_kind"] == "attempt_record_captured"]

    assert result.proposal.answer == "recovered"
    assert starts[0]["captured_prompt"] == "invented question"
    assert [event["captured_prompt"] for event in prompts] == provider.prompts
    assert prompts[0]["captured_prompt"] != prompts[1]["captured_prompt"]
    assert [event["attempt_ordinal"] for event in prompts] == [1, 2]
    assert records[0]["failure_code"] == "invalid_output"
    assert records[0]["validation_failure_codes"]
    assert records[1]["failure_code"] is None
    assert records[0]["call_record_digest"] != records[1]["call_record_digest"]


def test_audit_sink_failure_poisoning_prevents_return_cache_and_retry() -> None:
    provider = _Provider()
    runtime = _runtime(provider, audit_sink=_FailingAuditSink("owner_completed"), reuse=True)

    with pytest.raises(SemanticInvocationAuditRefusal):
        runtime.invoke(_invocation())
    assert provider.prompts == ["invented question"]
    assert runtime._completed_invocations == {}
    with pytest.raises(SemanticInvocationAuditRefusal):
        runtime.invoke(_invocation())
    assert provider.prompts == ["invented question"]


def test_cancelled_provider_attempt_is_recorded_without_retry() -> None:
    provider = _Provider(error=SemanticProviderCancelledError("invented cancellation"))
    sink = InMemorySemanticInvocationAuditSink()
    runtime = _runtime(provider, audit_sink=sink, retries=1)

    with pytest.raises(SemanticCancellationError):
        runtime.invoke(_invocation())

    records = [
        event
        for event in sink.private_snapshot()
        if event["event_kind"] == "attempt_record_captured"
    ]
    assert provider.prompts == ["invented question"]
    assert len(records) == 1
    assert records[0]["failure_code"] == "cancelled"


def test_prompt_and_metadata_bounds_refuse_before_provider_dispatch() -> None:
    prompt_provider = _Provider()
    prompt_runtime = _runtime(
        prompt_provider,
        audit_sink=InMemorySemanticInvocationAuditSink(),
        audit_limits=SemanticInvocationAuditLimits(maximum_prompt_utf8_bytes=5),
    )
    with pytest.raises(SemanticInvocationAuditRefusal, match="prompt limit"):
        prompt_runtime.invoke(_invocation("too long"))
    assert prompt_provider.prompts == []

    metadata_provider = _Provider()
    metadata_runtime = _runtime(
        metadata_provider,
        audit_sink=InMemorySemanticInvocationAuditSink(),
        audit_limits=SemanticInvocationAuditLimits(
            maximum_event_metadata_utf8_bytes=5_000,
            maximum_metadata_utf8_bytes=20_000,
        ),
    )
    prompt = "source " + ("s" * 700) + " end"
    disclosures = bind_semantic_source_disclosures(
        prompt=prompt,
        sources=(("doc:" + ("d" * 296), "artifact:" + ("a" * 491), "evidence_text", "s" * 700, "s" * 700),),
    )
    with pytest.raises(SemanticInvocationAuditRefusal, match="identity exceeds"):
        metadata_runtime.invoke(_invocation(prompt).model_copy(update={"source_disclosures": disclosures}))
    assert metadata_provider.prompts == []

    event_provider = _Provider()
    event_sink = InMemorySemanticInvocationAuditSink()
    event_runtime = _runtime(
        event_provider,
        audit_sink=event_sink,
        audit_limits=SemanticInvocationAuditLimits(maximum_events=1),
    )
    with pytest.raises(SemanticInvocationAuditRefusal, match="event limit"):
        event_runtime.invoke(_invocation())
    assert event_provider.prompts == []
    assert len(event_sink.snapshot()) == 1

    measured_runtime = _runtime(_Provider(), audit_sink=InMemorySemanticInvocationAuditSink())
    measured_runtime._begin_invocation_audit(_invocation())
    first_event_metadata = measured_runtime._invocation_audit_metadata_utf8_bytes
    aggregate_provider = _Provider()
    aggregate_sink = InMemorySemanticInvocationAuditSink()
    aggregate_runtime = _runtime(
        aggregate_provider,
        audit_sink=aggregate_sink,
        audit_limits=SemanticInvocationAuditLimits(maximum_metadata_utf8_bytes=first_event_metadata),
    )
    with pytest.raises(SemanticInvocationAuditRefusal, match="metadata limit"):
        aggregate_runtime.invoke(_invocation())
    assert aggregate_provider.prompts == []
    assert len(aggregate_sink.snapshot()) == 1


def test_figure_binding_and_stage_are_captured_even_when_dispatch_is_refused() -> None:
    provider = _Provider(identity=_figure_identity())
    sink = InMemorySemanticInvocationAuditSink()
    image_digest = "sha256:" + "b" * 64
    document_digest = "sha256:" + "a" * 64
    binding = {
        "generation_id": "generation:invented",
        "document_id": "doc:invented",
        "document_raw_digest": document_digest,
        "figure_element_id": "figure:1",
        "caption_element_id": "caption:1",
        "caption_evidence_id": "evidence:caption",
        "image_sha256": image_digest,
        "asset_id": "marker-figure-" + "b" * 64,
    }
    prompt = "Caption evidence: invented caption."
    disclosures = bind_semantic_source_disclosures(
        prompt=prompt,
        sources=(("doc:invented", "evidence:caption", "evidence_text", "invented caption", "invented caption"),),
    )
    invocation = SemanticInvocation(
        request_id="request:figure",
        task_id="wrong-task-id",
        task_kind=SemanticTaskKind.figure_interpretation,
        prompt=prompt,
        input_artifact_digests=(image_digest,),
        image_path=Path("/invented/figure.png"),
        image_sha256=image_digest,
        figure_document_raw_digest=document_digest,
        figure_source_binding=binding,
        figure_call_stage="early",
        source_disclosures=disclosures,
    )
    runtime = _runtime(
        provider,
        audit_sink=sink,
        task_kind=SemanticTaskKind.figure_interpretation,
        allowed_figures=frozenset({document_digest}),
    )

    with pytest.raises(SemanticPreDispatchRejectedError, match="canonical image task id"):
        runtime.invoke(invocation)
    started = sink.private_snapshot()[0]
    assert json.loads(started["figure_source_binding_json"])["asset_id"] == binding["asset_id"]
    assert started["figure_call_stage"] == "early"
    assert provider.prompts == []
