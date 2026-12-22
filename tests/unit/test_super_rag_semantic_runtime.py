from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from super_rag.answer_trace import AnswerTrace, bind_trace, unbind_trace, use_trace
from super_rag.benchmarking.pilot_trace_frames import (
    TraceFrameCaptureIdentity,
    capture_trace_frames,
)
from super_rag.semantic.concurrency import (
    ProviderConcurrencyGovernor,
    SemanticWaveLeaseState,
)
from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticDisclosureClass,
    SemanticLocality,
    SemanticProviderKind,
    SemanticTaskBinding,
    SemanticTaskKind,
)
from super_rag.semantic.profiles import (
    CODEX_SEMANTIC_PROFILE_V50,
    CODEX_SEMANTIC_PROFILE_V82,
    CODEX_SEMANTIC_PROFILE_V83,
    build_semantic_pipeline_session,
)
from super_rag.semantic.providers import (
    SemanticProviderReadiness,
    SemanticProviderResponse,
    SemanticProviderUnavailableError,
    SemanticProviderUsage,
)
from super_rag.semantic.runtime import (
    InMemorySemanticCallRecordSink,
    SemanticBudgetExceededError,
    SemanticCancellationError,
    SemanticDisclosureAuthority,
    SemanticInvalidOutputError,
    SemanticInvocation,
    SemanticPreDispatchRejectedError,
    SemanticRuntime,
    SemanticRuntimeBudget,
    SemanticTaskRegistration,
    bind_semantic_source_disclosures,
    strict_output_schema,
)
from super_rag.semantic.testing import StubSemanticProvider, StubSemanticResponse


class _Output(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    answer: str = Field(min_length=1, max_length=100)


def test_v83_session_uses_the_updated_client_for_primary_draft_and_figure_tasks() -> None:
    authorized = frozenset({"sha256:" + "a" * 64})
    previous = build_semantic_pipeline_session(
        CODEX_SEMANTIC_PROFILE_V82, authorized_figure_document_raw_digests=authorized
    )
    successor = build_semantic_pipeline_session(
        CODEX_SEMANTIC_PROFILE_V83, authorized_figure_document_raw_digests=authorized
    )
    for kind, model, effort in (
        (SemanticTaskKind.question_plan, "gpt-6-luna", "xhigh"),
        (SemanticTaskKind.answer_draft, "gpt-6-sol", "high"),
        (SemanticTaskKind.figure_interpretation, "gpt-6-sol", "high"),
    ):
        old_identity = previous.runtime.provider_for_task(kind).identity
        identity = successor.runtime.provider_for_task(kind).identity
        assert identity.client_revision == "0.159.0"
        assert identity.client_digest == (
            "sha256:ccd1b9441d35ce30102059c78514a125d676e6765ea1d001033e8cbe88718314"
        )
        assert identity.requested_model_id == model
        assert identity.reasoning_effort == effort
        assert identity.model_dump(exclude={"client_revision", "client_digest"}) == (
            old_identity.model_dump(exclude={"client_revision", "client_digest"})
        )


@pytest.mark.parametrize("profile", (CODEX_SEMANTIC_PROFILE_V82, CODEX_SEMANTIC_PROFILE_V83))
@pytest.mark.parametrize("document_count", (0, 6))
def test_caption_pilot_session_rejects_document_rosters_outside_one_to_five(
    profile, document_count: int,
) -> None:
    with pytest.raises(ValueError, match="one to five authorized figure documents"):
        build_semantic_pipeline_session(
            profile,
            authorized_figure_document_raw_digests=frozenset(
                f"sha256:{index:064x}" for index in range(document_count)
            ),
        )


@pytest.mark.parametrize("profile", (CODEX_SEMANTIC_PROFILE_V82, CODEX_SEMANTIC_PROFILE_V83))
@pytest.mark.parametrize("image_cap", (-1, 4, True))
def test_caption_pilot_session_rejects_image_permissions_outside_zero_to_three(
    profile, image_cap,
) -> None:
    with pytest.raises(ValueError, match="integer from zero to three"):
        build_semantic_pipeline_session(
            profile,
            authorized_figure_document_raw_digests=frozenset({"sha256:" + "a" * 64}),
            maximum_figure_images_per_request=image_cap,
        )


@pytest.mark.parametrize("profile", (CODEX_SEMANTIC_PROFILE_V82, CODEX_SEMANTIC_PROFILE_V83))
@pytest.mark.parametrize(
    ("image_cap", "authorized", "expected_error"),
    (
        (0, True, "no permission to dispatch figure images"),
        (3, False, "outside the authorized five-document pilot"),
        (3, True, "requires authenticated source binding and stage"),
    ),
)
def test_caption_pilot_rejects_unpermitted_or_unbound_images_before_provider_dispatch(
    profile, image_cap: int, authorized: bool, expected_error: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_digest = "sha256:" + "a" * 64
    image_digest = "sha256:" + "b" * 64
    session = build_semantic_pipeline_session(
        profile,
        authorized_figure_document_raw_digests=frozenset(
            {document_digest if authorized else "sha256:" + "c" * 64}
        ),
        maximum_figure_images_per_request=image_cap,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("A rejected figure must never reach the provider.")

    monkeypatch.setattr(
        "super_rag.semantic.codex_cli.CodexCliSemanticProvider.invoke", forbidden
    )
    monkeypatch.setattr(
        "super_rag.semantic.codex_cli.CodexCliSemanticProvider.invoke_with_image", forbidden
    )
    with pytest.raises(SemanticPreDispatchRejectedError, match=expected_error):
        session.runtime.invoke(
            SemanticInvocation(
                request_id="request:caption-pilot",
                task_id="task:unbound-image",
                task_kind=SemanticTaskKind.figure_interpretation,
                prompt="Read this figure.",
                input_artifact_digests=(image_digest,),
                image_path=Path("/synthetic/unused.png"),
                image_sha256=image_digest,
                figure_document_raw_digest=document_digest,
            )
        )


def _identity() -> ModelExecutionIdentity:
    return ModelExecutionIdentity(
        provider=SemanticProviderKind.test_stub,
        requested_model_id="stub-model",
        locality=SemanticLocality.in_process_test,
        client_name="semantic-test-stub",
        client_revision="1",
        client_digest="sha256:" + "1" * 64,
    )


def _binding(*, retries: int = 0) -> SemanticTaskBinding:
    return SemanticTaskBinding(
        task_kind=SemanticTaskKind.answer_draft,
        task_contract_version="answer-draft.test.v1",
        prompt_version="answer-draft-prompt.test.v1",
        output_schema_version="answer-draft-schema.test.v1",
        maximum_input_chars=1_000,
        maximum_output_chars=1_000,
        timeout_seconds=1,
        maximum_retries=retries,
        disclosure_class=SemanticDisclosureClass.synthetic_test,
    )


def _runtime(
    provider: StubSemanticProvider,
    *,
    retries: int = 0,
    budget: SemanticRuntimeBudget | None = None,
    sink: InMemorySemanticCallRecordSink | None = None,
    enable_exact_in_run_reuse: bool = False,
    provider_governor: ProviderConcurrencyGovernor | None = None,
    disclosure_authority: SemanticDisclosureAuthority | None = None,
    task_providers: dict[SemanticTaskKind, StubSemanticProvider] | None = None,
    registrations: tuple[Any, ...] | None = None,
    pre_dispatch_guard: Any | None = None,
    durable_attempt_runner: Any | None = None,
) -> SemanticRuntime:
    return SemanticRuntime(
        semantic_profile_id="semantic-test-profile.v1",
        provider=provider,
        registrations=registrations
        or (
            SemanticTaskRegistration(
                binding=_binding(retries=retries),
                output_model=_Output,
            ),
        ),
        budget=budget or SemanticRuntimeBudget(maximum_attempts=4, maximum_completed_calls=2),
        call_record_sink=sink,
        enable_exact_in_run_reuse=enable_exact_in_run_reuse,
        provider_governor=provider_governor,
        disclosure_authority=disclosure_authority,
        task_providers=task_providers,
        pre_dispatch_guard=pre_dispatch_guard,
        durable_attempt_runner=durable_attempt_runner,
    )


def _authority() -> SemanticDisclosureAuthority:
    return SemanticDisclosureAuthority(
        authority_id="authority:test",
        authority_digest="sha256:" + "a" * 64,
        session_nonce_digest="sha256:" + "b" * 64,
    )


def test_task_provider_routes_answer_draft_and_keeps_primary_for_other_tasks() -> None:
    primary = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"primary"}'),),
    )
    answer_draft_identity = _identity().model_copy(update={"requested_model_id": "draft-model"})
    answer_draft_provider = StubSemanticProvider(
        identity=answer_draft_identity,
        responses=(StubSemanticResponse(output_json='{"answer":"draft"}'),),
    )
    registrations = (
        SemanticTaskRegistration(binding=_binding(), output_model=_Output),
        SemanticTaskRegistration(
            binding=_binding().model_copy(
                update={
                    "task_kind": SemanticTaskKind.evidence_assessment,
                    "task_contract_version": "evidence-assessment.test.v1",
                    "prompt_version": "evidence-assessment-prompt.test.v1",
                    "output_schema_version": "evidence-assessment-schema.test.v1",
                }
            ),
            output_model=_Output,
        ),
    )
    task_providers = {SemanticTaskKind.answer_draft: answer_draft_provider}
    runtime = _runtime(
        primary,
        registrations=registrations,
        sink=InMemorySemanticCallRecordSink(),
        task_providers=task_providers,
        enable_exact_in_run_reuse=True,
    )
    task_providers.clear()
    draft_invocation = SemanticInvocation(
        request_id="request:task-provider-routing",
        task_id="task:answer-draft",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="final dossier",
    )

    draft_result = runtime.invoke(draft_invocation)
    reused_result = runtime.invoke(draft_invocation)
    assessment_result = runtime.invoke(
        SemanticInvocation(
            request_id="request:task-provider-routing",
            task_id="task:evidence-assessment",
            task_kind=SemanticTaskKind.evidence_assessment,
            prompt="bounded evidence",
        )
    )

    assert runtime.task_providers[SemanticTaskKind.answer_draft] is answer_draft_provider
    assert answer_draft_provider.invocation_count == 1
    assert primary.invocation_count == 1
    assert draft_result.provenance.execution_identity == answer_draft_identity
    assert assessment_result.provenance.execution_identity == primary.identity
    assert reused_result == draft_result
    assert [record.requested_model_id for record in runtime.call_record_sink.records] == [
        "draft-model",
        "draft-model",
        "stub-model",
    ]
    assert runtime.call_record_sink.records[1].provider_call is False


def test_task_provider_identity_is_part_of_the_exact_reuse_key() -> None:
    primary = StubSemanticProvider(identity=_identity(), responses=())
    invocation = SemanticInvocation(
        request_id="request:task-provider-key",
        task_id="task:answer-draft",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="final dossier",
    )

    def runtime_for(model_id: str) -> SemanticRuntime:
        provider = StubSemanticProvider(
            identity=_identity().model_copy(update={"requested_model_id": model_id}),
            responses=(),
        )
        return _runtime(
            primary,
            task_providers={SemanticTaskKind.answer_draft: provider},
        )

    assert runtime_for("draft-model-a")._reuse_key(invocation) != runtime_for(
        "draft-model-b"
    )._reuse_key(invocation)


def test_preflight_checks_primary_and_task_provider_and_fails_closed() -> None:
    class _CountingPreflightStub(StubSemanticProvider):
        def __init__(self, *, identity: ModelExecutionIdentity, ready: bool) -> None:
            super().__init__(identity=identity, responses=())
            self.ready = ready
            self.preflight_count = 0

        def preflight(self) -> SemanticProviderReadiness:
            self.preflight_count += 1
            return SemanticProviderReadiness(
                ready=self.ready,
                execution_identity=self.identity,
                observed_client_revision=self.identity.client_revision,
                failure_code=None if self.ready else "task_provider_unavailable",
            )

    primary = _CountingPreflightStub(identity=_identity(), ready=True)
    task_identity = _identity().model_copy(update={"requested_model_id": "draft-model"})
    task_provider = _CountingPreflightStub(identity=task_identity, ready=False)
    runtime = _runtime(
        primary,
        task_providers={SemanticTaskKind.answer_draft: task_provider},
    )

    readiness = runtime.preflight()

    assert primary.preflight_count == 1
    assert task_provider.preflight_count == 1
    assert readiness.ready is False
    assert readiness.execution_identity == task_identity
    assert readiness.failure_code == "task_provider_unavailable"


def test_pre_dispatch_guard_receives_the_effective_task_provider_identity() -> None:
    primary = StubSemanticProvider(identity=_identity(), responses=())
    task_identity = _identity().model_copy(update={"requested_model_id": "draft-model"})
    task_provider = StubSemanticProvider(identity=task_identity, responses=())
    observed_identities: list[ModelExecutionIdentity] = []
    sink = InMemorySemanticCallRecordSink()

    def reject(context: Any) -> None:
        observed_identities.append(context.provider_identity)
        raise SemanticPreDispatchRejectedError("provider identity observed")

    runtime = _runtime(
        primary,
        task_providers={SemanticTaskKind.answer_draft: task_provider},
        pre_dispatch_guard=reject,
        sink=sink,
    )

    with pytest.raises(SemanticPreDispatchRejectedError, match="provider identity observed"):
        runtime.invoke(
            SemanticInvocation(
                request_id="request:task-provider-guard",
                task_id="task:answer-draft",
                task_kind=SemanticTaskKind.answer_draft,
                prompt="final dossier",
            )
        )

    assert observed_identities == [task_identity]
    assert task_provider.invocation_count == 0
    assert sink.records[0].provider_call is False
    assert sink.records[0].requested_model_id == "draft-model"


def test_durable_runner_receives_the_effective_task_provider() -> None:
    class _Handle:
        response = SemanticProviderResponse(output_json='{"answer":"draft"}')

    class _RecordingDurableRunner:
        def __init__(self) -> None:
            self.provider: Any | None = None
            self.completed = False

        def invoke(self, **kwargs: Any) -> _Handle:
            self.provider = kwargs["provider"]
            return _Handle()

        def complete(self, _handle: _Handle) -> None:
            self.completed = True

    primary = StubSemanticProvider(identity=_identity(), responses=())
    task_identity = _identity().model_copy(update={"requested_model_id": "draft-model"})
    task_provider = StubSemanticProvider(identity=task_identity, responses=())
    durable_runner = _RecordingDurableRunner()
    sink = InMemorySemanticCallRecordSink()
    runtime = _runtime(
        primary,
        task_providers={SemanticTaskKind.answer_draft: task_provider},
        durable_attempt_runner=durable_runner,
        sink=sink,
    )

    result = runtime.invoke(
        SemanticInvocation(
            request_id="request:task-provider-durable",
            task_id="task:answer-draft",
            task_kind=SemanticTaskKind.answer_draft,
            prompt="final dossier",
        )
    )

    assert durable_runner.provider is task_provider
    assert durable_runner.completed is True
    assert result.provenance.execution_identity == task_identity
    assert sink.records[0].requested_model_id == "draft-model"
    assert primary.invocation_count == 0
    assert task_provider.invocation_count == 0


def test_task_provider_override_requires_a_registered_task() -> None:
    primary = StubSemanticProvider(identity=_identity(), responses=())
    task_provider = StubSemanticProvider(identity=_identity(), responses=())

    with pytest.raises(ValueError, match="unregistered semantic task"):
        _runtime(
            primary,
            task_providers={SemanticTaskKind.evidence_assessment: task_provider},
        )


def _redigest_disclosure_payload(payload: dict[str, Any]) -> None:
    disclosure = payload["disclosure"]
    disclosure.pop("disclosure_digest", None)
    disclosure["disclosure_digest"] = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(
                disclosure,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()
    )


def _rebind_disclosure_payload(payload: dict[str, Any]) -> None:
    binding = {
        key: payload[key]
        for key in (
            "request_id",
            "task_id",
            "task_kind",
            "semantic_profile_id",
            "provider",
            "requested_model_id",
            "prompt_version",
            "output_schema_version",
            "attempt_count",
            "provider_call",
            "input_digest",
            "provider_started_ns",
            "provider_completed_ns",
        )
    }
    payload["disclosure"]["call_binding_digest"] = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(
                binding,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()
    )
    _redigest_disclosure_payload(payload)


def _source_invocation(
    *,
    request_id: str = "request:source",
    task_id: str = "task:source",
    document_id: str = "document:one",
) -> SemanticInvocation:
    source_text = "Exact source with Unicode: café."
    prompt_fragment = json.dumps(source_text, ensure_ascii=False)
    prompt = f"SOURCE\n{prompt_fragment}\nEND"
    return SemanticInvocation(
        request_id=request_id,
        task_id=task_id,
        task_kind=SemanticTaskKind.answer_draft,
        prompt=prompt,
        source_disclosures=bind_semantic_source_disclosures(
            prompt=prompt,
            sources=((document_id, "evidence:one", "evidence_text", source_text, prompt_fragment),),
            search_start=prompt.index("SOURCE"),
        ),
    )


class _BlockingProvider(StubSemanticProvider):
    def __init__(self, *, fail: bool = False, delay: float = 0) -> None:
        super().__init__(
            identity=_identity(),
            responses=tuple(
                StubSemanticResponse(output_json='{"answer":"grounded"}') for _ in range(8)
            ),
        )
        self.started = threading.Event()
        self.release = threading.Event()
        self.fail = fail
        self.delay = delay
        self.active = 0
        self.maximum_active = 0
        self._active_lock = threading.Lock()

    def invoke(self, **kwargs: Any) -> SemanticProviderResponse:
        with self._active_lock:
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
        self.started.set()
        try:
            if self.delay:
                time.sleep(self.delay)
            else:
                self.release.wait(timeout=1)
            if self.fail:
                self.invocation_count += 1
                raise SemanticProviderUnavailableError("provider_unavailable")
            return super().invoke(**kwargs)
        finally:
            with self._active_lock:
                self.active -= 1


def test_runtime_validates_typed_output_and_records_only_digests() -> None:
    sink = InMemorySemanticCallRecordSink()
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"grounded"}'),),
    )
    runtime = _runtime(provider, sink=sink)

    result = runtime.invoke(
        SemanticInvocation(
            request_id="request:one",
            task_id="task:one",
            task_kind=SemanticTaskKind.answer_draft,
            prompt="private question and private evidence",
            input_artifact_digests=("sha256:" + "2" * 64,),
        )
    )

    assert result.proposal == _Output(answer="grounded")
    assert result.provenance.execution_identity == _identity()
    assert result.attempt_count == 1
    assert len(sink.records) == 1
    dumped = sink.records[0].model_dump_json()
    assert "private question" not in dumped
    assert "private evidence" not in dumped
    assert sink.records[0].input_digest.startswith("sha256:")
    assert sink.records[0].output_digest.startswith("sha256:")


def test_source_disclosure_binds_exact_prompt_span_without_retaining_text() -> None:
    sink = InMemorySemanticCallRecordSink()
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"grounded"}'),),
    )
    invocation = _source_invocation()
    runtime = _runtime(
        provider,
        sink=sink,
        disclosure_authority=_authority(),
    )

    runtime.invoke(invocation)

    disclosure = sink.records[0].disclosure
    assert disclosure is not None
    assert disclosure.authority == _authority()
    assert disclosure.provider_invocation_started is True
    assert disclosure.disclosed_characters == len("Exact source with Unicode: café.")
    assert (
        disclosure.entries[0].prompt_fragment_characters > disclosure.entries[0].source_characters
    )
    dumped = sink.records[0].model_dump_json()
    assert "Exact source" not in dumped
    assert "café" not in dumped


def test_full_corpus_disclosures_remain_exact_above_one_thousand_sources() -> None:
    source_texts = tuple(f"document-{index:04d}.pdf" for index in range(1_005))
    prompt_fragments = tuple(json.dumps(item) for item in source_texts)
    prompt = "PINNED CORPUS DOCUMENT NAMES\n" + "\n".join(prompt_fragments)
    disclosures = bind_semantic_source_disclosures(
        prompt=prompt,
        sources=tuple(
            (
                f"document:{index:04d}",
                f"corpus-document-name:document:{index:04d}",
                "document_name",
                source_text,
                prompt_fragment,
            )
            for index, (source_text, prompt_fragment) in enumerate(
                zip(source_texts, prompt_fragments, strict=True)
            )
        ),
        search_start=prompt.index("PINNED CORPUS DOCUMENT NAMES"),
    )

    invocation = SemanticInvocation(
        request_id="request:full-corpus",
        task_id="task:full-corpus",
        task_kind=SemanticTaskKind.answer_draft,
        prompt=prompt,
        source_disclosures=disclosures,
    )
    sink = InMemorySemanticCallRecordSink()
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"grounded"}'),),
    )
    runtime = SemanticRuntime(
        semantic_profile_id="semantic-test-profile.v1",
        provider=provider,
        registrations=(
            SemanticTaskRegistration(
                binding=_binding().model_copy(update={"maximum_input_chars": 100_000}),
                output_model=_Output,
            ),
        ),
        budget=SemanticRuntimeBudget(maximum_attempts=2, maximum_completed_calls=1),
        call_record_sink=sink,
        disclosure_authority=_authority(),
    )

    runtime.invoke(invocation)

    assert len(invocation.source_disclosures) == 1_005
    assert sink.records[0].disclosure is not None
    assert len(sink.records[0].disclosure.entries) == 1_005


def test_source_disclosure_rejects_a_prompt_span_digest_mismatch() -> None:
    invocation = _source_invocation()
    disclosure = invocation.source_disclosures[0].model_copy(
        update={"prompt_fragment_digest": "sha256:" + "0" * 64}
    )

    with pytest.raises(ValueError, match="transformation differs"):
        SemanticInvocation(
            request_id=invocation.request_id,
            task_id=invocation.task_id,
            task_kind=invocation.task_kind,
            prompt=invocation.prompt,
            source_disclosures=(disclosure,),
        )


def test_schema_retry_counts_the_same_source_disclosure_for_each_provider_attempt() -> None:
    sink = InMemorySemanticCallRecordSink()
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(
            StubSemanticResponse(output_json='{"wrong":"shape"}'),
            StubSemanticResponse(output_json='{"answer":"grounded"}'),
        ),
    )
    runtime = _runtime(
        provider,
        retries=1,
        sink=sink,
        disclosure_authority=_authority(),
    )

    runtime.invoke(_source_invocation())

    assert len(sink.records) == 2
    assert [record.failure_code for record in sink.records] == ["invalid_output", None]
    assert all(
        record.disclosure is not None
        and record.disclosure.provider_invocation_started
        and record.disclosure.disclosed_characters == len("Exact source with Unicode: café.")
        for record in sink.records
    )
    assert sink.records[0].disclosure is not None
    assert sink.records[1].disclosure is not None
    assert (
        sink.records[0].disclosure.disclosure_digest != sink.records[1].disclosure.disclosure_digest
    )


def test_reuse_records_zero_disclosure_and_manifest_identity_prevents_cross_document_reuse() -> (
    None
):
    sink = InMemorySemanticCallRecordSink()
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(
            StubSemanticResponse(output_json='{"answer":"first"}'),
            StubSemanticResponse(output_json='{"answer":"second"}'),
        ),
    )
    runtime = _runtime(
        provider,
        sink=sink,
        enable_exact_in_run_reuse=True,
        disclosure_authority=_authority(),
    )
    first = _source_invocation()

    runtime.invoke(first)
    runtime.invoke(first)
    runtime.invoke(
        _source_invocation(
            request_id="request:source-two",
            task_id="task:source-two",
            document_id="document:two",
        )
    )

    assert provider.invocation_count == 2
    assert [record.provider_call for record in sink.records] == [True, False, True]
    reused_disclosure = sink.records[1].disclosure
    assert reused_disclosure is not None
    assert reused_disclosure.provider_invocation_started is False
    assert reused_disclosure.disclosed_characters == 0


def test_call_disclosure_cannot_be_transplanted_to_another_call_identity() -> None:
    sink = InMemorySemanticCallRecordSink()
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"grounded"}'),),
    )
    runtime = _runtime(
        provider,
        sink=sink,
        disclosure_authority=_authority(),
    )
    runtime.invoke(_source_invocation())
    payload = sink.records[0].model_dump(mode="python")
    payload["task_id"] = "task:other"

    with pytest.raises(ValueError, match="belongs to another call attempt"):
        type(sink.records[0]).model_validate(payload)


def test_durable_disclosure_rejects_a_span_beyond_provider_input() -> None:
    sink = InMemorySemanticCallRecordSink()
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"grounded"}'),),
    )
    _runtime(provider, sink=sink, disclosure_authority=_authority()).invoke(_source_invocation())
    payload = sink.records[0].model_dump(mode="python")
    entry = payload["disclosure"]["entries"][0]
    entry["prompt_end"] = payload["input_chars"] + 1
    entry["prompt_fragment_characters"] = entry["prompt_end"] - entry["prompt_start"]
    payload["disclosure"]["transmitted_characters"] = entry["prompt_fragment_characters"]
    _redigest_disclosure_payload(payload)

    with pytest.raises(ValueError, match="span exceeds the provider input"):
        type(sink.records[0]).model_validate(payload)


def test_durable_disclosure_rejects_overlapping_spans() -> None:
    sink = InMemorySemanticCallRecordSink()
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"grounded"}'),),
    )
    _runtime(provider, sink=sink, disclosure_authority=_authority()).invoke(_source_invocation())
    payload = sink.records[0].model_dump(mode="python")
    first = payload["disclosure"]["entries"][0]
    payload["disclosure"]["entries"] = [dict(first), dict(first)]
    payload["disclosure"]["disclosed_characters"] *= 2
    payload["disclosure"]["transmitted_characters"] *= 2
    _redigest_disclosure_payload(payload)

    with pytest.raises(ValueError, match="spans overlap or are unordered"):
        type(sink.records[0]).model_validate(payload)


def test_durable_disclosure_rejects_changed_verbatim_character_count() -> None:
    sink = InMemorySemanticCallRecordSink()
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"grounded"}'),),
    )
    _runtime(provider, sink=sink, disclosure_authority=_authority()).invoke(_source_invocation())
    payload = sink.records[0].model_dump(mode="python")
    entry = payload["disclosure"]["entries"][0]
    entry["transformation"] = "verbatim"
    entry["source_characters"] += 1
    payload["disclosure"]["disclosed_characters"] += 1
    _redigest_disclosure_payload(payload)

    with pytest.raises(ValueError, match="changed the source character count"):
        type(sink.records[0]).model_validate(payload)


def test_durable_disclosure_rejects_reversed_provider_timestamps() -> None:
    sink = InMemorySemanticCallRecordSink()
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"grounded"}'),),
    )
    _runtime(provider, sink=sink, disclosure_authority=_authority()).invoke(_source_invocation())
    payload = sink.records[0].model_dump(mode="python")
    payload["provider_completed_ns"] = payload["provider_started_ns"] - 1
    _rebind_disclosure_payload(payload)

    with pytest.raises(ValueError, match="completion precedes its start"):
        type(sink.records[0]).model_validate(payload)


def test_runtime_reuses_an_exact_completed_invocation_without_a_provider_call() -> None:
    sink = InMemorySemanticCallRecordSink()
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"grounded"}'),),
    )
    runtime = _runtime(provider, sink=sink, enable_exact_in_run_reuse=True)
    invocation = SemanticInvocation(
        request_id="request:reuse",
        task_id="task:reuse",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="identical bounded input",
        input_artifact_digests=("sha256:" + "2" * 64,),
    )

    from super_rag.semantic.runtime import observe_provider_dispatches

    with observe_provider_dispatches() as initial_dispatches:
        first = runtime.invoke(invocation)
    with observe_provider_dispatches() as reused_dispatches:
        reused = runtime.invoke(invocation)
    assert initial_dispatches == [True]
    assert reused_dispatches == [False]

    assert reused == first
    assert provider.invocation_count == 1
    assert runtime.completed_call_count == 1
    assert len(sink.records) == 2
    assert sink.records[0].provider_call is True
    assert sink.records[1].provider_call is False
    assert sink.records[1].reused_from_invocation_digest == first.invocation_digest


def test_runtime_single_flights_identical_inflight_invocations() -> None:
    sink = InMemorySemanticCallRecordSink()
    provider = _BlockingProvider()
    runtime = _runtime(provider, sink=sink, enable_exact_in_run_reuse=True)
    first = SemanticInvocation(
        request_id="request:single-flight",
        task_id="task:owner",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="one exact bounded input",
    )
    follower = first.model_copy(update={"task_id": "task:follower"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        owner_future = pool.submit(runtime.invoke, first)
        assert provider.started.wait(timeout=1)
        follower_future = pool.submit(runtime.invoke, follower)
        time.sleep(0.01)
        provider.release.set()
        owner_result = owner_future.result(timeout=1)
        follower_result = follower_future.result(timeout=1)

    assert owner_result == follower_result
    assert provider.invocation_count == 1
    assert runtime.completed_call_count == 1
    assert [item.provider_call for item in sink.records] == [True, False]


def test_single_flight_failure_is_shared_but_a_later_call_can_retry() -> None:
    provider = _BlockingProvider(fail=True)
    runtime = _runtime(provider, enable_exact_in_run_reuse=True)
    invocation = SemanticInvocation(
        request_id="request:single-flight-failure",
        task_id="task:owner",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="one failing bounded input",
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(runtime.invoke, invocation)
        assert provider.started.wait(timeout=1)
        follower = pool.submit(
            runtime.invoke,
            invocation.model_copy(update={"task_id": "task:follower"}),
        )
        provider.release.set()
        with pytest.raises(SemanticProviderUnavailableError):
            owner.result(timeout=1)
        with pytest.raises(SemanticProviderUnavailableError):
            follower.result(timeout=1)
    assert provider.invocation_count == 1

    with pytest.raises(SemanticProviderUnavailableError):
        runtime.invoke(invocation.model_copy(update={"task_id": "task:retry"}))
    assert provider.invocation_count == 2


def test_single_flight_follower_cancellation_does_not_cancel_owner() -> None:
    provider = _BlockingProvider()
    runtime = _runtime(provider, enable_exact_in_run_reuse=True)
    invocation = SemanticInvocation(
        request_id="request:single-flight-cancel",
        task_id="task:owner",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="one bounded input",
    )
    follower_cancel = threading.Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(runtime.invoke, invocation)
        assert provider.started.wait(timeout=1)
        follower = pool.submit(
            runtime.invoke,
            invocation.model_copy(
                update={"task_id": "task:follower", "cancellation": follower_cancel}
            ),
        )
        follower_cancel.set()
        with pytest.raises(SemanticCancellationError, match="follower"):
            follower.result(timeout=1)
        provider.release.set()
        assert owner.result(timeout=1).proposal.answer == "grounded"
    assert provider.invocation_count == 1


def test_wave_lease_commits_used_call_and_releases_unused_reserve() -> None:
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(
            StubSemanticResponse(output_json='{"answer":"first"}'),
            StubSemanticResponse(output_json='{"answer":"second"}'),
        ),
    )
    runtime = _runtime(
        provider,
        budget=SemanticRuntimeBudget(maximum_attempts=4, maximum_completed_calls=2),
    )
    reserved = runtime.reserve_wave(
        request_id="request:lease",
        lease_id="lease:one",
        task_kinds=(SemanticTaskKind.answer_draft, SemanticTaskKind.answer_draft),
    )
    assert reserved.state == SemanticWaveLeaseState.reserved
    with runtime.activate_wave_lease("lease:one"):
        runtime.invoke(
            SemanticInvocation(
                request_id="request:lease",
                task_id="task:leased",
                task_kind=SemanticTaskKind.answer_draft,
                prompt="leased input",
            )
        )
    settled = runtime.release_wave("lease:one")
    assert settled.state == SemanticWaveLeaseState.committed
    assert settled.committed_calls == 1
    assert settled.consumed_attempts == 1

    runtime.invoke(
        SemanticInvocation(
            request_id="request:lease",
            task_id="task:after-release",
            task_kind=SemanticTaskKind.answer_draft,
            prompt="unreserved input",
        )
    )
    assert runtime.completed_call_count == 2
    with pytest.raises(ValueError, match="already settled"):
        runtime.release_wave("lease:one")


def test_wave_lease_admission_is_atomic_under_race() -> None:
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"unused"}'),),
    )
    runtime = _runtime(
        provider,
        budget=SemanticRuntimeBudget(maximum_attempts=1, maximum_completed_calls=1),
    )
    start = threading.Barrier(3)

    def reserve(index: int) -> str:
        start.wait(timeout=1)
        try:
            runtime.reserve_wave(
                request_id="request:lease-race",
                lease_id=f"lease:{index}",
                task_kinds=(SemanticTaskKind.answer_draft,),
            )
            return "admitted"
        except SemanticBudgetExceededError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(reserve, index) for index in (1, 2)]
        start.wait(timeout=1)
        outcomes = sorted(future.result(timeout=1) for future in futures)
    assert outcomes == ["admitted", "rejected"]


def test_wave_lease_token_overrun_does_not_commit_or_leak_reservations() -> None:
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(
            StubSemanticResponse(
                output_json='{"answer":"too expensive"}',
                input_tokens=50,
                output_tokens=50,
            ),
        ),
    )
    binding = _binding().model_copy(update={"initial_input_tokens": 5, "initial_output_tokens": 5})
    runtime = SemanticRuntime(
        semantic_profile_id="semantic-lease-overrun-test.v1",
        provider=provider,
        registrations=(SemanticTaskRegistration(binding=binding, output_model=_Output),),
        budget=SemanticRuntimeBudget(
            maximum_attempts=2,
            maximum_completed_calls=1,
            maximum_input_tokens=10,
            maximum_output_tokens=10,
        ),
    )
    runtime.reserve_wave(
        request_id="request:lease-overrun",
        lease_id="lease:overrun",
        task_kinds=(SemanticTaskKind.answer_draft,),
    )

    with runtime.activate_wave_lease("lease:overrun"):
        with pytest.raises(SemanticBudgetExceededError):
            runtime.invoke(
                SemanticInvocation(
                    request_id="request:lease-overrun",
                    task_id="task:lease-overrun",
                    task_kind=SemanticTaskKind.answer_draft,
                    prompt="bounded input",
                )
            )

    settled = runtime.release_wave("lease:overrun")
    assert settled.state == SemanticWaveLeaseState.released
    assert settled.committed_calls == 0
    assert settled.committed_input_tokens == 0
    assert settled.committed_output_tokens == 0
    assert runtime.completed_call_count == 0
    assert runtime.input_token_count == 0
    assert runtime.output_token_count == 0


def test_runtime_provider_governor_records_queue_and_caps_active_calls() -> None:
    provider = _BlockingProvider(delay=0.02)
    governor = ProviderConcurrencyGovernor(1)
    sink = InMemorySemanticCallRecordSink()
    runtime = _runtime(provider, sink=sink, provider_governor=governor)
    invocations = tuple(
        SemanticInvocation(
            request_id="request:governor",
            task_id=f"task:{index}",
            task_kind=SemanticTaskKind.answer_draft,
            prompt=f"distinct input {index}",
        )
        for index in (1, 2)
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(runtime.invoke, invocation) for invocation in invocations]
        for result in results:
            result.result(timeout=1)

    assert provider.maximum_active == 1
    assert governor.snapshot().high_water_mark == 1
    assert max(item.provider_queue_ms for item in sink.records) > 0
    assert all(item.provider_started_ns is not None for item in sink.records)
    assert all(item.provider_completed_ns is not None for item in sink.records)


def test_runtime_records_cancelled_provider_queue_wait_and_releases_reservation() -> None:
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"unused"}'),),
    )
    governor = ProviderConcurrencyGovernor(1)
    owner = governor.acquire(cancellation=threading.Event())
    sink = InMemorySemanticCallRecordSink()
    runtime = _runtime(provider, sink=sink, provider_governor=governor)
    cancellation = threading.Event()
    invocation = SemanticInvocation(
        request_id="request:governor-cancel",
        task_id="task:governor-cancel",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="bounded input",
        cancellation=cancellation,
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(runtime.invoke, invocation)
        for _ in range(1_000):
            if governor.snapshot().queued == 1:
                break
            time.sleep(0.001)
        assert governor.snapshot().queued == 1
        cancellation.set()
        with pytest.raises(SemanticCancellationError):
            future.result(timeout=1)
    owner.release()

    assert provider.invocation_count == 0
    assert sink.records[-1].failure_code == "cancelled"
    assert sink.records[-1].provider_queue_ms > 0
    assert sink.records[-1].provider_started_ns is None
    assert governor.snapshot().active == 0
    assert governor.snapshot().queued == 0


def test_runtime_retries_one_invalid_structured_output_then_succeeds() -> None:
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(
            StubSemanticResponse(output_json='{"wrong":"shape"}'),
            StubSemanticResponse(output_json='{"answer":"repaired"}'),
        ),
    )
    result = _runtime(provider, retries=1).invoke(
        SemanticInvocation(
            request_id="request:retry",
            task_id="task:retry",
            task_kind=SemanticTaskKind.answer_draft,
            prompt="bounded input",
        )
    )

    assert result.proposal.answer == "repaired"
    assert result.attempt_count == 2
    assert provider.invocation_count == 2
    repair_prompt = provider.prompts[1]
    assert "answer:missing" in repair_prompt
    assert "$:extra_forbidden" in repair_prompt
    assert '"wrong":"shape"' not in repair_prompt


def test_schema_retry_over_input_limit_never_reaches_provider() -> None:
    from super_rag.retrieval.evidence_budget import EvidenceInputSizeError

    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(
            StubSemanticResponse(output_json='{"wrong":"shape"}'),
            StubSemanticResponse(output_json='{"answer":"repaired"}'),
        ),
    )
    with pytest.raises(EvidenceInputSizeError) as error:
        _runtime(provider, retries=1).invoke(SemanticInvocation(
            request_id="request:corrected-input",
            task_id="task:corrected-input",
            task_kind=SemanticTaskKind.answer_draft,
            prompt="x" * 1000,
        ))
    assert provider.invocation_count == 1
    assert error.value.actual > error.value.limit == 1000


def test_runtime_fails_closed_after_invalid_output_exhausts_retry() -> None:
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"wrong":"shape"}'),),
    )

    with pytest.raises(SemanticInvalidOutputError):
        _runtime(provider).invoke(
            SemanticInvocation(
                request_id="request:invalid",
                task_id="task:invalid",
                task_kind=SemanticTaskKind.answer_draft,
                prompt="bounded input",
            )
        )


def test_runtime_writes_raw_prompt_and_response_to_active_answer_trace(
    tmp_path: Any,
) -> None:
    request_id = "request:answer-trace-success"
    prompt = "bounded input\nwith exact spacing "
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"grounded"}'),),
    )
    trace = AnswerTrace.create(tmp_path, "question for semantic trace")
    bind_trace(request_id, trace)
    try:
        _runtime(provider).invoke(
            SemanticInvocation(
                request_id=request_id,
                task_id="task:trace-success",
                task_kind=SemanticTaskKind.answer_draft,
                prompt=prompt,
            )
        )
    finally:
        unbind_trace(request_id)
        trace.close()

    prompt_file = trace.directory / "11_draft_model_requests.txt"
    response_file = trace.directory / "12_draft_model_responses.txt"
    prompt_text = prompt_file.read_text(encoding="utf-8")
    expected_schema_json = json.dumps(
        strict_output_schema(_Output.model_json_schema()),
        sort_keys=True,
        separators=(",", ":"),
    )
    assert prompt in prompt_text
    assert "Output schema JSON (exact):" in prompt_text
    assert expected_schema_json in prompt_text
    assert '{"answer":"grounded"}' in response_file.read_text(encoding="utf-8")
    assert not (trace.directory / "16_final_request.txt").exists()


def test_runtime_writes_shortlist_prompt_and_raw_response_to_distinct_trace_stage(
    tmp_path: Any,
) -> None:
    request_id = "request:referenced-figure-shortlist-trace"
    prompt = "exact shortlist prompt with full caption and citing excerpt"
    raw_response = '{"answer":"candidate:figure-2.6"}'
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json=raw_response),),
    )
    shortlist_binding = _binding().model_copy(
        update={
            "task_kind": SemanticTaskKind.referenced_figure_shortlist,
            "task_contract_version": "referenced-figure-shortlist.test.v1",
            "prompt_version": "referenced-figure-shortlist-prompt.test.v1",
            "output_schema_version": "referenced-figure-shortlist-schema.test.v1",
        }
    )
    trace = AnswerTrace.create(tmp_path, "question for shortlist trace")
    bind_trace(request_id, trace)
    try:
        _runtime(
            provider,
            registrations=(
                SemanticTaskRegistration(
                    binding=shortlist_binding,
                    output_model=_Output,
                ),
            ),
        ).invoke(
            SemanticInvocation(
                request_id=request_id,
                task_id="task:referenced-figure-shortlist-trace",
                task_kind=SemanticTaskKind.referenced_figure_shortlist,
                prompt=prompt,
            )
        )
    finally:
        unbind_trace(request_id)
        trace.close()

    trace_text = (
        trace.directory / "19_referenced_figure_shortlist.txt"
    ).read_text(encoding="utf-8")
    assert prompt in trace_text
    assert raw_response in trace_text
    assert "Output schema JSON (exact):" in trace_text


def test_runtime_traces_planning_call_with_derived_request_id(tmp_path: Any) -> None:
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"planned"}'),),
    )
    trace = AnswerTrace.create(tmp_path, "question with a planning request")
    try:
        with use_trace(trace):
            _runtime(provider).invoke(
                SemanticInvocation(
                    request_id="planning:derived-from-question-digest",
                    task_id="task:planning-trace",
                    task_kind=SemanticTaskKind.answer_draft,
                    prompt="exact planning prompt",
                )
            )
    finally:
        trace.close()

    assert "exact planning prompt" in (
        trace.directory / "11_draft_model_requests.txt"
    ).read_text(encoding="utf-8")


def test_runtime_traces_invalid_raw_response_and_failure_marker(tmp_path: Any) -> None:
    request_id = "request:answer-trace-invalid"
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"wrong":"shape"}'),),
    )
    trace = AnswerTrace.create(tmp_path, "question for invalid semantic trace")
    bind_trace(request_id, trace)
    try:
        with pytest.raises(SemanticInvalidOutputError):
            _runtime(provider).invoke(
                SemanticInvocation(
                    request_id=request_id,
                    task_id="task:trace-invalid",
                    task_kind=SemanticTaskKind.answer_draft,
                    prompt="bounded input",
                )
            )
    finally:
        unbind_trace(request_id)
        trace.close()

    response_text = (
        trace.directory / "12_draft_model_responses.txt"
    ).read_text(encoding="utf-8")
    assert '{"wrong":"shape"}' in response_text
    assert "Semantic provider attempt 1 failed (invalid_output)" in response_text
    assert "ValidationError" in response_text


def test_runtime_enforces_request_budget_without_calling_provider() -> None:
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"unused"}'),),
    )
    runtime = _runtime(
        provider,
        budget=SemanticRuntimeBudget(maximum_attempts=1, maximum_completed_calls=1),
    )
    invocation = SemanticInvocation(
        request_id="request:budget",
        task_id="task:first",
        task_kind=SemanticTaskKind.answer_draft,
        prompt="bounded input",
    )
    runtime.invoke(invocation)

    with pytest.raises(SemanticBudgetExceededError):
        runtime.invoke(invocation.model_copy(update={"task_id": "task:second"}))

    assert provider.invocation_count == 1


def test_optional_work_reserve_uses_fake_clock_and_cold_start_estimates() -> None:
    now = [10.0]
    provider = StubSemanticProvider(identity=_identity(), responses=())
    binding = _binding().model_copy(
        update={
            "initial_duration_seconds": 10,
            "initial_input_tokens": 100,
            "initial_output_tokens": 50,
        }
    )
    runtime = SemanticRuntime(
        semantic_profile_id="semantic-reserve-test.v1",
        provider=provider,
        registrations=(SemanticTaskRegistration(binding=binding, output_model=_Output),),
        budget=SemanticRuntimeBudget(
            maximum_attempts=3,
            maximum_completed_calls=3,
            maximum_wall_seconds=25,
            maximum_input_tokens=1_000,
            maximum_output_tokens=1_000,
        ),
        clock=lambda: now[0],
    )

    admitted = runtime.optional_work_decision(
        SemanticTaskKind.answer_draft,
        protected_task_kinds=(SemanticTaskKind.answer_draft,),
    )
    assert admitted.admitted is True
    assert admitted.estimated_required_wall_seconds == 20

    now[0] += 6
    rejected = runtime.optional_work_decision(
        SemanticTaskKind.answer_draft,
        protected_task_kinds=(SemanticTaskKind.answer_draft,),
    )
    assert rejected.admitted is False
    assert rejected.reason == "semantic wall-time reserve is too small"
    assert provider.invocation_count == 0


def test_optional_work_reserve_learns_duration_from_injected_clock() -> None:
    now = [10.0]

    class _ClockAdvancingProvider:
        identity = _identity()

        def preflight(self) -> SemanticProviderReadiness:
            return SemanticProviderReadiness(
                ready=True,
                execution_identity=self.identity,
                observed_client_revision=self.identity.client_revision,
            )

        def invoke(
            self,
            *,
            prompt: str,
            output_schema: dict[str, Any],
            binding: SemanticTaskBinding,
            cancellation: threading.Event,
        ) -> SemanticProviderResponse:
            del prompt, output_schema, binding, cancellation
            now[0] += 12
            return SemanticProviderResponse(
                output_json='{"answer":"grounded"}',
                usage=SemanticProviderUsage(input_tokens=80, output_tokens=40),
                observed_provider_revision="clock-advancing-provider.v1",
            )

    binding = _binding().model_copy(
        update={
            "initial_duration_seconds": 10,
            "initial_input_tokens": 100,
            "initial_output_tokens": 50,
        }
    )
    runtime = SemanticRuntime(
        semantic_profile_id="semantic-rolling-reserve-test.v1",
        provider=_ClockAdvancingProvider(),
        registrations=(SemanticTaskRegistration(binding=binding, output_model=_Output),),
        budget=SemanticRuntimeBudget(
            maximum_attempts=4,
            maximum_completed_calls=4,
            maximum_wall_seconds=100,
            maximum_input_tokens=1_000,
            maximum_output_tokens=1_000,
        ),
        clock=lambda: now[0],
    )

    runtime.invoke(
        SemanticInvocation(
            request_id="request:rolling-reserve",
            task_id="task:rolling-reserve",
            task_kind=SemanticTaskKind.answer_draft,
            prompt="bounded input",
        )
    )

    decision = runtime.optional_work_decision(SemanticTaskKind.answer_draft)

    assert decision.admitted is True
    assert decision.estimated_required_wall_seconds == 12


def test_conversational_profile_admits_observed_scope_wave_at_live_latency_boundary() -> None:
    """Preserve headroom for the scope wave observed in the live follow-up failure."""

    now = [0.0]

    class _ObservedLatencyProvider:
        identity = _identity()

        def preflight(self) -> SemanticProviderReadiness:
            return SemanticProviderReadiness(
                ready=True,
                execution_identity=self.identity,
                observed_client_revision=self.identity.client_revision,
            )

        def invoke(
            self,
            *,
            prompt: str,
            output_schema: dict[str, Any],
            binding: SemanticTaskBinding,
            cancellation: threading.Event,
        ) -> SemanticProviderResponse:
            del prompt, output_schema, binding, cancellation
            now[0] += 63.613477208
            return SemanticProviderResponse(
                output_json='{"answer":"grounded"}',
                usage=SemanticProviderUsage(input_tokens=80, output_tokens=40),
                observed_provider_revision="observed-latency-provider.v1",
            )

    binding = _binding(retries=1).model_copy(
        update={
            "task_kind": SemanticTaskKind.evidence_assessment,
            "initial_duration_seconds": 30,
        }
    )
    runtime = SemanticRuntime(
        semantic_profile_id=CODEX_SEMANTIC_PROFILE_V50.profile_id,
        provider=_ObservedLatencyProvider(),
        registrations=(SemanticTaskRegistration(binding=binding, output_model=_Output),),
        budget=CODEX_SEMANTIC_PROFILE_V50.budget,
        clock=lambda: now[0],
    )
    runtime.invoke(
        SemanticInvocation(
            request_id="request:observed-scope-boundary",
            task_id="task:initial-evidence-assessment",
            task_kind=SemanticTaskKind.evidence_assessment,
            prompt="bounded evidence",
        )
    )
    now[0] = 136.974

    lease = runtime.reserve_wave(
        request_id="request:observed-scope-boundary",
        lease_id="lease:observed-scope-boundary",
        task_kinds=(SemanticTaskKind.evidence_assessment,) * 12,
    )

    assert lease.state == SemanticWaveLeaseState.reserved


def test_runtime_honours_cancellation_before_provider_dispatch() -> None:
    cancellation = threading.Event()
    cancellation.set()
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(StubSemanticResponse(output_json='{"answer":"unused"}'),),
    )

    with pytest.raises(SemanticCancellationError):
        _runtime(provider).invoke(
            SemanticInvocation(
                request_id="request:cancelled",
                task_id="task:cancelled",
                task_kind=SemanticTaskKind.answer_draft,
                prompt="bounded input",
                cancellation=cancellation,
            )
        )

    assert provider.invocation_count == 0


def test_runtime_fails_closed_when_reported_token_usage_exceeds_budget() -> None:
    sink = InMemorySemanticCallRecordSink()
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=(
            StubSemanticResponse(
                output_json='{"answer":"too expensive"}',
                input_tokens=50,
                output_tokens=50,
            ),
        ),
    )
    runtime = _runtime(
        provider,
        sink=sink,
        budget=SemanticRuntimeBudget(
            maximum_attempts=1,
            maximum_completed_calls=1,
            maximum_input_tokens=10,
            maximum_output_tokens=10,
        ),
    )

    with pytest.raises(SemanticBudgetExceededError):
        runtime.invoke(
            SemanticInvocation(
                request_id="request:token-budget",
                task_id="task:token-budget",
                task_kind=SemanticTaskKind.answer_draft,
                prompt="bounded input",
            )
        )

    assert sink.records[-1].failure_code == "budget_exceeded"


def test_runtime_rejects_unregistered_task_and_oversized_prompt() -> None:
    provider = StubSemanticProvider(identity=_identity(), responses=())
    runtime = _runtime(provider)

    with pytest.raises(ValueError, match="not registered"):
        runtime.invoke(
            SemanticInvocation(
                request_id="request:unknown",
                task_id="task:unknown",
                task_kind=SemanticTaskKind.question_plan,
                prompt="input",
            )
        )
    with pytest.raises(ValueError, match="input character budget"):
        runtime.invoke(
            SemanticInvocation(
                request_id="request:large",
                task_id="task:large",
                task_kind=SemanticTaskKind.answer_draft,
                prompt="x" * 1_001,
            )
        )


def test_provider_queue_is_bounded_by_remaining_attempt_time():
    allowances = []
    class Queue:
        def acquire(self, *, cancellation, timeout_seconds):
            allowances.append(timeout_seconds)
            raise TimeoutError('capacity unavailable')
    provider = StubSemanticProvider(identity=_identity(), responses=())
    runtime = _runtime(provider, provider_governor=Queue())
    runtime._clock = lambda: 0.0
    runtime._started = 0.0
    with pytest.raises(TimeoutError):
        runtime.invoke(SemanticInvocation(request_id='queue:deadline', task_id='queued',
            task_kind=SemanticTaskKind.answer_draft, prompt='synthetic'))
    assert allowances == [_binding().timeout_seconds]
    assert provider.invocation_count == 0


def test_historical_pilot_records_a_failed_attempt_and_retry_in_its_original_trace(tmp_path):
    root = tmp_path.resolve() / "pilot"
    question = "Test pilot retry"
    identity = TraceFrameCaptureIdentity(
        "case", "run", "session", "question", "request:pilot", str(root),
        hashlib.sha256(question.encode()).hexdigest(), len(question), len(question.encode()),
    )
    provider = StubSemanticProvider(identity=_identity(), responses=(
        StubSemanticResponse(output_json='{"wrong":"shape"}'),
        StubSemanticResponse(output_json='{"answer":"repaired"}'),
    ))
    with capture_trace_frames(identity) as capture:
        trace = AnswerTrace.create(root, question)
        bind_trace(identity.request_id, trace)
        try:
            _runtime(provider, retries=1).invoke(SemanticInvocation(
                request_id=identity.request_id, task_id="task:pilot",
                task_kind=SemanticTaskKind.answer_draft, prompt=question,
            ))
            trace.finish("completed")
        finally:
            unbind_trace(identity.request_id)
    stages = capture.snapshot().stage_lengths
    assert len(stages) == 20
    assert {path.name for path in trace.directory.iterdir()} == {name for name, _ in stages}
    assert not (trace.directory / "21_rejected_model_outputs.txt").exists()
    responses = (trace.directory / "12_draft_model_responses.txt").read_text()
    assert "failed (invalid_output)" in responses
    assert "repaired" in responses


def test_rejected_attempt_trace_preserves_replay_input_and_validation_errors(tmp_path):
    raw = '{"wrong":"shape"}'
    provider = StubSemanticProvider(identity=_identity(), responses=(StubSemanticResponse(output_json=raw), StubSemanticResponse(output_json=raw)))
    trace = AnswerTrace.create(tmp_path, "Failed plan")
    with use_trace(trace):
        with pytest.raises(SemanticInvalidOutputError):
            _runtime(provider, retries=1).invoke(SemanticInvocation(
                request_id="request:rejected", task_id="task:rejected",
                task_kind=SemanticTaskKind.answer_draft, prompt="Exact source-bound input",
            ))
    trace.close()
    file = next(trace.directory.glob('*_rejected_model_outputs.txt'))
    entries = [json.loads(line) for line in file.read_text().splitlines() if line.startswith('{')]
    assert len(entries) == 2
    assert entries[0]['prompt'] == "Exact source-bound input"
    assert entries[0]['output_json'] == raw
    assert entries[0]['output_schema'] == strict_output_schema(_Output.model_json_schema())
    assert entries[0]['execution_identity']['requested_model_id'] == 'stub-model'
    assert entries[0]['validation_errors'][0]['msg'] == 'Extra inputs are not permitted'
    assert any(e['loc'] == ['wrong'] and e['type'] == 'extra_forbidden' for e in entries[0]['validation_errors'])
    assert 'previous response did not match' in entries[1]['prompt']
    assert file.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("count", [0, 101])
def test_review_generation_count_is_bounded(count):
    with pytest.raises(ValueError):
        SemanticInvocation(request_id="request:review", task_id="review",
                           task_kind=SemanticTaskKind.factual_review, prompt="review",
                           review_unit_count=count)


def test_review_generation_count_requires_review_task():
    with pytest.raises(ValueError, match="only factual review"):
        SemanticInvocation(request_id="request:review", task_id="review",
                           task_kind=SemanticTaskKind.answer_draft, prompt="draft",
                           review_unit_count=1)


@pytest.mark.parametrize("local", [False, True])
def test_runtime_sends_constrained_review_schema_and_binds_reuse_to_it(local):
    from super_rag.retrieval.semantic_answer_slice import SemanticFactualReviewProposal

    class CaptureProvider(StubSemanticProvider):
        schemas = None

        def invoke(self, **kwargs):
            self.schemas.append(kwargs["output_schema"])
            return super().invoke(**kwargs)

    identity = _identity()
    if local:
        identity = ModelExecutionIdentity(
            provider=SemanticProviderKind.llama_cpp, requested_model_id="local-test",
            locality=SemanticLocality.in_process_local, local_model_digest="sha256:" + "b" * 64,
            client_name="test", client_revision="1", client_digest="sha256:" + "c" * 64,
        )
    provider = CaptureProvider(identity=identity, responses=tuple(
        StubSemanticResponse(output_json='{"accepted":false,"reasons":["Insufficient"]}')
        for _ in range(2)
    ))
    provider.schemas = []
    sink = InMemorySemanticCallRecordSink()
    runtime = _runtime(provider, sink=sink, enable_exact_in_run_reuse=True, registrations=(
        SemanticTaskRegistration(
            binding=_binding().model_copy(update={"task_kind": SemanticTaskKind.factual_review}),
            output_model=SemanticFactualReviewProposal,
        ),
    ))
    for count in (1, 2):
        runtime.invoke(SemanticInvocation(
            request_id="request:review", task_id="review", task_kind=SemanticTaskKind.factual_review,
            prompt="same prompt", review_unit_count=count,
        ))
    if local:
        assert provider.invocation_count == 2
        for count, schema in enumerate(provider.schemas, 1):
            reviews = schema["properties"]["unit_reviews"]
            assert reviews["minItems"] == reviews["maxItems"] == count
            assert [item["properties"]["unit_index"]["const"] for item in reviews["prefixItems"]] == list(range(count))
    else:
        assert provider.invocation_count == 1
        assert provider.schemas[0] == strict_output_schema(SemanticFactualReviewProposal.model_json_schema())


@pytest.mark.parametrize("local", [False, True])
def test_requirement_bindings_are_sent_and_separate_local_reuse(local):
    from super_rag.retrieval.semantic_answer_slice import SemanticUsefulnessReviewProposal
    from super_rag.semantic.local_generation_schema import RequirementReviewContext

    class CaptureProvider(StubSemanticProvider):
        def invoke(self, **kwargs):
            schemas.append(kwargs["output_schema"])
            return super().invoke(**kwargs)

    schemas = []
    identity = _identity() if not local else ModelExecutionIdentity(
        provider=SemanticProviderKind.llama_cpp, requested_model_id="local-test",
        locality=SemanticLocality.in_process_local, local_model_digest="sha256:" + "b" * 64,
        client_name="test", client_revision="1", client_digest="sha256:" + "c" * 64,
    )
    provider = CaptureProvider(identity=identity, responses=tuple(
        StubSemanticResponse(output_json='{"action":"reject_invalid","reasons":["Revise"]}')
        for _ in range(2)
    ))
    runtime = _runtime(provider, enable_exact_in_run_reuse=True, registrations=(SemanticTaskRegistration(
        binding=_binding().model_copy(update={"task_kind": SemanticTaskKind.usefulness_review}),
        output_model=SemanticUsefulnessReviewProposal,
    ),))
    for claims in ([], ["C1"]):
        runtime.invoke(SemanticInvocation(
            request_id="request:requirements", task_id="review", task_kind=SemanticTaskKind.usefulness_review,
            prompt="same review prompt", requirement_review_context=RequirementReviewContext.model_validate({
                "requirements": [{"requirement_alias": "R1", "claim_aliases": claims}],
                "known_claim_aliases": ["C1"],
            }),
        ))
    if local:
        assert provider.invocation_count == 2
        assert len(schemas[0]["anyOf"]) == 1  # No bound claim: acceptance is impossible.
        assert len(schemas[1]["anyOf"]) == 2  # Bound claim: acceptance and rejection remain available.
    else:
        assert provider.invocation_count == 1
        assert schemas[0] == strict_output_schema(SemanticUsefulnessReviewProposal.model_json_schema())


def test_requirement_bindings_cannot_be_supplied_to_nonreview_task():
    with pytest.raises(ValueError, match="only review tasks"):
        SemanticInvocation(request_id="r", task_id="t", task_kind=SemanticTaskKind.answer_draft,
                           prompt="draft", requirement_review_context={"requirements": [], "known_claim_aliases": []})


@pytest.mark.parametrize("local", [False, True])
def test_draft_claim_roster_reaches_generation_and_separates_local_reuse(local):
    from super_rag.retrieval.semantic_answer_slice import SemanticAnswerDraftProposal

    schemas = []

    class CaptureProvider(StubSemanticProvider):
        def invoke(self, **kwargs):
            schemas.append(kwargs["output_schema"])
            return super().invoke(**kwargs)

    identity = _identity() if not local else ModelExecutionIdentity(
        provider=SemanticProviderKind.llama_cpp, requested_model_id="local-test",
        locality=SemanticLocality.in_process_local, local_model_digest="sha256:" + "b" * 64,
        client_name="test", client_revision="1", client_digest="sha256:" + "c" * 64,
    )
    payload = '{"units":[{"text":"Supported","claim_aliases":["C1"],"requirement_aliases":["R1"],"unit_kind":"direct_answer"}],"limitations":[]}'
    provider = CaptureProvider(identity=identity, responses=tuple(StubSemanticResponse(output_json=payload) for _ in range(2)))
    runtime = _runtime(provider, enable_exact_in_run_reuse=True, registrations=(
        SemanticTaskRegistration(binding=_binding(), output_model=SemanticAnswerDraftProposal),
    ))
    for roster in (("C1",), ("C1", "C2")):
        runtime.invoke(SemanticInvocation(request_id="r", task_id="draft", task_kind=SemanticTaskKind.answer_draft,
                                          prompt="same draft", approved_draft_claim_aliases=roster))
    if local:
        assert provider.invocation_count == 2
        assert [s["$defs"]["SemanticAnswerDraftUnit"]["properties"]["claim_aliases"]["items"]["enum"]
                for s in schemas] == [["C1"], ["C1", "C2"]]
    else:
        assert provider.invocation_count == 1
        assert schemas[0] == strict_output_schema(SemanticAnswerDraftProposal.model_json_schema())


@pytest.mark.parametrize("roster", [(), ("C1", "C1"), ("",)])
def test_draft_claim_roster_rejects_empty_or_duplicate_identifiers(roster):
    with pytest.raises(ValueError):
        SemanticInvocation(request_id="r", task_id="t", task_kind=SemanticTaskKind.answer_draft,
                           prompt="draft", approved_draft_claim_aliases=roster)


def test_draft_roster_is_only_allowed_for_answer_drafts():
    with pytest.raises(ValueError, match="only answer drafts"):
        SemanticInvocation(request_id="r", task_id="t", task_kind=SemanticTaskKind.factual_review,
                           prompt="review", approved_draft_claim_aliases=("C1",))


def test_authorised_extension_continues_same_runtime_and_keeps_other_limits() -> None:
    now = [0.0]
    provider = StubSemanticProvider(
        identity=_identity(),
        responses=tuple(StubSemanticResponse(output_json='{"answer":"supported"}') for _ in range(2)),
    )
    runtime = SemanticRuntime(
        semantic_profile_id="interactive-test", provider=provider, clock=lambda: now[0],
        registrations=(SemanticTaskRegistration(binding=_binding(), output_model=_Output),),
        budget=SemanticRuntimeBudget(maximum_wall_seconds=300, maximum_completed_calls=2),
    )
    grants = []
    def extend(missing_seconds: float) -> int:
        grants.append(True)
        now[0] += 900  # The decision time must not consume the new allowance.
        return 300

    runtime.request_wall_extension = extend
    invocation = SemanticInvocation(request_id="request:extension", task_id="first",
                                    task_kind=SemanticTaskKind.answer_draft, prompt="bounded input")
    runtime.invoke(invocation)
    now[0] += 301
    runtime.invoke(invocation.model_copy(update={"task_id": "second"}))
    with pytest.raises(SemanticBudgetExceededError, match="completed-call"):
        runtime.invoke(invocation.model_copy(update={"task_id": "third"}))
    assert grants == [True]
    assert runtime.completed_call_count == provider.invocation_count == 2
