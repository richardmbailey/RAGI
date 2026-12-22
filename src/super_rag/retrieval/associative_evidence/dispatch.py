"""One optional reading, with the ordinary release checks and writing time protected."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import ceil
from time import monotonic
from types import MappingProxyType

from pydantic import BaseModel

from super_rag.runtime.budget import BudgetExhaustedError, BudgetLedger, RunnerStage
from super_rag.semantic import ollama
from super_rag.semantic.codex_cli import CodexCliSemanticProvider
from super_rag.semantic.contracts import SemanticTaskKind as Task
from super_rag.semantic.generation_guard import guard_generation
from super_rag.semantic.openai_compatible import (
    CompatibleOptions,
    CompatibleSemanticProvider,
    disclosure,
)
from super_rag.semantic.runtime import (
    SemanticInvalidOutputError,
    SemanticInvocation,
    SemanticRuntime,
    SemanticTaskRegistration,
)

from .graph import Reading
from .policy import chat_http_key, exact_digest, sol_key
from .transport import current_transport

_PROTECT = (Task.claim_extraction, Task.answer_draft, Task.factual_review, Task.usefulness_review)


def _http_key(runtime: SemanticRuntime) -> str:
    provider = runtime.provider
    options: ollama.OllamaExecutionOptions | CompatibleOptions
    if isinstance(provider, ollama.OllamaSemanticProvider):
        if provider.transport is not ollama._request_json or provider.seed != 17:
            raise ValueError("local reader transport changed")
        options = ollama.OllamaExecutionOptions(
            context_tokens=provider.context_tokens, maximum_output_tokens=provider.maximum_output_tokens,
            require_local_weights=provider.require_local_weights, thinking=provider.thinking,
            output_mode=provider.output_mode,
        )
    elif isinstance(provider, CompatibleSemanticProvider):
        options = provider.options
    else:
        raise ValueError("unexpected HTTP reader")
    return chat_http_key(provider.identity, options, runtime.disclosure_authority)


def pin_reader(runtime: SemanticRuntime, *, full_text_chat: bool = False) -> str:
    if not full_text_chat:
        current_transport()
    provider = runtime.provider
    if isinstance(provider, CodexCliSemanticProvider):
        # Verify the installed executable before freezing its observed identity.
        sol_key(provider.identity, runtime.disclosure_authority, full_text_chat=full_text_chat)
        ready = runtime.preflight()
        if (
            not ready.ready
            or ready.execution_identity != provider.identity
            or not ready.observed_client_digest
            or ready.observed_client_digest != provider.identity.client_digest
            or ready.observed_client_revision != provider.identity.client_revision
            or not ready.observed_client_revision
        ):
            raise ValueError("the selected Codex client did not pass verification")
        key = sol_key(provider.identity, runtime.disclosure_authority, full_text_chat=full_text_chat)
        allowed = frozenset({"agent_message", "reasoning"})
        provider.item_type_allowlist = (
            allowed
            if provider.item_type_allowlist is None
            else allowed & provider.item_type_allowlist
        )
    elif full_text_chat:
        key = _http_key(runtime)
        ready = runtime.preflight()
        if not ready.ready or ready.execution_identity != provider.identity:
            raise ValueError("the selected HTTP reader did not pass verification")
    else:
        raise ValueError("only the verified Codex reader is available")
    require_reader(runtime, key, full_text_chat=full_text_chat)
    return key


def require_reader(
    runtime: SemanticRuntime, model_digest: str, *, full_text_chat: bool = False
) -> CodexCliSemanticProvider | ollama.OllamaSemanticProvider | CompatibleSemanticProvider:
    provider = runtime.provider
    if any(p is not provider for p in runtime.task_providers.values()):
        raise ValueError("the question cannot switch readers")
    if any(
        r.binding.reasoning_effort != provider.identity.reasoning_effort
        or r.binding.disclosure_class != disclosure(provider.identity)
        for task in runtime.registrations.values()
        for r in (
            task, task.recommendation_assessment, task.passage_search,
            task.verification, *(task.associative_evidence or {}).values(),
        )
        if r is not None
    ):
        raise ValueError("reader effort or disclosure changed")
    if isinstance(provider, CodexCliSemanticProvider):
        if (
            model_digest != sol_key(provider.identity, runtime.disclosure_authority, full_text_chat=full_text_chat)
            or not provider.item_type_allowlist
            or "agent_message" not in provider.item_type_allowlist
            or not provider.item_type_allowlist <= frozenset({"agent_message", "reasoning"})
        ):
            raise ValueError("Sol identity, effort or authority changed")
        return provider
    if full_text_chat and isinstance(provider, (ollama.OllamaSemanticProvider, CompatibleSemanticProvider)):
        if model_digest != _http_key(runtime):
            raise ValueError("HTTP reader changed")
        return provider
    raise ValueError("unexpected semantic provider")


def register(runtime: SemanticRuntime, model_digest: str) -> None:
    require_reader(runtime, model_digest)
    original = runtime.registrations[Task.claim_extraction]
    version = "associative-evidence-read.v1"
    reading: SemanticTaskRegistration[BaseModel] = SemanticTaskRegistration(
        binding=original.binding.model_copy(
            update={
                "task_contract_version": version,
                "output_schema_version": version,
                "prompt_version": version,
                "timeout_seconds": min(120.0, original.binding.timeout_seconds),
                "maximum_retries": 0,
                "allow_format_fallback": False,
            }
        ),
        output_model=Reading,
    )
    runtime.registrations[Task.claim_extraction] = replace(
        original, associative_evidence=MappingProxyType({"read": reading})
    )


@dataclass(slots=True)
class Controller:
    request: str
    runtime: SemanticRuntime
    ledger: BudgetLedger
    guard: Callable[[], None]
    observe: Callable[[str, dict[str, object]], None]
    clock: Callable[[], float] = monotonic
    sent: set[str] = field(default_factory=set)

    def read(
        self, task: SemanticInvocation, *, search: bool = False, two_readers: bool = False
    ) -> Reading | None:
        self.guard()
        owner = self.runtime
        if task.request_id != self.request or task.associative_evidence_task != "read":
            raise ValueError("unauthorised graph invocation")
        registration = owner.registrations[task.task_kind].for_invocation(task)
        binding = registration.binding
        minimum = ceil(1000 * binding.timeout_seconds)
        allowance = self.ledger.available_for(RunnerStage.claims)
        # Reserve a separate factual review for each reader.
        protected = (*_PROTECT[:3], Task.factual_review) if two_readers else _PROTECT
        decision = owner.optional_work_decision(
            task.task_kind,
            protected_task_kinds=(Task.evidence_assessment, *protected) if search else protected,
            invocation=task,
        )
        key = task.input_digest()
        reason = None
        if key in self.sent:
            reason = "repeat"
        elif len(self.sent) >= 3:
            reason = "reading limit"
        elif len(task.prompt) > binding.maximum_input_chars or len(task.prompt.encode()) > 100_000:
            reason = "original context exceeds optional limit"
        elif (
            not decision.admitted
            or owner.budget.maximum_failed_attempts - owner.failed_attempt_count <= 1
            or allowance < minimum
            or decision.remaining_wall_seconds < binding.timeout_seconds
        ):
            reason = "reserved for ordinary answering"
        if reason:
            self.observe("skip", dict(reason=reason, input=key, available_ms=allowance))
            return None
        self.sent.add(key)
        self.observe(
            "dispatch",
            dict(
                input=key,
                attempt=len(self.sent),
                remaining_ms=allowance,
                sources=task.input_artifact_digests,
                timeout=binding.timeout_seconds,
                remaining_wall=decision.remaining_wall_seconds,
            ),
        )
        before = self.clock()
        safe = min(allowance / 1000, decision.remaining_wall_seconds)

        def before_generation() -> None:
            self.guard()
            if safe - (self.clock() - before) < binding.timeout_seconds:
                raise BudgetExhaustedError("optional reading lost its reserve at dispatch")
            self.ledger.require(RunnerStage.claims, minimum)

        try:
            with guard_generation(before_generation):
                result = owner.invoke(task)
        except SemanticInvalidOutputError:
            # A completed but unusable response supplies no advice. Unknown
            # completion, refusal or permission failures are never caught here.
            self.guard()
            self.observe("skip", dict(reason="invalid optional reading", input=key))
            return None
        finally:
            elapsed = self.clock() - before
            self.ledger.charge_attempt(RunnerStage.claims, max(1, ceil(elapsed * 1000)))
        self.guard()
        if (
            elapsed > binding.timeout_seconds
            or result.attempt_count != 1
            or result.duration_ms > binding.timeout_seconds * 1000
            or result.input_digest != key
            or result.request_id != self.request
            or result.provenance.execution_identity != owner.provider.identity
            or result.provenance.task_contract_version != binding.task_contract_version
            or result.provenance.prompt_version != binding.prompt_version
            or result.provenance.output_schema_version != binding.output_schema_version
            or result.task_id != task.task_id
            or not result.raw_output_json
            or result.output_digest != exact_digest(result.raw_output_json)
            or not isinstance(result.proposal, Reading)
            or result.proposal != Reading.model_validate_json(result.raw_output_json)
        ):
            raise ValueError("late or changed response to an evidence reading")
        self.observe(
            "returned",
            dict(
                output=result.output_digest,
                elapsed=elapsed,
                remaining_ms=self.ledger.remaining_ms,
                usage=result.usage.model_dump(mode="json"),
            ),
        )
        if (
            result.usage.input_tokens is None
            or result.usage.output_tokens is None
            or result.usage.usage_is_estimated
        ):
            raise BudgetExhaustedError("unknown usage after reading")
        return result.proposal
