"""Provider boundary used by the deterministic semantic runtime."""

from __future__ import annotations

import threading
from types import MappingProxyType
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from super_rag.semantic.contracts import ModelExecutionIdentity, SemanticTaskBinding


class SemanticProviderReadiness(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ready: bool
    execution_identity: ModelExecutionIdentity
    observed_client_revision: str | None = Field(default=None, max_length=300)
    observed_client_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    observed_provider_revision: str | None = Field(default=None, max_length=300)
    failure_code: str | None = Field(default=None, max_length=200)


class SemanticProviderUsage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    usage_is_estimated: bool = False


class SemanticProviderResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_json: str = Field(min_length=1, max_length=2_000_000)
    usage: SemanticProviderUsage = Field(default_factory=SemanticProviderUsage)
    observed_provider_revision: str | None = Field(default=None, max_length=300)


class SemanticProvider(Protocol):
    @property
    def identity(self) -> ModelExecutionIdentity: ...

    def preflight(self) -> SemanticProviderReadiness: ...

    def invoke(
        self,
        *,
        prompt: str,
        output_schema: dict[str, Any],
        binding: SemanticTaskBinding,
        cancellation: threading.Event,
    ) -> SemanticProviderResponse: ...


class SemanticProviderLifecycle(Protocol):
    """Durable callbacks around the provider dispatch and raw-output boundary."""

    def before_dispatch(self) -> None: ...

    def output_received(self, payload: bytes, *, exit_code: int) -> None: ...


class DurableSemanticProvider(SemanticProvider, Protocol):
    def invoke_durable(
        self,
        *,
        prompt: str,
        output_schema: dict[str, Any],
        binding: SemanticTaskBinding,
        cancellation: threading.Event,
        lifecycle: SemanticProviderLifecycle,
    ) -> SemanticProviderResponse: ...

    def recover_durable_output(
        self,
        *,
        payload: bytes,
        exit_code: int,
    ) -> SemanticProviderResponse: ...


class SemanticProviderUnavailableError(RuntimeError):
    pass


# Safe text shared by question execution and the application. Never echo raw errors.
PROVIDER_FAILURE_MESSAGES = MappingProxyType({
    "compatible_key_required": "Enter the API key in Reasoning model, then check and apply the model.",
    "compatible_authentication_failed": "The model server refused access. Check your API key and model permissions.",
    "compatible_model_changed": "The server reported a different model. Check and apply the model again before asking.",
    "compatible_model_missing": "The server did not identify the model that answered.",
    "compatible_settings_changed": "The provider settings changed. Check the model before asking again.",
    "compatible_incomplete_response": "The server did not finish a text response. No incomplete result was accepted.",
    "compatible_output_limit": "The model reached its output limit. No incomplete response was accepted.",
    "compatible_invalid_response": "The model server returned an unreadable response.",
    "compatible_endpoint_missing": "Check the API base URL and model name in Reasoning model.",
    "compatible_service_error": "The model server returned an error. Check its address and service status.",
    "compatible_request_rejected": "The server rejected the request. Check the model, context size and output format.",
    "compatible_context_limit": "The server rejected the request size. Choose a model with more context or a smaller Topic.",
    "compatible_connection_failed": "Cannot reach the selected model server. Check its address and service status.",
    "compatible_tls_error": "RAGI could not verify the HTTPS connection to the model server.",
    "compatible_rate_limit": "The model server reported a usage limit. Check your quota or try again later.",
    "ollama_output_limit_reached": "The local model reached its output limit before finishing. No incomplete response was accepted.",
    "ollama_context_capacity_exceeded": "The request does not fit the local model's configured context. Choose a larger supported context or narrow the question.",
    "ollama_response_missing": "The local model returned no final response.",
    "ollama_json_invalid": "The local model returned an unreadable response.",
})


def provider_failure_message(error: Exception, fallback: str) -> str:
    if isinstance(error, SemanticProviderUnavailableError) and len(error.args) == 1:
        code = error.args[0]
        if type(code) is str:
            return PROVIDER_FAILURE_MESSAGES.get(code, fallback)
    return fallback


class SemanticProviderTimeoutError(TimeoutError):
    pass


class SemanticProviderCancelledError(RuntimeError):
    pass


__all__ = [
    "PROVIDER_FAILURE_MESSAGES",
    "DurableSemanticProvider",
    "SemanticProvider",
    "SemanticProviderCancelledError",
    "SemanticProviderLifecycle",
    "SemanticProviderReadiness",
    "SemanticProviderResponse",
    "SemanticProviderTimeoutError",
    "SemanticProviderUnavailableError",
    "SemanticProviderUsage",
    "provider_failure_message",
]
