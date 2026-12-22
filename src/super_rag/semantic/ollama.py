"""Loopback-only Ollama provider for the common semantic task runtime."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import queue
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field

from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticLocality,
    SemanticProviderKind,
    SemanticTaskBinding,
    SemanticTaskKind,
)
from super_rag.semantic.providers import (
    SemanticProviderCancelledError,
    SemanticProviderLifecycle,
    SemanticProviderReadiness,
    SemanticProviderResponse,
    SemanticProviderTimeoutError,
    SemanticProviderUnavailableError,
    SemanticProviderUsage,
)

JsonTransport = Callable[[str, dict[str, Any] | None, float], dict[str, Any]]
LOGGER = logging.getLogger(__name__)


def settings_identity(model: str, endpoint: str, model_digest: str) -> ModelExecutionIdentity:
    _require_loopback_endpoint(endpoint)
    return ModelExecutionIdentity(
        provider=SemanticProviderKind.ollama,
        requested_model_id=model,
        locality=SemanticLocality.loopback_local,
        client_name="super-rag-ollama-http",
        client_revision="semantic-ollama-settings.v1",
        client_digest="sha256:" + hashlib.sha256(b"super-rag-ollama-settings.v1").hexdigest(),
        local_model_digest=model_digest,
        endpoint=endpoint.rstrip("/"),
    )


class OllamaExecutionOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    context_tokens: int = Field(default=32768, ge=4096, le=262144)
    maximum_output_tokens: int = Field(default=4096, ge=256, le=16000)
    require_local_weights: bool = True
    thinking: bool = True
    output_mode: Literal["schema", "prompt_json"] = "schema"


class OllamaSemanticProvider:
    def __init__(
        self,
        identity: ModelExecutionIdentity,
        *,
        transport: JsonTransport | None = None,
        context_tokens: int = 65_536,
        maximum_output_tokens: int = 8_000,
        seed: int = 17,
        require_local_weights: bool = False,
        thinking: bool = False,
        output_mode: Literal["schema", "prompt_json"] = "schema",
    ) -> None:
        if identity.provider != SemanticProviderKind.ollama:
            raise ValueError("Ollama provider requires an Ollama execution identity")
        assert identity.endpoint is not None
        _require_loopback_endpoint(identity.endpoint)
        if context_tokens < 1_000 or maximum_output_tokens < 1:
            raise ValueError("Ollama semantic budgets must be positive")
        self._identity = identity
        self.transport = transport or _request_json
        self.context_tokens = context_tokens
        self.maximum_output_tokens = maximum_output_tokens
        self.seed = seed
        self.require_local_weights = require_local_weights
        self.thinking = thinking
        self._supports_thinking = True
        if output_mode not in {"schema", "prompt_json"}:
            raise ValueError("unknown Ollama output mode")
        self.output_mode = output_mode

    @property
    def identity(self) -> ModelExecutionIdentity:
        return self._identity

    def _schema_suffix(self, output_schema: dict[str, Any]) -> str:
        if self.output_mode != "prompt_json":
            return ""
        return (
            "\n\nREQUIRED OUTPUT\nReturn only one JSON object matching this schema, "
            "with all required fields and no Markdown fences.\n"
            + json.dumps(output_schema, sort_keys=True, separators=(",", ":"))
        )

    def maximum_prompt_bytes(self, output_schema: dict[str, Any]) -> int:
        """Apply the same conservative context check before selecting source excerpts."""
        schema = (json.dumps(output_schema) if self.output_mode == "schema"
                  else self._schema_suffix(output_schema))
        return self.context_tokens - 1024 - self.maximum_output_tokens - len(schema.encode("utf-8"))

    def preflight(self) -> SemanticProviderReadiness:
        assert self.identity.endpoint is not None
        try:
            payload = self.transport(self.identity.endpoint + "/api/tags", None, 10)
            models = payload.get("models")
            if not isinstance(models, list):
                raise SemanticProviderUnavailableError("ollama_tags_invalid")
            match = next(
                (
                    item
                    for item in models
                    if isinstance(item, Mapping)
                    and item.get("name") == self.identity.requested_model_id
                    and "sha256:" + str(item.get("digest"))
                    == self.identity.local_model_digest
                ),
                None,
            )
            if match is None:
                raise SemanticProviderUnavailableError("ollama_model_digest_mismatch")
            if self.require_local_weights:
                show = self.transport(self.identity.endpoint + "/api/show", {"model": self.identity.requested_model_id}, 10)
                require_local_completion_model(match, show, context_tokens=self.context_tokens)
                self._supports_thinking = "thinking" in show.get("capabilities", [])
        except SemanticProviderUnavailableError as exc:
            return SemanticProviderReadiness(
                ready=False,
                execution_identity=self.identity,
                failure_code=str(exc),
            )
        return SemanticProviderReadiness(
            ready=True,
            execution_identity=self.identity,
            observed_client_revision=self.identity.client_revision,
            observed_provider_revision=str(match.get("modified_at", "unknown")),
        )

    def invoke(
        self,
        *,
        prompt: str,
        output_schema: dict[str, Any],
        binding: SemanticTaskBinding,
        cancellation: threading.Event,
    ) -> SemanticProviderResponse:
        return self._invoke(prompt=prompt, output_schema=output_schema, binding=binding,
                            cancellation=cancellation)

    def invoke_durable(
        self, *, prompt: str, output_schema: dict[str, Any], binding: SemanticTaskBinding,
        cancellation: threading.Event, lifecycle: SemanticProviderLifecycle,
    ) -> SemanticProviderResponse:
        return self._invoke(prompt=prompt, output_schema=output_schema, binding=binding,
                            cancellation=cancellation, lifecycle=lifecycle)

    def recover_durable_output(self, *, payload: bytes, exit_code: int) -> SemanticProviderResponse:
        if exit_code != 0:
            raise SemanticProviderUnavailableError("ollama_output_failed")
        try:
            value = json.loads(payload)
        except (ValueError, UnicodeError) as exc:
            raise SemanticProviderUnavailableError("ollama_json_invalid") from exc
        if not isinstance(value, dict):
            raise SemanticProviderUnavailableError("ollama_json_invalid")
        return self._response(value)

    def _invoke(
        self, *, prompt: str, output_schema: dict[str, Any], binding: SemanticTaskBinding,
        cancellation: threading.Event, lifecycle: SemanticProviderLifecycle | None = None,
    ) -> SemanticProviderResponse:
        if cancellation.is_set():
            raise SemanticProviderCancelledError("cancelled before Ollama dispatch")
        original_prompt = prompt
        required_context_bound: int | None = None
        prompt += self._schema_suffix(output_schema)
        if self.require_local_weights:
            readiness = self.preflight()
            if not readiness.ready:
                raise SemanticProviderUnavailableError(readiness.failure_code or "ollama_not_ready")
            # A deliberately conservative byte bound leaves space for the template and
            # generated tokens. Reject before Ollama can silently truncate the prompt.
            required_context_bound = (
                len(original_prompt.encode("utf-8")) + self.context_tokens
                - self.maximum_prompt_bytes(output_schema)
            )
            if required_context_bound > self.context_tokens:
                LOGGER.info("ollama_request_rejected %s", json.dumps({
                    "model": self.identity.requested_model_id,
                    "task": binding.task_kind.value,
                    "output_mode": self.output_mode,
                    "reason": "ollama_context_capacity_exceeded",
                    "context_tokens": self.context_tokens,
                    "required_conservative_context_bound": required_context_bound,
                }, sort_keys=True))
                raise SemanticProviderUnavailableError("ollama_context_capacity_exceeded")
        assert self.identity.endpoint is not None
        request_payload: dict[str, Any] = {
            "model": self.identity.requested_model_id,
            "prompt": prompt,
            "stream": False,
            "think": self.thinking and self._supports_thinking,
            "keep_alive": "10m",
            "options": {
                "temperature": 0,
                "top_p": 1,
                "seed": self.seed,
                "num_predict": self.maximum_output_tokens,
                "num_ctx": self.context_tokens,
            },
        }
        if self.output_mode == "schema":
            request_payload["format"] = output_schema
        if lifecycle is not None:
            lifecycle.before_dispatch()
        started = time.monotonic()
        effective_format: str = self.output_mode
        try:
            payload = self._invoke_transport(
                self.identity.endpoint + "/api/generate",
                request_payload,
                binding.timeout_seconds,
                cancellation,
            )
        except SemanticProviderUnavailableError as exc:
            if (not binding.allow_format_fallback
                    or str(exc) != "ollama_http_400" or self.output_mode != "schema"):
                raise
            fallback_prompt = (
                prompt
                + "\n\nREQUIRED JSON SCHEMA\n"
                + json.dumps(output_schema, sort_keys=True, separators=(",", ":"))
            )
            from super_rag.answer_trace import active_trace

            qa_trace = active_trace()
            if qa_trace is not None:
                stage = (
                    "draft_model_requests"
                    if binding.task_kind == SemanticTaskKind.answer_draft
                    else "execution_log"
                )
                qa_trace.record(
                    stage,
                    f"Actual Ollama fallback prompt for {binding.task_kind.value}",
                    fallback_prompt,
                )
            payload = self._invoke_transport(
                self.identity.endpoint + "/api/generate",
                {
                    **request_payload,
                    "prompt": fallback_prompt,
                    "format": "json",
                },
                binding.timeout_seconds,
                cancellation,
            )
            effective_format = "json_fallback"
        LOGGER.info("ollama_generation %s", json.dumps({
            "model": self.identity.requested_model_id,
            "model_digest": self.identity.local_model_digest,
            "task": binding.task_kind.value,
            "prompt_digest": "sha256:" + hashlib.sha256(original_prompt.encode()).hexdigest(),
            "output_mode": self.output_mode,
            "effective_format": effective_format,
            "thinking_requested": request_payload["think"],
            "context_tokens": self.context_tokens,
            "required_conservative_context_bound": required_context_bound,
            "input_tokens": _payload_count(payload, "prompt_eval_count"),
            "output_tokens": _payload_count(payload, "eval_count"),
            "done_reason": payload.get("done_reason"),
            "thinking_characters": len(str(payload.get("thinking", ""))),
            "response_characters": len(str(payload.get("response", ""))),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }, sort_keys=True))
        if cancellation.is_set():
            raise SemanticProviderCancelledError("cancelled during Ollama dispatch")
        if lifecycle is not None:
            lifecycle.output_received(json.dumps(payload).encode("utf-8"), exit_code=0)
        return self._response(payload)

    def _response(self, payload: dict[str, Any]) -> SemanticProviderResponse:
        if payload.get("done_reason") == "length":
            raise SemanticProviderUnavailableError("ollama_output_limit_reached")
        response = payload.get("response")
        if not isinstance(response, str) or not response.strip():
            raise SemanticProviderUnavailableError("ollama_response_missing")
        return SemanticProviderResponse(
            output_json=response.strip(),
            usage=SemanticProviderUsage(
                input_tokens=_payload_count(payload, "prompt_eval_count"),
                output_tokens=_payload_count(payload, "eval_count"),
            ),
            observed_provider_revision=(
                str(payload["model"]) if isinstance(payload.get("model"), str) else None
            ),
        )

    def _invoke_transport(
        self,
        url: str,
        payload: dict[str, Any],
        timeout_seconds: float,
        cancellation: threading.Event,
    ) -> dict[str, Any]:
        result: queue.Queue[tuple[bool, object]] = queue.Queue(maxsize=1)

        def dispatch() -> None:
            try:
                result.put((True, self.transport(url, payload, timeout_seconds)))
            except BaseException as exc:
                result.put((False, exc))

        thread = threading.Thread(
            target=dispatch,
            name="ragi-ollama-request",
            daemon=True,
        )
        thread.start()
        deadline = time.monotonic() + timeout_seconds
        while True:
            if cancellation.is_set():
                raise SemanticProviderCancelledError("cancelled during Ollama dispatch")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SemanticProviderTimeoutError("ollama_request_timeout")
            try:
                succeeded, value = result.get(timeout=min(0.1, remaining))
            except queue.Empty:
                continue
            if succeeded:
                assert isinstance(value, dict)
                return value
            assert isinstance(value, BaseException)
            raise value


def _require_loopback_endpoint(endpoint: str) -> None:
    parsed = urlparse(endpoint)
    if parsed.scheme != "http" or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Ollama endpoint must be a plain loopback HTTP origin")
    if parsed.path not in {"", "/"} or parsed.hostname is None:
        raise ValueError("Ollama endpoint must not contain a path")
    host = "127.0.0.1" if parsed.hostname.casefold() == "localhost" else parsed.hostname
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError("Ollama endpoint host must be a numeric loopback or localhost") from exc
    if not address.is_loopback:
        raise ValueError("Ollama endpoint must be loopback-only")
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise ValueError("invalid Ollama port")


def require_local_completion_model(
    tag: Mapping[str, Any], show: Mapping[str, Any], *, context_tokens: int,
) -> None:
    """Reject cloud proxies and embedding-only models before sending any source text."""
    if any(record.get(key) for record in (tag, show) for key in ("remote_host", "remote_model")):
        raise SemanticProviderUnavailableError("ollama_cloud_model_not_allowed")
    info = show.get("model_info")
    capabilities = show.get("capabilities", [])
    if not isinstance(info, dict) or not isinstance(capabilities, list):
        raise SemanticProviderUnavailableError("ollama_local_weights_unverified")
    parameter_count = info.get("general.parameter_count")
    if not isinstance(parameter_count, int) or parameter_count <= 0 or not tag.get("size"):
        raise SemanticProviderUnavailableError("ollama_local_weights_unverified")
    if "completion" not in capabilities:
        raise SemanticProviderUnavailableError("ollama_completion_required")
    lengths = [v for k, v in info.items() if k.endswith(".context_length") and isinstance(v, int)]
    if not lengths or context_tokens > max(lengths):
        raise SemanticProviderUnavailableError("ollama_context_not_supported")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise SemanticProviderUnavailableError("ollama_redirect_not_allowed")


def _request_json(
    url: str,
    payload: dict[str, Any] | None,
    timeout_seconds: float,
) -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    try:
        # Never pass private prompts through an ambient proxy or follow a redirect.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        with opener.open(request, timeout=timeout_seconds) as response:
            data = response.read(8_000_001)
            if len(data) > 8_000_000:
                raise SemanticProviderUnavailableError("ollama_response_too_large")
            parsed = json.loads(data)
    except TimeoutError as exc:
        raise SemanticProviderTimeoutError("ollama_request_timeout") from exc
    except urllib.error.HTTPError as exc:
        raise SemanticProviderUnavailableError(f"ollama_http_{exc.code}") from exc
    except OSError as exc:
        raise SemanticProviderUnavailableError("ollama_service_unavailable") from exc
    except (ValueError, UnicodeError) as exc:
        raise SemanticProviderUnavailableError("ollama_json_invalid") from exc
    if not isinstance(parsed, dict):
        raise SemanticProviderUnavailableError("ollama_json_invalid")
    return parsed


def _payload_count(payload: dict[str, Any], field: str) -> int | None:
    value = payload.get(field)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SemanticProviderUnavailableError("ollama_usage_invalid")
    return value


__all__ = ["OllamaSemanticProvider"]
