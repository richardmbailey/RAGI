"""An explicitly selected Chat Completions endpoint. No redirects, tools or fallback."""

from __future__ import annotations

import hashlib
import http.client
import json
import queue
import socket
import ssl
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit

import certifi
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SecretStr

from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticDisclosureClass,
    SemanticLocality,
    SemanticProviderKind,
    SemanticTaskBinding,
    compatible_locality,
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

_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
Unavailable = SemanticProviderUnavailableError


def compatible_identity(model: str, endpoint: str) -> ModelExecutionIdentity:
    if not model.strip() or model.strip() != model or not model.isprintable():
        raise ValueError("invalid model name")
    return ModelExecutionIdentity(
        provider=SemanticProviderKind.openai_compatible,
        requested_model_id=model,
        locality=compatible_locality(endpoint),
        client_name="ragi-chat-completions",
        client_revision="chat-completions.v1",
        client_digest="sha256:" + hashlib.sha256(b"ragi-chat-completions.v1").hexdigest(),
        endpoint=endpoint.rstrip("/"),
    )


def disclosure(identity: ModelExecutionIdentity) -> SemanticDisclosureClass:
    return (
        SemanticDisclosureClass.local_source_text if identity.locality == SemanticLocality.loopback_local
        else SemanticDisclosureClass.service_source_text
    )


class CompatibleOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    reported_model: str = Field(min_length=1, max_length=300)
    api_key_required: bool
    output_mode: Literal["schema", "prompt_json"]
    # Private attributes are omitted from the profile, digests and execution records.
    _access: tuple[ModelExecutionIdentity, SecretStr] | None = PrivateAttr(default=None)

    def with_key(self, identity: ModelExecutionIdentity, key: SecretStr) -> CompatibleOptions:
        if not self.api_key_required or self._access is not None:
            raise ValueError("unexpected model credentials")
        result = self.model_copy()
        result._access = (identity, key)
        return result

    def key_for(self, identity: ModelExecutionIdentity) -> SecretStr | None:
        if self._access:
            owner, key = self._access
            if identity != owner or not self.api_key_required:
                raise Unavailable("compatible_settings_changed")
            return key
        if self.api_key_required or identity.locality == SemanticLocality.service_backed:
            raise Unavailable("compatible_key_required")
        return None


def _contains_key(value: object, key: SecretStr | None) -> bool:
    if key is None or not isinstance(value, str):
        return False
    secret = key.get_secret_value()
    return value == secret or (len(secret) >= 8 and secret in value)


def _usage_count(usage: dict[str, Any], field: str) -> int | None:
    count = usage.get(field)
    if count is not None and (type(count) is not int or count < 0 or count > 2**63 - 1):
        raise Unavailable("compatible_invalid_response")
    return count


def _response(
    payload: Any, key: SecretStr | None, expected: str | None,
) -> SemanticProviderResponse:
    if not isinstance(payload, dict) or payload.get("error") is not None:
        raise Unavailable("compatible_invalid_response")
    reported = payload.get("model")
    if (
        not isinstance(reported, str) or not reported or len(reported) > 300 or not reported.isprintable()
        or reported.strip() != reported or _contains_key(reported, key)
    ):
        raise Unavailable("compatible_model_missing")
    if expected is not None and reported != expected:
        raise Unavailable("compatible_model_changed")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise Unavailable("compatible_invalid_response")
    choice = choices[0]
    if choice.get("finish_reason") == "length":
        raise Unavailable("compatible_output_limit")
    message = choice.get("message")
    if (
        choice.get("finish_reason") != "stop" or not isinstance(message, dict)
        or message.get("role") != "assistant" or message.get("tool_calls")
        or message.get("function_call") or message.get("refusal")
    ):
        raise Unavailable("compatible_incomplete_response")
    content = message.get("content")
    if (
        not isinstance(content, str) or not content.strip() or len(content) > 2_000_000
        or _contains_key(content, key)
    ):
        raise Unavailable("compatible_invalid_response")
    usage = payload.get("usage")
    if usage is None:
        usage = {}
    if not isinstance(usage, dict):
        raise Unavailable("compatible_invalid_response")
    details = usage.get("prompt_tokens_details")
    if details is not None and not isinstance(details, dict):
        raise Unavailable("compatible_invalid_response")
    return SemanticProviderResponse(
        output_json=content,
        usage=SemanticProviderUsage(
            input_tokens=_usage_count(usage, "prompt_tokens"),
            cached_input_tokens=_usage_count(details or {}, "cached_tokens"),
            output_tokens=_usage_count(usage, "completion_tokens"),
        ),
        observed_provider_revision=reported,
    )


def _post(
    endpoint: str, key: SecretStr | None, payload: dict[str, Any],
    timeout: float, cancellation: threading.Event,
) -> Any:
    """Connect directly to the checked origin. Never follow a redirect or use environment proxies."""
    parts = urlsplit(endpoint)
    host = parts.hostname
    assert host is not None
    connection: http.client.HTTPConnection
    if parts.scheme == "https":
        context = ssl.create_default_context()
        context.load_verify_locations(cafile=certifi.where())
        connection = http.client.HTTPSConnection(host, parts.port, timeout=timeout, context=context)
    else:
        connection = http.client.HTTPConnection(
            "127.0.0.1" if host == "localhost" else host, parts.port, timeout=timeout,
        )
    results: queue.Queue[bytes | Exception] = queue.Queue(maxsize=1)
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json", "Connection": "close"}
    if key:
        headers["Authorization"] = "Bearer " + key.get_secret_value()

    stopped = threading.Event()
    active_socket: socket.socket | None = None
    deadline = time.monotonic() + timeout

    def send() -> None:
        nonlocal active_socket
        try:
            connection.connect()
            # The response may take ownership of the socket. Keep a handle so
            # cancellation can also interrupt a stalled read on a closing connection.
            active_socket = connection.sock
            if stopped.is_set() or cancellation.is_set() or time.monotonic() >= deadline:
                return
            connection.request("POST", parts.path + "/chat/completions", body=body, headers=headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    code = {
                        401: "compatible_authentication_failed", 403: "compatible_authentication_failed",
                        404: "compatible_endpoint_missing", 429: "compatible_rate_limit",
                        400: "compatible_request_rejected", 413: "compatible_context_limit",
                        422: "compatible_request_rejected",
                    }.get(response.status, "compatible_service_error")
                    results.put(Unavailable(code))
                else:
                    results.put(response.read(_MAX_RESPONSE_BYTES + 1))
        except TimeoutError:
            results.put(SemanticProviderTimeoutError("compatible_timeout"))
        except ssl.SSLError:
            results.put(Unavailable("compatible_tls_error"))
        except (OSError, ValueError, http.client.HTTPException):
            results.put(Unavailable("compatible_connection_failed"))
        finally:
            connection.close()

    threading.Thread(target=send, name="ragi-chat-completions", daemon=True).start()
    while not cancellation.is_set() and time.monotonic() < deadline:
        try:
            raw = results.get(timeout=.05)
        except queue.Empty:
            continue
        if isinstance(raw, Exception):
            raise raw
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise Unavailable("compatible_invalid_response")
        try:
            return json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            raise Unavailable("compatible_invalid_response") from None
    stopped.set()
    if active_socket is not None:
        try:
            active_socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    if cancellation.is_set():
        raise SemanticProviderCancelledError("cancelled during compatible dispatch")
    raise SemanticProviderTimeoutError("compatible_timeout")


@dataclass(frozen=True)
class CompatibleSemanticProvider:
    identity: ModelExecutionIdentity
    options: CompatibleOptions

    def __post_init__(self) -> None:
        if self.identity != compatible_identity(self.identity.requested_model_id, self.identity.endpoint or ""):
            raise ValueError("inconsistent compatible identity")

    def preflight(self) -> SemanticProviderReadiness:
        try:
            self.options.key_for(self.identity)
        except Unavailable as error:
            return SemanticProviderReadiness(ready=False, execution_identity=self.identity, failure_code=str(error))
        return SemanticProviderReadiness(
            ready=True, execution_identity=self.identity, observed_client_revision=self.identity.client_revision,
            observed_client_digest=self.identity.client_digest, observed_provider_revision=self.options.reported_model,
        )

    def invoke(
        self, *, prompt: str, output_schema: dict[str, Any], binding: SemanticTaskBinding, cancellation: threading.Event,
    ) -> SemanticProviderResponse:
        return self._invoke(prompt, output_schema, binding, cancellation, None)

    def invoke_durable(
        self, *, prompt: str, output_schema: dict[str, Any], binding: SemanticTaskBinding, cancellation: threading.Event,
        lifecycle: SemanticProviderLifecycle,
    ) -> SemanticProviderResponse:
        return self._invoke(prompt, output_schema, binding, cancellation, lifecycle)

    def _invoke(
        self, prompt: str, schema: dict[str, Any], binding: SemanticTaskBinding, cancellation: threading.Event,
        lifecycle: SemanticProviderLifecycle | None,
    ) -> SemanticProviderResponse:
        key = self.options.key_for(self.identity)
        checking = binding.disclosure_class == SemanticDisclosureClass.synthetic_test
        if not checking and binding.disclosure_class != disclosure(self.identity):
            raise Unavailable("compatible_settings_changed")
        if binding.reasoning_effort is not None:
            raise Unavailable("compatible_settings_changed")
        payload: dict[str, Any] = {"model": self.identity.requested_model_id, "stream": False}
        if self.options.output_mode == "schema":
            payload["response_format"] = {
                "type": "json_schema", "json_schema": {"name": "ragi_response", "strict": True, "schema": schema},
            }
        else:
            prompt += "\n\nReturn just one JSON object matching this schema. No Markdown.\n" + json.dumps(schema)
        payload["messages"] = [{"role": "user", "content": prompt}]
        if cancellation.is_set():
            raise SemanticProviderCancelledError("cancelled before compatible dispatch")
        if lifecycle is not None:
            lifecycle.before_dispatch()
        assert self.identity.endpoint is not None
        raw = _post(self.identity.endpoint, key, payload, binding.timeout_seconds, cancellation)
        if cancellation.is_set():
            raise SemanticProviderCancelledError("cancelled during compatible dispatch")
        result = _response(raw, key, None if checking else self.options.reported_model)
        # Do not retain server metadata, responses to tools, hidden reasoning or credentials.
        if lifecycle is not None:
            lifecycle.output_received(result.model_dump_json().encode(), exit_code=0)
        return result

    def recover_durable_output(self, *, payload: bytes, exit_code: int) -> SemanticProviderResponse:
        try:
            result = SemanticProviderResponse.model_validate_json(payload, strict=True)
        except ValueError:
            raise Unavailable("compatible_invalid_response") from None
        if (
            exit_code != 0 or result.observed_provider_revision != self.options.reported_model
            or _contains_key(result.output_json, self.options.key_for(self.identity))
        ):
            raise Unavailable("compatible_invalid_response")
        return result
