"""Deterministic semantic provider used by software tests and runner recovery tests."""

from __future__ import annotations

import threading
from collections import deque
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from super_rag.semantic.contracts import ModelExecutionIdentity, SemanticTaskBinding
from super_rag.semantic.providers import (
    SemanticProviderReadiness,
    SemanticProviderResponse,
    SemanticProviderUsage,
)


class StubSemanticResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_json: str = Field(min_length=1)
    input_tokens: int = Field(default=10, ge=0)
    output_tokens: int = Field(default=10, ge=0)


class StubSemanticProvider:
    def __init__(
        self,
        *,
        identity: ModelExecutionIdentity,
        responses: tuple[StubSemanticResponse, ...],
    ) -> None:
        self._identity = identity
        self._responses = deque(responses)
        self.invocation_count = 0
        self.prompts: list[str] = []
        self.bindings: list[SemanticTaskBinding] = []

    @property
    def identity(self) -> ModelExecutionIdentity:
        return self._identity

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
        del output_schema
        if cancellation.is_set():
            raise RuntimeError("stub was invoked after cancellation")
        if not self._responses:
            raise AssertionError("semantic test stub has no remaining response")
        self.invocation_count += 1
        self.prompts.append(prompt)
        self.bindings.append(binding)
        response = self._responses.popleft()
        return SemanticProviderResponse(
            output_json=response.output_json,
            usage=SemanticProviderUsage(
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
            ),
            observed_provider_revision="stub-provider.v1",
        )


__all__ = ["StubSemanticProvider", "StubSemanticResponse"]
