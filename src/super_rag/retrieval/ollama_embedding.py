"""Authenticated loopback-only Ollama embedding provider."""

from __future__ import annotations

import json
import math
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import canonical_digest, canonical_json_bytes
from super_rag.retrieval.learned_retrieval_contracts import (
    EmbeddingBatchRequest,
    EmbeddingBatchResult,
    EmbeddingModelProfile,
    EmbeddingNormalization,
    EmbeddingProviderReadiness,
    EmbeddingReadinessState,
    EmbeddingVector,
    LearnedRetrievalFailure,
    LearnedRetrievalFailureCode,
    LocalEmbeddingCallReceipt,
    LocalSourceDisclosure,
)

EmbeddingJsonTransport = Callable[
    [str, Mapping[str, object] | None, float],
    dict[str, object],
]

_MAXIMUM_RESPONSE_BYTES = 64 * 1024 * 1024

_RUNTIME_COMPATIBILITY_PROBES = (
    "Instruct: Retrieve passages that answer the user's question.\nQuery:\n"
    "Under what electricity-system and vehicle-lifecycle conditions do electric cars "
    "produce substantial net emissions reductions?",
    "Lifecycle emissions of battery-electric vehicles\n\nElectricity generation > Regional "
    "power systems\n\nRepresentation: paragraph_child\n\nNet greenhouse-gas benefits depend "
    "on the carbon intensity of marginal electricity, battery manufacturing emissions, "
    "vehicle efficiency, lifetime mileage, and end-of-life treatment.",
    "Café naïve — CO₂, CH₄ & N₂O; 1.5°C / 2030–2050.",  # noqa: RUF001
)

# Each fingerprint is produced by the exact admitted runtime and model profile. A newer
# runtime is compatible only when every value from the complete probe suite is identical.
_VERIFIED_RUNTIME_VECTOR_FINGERPRINTS: dict[tuple[str, str], str] = {
    (
        "sha256:30561ce45173b7ca6b62704fe7dcf4355f3fca003a1d9cafa9782ab2e2a51661",
        "0.33.2",
    ): "sha256:f19d073043d5f714e43a39ec2618104c2e5d483789ddf6d126deb43c38eddcce",
}

_RUNTIME_COMPATIBILITY_PROBE_SUITE_DIGEST = canonical_digest(
    list(_RUNTIME_COMPATIBILITY_PROBES)
)
_SHA256_PATTERN = r"^sha256:[0-9a-f]{64}$"


class OllamaRuntimeCompatibilityCandidate(BaseModel):
    """One server-observed compatibility result; it grants no admission itself."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    state: Literal["admitted", "compatible", "incompatible", "unverified"]
    profile_digest: str = Field(pattern=_SHA256_PATTERN)
    model_manifest_digest: str = Field(pattern=_SHA256_PATTERN)
    configured_runtime_version: str = Field(min_length=1, max_length=200)
    observed_runtime_version: str = Field(min_length=1, max_length=200)
    probe_suite_digest: str = Field(pattern=_SHA256_PATTERN)
    expected_vector_fingerprint: str | None = Field(
        default=None,
        pattern=_SHA256_PATTERN,
    )
    observed_vector_fingerprint: str = Field(pattern=_SHA256_PATTERN)


class OllamaRuntimeCompatibilityReceipt(BaseModel):
    """Durable local admission for one exact equivalent runtime identity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi-ollama-runtime-acceptance.v1"] = (
        "ragi-ollama-runtime-acceptance.v1"
    )
    profile_digest: str = Field(pattern=_SHA256_PATTERN)
    model_manifest_digest: str = Field(pattern=_SHA256_PATTERN)
    runtime_version: str = Field(min_length=1, max_length=200)
    probe_suite_digest: str = Field(pattern=_SHA256_PATTERN)
    vector_fingerprint: str = Field(pattern=_SHA256_PATTERN)
    accepted_at: str = Field(min_length=1, max_length=100)
    receipt_digest: str = Field(pattern=_SHA256_PATTERN)

    @model_validator(mode="after")
    def _receipt_is_authenticated(self) -> OllamaRuntimeCompatibilityReceipt:
        payload = self.model_dump(mode="json", exclude={"receipt_digest"})
        if canonical_digest(payload) != self.receipt_digest:
            raise ValueError("Ollama compatibility receipt digest is invalid")
        return self


class OllamaRuntimeCompatibilityStatus(BaseModel):
    """Non-probing Settings view of configured and locally accepted identities."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    configured_runtime_version: str = Field(min_length=1, max_length=200)
    installed_runtime_version: str | None = Field(default=None, max_length=200)
    accepted_runtime_version: str | None = Field(default=None, max_length=200)
    candidate_runtime_version: str | None = Field(default=None, max_length=200)
    profile_digest: str = Field(pattern=_SHA256_PATTERN)


class OllamaRuntimeCompatibilityStore:
    """Fail-closed local persistence for one accepted Ollama runtime revision."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def read(
        self,
        *,
        profile: EmbeddingModelProfile,
        runtime_version: str,
    ) -> OllamaRuntimeCompatibilityReceipt | None:
        receipt = self.read_any()
        if receipt is None:
            return None
        if (
            receipt.profile_digest != profile.digest
            or receipt.model_manifest_digest != profile.model_manifest_digest
            or receipt.runtime_version != runtime_version
            or receipt.probe_suite_digest != _RUNTIME_COMPATIBILITY_PROBE_SUITE_DIGEST
        ):
            return None
        return receipt

    def read_any(self) -> OllamaRuntimeCompatibilityReceipt | None:
        try:
            if (
                self.path.is_symlink()
                or not self.path.is_file()
                or self.path.stat().st_size > 100_000
            ):
                return None
            return OllamaRuntimeCompatibilityReceipt.model_validate_json(
                self.path.read_bytes()
            )
        except (OSError, ValueError):
            return None

    def write(
        self,
        candidate: OllamaRuntimeCompatibilityCandidate,
        *,
        accepted_at: str,
    ) -> OllamaRuntimeCompatibilityReceipt:
        if candidate.state != "compatible":
            raise ValueError("only an exactly compatible Ollama runtime can be accepted")
        if (
            candidate.expected_vector_fingerprint is None
            or candidate.observed_vector_fingerprint
            != candidate.expected_vector_fingerprint
            or candidate.probe_suite_digest
            != _RUNTIME_COMPATIBILITY_PROBE_SUITE_DIGEST
        ):
            raise ValueError("Ollama compatibility candidate is not equivalent")
        payload = {
            "schema_version": "ragi-ollama-runtime-acceptance.v1",
            "profile_digest": candidate.profile_digest,
            "model_manifest_digest": candidate.model_manifest_digest,
            "runtime_version": candidate.observed_runtime_version,
            "probe_suite_digest": candidate.probe_suite_digest,
            "vector_fingerprint": candidate.observed_vector_fingerprint,
            "accepted_at": accepted_at,
        }
        receipt = OllamaRuntimeCompatibilityReceipt.model_validate(
            {**payload, "receipt_digest": canonical_digest(payload)}
        )
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("xb") as target:
                target.write(canonical_json_bytes(receipt))
                target.flush()
                os.fsync(target.fileno())
            os.replace(temporary, self.path)
            directory = os.open(
                self.path.parent,
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
            )
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)
        return receipt


class EmbeddingProviderError(RuntimeError):
    """One typed embedding-provider failure."""

    def __init__(
        self,
        failure: LearnedRetrievalFailure,
        *,
        dispatch_indeterminate: bool = False,
        observed_runtime_version: str | None = None,
    ) -> None:
        super().__init__(failure.technical_detail)
        self.failure = failure
        self.dispatch_indeterminate = dispatch_indeterminate
        self.observed_runtime_version = observed_runtime_version


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        request: urllib.request.Request,
        file_pointer: Any,
        code: int,
        message: str,
        headers: Any,
        new_url: str,
    ) -> None:
        del request, file_pointer, code, message, headers, new_url
        raise urllib.error.URLError("ollama_redirect_rejected")


def _failure(
    code: LearnedRetrievalFailureCode,
    detail: str,
    *,
    retryable: bool,
) -> LearnedRetrievalFailure:
    public_messages = {
        LearnedRetrievalFailureCode.provider_unavailable: (
            "The selected local embedding service is unavailable."
        ),
        LearnedRetrievalFailureCode.runtime_version_unaccepted: (
            "The installed Ollama release needs a compatibility check in Settings."
        ),
        LearnedRetrievalFailureCode.runtime_behavior_mismatch: (
            "The installed Ollama release changes embedding behaviour and cannot be accepted."
        ),
        LearnedRetrievalFailureCode.model_unavailable: (
            "The selected local embedding model is unavailable."
        ),
        LearnedRetrievalFailureCode.model_manifest_mismatch: (
            "The installed local embedding model does not match the selected profile."
        ),
        LearnedRetrievalFailureCode.dimensions_mismatch: (
            "The local embedding model returned an unexpected vector shape."
        ),
        LearnedRetrievalFailureCode.malformed_vector: (
            "The local embedding model returned an invalid vector."
        ),
        LearnedRetrievalFailureCode.timeout: "The local embedding request timed out.",
        LearnedRetrievalFailureCode.cancelled: "The local embedding request was cancelled.",
        LearnedRetrievalFailureCode.budget_exceeded: (
            "The local embedding request exceeded its configured bound."
        ),
        LearnedRetrievalFailureCode.provider_failed: (
            "The local embedding service could not complete the request."
        ),
    }
    return LearnedRetrievalFailure(
        code=code,
        component="ollama_embedding_provider",
        retryable=retryable,
        public_message=public_messages.get(code, "The local embedding request failed."),
        technical_detail=detail,
    )


class OllamaEmbeddingProvider:
    """Narrow embedding capability bound to one exact local model profile."""

    def __init__(
        self,
        profile: EmbeddingModelProfile,
        *,
        transport: EmbeddingJsonTransport | None = None,
        compatibility_store: OllamaRuntimeCompatibilityStore | None = None,
    ) -> None:
        self.profile = profile
        self.transport = transport or _request_json
        self.compatibility_store = compatibility_store
        self._call_receipts: list[LocalEmbeddingCallReceipt] = []
        self._dispatch_lock = threading.Lock()
        self._runtime_compatibility_lock = threading.Lock()
        self._verified_runtime_compatibility: set[tuple[str, str]] = set()

    def check_runtime_compatibility(
        self,
        *,
        timeout_seconds: float | None = None,
    ) -> OllamaRuntimeCompatibilityCandidate:
        """Probe the installed runtime without granting it admission."""

        profile = self.profile
        observed_version = self._authenticate(
            profile,
            timeout_seconds=timeout_seconds,
            verify_runtime=False,
        )
        bounded_timeout = profile.timeout_seconds if timeout_seconds is None else timeout_seconds
        observed_fingerprint = self._runtime_vector_fingerprint(
            profile,
            timeout_seconds=bounded_timeout,
        )
        expected_fingerprint = self._baseline_vector_fingerprint(profile)
        built_in = _VERIFIED_RUNTIME_VECTOR_FINGERPRINTS.get(
            (profile.digest, observed_version)
        )
        receipt = (
            self.compatibility_store.read(
                profile=profile,
                runtime_version=observed_version,
            )
            if self.compatibility_store is not None
            else None
        )
        if expected_fingerprint is None:
            state: Literal["admitted", "compatible", "incompatible", "unverified"] = (
                "unverified"
            )
        elif observed_fingerprint != expected_fingerprint:
            state = "incompatible"
        elif (
            observed_version == profile.admitted_provider_runtime_version
            or built_in == observed_fingerprint
            or (receipt is not None and receipt.vector_fingerprint == observed_fingerprint)
        ):
            state = "admitted"
        else:
            state = "compatible"
        return OllamaRuntimeCompatibilityCandidate(
            state=state,
            profile_digest=profile.digest,
            model_manifest_digest=profile.model_manifest_digest,
            configured_runtime_version=profile.admitted_provider_runtime_version,
            observed_runtime_version=observed_version,
            probe_suite_digest=_RUNTIME_COMPATIBILITY_PROBE_SUITE_DIGEST,
            expected_vector_fingerprint=expected_fingerprint,
            observed_vector_fingerprint=observed_fingerprint,
        )

    def runtime_compatibility_status(
        self,
        *,
        timeout_seconds: float | None = None,
    ) -> OllamaRuntimeCompatibilityStatus:
        try:
            installed_runtime_version = self._observe_runtime_version(
                timeout_seconds=timeout_seconds,
            )
        except EmbeddingProviderError:
            installed_runtime_version = None
        accepted = (
            self.compatibility_store.read_any()
            if self.compatibility_store is not None
            else None
        )
        return OllamaRuntimeCompatibilityStatus(
            configured_runtime_version=self.profile.admitted_provider_runtime_version,
            installed_runtime_version=installed_runtime_version,
            accepted_runtime_version=(
                accepted.runtime_version
                if accepted is not None
                and accepted.profile_digest == self.profile.digest
                and accepted.model_manifest_digest == self.profile.model_manifest_digest
                and accepted.probe_suite_digest
                == _RUNTIME_COMPATIBILITY_PROBE_SUITE_DIGEST
                and accepted.vector_fingerprint
                == self._baseline_vector_fingerprint(self.profile)
                else None
            ),
            candidate_runtime_version=None,
            profile_digest=self.profile.digest,
        )

    def _observe_runtime_version(self, *, timeout_seconds: float | None = None) -> str:
        profile = self.profile
        bounded_timeout = profile.timeout_seconds if timeout_seconds is None else timeout_seconds
        if not math.isfinite(bounded_timeout) or bounded_timeout <= 0:
            raise ValueError("embedding readiness timeout must be finite and positive")
        response = self._transport_call(
            profile.endpoint + "/api/version",
            None,
            profile,
            timeout_seconds=bounded_timeout,
        )
        observed = response.get("version")
        if not isinstance(observed, str) or not observed:
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.provider_unavailable,
                    "ollama version response lacks a runtime version",
                    retryable=True,
                )
            )
        return observed

    def accept_runtime_compatibility(
        self,
        *,
        accepted_at: str,
        timeout_seconds: float | None = None,
    ) -> OllamaRuntimeCompatibilityReceipt:
        """Rerun the server-side probe and persist only exact equivalence."""

        if self.compatibility_store is None:
            raise ValueError("Ollama compatibility persistence is not configured")
        candidate = self.check_runtime_compatibility(timeout_seconds=timeout_seconds)
        receipt = self.compatibility_store.write(candidate, accepted_at=accepted_at)
        self._verified_runtime_compatibility.discard(
            (candidate.profile_digest, candidate.observed_runtime_version)
        )
        return receipt

    @property
    def call_receipts(self) -> tuple[LocalEmbeddingCallReceipt, ...]:
        return tuple(self._call_receipts)

    def readiness(
        self,
        profile: EmbeddingModelProfile,
        *,
        timeout_seconds: float | None = None,
    ) -> EmbeddingProviderReadiness:
        try:
            self._require_profile(profile)
            observed_version = self._authenticate(
                profile,
                timeout_seconds=timeout_seconds,
            )
        except EmbeddingProviderError as exc:
            return EmbeddingProviderReadiness(
                provider=profile.provider,
                state=EmbeddingReadinessState.not_ready,
                model_profile_digest=profile.digest,
                observed_provider_runtime_version=exc.observed_runtime_version,
                admitted_model_manifest_digest=None,
                dimensions=None,
                reason_code=exc.failure.code,
            )
        return EmbeddingProviderReadiness(
            provider=profile.provider,
            state=EmbeddingReadinessState.ready,
            model_profile_digest=profile.digest,
            observed_provider_runtime_version=observed_version,
            admitted_model_manifest_digest=profile.model_manifest_digest,
            dimensions=profile.output_dimensions,
            reason_code=None,
        )

    def prepare_startup(self, *, timeout_seconds: float) -> EmbeddingProviderReadiness:
        """Use a local receipt for a new runtime only after exact verification."""

        profile = self.profile
        readiness = self.readiness(profile, timeout_seconds=timeout_seconds)
        if (
            readiness.reason_code != LearnedRetrievalFailureCode.runtime_version_unaccepted
            or self.compatibility_store is None
            or self._baseline_vector_fingerprint(profile) is None
        ):
            return readiness
        try:
            candidate = self.check_runtime_compatibility(timeout_seconds=timeout_seconds)
            if candidate.state == "incompatible":
                return readiness.model_copy(update={
                    "observed_provider_runtime_version": candidate.observed_runtime_version,
                    "reason_code": LearnedRetrievalFailureCode.runtime_behavior_mismatch,
                })
            if candidate.state == "unverified":
                return readiness
            if candidate.state == "compatible":
                # The admission must describe the runtime and model still installed
                # after the deterministic probe completed.
                current_version = self._authenticate(
                    profile, timeout_seconds=timeout_seconds, verify_runtime=False,
                )
                if current_version != candidate.observed_runtime_version:
                    return readiness.model_copy(update={
                        "observed_provider_runtime_version": current_version,
                    })
                self.compatibility_store.write(
                    candidate, accepted_at=datetime.now(UTC).isoformat(),
                )
        except EmbeddingProviderError as exc:
            return readiness.model_copy(update={"reason_code": exc.failure.code})
        return self.readiness(profile, timeout_seconds=timeout_seconds)

    def embed(
        self,
        request: EmbeddingBatchRequest,
        *,
        profile: EmbeddingModelProfile,
        cancellation: threading.Event,
    ) -> EmbeddingBatchResult:
        call_id = "local-embedding-call:" + canonical_digest(
            {"request_digest": request.digest, "attempt": len(self._call_receipts) + 1}
        ).removeprefix("sha256:")
        if cancellation.is_set():
            self._record_not_dispatched(call_id, request, profile)
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.cancelled,
                    "embedding request cancelled before provider dispatch",
                    retryable=False,
                )
            )
        try:
            self._require_profile(profile)
            self._validate_request(request, profile)
            self._authenticate(profile)
        except EmbeddingProviderError:
            self._record_not_dispatched(call_id, request, profile)
            raise
        if cancellation.is_set():
            self._record_not_dispatched(call_id, request, profile)
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.cancelled,
                    "embedding request cancelled before source dispatch",
                    retryable=False,
                )
            )

        disclosures = self._disclosures(request)
        started_at = datetime.now(UTC)
        payload: Mapping[str, object] = {
            "model": profile.install_name,
            "input": [item.text for item in request.items],
            "truncate": False,
            "dimensions": profile.output_dimensions,
            "keep_alive": f"{profile.keep_alive_seconds}s",
            "options": {"num_ctx": profile.maximum_context_tokens},
        }
        acquired = False
        while not cancellation.is_set():
            acquired = self._dispatch_lock.acquire(timeout=0.05)
            if acquired:
                break
        if cancellation.is_set() or not acquired:
            if acquired:
                self._dispatch_lock.release()
            self._record_not_dispatched(call_id, request, profile)
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.cancelled,
                    "embedding request cancelled while waiting for source dispatch",
                    retryable=False,
                )
            )
        try:
            raw = self._invoke_cancellable(
                profile.endpoint + "/api/embed",
                payload,
                profile.timeout_seconds,
                cancellation,
            )
            result = self._parse_result(raw, request=request, profile=profile)
            self._authenticate(profile)
        except EmbeddingProviderError as exc:
            state: Literal["indeterminate", "failed"] = (
                "indeterminate" if exc.dispatch_indeterminate else "failed"
            )
            completed_at = None if state == "indeterminate" else datetime.now(UTC)
            self._call_receipts.append(
                LocalEmbeddingCallReceipt(
                    call_id=call_id,
                    request_id=request.request_id,
                    purpose=request.purpose,
                    provider=profile.provider,
                    model_profile_digest=profile.digest,
                    provider_dispatch_state=state,
                    input_ids=tuple(item.input_id for item in request.items),
                    input_digest=request.digest,
                    output_digest=None,
                    disclosures=disclosures,
                    started_at=started_at,
                    completed_at=completed_at,
                )
            )
            raise
        completed_at = datetime.now(UTC)
        self._call_receipts.append(
            LocalEmbeddingCallReceipt(
                call_id=call_id,
                request_id=request.request_id,
                purpose=request.purpose,
                provider=profile.provider,
                model_profile_digest=profile.digest,
                provider_dispatch_state="completed",
                input_ids=tuple(item.input_id for item in request.items),
                input_digest=request.digest,
                output_digest=result.digest,
                disclosures=disclosures,
                started_at=started_at,
                completed_at=completed_at,
            )
        )
        return result

    def _require_profile(self, profile: EmbeddingModelProfile) -> None:
        if profile.digest != self.profile.digest:
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.model_manifest_mismatch,
                    "embedding provider profile differs from its construction identity",
                    retryable=False,
                )
            )

    def _validate_request(
        self,
        request: EmbeddingBatchRequest,
        profile: EmbeddingModelProfile,
    ) -> None:
        if request.model_profile_digest != profile.digest:
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.model_manifest_mismatch,
                    "embedding request model profile digest differs",
                    retryable=False,
                )
            )
        if len(request.items) > min(profile.batch_size, 1_024):
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.budget_exceeded,
                    "embedding request exceeds the admitted batch size",
                    retryable=False,
                )
            )
        if any(len(item.text) > profile.maximum_input_characters for item in request.items):
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.budget_exceeded,
                    "embedding request contains an overlong input",
                    retryable=False,
                )
            )
        if any(
            len(item.text.encode("utf-8")) > profile.maximum_input_tokens
            for item in request.items
        ):
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.budget_exceeded,
                    "embedding request exceeds the conservative UTF-8 token ceiling",
                    retryable=False,
                )
            )
        if request.purpose == "query" and any(
            item.source_document_ids or item.source_artifact_ids for item in request.items
        ):
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.provider_failed,
                    "query embedding request cannot claim source identities",
                    retryable=False,
                )
            )
        if request.purpose == "passage" and any(
            not item.source_document_ids or not item.source_artifact_ids
            for item in request.items
        ):
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.provider_failed,
                    "passage embedding request requires document and source identities",
                    retryable=False,
                )
            )

    def _authenticate(
        self,
        profile: EmbeddingModelProfile,
        *,
        timeout_seconds: float | None = None,
        verify_runtime: bool = True,
    ) -> str:
        bounded_timeout = profile.timeout_seconds if timeout_seconds is None else timeout_seconds
        if not math.isfinite(bounded_timeout) or bounded_timeout <= 0:
            raise ValueError("embedding readiness timeout must be finite and positive")
        observed_version = self._observe_runtime_version(
            timeout_seconds=bounded_timeout,
        )
        tags = self._transport_call(
            profile.endpoint + "/api/tags",
            None,
            profile,
            timeout_seconds=bounded_timeout,
        )
        models = tags.get("models")
        if not isinstance(models, list):
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.provider_unavailable,
                    "ollama tags response lacks a model list",
                    retryable=True,
                )
            )
        selected = next(
            (
                item
                for item in models
                if isinstance(item, Mapping) and item.get("name") == profile.install_name
            ),
            None,
        )
        if selected is None:
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.model_unavailable,
                    "admitted Ollama embedding model is not installed",
                    retryable=False,
                )
            )
        observed_digest = str(selected.get("digest", ""))
        if not observed_digest.startswith("sha256:"):
            observed_digest = "sha256:" + observed_digest
        if observed_digest != profile.model_manifest_digest:
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.model_manifest_mismatch,
                    "installed Ollama model digest differs from the admitted profile",
                    retryable=False,
                )
            )
        show = self._transport_call(
            profile.endpoint + "/api/show",
            {"model": profile.install_name, "verbose": True},
            profile,
            timeout_seconds=bounded_timeout,
        )
        capabilities = show.get("capabilities")
        if not isinstance(capabilities, list) or "embedding" not in capabilities:
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.model_unavailable,
                    "admitted Ollama model does not advertise embedding capability",
                    retryable=False,
                )
            )
        details = show.get("details")
        if not isinstance(details, Mapping) or details.get("quantization_level") != (
            profile.quantization
        ):
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.model_manifest_mismatch,
                    "Ollama model quantization differs from the admitted profile",
                    retryable=False,
                )
            )
        model_info = show.get("model_info")
        if not isinstance(model_info, Mapping):
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.model_manifest_mismatch,
                    "Ollama show response lacks model metadata",
                    retryable=False,
                )
            )
        context = _single_integer_suffix(model_info, ".context_length")
        dimensions = _single_integer_suffix(model_info, ".embedding_length")
        if context is None or context < profile.maximum_context_tokens:
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.model_manifest_mismatch,
                    "Ollama model context is below the admitted ceiling",
                    retryable=False,
                )
            )
        if dimensions != profile.trained_dimensions:
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.dimensions_mismatch,
                    "Ollama model trained dimensions differ from the admitted profile",
                    retryable=False,
                )
            )
        if verify_runtime and observed_version != profile.admitted_provider_runtime_version:
            self._verify_runtime_vector_compatibility(
                profile,
                observed_version=observed_version,
                timeout_seconds=bounded_timeout,
            )
        return observed_version

    def _verify_runtime_vector_compatibility(
        self,
        profile: EmbeddingModelProfile,
        *,
        observed_version: str,
        timeout_seconds: float,
    ) -> None:
        key = (profile.digest, observed_version)
        with self._runtime_compatibility_lock:
            if key in self._verified_runtime_compatibility:
                return
            expected_fingerprint = _VERIFIED_RUNTIME_VECTOR_FINGERPRINTS.get(key)
            if expected_fingerprint is None and self.compatibility_store is not None:
                receipt = self.compatibility_store.read(
                    profile=profile,
                    runtime_version=observed_version,
                )
                if (
                    receipt is not None
                    and receipt.vector_fingerprint
                    == self._baseline_vector_fingerprint(profile)
                ):
                    expected_fingerprint = receipt.vector_fingerprint
            if expected_fingerprint is None:
                raise EmbeddingProviderError(
                    _failure(
                        LearnedRetrievalFailureCode.runtime_version_unaccepted,
                        "ollama runtime version has no admitted vector-compatibility fingerprint",
                        retryable=False,
                    ),
                    observed_runtime_version=observed_version,
                )
            observed_fingerprint = self._runtime_vector_fingerprint(
                profile,
                timeout_seconds=timeout_seconds,
            )
            if observed_fingerprint != expected_fingerprint:
                raise EmbeddingProviderError(
                    _failure(
                        LearnedRetrievalFailureCode.runtime_behavior_mismatch,
                        "ollama runtime compatibility probe differs from the admitted vectors",
                        retryable=False,
                    ),
                    observed_runtime_version=observed_version,
                )
            self._verified_runtime_compatibility.add(key)

    def _runtime_vector_fingerprint(
        self,
        profile: EmbeddingModelProfile,
        *,
        timeout_seconds: float,
    ) -> str:
        result = self._transport_call(
                profile.endpoint + "/api/embed",
                {
                    "model": profile.install_name,
                    "input": list(_RUNTIME_COMPATIBILITY_PROBES),
                    "truncate": False,
                    "dimensions": profile.output_dimensions,
                    "keep_alive": f"{profile.keep_alive_seconds}s",
                    "options": {"num_ctx": profile.maximum_context_tokens},
                },
                profile,
                timeout_seconds=timeout_seconds,
            )
        embeddings = result.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(
            _RUNTIME_COMPATIBILITY_PROBES
        ):
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.provider_unavailable,
                    "ollama runtime compatibility probe returned an unexpected batch",
                    retryable=False,
                )
            )
        for vector in embeddings:
            if (
                not isinstance(vector, list)
                or len(vector) != profile.output_dimensions
                or any(
                    not isinstance(value, (int, float)) or not math.isfinite(value)
                    for value in vector
                )
            ):
                raise EmbeddingProviderError(
                    _failure(
                        LearnedRetrievalFailureCode.provider_unavailable,
                        "ollama runtime compatibility probe returned an invalid vector",
                        retryable=False,
                    )
                )
        return canonical_digest(embeddings)

    @staticmethod
    def _baseline_vector_fingerprint(profile: EmbeddingModelProfile) -> str | None:
        admitted = _VERIFIED_RUNTIME_VECTOR_FINGERPRINTS.get(
            (profile.digest, profile.admitted_provider_runtime_version)
        )
        if admitted is not None:
            return admitted
        fingerprints = {
            fingerprint
            for (profile_digest, _version), fingerprint in (
                _VERIFIED_RUNTIME_VECTOR_FINGERPRINTS.items()
            )
            if profile_digest == profile.digest
        }
        return next(iter(fingerprints)) if len(fingerprints) == 1 else None

    def _transport_call(
        self,
        url: str,
        payload: Mapping[str, object] | None,
        profile: EmbeddingModelProfile,
        *,
        timeout_seconds: float | None = None,
    ) -> dict[str, object]:
        try:
            return self.transport(
                url,
                payload,
                profile.timeout_seconds if timeout_seconds is None else timeout_seconds,
            )
        except EmbeddingProviderError:
            raise
        except TimeoutError as exc:
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.timeout,
                    "ollama authentication request timed out",
                    retryable=True,
                )
            ) from exc
        except Exception as exc:
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.provider_unavailable,
                    "ollama authentication request failed",
                    retryable=True,
                )
            ) from exc

    def _invoke_cancellable(
        self,
        url: str,
        payload: Mapping[str, object],
        timeout_seconds: float,
        cancellation: threading.Event,
    ) -> dict[str, object]:
        result: queue.Queue[tuple[bool, object]] = queue.Queue(maxsize=1)

        def dispatch() -> None:
            try:
                result.put((True, self.transport(url, payload, timeout_seconds)))
            except BaseException as exc:
                result.put((False, exc))
            finally:
                # A cancelled consumer may leave a transport in flight. Keep
                # its dispatch slot occupied until the actual request returns.
                self._dispatch_lock.release()

        try:
            thread = threading.Thread(target=dispatch, name="ragi-ollama-embedding", daemon=True)
            thread.start()
        except BaseException:
            self._dispatch_lock.release()
            raise
        deadline = time.monotonic() + timeout_seconds
        while True:
            if cancellation.is_set():
                raise EmbeddingProviderError(
                    _failure(
                        LearnedRetrievalFailureCode.cancelled,
                        "embedding request cancelled after provider dispatch",
                        retryable=False,
                    ),
                    dispatch_indeterminate=True,
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EmbeddingProviderError(
                    _failure(
                        LearnedRetrievalFailureCode.timeout,
                        "embedding request timed out after provider dispatch",
                        retryable=True,
                    ),
                    dispatch_indeterminate=True,
                )
            try:
                succeeded, value = result.get(timeout=min(0.05, remaining))
            except queue.Empty:
                continue
            if succeeded:
                if not isinstance(value, dict):
                    raise EmbeddingProviderError(
                        _failure(
                            LearnedRetrievalFailureCode.provider_failed,
                            "embedding transport returned a non-object response",
                            retryable=False,
                        )
                    )
                return value
            if isinstance(value, EmbeddingProviderError):
                if value.failure.code in {
                    LearnedRetrievalFailureCode.timeout,
                    LearnedRetrievalFailureCode.provider_unavailable,
                }:
                    raise EmbeddingProviderError(
                        value.failure,
                        dispatch_indeterminate=True,
                    ) from value
                raise value
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.provider_failed,
                    "embedding transport failed after dispatch",
                    retryable=True,
                )
            ) from value if isinstance(value, BaseException) else None

    def _parse_result(
        self,
        payload: Mapping[str, object],
        *,
        request: EmbeddingBatchRequest,
        profile: EmbeddingModelProfile,
    ) -> EmbeddingBatchResult:
        observed_model = payload.get("model")
        if observed_model is not None and observed_model != profile.install_name:
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.model_manifest_mismatch,
                    "embedding response names another model",
                    retryable=False,
                )
            )
        raw_vectors = payload.get("embeddings")
        if not isinstance(raw_vectors, list) or len(raw_vectors) != len(request.items):
            raise EmbeddingProviderError(
                _failure(
                    LearnedRetrievalFailureCode.malformed_vector,
                    "embedding response vector count differs from its request",
                    retryable=False,
                )
            )
        vectors: list[EmbeddingVector] = []
        for item, raw in zip(request.items, raw_vectors, strict=True):
            vector = _normalise_vector(raw, profile=profile)
            norm = math.sqrt(math.fsum(value * value for value in vector))
            vectors.append(
                EmbeddingVector(
                    input_id=item.input_id,
                    values=vector,
                    dimensions=profile.output_dimensions,
                    norm=norm,
                    normalization=EmbeddingNormalization.l2,
                )
            )
        result_material = {
            "request_id": request.request_id,
            "model_profile_digest": profile.digest,
            "vectors": [vector.model_dump(mode="json") for vector in vectors],
        }
        return EmbeddingBatchResult(
            request_id=request.request_id,
            model_profile_digest=profile.digest,
            vectors=tuple(vectors),
            provider_result_digest=canonical_digest(result_material),
        )

    def _disclosures(
        self,
        request: EmbeddingBatchRequest,
    ) -> tuple[LocalSourceDisclosure, ...]:
        if request.purpose == "query":
            return ()
        return tuple(
            LocalSourceDisclosure(
                input_id=item.input_id,
                document_ids=item.source_document_ids,
                source_artifact_ids=item.source_artifact_ids,
                source_character_count=len(item.text),
                transmitted_character_count=len(item.text),
                source_text_digest=item.text_digest,
                transmitted_text_digest=item.text_digest,
            )
            for item in request.items
        )

    def _record_not_dispatched(
        self,
        call_id: str,
        request: EmbeddingBatchRequest,
        profile: EmbeddingModelProfile,
    ) -> None:
        self._call_receipts.append(
            LocalEmbeddingCallReceipt(
                call_id=call_id,
                request_id=request.request_id,
                purpose=request.purpose,
                provider=profile.provider,
                model_profile_digest=profile.digest,
                provider_dispatch_state="not_dispatched",
                input_ids=tuple(item.input_id for item in request.items),
                input_digest=request.digest,
                output_digest=None,
                disclosures=(),
                started_at=None,
                completed_at=None,
            )
        )


def _single_integer_suffix(values: Mapping[object, object], suffix: str) -> int | None:
    matches = [
        value
        for key, value in values.items()
        if isinstance(key, str)
        and key.endswith(suffix)
        and isinstance(value, int)
        and not isinstance(value, bool)
    ]
    return matches[0] if len(matches) == 1 else None


def _normalise_vector(
    value: object,
    *,
    profile: EmbeddingModelProfile,
) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != profile.output_dimensions:
        raise EmbeddingProviderError(
            _failure(
                LearnedRetrievalFailureCode.dimensions_mismatch,
                "embedding vector dimensions differ from the admitted profile",
                retryable=False,
            )
        )
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise EmbeddingProviderError(
            _failure(
                LearnedRetrievalFailureCode.malformed_vector,
                "embedding vector contains non-numeric values",
                retryable=False,
            )
        ) from exc
    if array.ndim != 1 or not bool(np.isfinite(array).all()):
        raise EmbeddingProviderError(
            _failure(
                LearnedRetrievalFailureCode.malformed_vector,
                "embedding vector contains non-finite values",
                retryable=False,
            )
        )
    norm = float(np.linalg.vector_norm(array))
    if not math.isfinite(norm) or norm <= 0.0:
        raise EmbeddingProviderError(
            _failure(
                LearnedRetrievalFailureCode.malformed_vector,
                "embedding vector has no positive finite norm",
                retryable=False,
            )
        )
    normalized = np.asarray(array / norm, dtype="<f4")
    normalized_norm = float(np.linalg.vector_norm(normalized.astype(np.float64)))
    normalized = np.asarray(normalized / normalized_norm, dtype="<f4")
    return tuple(float(item) for item in normalized)


def _request_json(
    url: str,
    payload: Mapping[str, object] | None,
    timeout_seconds: float,
) -> dict[str, object]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _RejectRedirects(),
    )
    try:
        with opener.open(request, timeout=timeout_seconds) as response:
            content_length = response.headers.get("Content-Length")
            if content_length is not None and int(content_length) > _MAXIMUM_RESPONSE_BYTES:
                raise EmbeddingProviderError(
                    _failure(
                        LearnedRetrievalFailureCode.provider_failed,
                        "Ollama response exceeds the configured byte ceiling",
                        retryable=False,
                    )
                )
            raw = response.read(_MAXIMUM_RESPONSE_BYTES + 1)
    except EmbeddingProviderError:
        raise
    except TimeoutError as exc:
        raise EmbeddingProviderError(
            _failure(
                LearnedRetrievalFailureCode.timeout,
                "Ollama loopback request timed out",
                retryable=True,
            )
        ) from exc
    except urllib.error.HTTPError as exc:
        raise EmbeddingProviderError(
            _failure(
                LearnedRetrievalFailureCode.provider_failed,
                f"Ollama loopback request returned HTTP {exc.code}",
                retryable=500 <= exc.code < 600,
            )
        ) from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise EmbeddingProviderError(
            _failure(
                LearnedRetrievalFailureCode.provider_unavailable,
                "Ollama loopback request could not connect or redirected",
                retryable=True,
            )
        ) from exc
    if len(raw) > _MAXIMUM_RESPONSE_BYTES:
        raise EmbeddingProviderError(
            _failure(
                LearnedRetrievalFailureCode.provider_failed,
                "Ollama response exceeds the configured byte ceiling",
                retryable=False,
            )
        )
    try:
        parsed = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EmbeddingProviderError(
            _failure(
                LearnedRetrievalFailureCode.provider_failed,
                "Ollama response is not valid JSON",
                retryable=False,
            )
        ) from exc
    if not isinstance(parsed, dict):
        raise EmbeddingProviderError(
            _failure(
                LearnedRetrievalFailureCode.provider_failed,
                "Ollama response is not a JSON object",
                retryable=False,
            )
        )
    return parsed


__all__ = [
    "EmbeddingJsonTransport",
    "EmbeddingProviderError",
    "OllamaEmbeddingProvider",
    "OllamaRuntimeCompatibilityCandidate",
    "OllamaRuntimeCompatibilityReceipt",
    "OllamaRuntimeCompatibilityStatus",
    "OllamaRuntimeCompatibilityStore",
]
