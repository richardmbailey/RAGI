"""Persistent model choices, kept separate from the versioned reasoning workflow."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from super_rag.library.reader_factory import ReaderAssembly
from super_rag.retrieval.contracts import canonical_digest
from super_rag.semantic.codex_cli import CodexCliSemanticProvider
from super_rag.semantic.contracts import (
    SemanticDisclosureClass,
    SemanticLocality,
    SemanticTaskBinding,
    SemanticTaskKind,
)
from super_rag.semantic.ollama import (
    OllamaExecutionOptions,
    OllamaSemanticProvider,
    _request_json,
    _require_loopback_endpoint,
    require_local_completion_model,
    settings_identity,
)
from super_rag.semantic.openai_compatible import (
    CompatibleOptions,
    CompatibleSemanticProvider,
    compatible_identity,
    disclosure,
)
from super_rag.semantic.profiles import (
    CODEX_SEMANTIC_PROFILE_V62_ID,
    SemanticPipelineProfile,
    build_semantic_pipeline_session,
)
from super_rag.semantic.providers import (
    SemanticProvider,
    SemanticProviderReadiness,
    SemanticProviderTimeoutError,
    SemanticProviderUnavailableError,
)

DEFAULT_CODEX_MODEL = "gpt-6.2-sol"
DEFAULT_CODEX_REASONING_EFFORT = "high"


class ReasoningSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["codex-cli", "ollama", "openai-compatible"] = "codex-cli"
    reported_model: str | None = Field(default=None, min_length=1, max_length=300, exclude_if=lambda x: x is None)
    api_key_required: bool = Field(default=False, strict=True, exclude_if=lambda x: not x)
    model: str | None = Field(default=None, min_length=1, max_length=300)
    model_digest: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    endpoint: str = "http://127.0.0.1:11434"
    context_tokens: int = Field(default=32768, ge=4096, le=262144)
    output_mode: Literal["schema", "prompt_json"] = "schema"

    @model_validator(mode="after")
    def validate_choice(self) -> ReasoningSelection:
        if self.provider == "openai-compatible":
            if not self.model or self.model_digest or "endpoint" not in self.model_fields_set:
                raise ValueError("a compatible model and explicit endpoint are required")
            identity = compatible_identity(self.model, self.endpoint)
            if self.reported_model and (
                self.reported_model != self.reported_model.strip() or not self.reported_model.isprintable()
                or (identity.locality == SemanticLocality.service_backed and not self.api_key_required)
            ):
                raise ValueError("invalid checked model settings")
            return self
        if self.api_key_required or self.reported_model is not None:
            raise ValueError("compatible settings require a compatible provider")
        _require_loopback_endpoint(self.endpoint)
        if self.provider == "ollama":
            if not self.model or self.model != self.model.strip():
                raise ValueError("choose an installed Ollama model")
            if self.model.endswith(":cloud") or self.model.endswith("-cloud"):
                raise ValueError("cloud models cannot be used for local reasoning")
        elif self.model_digest is not None:
            raise ValueError("Codex does not use a local model digest")
        return self


def load_selection(root: Path) -> ReasoningSelection | None:
    path = root / "state" / "reasoning-model.json"
    if path.is_symlink():
        raise ValueError("reasoning settings must not be a symbolic link")
    if not path.exists():
        return None
    try:
        selection = ReasoningSelection.model_validate_json(path.read_bytes())
        if selection.provider == "openai-compatible" and not selection.reported_model:
            raise ValueError("compatible model was not checked")
        return selection
    except (OSError, ValueError) as exc:
        raise ValueError("Cannot read reasoning settings; refusing to fall back to Codex") from exc


def save_selection(root: Path, selection: ReasoningSelection) -> None:
    if selection.provider == "openai-compatible" and not selection.reported_model:
        raise ValueError("check the compatible model before saving reasoning settings")
    if selection.provider == "ollama" and selection.model_digest is None:
        raise ValueError("check the local model before saving reasoning settings")
    state = root / "state"
    state.mkdir(parents=True, exist_ok=True)
    path = state / "reasoning-model.json"
    if path.is_symlink():
        raise ValueError("reasoning settings must not be a symbolic link")
    fd, temporary = tempfile.mkstemp(prefix=".reasoning-", dir=state)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(selection.model_dump_json(indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def bind_reasoning_profile(
    base: SemanticPipelineProfile, selection: ReasoningSelection, *, api_key: SecretStr | None = None,
) -> SemanticPipelineProfile:
    if base.profile_id != CODEX_SEMANTIC_PROFILE_V62_ID:
        raise ValueError("reasoning settings currently support the ordinary v62 workflow")
    if selection.provider == "openai-compatible":
        if not selection.model or not selection.reported_model:
            raise ValueError("check the compatible model before selecting it")
        identity = compatible_identity(selection.model, selection.endpoint)
        options = CompatibleOptions(
            reported_model=selection.reported_model, api_key_required=selection.api_key_required,
            output_mode=selection.output_mode,
        )
        if api_key is not None:
            options = options.with_key(identity, api_key)
        return base.model_copy(update={
            "execution_identity": identity, "task_reasoning_effort_override": None,
            "disclosure_class": disclosure(identity), "compatible_options": options,
        })
    if api_key is not None:
        raise ValueError("credentials supplied for a different provider")
    if selection.provider == "codex-cli":
        model = selection.model or DEFAULT_CODEX_MODEL
        effort = (
            DEFAULT_CODEX_REASONING_EFFORT
            if model == DEFAULT_CODEX_MODEL
            else base.execution_identity.reasoning_effort
        )
        identity = base.execution_identity.model_copy(
            update={
                "requested_model_id": model,
                "reasoning_effort": effort,
            }
        )
        return base.model_copy(update={
            "execution_identity": identity,
            "task_reasoning_effort_override": (
                effort if model == DEFAULT_CODEX_MODEL else None
            ),
        })
    if selection.model_digest is None:
        raise ValueError("check the local model before selecting it")
    identity = settings_identity(selection.model or "", selection.endpoint, selection.model_digest)
    # profile_id remains the workflow selector, including existing prompt/feature
    # routing. The profile digest binds the effective model and execution options.
    return base.model_copy(
        update={
            "execution_identity": identity,
            "task_reasoning_effort_override": None,
            "disclosure_class": SemanticDisclosureClass.local_source_text,
            "ollama_options": OllamaExecutionOptions(
                context_tokens=selection.context_tokens,
                maximum_output_tokens=min(4096, selection.context_tokens // 4),
                output_mode=selection.output_mode,
            ),
        }
    )


def selected_reader(
    base: ReaderAssembly, selection: ReasoningSelection | None, *, api_key: SecretStr | None = None,
) -> ReaderAssembly:
    profile = base.semantic_pipeline_profile
    if profile is None:
        raise ValueError("reasoning requires a semantic workflow")
    profile = bind_reasoning_profile(profile, selection or ReasoningSelection(), api_key=api_key)
    session = build_semantic_pipeline_session(
        profile,
        writer_input_policy=base.writer_input_policy,
        codex_client_admission_policy=base.codex_client_admission_policy,
        disclosure_authority=base.semantic_disclosure_authority,
    )
    try:
        readiness = session.runtime.preflight()
    except (SemanticProviderUnavailableError, SemanticProviderTimeoutError) as exc:
        readiness = SemanticProviderReadiness(
            ready=False, execution_identity=profile.execution_identity, failure_code=str(exc)
        )
    provider = session.runtime.provider
    return replace(
        base,
        semantic_pipeline_profile=profile,
        codex_login_check=(
            provider.login_failure if isinstance(provider, CodexCliSemanticProvider) else None
        ),
        semantic_provider_ready=readiness.ready,
        semantic_provider_failure_code=readiness.failure_code,
        semantic_observed_client_digest=readiness.observed_client_digest,
        application_runtime_profile_digest=selected_application_digest(base, profile),
    )


def selected_application_digest(base: ReaderAssembly, profile: SemanticPipelineProfile) -> str | None:
    assert base.semantic_pipeline_profile is not None
    if profile.profile_digest == base.semantic_pipeline_profile.profile_digest:
        return base.application_runtime_profile_digest
    return canonical_digest({
        "base_application_digest": base.application_runtime_profile_digest,
        "semantic_profile_digest": profile.profile_digest,
    })


def installed_models(endpoint: str = "http://127.0.0.1:11434") -> list[dict[str, Any]]:
    _require_loopback_endpoint(endpoint)
    payload = _request_json(endpoint.rstrip("/") + "/api/tags", None, 10)
    models = payload.get("models")
    if not isinstance(models, list):
        raise SemanticProviderUnavailableError("ollama_tags_invalid")
    return [
        {"name": item["name"], "size": item.get("size"), "details": item.get("details", {})}
        for item in models
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and not item.get("remote_model")
        and not item.get("remote_host")
        and not item["name"].endswith((":cloud", "-cloud"))
    ]


def check_local_selection(selection: ReasoningSelection) -> ReasoningSelection:
    """Check downloaded weights and a small structured task without private documents."""
    endpoint = selection.endpoint.rstrip("/")
    models = _request_json(endpoint + "/api/tags", None, 10).get("models", [])
    if not isinstance(models, list):
        raise SemanticProviderUnavailableError("ollama_tags_invalid")
    tag = next(
        (m for m in models if isinstance(m, dict) and m.get("name") == selection.model), None
    )
    if tag is None:
        raise SemanticProviderUnavailableError("ollama_model_not_installed")
    show = _request_json(endpoint + "/api/show", {"model": selection.model}, 10)
    require_local_completion_model(tag, show, context_tokens=selection.context_tokens)
    digest = str(tag.get("digest", ""))
    digest = digest if digest.startswith("sha256:") else "sha256:" + digest
    if selection.model_digest is not None and selection.model_digest != digest:
        raise SemanticProviderUnavailableError("ollama_model_changed_check_again")
    selected = ReasoningSelection.model_validate({**selection.model_dump(), "model_digest": digest})
    from super_rag.semantic.profiles import CODEX_SEMANTIC_PROFILE_V62

    profile = bind_reasoning_profile(CODEX_SEMANTIC_PROFILE_V62, selected)
    assert profile.ollama_options is not None
    provider = OllamaSemanticProvider(
        profile.execution_identity, **profile.ollama_options.model_dump()
    )
    _test_response(provider, "ollama")
    return selected


def check_compatible_selection(selection: ReasoningSelection, api_key: SecretStr | None) -> ReasoningSelection:
    identity = compatible_identity(selection.model or "", selection.endpoint)
    if identity.locality == SemanticLocality.service_backed and api_key is None:
        raise SemanticProviderUnavailableError("compatible_key_required")
    options = CompatibleOptions(
        reported_model=identity.requested_model_id, api_key_required=api_key is not None, output_mode=selection.output_mode,
    )
    if api_key is not None:
        options = options.with_key(identity, api_key)
    reported = _test_response(CompatibleSemanticProvider(identity, options), "compatible")
    if not reported:
        raise SemanticProviderUnavailableError("compatible_model_missing")
    return selection.model_copy(update={
        "endpoint": identity.endpoint, "reported_model": reported, "api_key_required": api_key is not None,
    })


def _test_response(provider: SemanticProvider, name: str) -> str | None:
    binding = SemanticTaskBinding(
        task_kind=SemanticTaskKind.evidence_assessment,
        task_contract_version="reasoning-check.v1",
        prompt_version="reasoning-check.v1",
        output_schema_version="reasoning-check.v1",
        maximum_input_chars=4096,
        maximum_output_chars=1024,
        timeout_seconds=180,
        disclosure_class=SemanticDisclosureClass.synthetic_test,
    )
    response = provider.invoke(
        prompt='Source S1 says: "The test box contains three blue tokens." Return JSON with count=3 and source="S1".',
        output_schema={
            "type": "object",
            "properties": {"count": {"type": "integer"}, "source": {"type": "string"}},
            "required": ["count", "source"],
            "additionalProperties": False,
        },
        binding=binding,
        cancellation=threading.Event(),
    )
    try:
        result = json.loads(response.output_json)
    except (ValueError, RecursionError):
        raise SemanticProviderUnavailableError(f"{name}_structured_check_failed") from None
    if result != {"count": 3, "source": "S1"} or type(result["count"]) is not int:
        raise SemanticProviderUnavailableError(f"{name}_structured_check_failed")
    return response.observed_provider_revision
