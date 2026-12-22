"""Bind the study to a single reader and the authority for its input material."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from super_rag.semantic.contracts import (
    ModelExecutionIdentity,
    SemanticDisclosureClass,
    SemanticLocality,
    SemanticProviderKind,
)

from .graph import Reading


def exact_digest(text: str) -> str:
    import hashlib

    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def digest(*values: object) -> str:
    import json

    return exact_digest(
        json.dumps(
            values, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
    )


def contract_digest() -> str:
    from .prompts import _INSTRUCTIONS, ADVICE

    return digest(
        "associative-evidence-search.v2", Reading.model_json_schema(), _INSTRUCTIONS, ADVICE
    )


if TYPE_CHECKING:
    from super_rag.retrieval.contracts import TerminalOutcomeKind
    from super_rag.semantic.ollama import OllamaExecutionOptions
    from super_rag.semantic.openai_compatible import CompatibleOptions
    from super_rag.semantic.profiles import SemanticPipelineProfile
    from super_rag.semantic.runtime import SemanticDisclosureAuthority

SOL = "gpt-6.2-sol"
STUDY_AUTHORITY = "ragi-associative-evidence.public-invented.v1"


def sol_key(
    identity: ModelExecutionIdentity, authority: SemanticDisclosureAuthority | None, *, full_text_chat: bool = False
) -> str:
    """Never use a disposable study permit to authorise an application question, or vice versa."""
    if (
        identity.provider != SemanticProviderKind.codex_cli
        or identity.locality != SemanticLocality.service_backed
        or identity.requested_model_id != SOL
        or identity.reasoning_effort != "high"
        or identity.client_name != "codex"
        or identity.endpoint is not None
        or identity.local_model_digest is not None
    ):
        raise ValueError(
            "Sol requires high effort and explicit authority for public or invented study material"
        )
    if full_text_chat:
        if authority is not None and authority.authority_id == STUDY_AUTHORITY:
            raise ValueError("a study permit cannot authorise application Chat")
        return "chat/" + SOL + "/high/" + digest(
            identity.model_dump(mode="json"), authority.model_dump(mode="json") if authority else None
        )
    if authority is None or authority.authority_id != STUDY_AUTHORITY:
        raise ValueError("Sol requires high effort and explicit authority for public or invented study material")
    return (
        SOL + "/high/" + digest(identity.model_dump(mode="json"), authority.model_dump(mode="json"))
    )


def chat_http_key(
    identity: ModelExecutionIdentity,
    options: OllamaExecutionOptions | CompatibleOptions | None,
    authority: SemanticDisclosureAuthority | None,
) -> str:
    """Only ordinary Chat accepts a user-checked HTTP reader."""
    from super_rag.semantic.ollama import OllamaExecutionOptions, settings_identity
    from super_rag.semantic.openai_compatible import CompatibleOptions, compatible_identity
    from super_rag.semantic.providers import SemanticProviderUnavailableError

    if authority is not None and authority.authority_id == STUDY_AUTHORITY:
        raise ValueError("a study permit cannot authorise application Chat")
    if isinstance(options, OllamaExecutionOptions) and options.require_local_weights:
        expected = settings_identity(identity.requested_model_id, identity.endpoint or "", identity.local_model_digest or "")
    elif isinstance(options, CompatibleOptions):
        expected = compatible_identity(identity.requested_model_id, identity.endpoint or "")
        try:
            options.key_for(identity)
        except SemanticProviderUnavailableError as exc:
            raise ValueError("model credentials unavailable") from exc
    else:
        raise ValueError("missing checked HTTP model options")
    if identity != expected:
        raise ValueError("HTTP reader differs from its selection")
    return "chat/" + identity.provider.value + "/" + digest(
        identity.model_dump(mode="json"), options.model_dump(mode="json"),
        authority.model_dump(mode="json") if authority else None,
    )


def reader_digest(
    profile: SemanticPipelineProfile | None, authority: SemanticDisclosureAuthority | None = None,
    *, full_text_chat: bool = False,
) -> str:
    from super_rag.semantic.profiles import CODEX_SEMANTIC_PROFILE_V62_ID

    if (
        profile is None
        or profile.profile_id != CODEX_SEMANTIC_PROFILE_V62_ID
        or profile.fallback_profile_ids
        or getattr(profile, "answer_draft_execution_identity", None) is not None
    ):
        raise ValueError("associative evidence requires a single pinned v62 reader")
    identity = profile.execution_identity
    if identity.provider == SemanticProviderKind.codex_cli:
        if (
            profile.task_reasoning_effort_override != "high"
            or profile.disclosure_class != SemanticDisclosureClass.service_source_text
            or profile.ollama_options or profile.compatible_options
        ):
            raise ValueError("all tasks must use high effort and service disclosure")
        key = sol_key(identity, authority, full_text_chat=full_text_chat)
        if full_text_chat:
            return digest(profile.profile_digest, key, "semantic_and_keyword.v1")
        return digest(profile.profile_digest, key)
    if full_text_chat:
        from super_rag.semantic.openai_compatible import disclosure

        if (
            profile.task_reasoning_effort_override is not None
            or profile.disclosure_class != disclosure(identity)
            or (profile.ollama_options is not None and profile.compatible_options is not None)
        ):
            raise ValueError("inconsistent HTTP reader policy")
        key = chat_http_key(identity, profile.ollama_options or profile.compatible_options, authority)
        return digest(profile.profile_digest, key, "semantic_and_keyword.v1")
    raise ValueError("the selected reader must use Codex CLI")


def study_scope_digest(root: Path, question: str, selection: str, nonce: str) -> str:
    from super_rag.retrieval.contracts import canonical_digest, text_digest

    return canonical_digest(
        dict(
            root=text_digest(str(root)),
            question=text_digest(question),
            selection=selection,
            nonce=nonce,
        )
    )


def check_study_scope(
    profile: SemanticPipelineProfile,
    authority: SemanticDisclosureAuthority | None,
    root: Path,
    question: str,
    selection: str,
) -> None:
    """A service reader has no blanket permission to inspect an application library."""
    import tempfile

    reader_digest(profile, authority)
    if (
        authority is None
        or authority.authority_id != STUDY_AUTHORITY
        or root.name != "library"
        or not root.parent.name.startswith("ragi-assoc-")
        or root.parent.parent != Path(tempfile.gettempdir()).resolve()
        or not root.is_dir()
        or root.resolve(strict=True) != root
        or study_scope_digest(root, question, selection, authority.session_nonce_digest)
        != authority.authority_digest
    ):
        raise ValueError(
            "Sol evidence study is not authorised for this question, library or selection"
        )


def withheld_notice(kind: TerminalOutcomeKind | None, *, full_text_chat: bool = False) -> str:
    """Host wording only. Review explanations may contain unverified assertions."""
    from super_rag.retrieval.contracts import TerminalOutcomeKind as Kind

    if kind is None or kind in (Kind.completed, Kind.partial_answer):
        raise ValueError("expected a non-answer outcome")
    if kind == Kind.insufficient_evidence:
        return "I could not verify an answer from the passages I checked."
    if full_text_chat and kind == Kind.processing_limited:
        return (
            "The selected text and the checks needed for this answer did not fit. "
            "Try a more specific question or a smaller set of papers."
        )
    if kind in (Kind.processing_limited, Kind.timeout):
        return "I reached a processing limit before I could verify an answer."
    if kind == Kind.provider_unavailable:
        return "The selected reader was unavailable. I could not finish checking the answer."
    if kind in (Kind.clarification_required, Kind.confirmation_required):
        return "I could not tell which information you meant. Please specify the subject or time period."
    if kind == Kind.no_evidence_lane_enabled:
        return "No search method was available for this question."
    if kind == Kind.cancelled:
        return "The question was cancelled."
    return "I could not complete the checks needed to display an answer."
