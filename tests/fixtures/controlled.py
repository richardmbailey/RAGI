"""Construct a test-only reader for synthetic evidence."""

from super_rag.ragi.reasoning_settings import (
    CODEX_SEMANTIC_PROFILE_V62_ID,
    ReasoningSelection,
    bind_reasoning_profile,
)
from super_rag.semantic.profiles import (
    semantic_pipeline_profile_by_id,
)
from super_rag.semantic.runtime import SemanticDisclosureAuthority


def sol_profile():
    base = semantic_pipeline_profile_by_id(CODEX_SEMANTIC_PROFILE_V62_ID)
    selected = bind_reasoning_profile(base, ReasoningSelection())
    if (
        selected.execution_identity.requested_model_id != "gpt-6.2-sol"
        or selected.task_reasoning_effort_override != "high"
        or selected.execution_identity.provider.value != "codex-cli"
    ):
        raise ValueError("the ordinary reader changed")
    return selected


def study_permit(seal, case):
    import hashlib

    def tag(value):
        return "sha256:" + hashlib.sha256(value.encode()).hexdigest()

    return SemanticDisclosureAuthority(
        authority_id="ragi-associative-evidence.public-invented.v1",
        authority_digest=tag("sealed-study/" + seal),
        session_nonce_digest=tag("disposable/" + case),
    )
