"""Common identities and closed contracts for bounded semantic invocations."""

from __future__ import annotations

import ipaddress
import re
from enum import StrEnum
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SemanticProviderKind(StrEnum):
    codex_cli = "codex-cli"
    ollama = "ollama"
    openai_compatible = "openai-compatible"
    llama_cpp = "llama-cpp"
    test_stub = "test-stub"


class SemanticLocality(StrEnum):
    service_backed = "service-backed"
    loopback_local = "loopback-local"
    in_process_local = "in-process-local"
    in_process_test = "in-process-test"


def compatible_locality(endpoint: str) -> SemanticLocality:
    """Validate a Chat Completions base URL before accepting any credentials."""
    if (
        not endpoint.isascii() or len(endpoint) > 2000
        or any(ord(c) < 33 or ord(c) > 126 or c in "\\?#%@" for c in endpoint)
    ):
        raise ValueError("invalid compatible endpoint")
    parsed = urlsplit(endpoint)
    host = parsed.hostname
    if (
        parsed.scheme not in {"http", "https"} or not host
        or parsed.netloc.endswith(":") or parsed.port == 0
        or not re.fullmatch(r"[A-Za-z0-9._~/-]*", parsed.path)
        or any(part in {".", ".."} for part in parsed.path.split("/"))
        or "//" in parsed.path or parsed.path.rstrip("/").endswith("/chat/completions")
    ):
        raise ValueError("expected a base URL without credentials, query or operation")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if not re.fullmatch(r"[A-Za-z0-9.-]+", host) or ".." in host:
            raise ValueError("invalid compatible hostname") from None
        local = host == "localhost"
    else:
        local = address.is_loopback
    # Reject ambiguous forms such as [::1]other.host and empty user information.
    authority = f"[{host}]" if ":" in host else host
    if parsed.port is not None:
        authority += f":{parsed.port}"
    if parsed.netloc.lower() != authority:
        raise ValueError("ambiguous compatible endpoint")
    if local:
        return SemanticLocality.loopback_local
    if parsed.scheme != "https":
        raise ValueError("hosted services require HTTPS")
    return SemanticLocality.service_backed


class SemanticDisclosureClass(StrEnum):
    service_source_text = "service-source-text"
    local_source_text = "local-source-text"
    synthetic_test = "synthetic-test"


class SemanticTaskKind(StrEnum):
    question_plan = "question-plan"
    answer_contract_review = "answer-contract-review"
    evidence_assessment = "evidence-assessment"
    source_scope_reading = "source-scope-reading"
    reference_resolution = "reference-resolution"
    follow_up = "follow-up"
    claim_extraction = "claim-extraction"
    fast_answer_draft = "fast-answer-draft"
    referenced_figure_shortlist = "referenced-figure-shortlist"
    figure_interpretation = "figure-interpretation"
    evidence_pack_cleanup = "evidence-pack-cleanup"
    answer_draft = "answer-draft"
    factual_review = "factual-review"
    usefulness_review = "usefulness-review"
    narrow_credit_review = "narrow-credit-review"
    narrow_amendment_verification = "narrow-amendment-verification"
    transfer_origin_review = "transfer-origin-review"
    narrow_identity_review = "narrow-identity-review"
    selective_finding_proposal = "selective-finding-proposal"
    selective_finding_verification = "selective-finding-verification"
    reuse_equivalence = "reuse-equivalence"
    conversation_resolution = "conversation-resolution"


class SemanticConversationRelationship(StrEnum):
    standalone = "standalone"
    repeat = "repeat"
    transform = "transform"
    elaborate = "elaborate"
    compare = "compare"
    correct = "correct"
    continue_partial = "continue_partial"
    clarify = "clarify"


class SemanticWikiQueryRelationship(StrEnum):
    equivalent = "equivalent"
    narrower = "narrower"
    broader = "broader"
    related = "related"
    different = "different"


class SemanticWikiQueryRelationshipProposal(BaseModel):
    """A bounded meaning comparison that cannot itself authorize answer reuse."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relationship: SemanticWikiQueryRelationship
    reason_code: str = Field(pattern=r"^[a-z][a-z0-9_]{0,99}$")


class SemanticConversationResolutionProposal(BaseModel):
    """A model proposal that cannot itself authorize reuse or publication."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relationship: SemanticConversationRelationship
    resolved_question: str = Field(min_length=1, max_length=20_000)
    referenced_message_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    factual_candidate_message_ids: tuple[str, ...] = Field(
        default_factory=tuple,
        max_length=32,
    )
    clarification_question: str | None = Field(default=None, min_length=1, max_length=20_000)
    reason_code: str = Field(pattern=r"^[a-z][a-z0-9_]{0,99}$")

    @model_validator(mode="after")
    def _shape_matches_relationship(self) -> SemanticConversationResolutionProposal:
        if len(self.referenced_message_ids) != len(set(self.referenced_message_ids)):
            raise ValueError("semantic conversation proposal repeats a reference")
        if len(self.factual_candidate_message_ids) != len(
            set(self.factual_candidate_message_ids)
        ):
            raise ValueError("semantic conversation proposal repeats a factual candidate")
        if not set(self.factual_candidate_message_ids).issubset(
            self.referenced_message_ids
        ):
            raise ValueError("semantic factual candidates must be referenced")
        if self.relationship == SemanticConversationRelationship.clarify:
            if self.clarification_question is None:
                raise ValueError("semantic clarification proposal requires a question")
        elif self.clarification_question is not None:
            raise ValueError("only semantic clarification can ask a question")
        return self


class SemanticDecisionStage(StrEnum):
    """Deterministic answer-controller stages that may launch more semantic work."""

    selective_finding_recovery = "selective_finding_recovery"
    claim_closure = "claim_closure"
    draft_closure = "draft_closure"
    factual_review = "factual_review"
    usefulness_review = "usefulness_review"
    claim_expansion = "claim_expansion"


class SemanticDecisionAction(StrEnum):
    """Closed actions selected by the deterministic answer controller."""

    accept = "accept"
    retry = "retry"
    retain_supported_subset = "retain_supported_subset"
    recompose_same_evidence = "recompose_same_evidence"
    retrieve_named_gap = "retrieve_named_gap"
    clarify_scope = "clarify_scope"
    expand_claims_same_evidence = "expand_claims_same_evidence"
    publish_partial = "publish_partial"
    insufficient_evidence = "insufficient_evidence"
    reject_invalid = "reject_invalid"
    return_checkpoint = "return_checkpoint"
    fail = "fail"


class SemanticDecisionReasonCode(StrEnum):
    """Closed, content-free reasons that may enter durable decision traces."""

    selective_finding_kept = "selective_finding_kept"
    selective_finding_added = "selective_finding_added"
    selective_finding_rejected = "selective_finding_rejected"
    selective_finding_unbound = "selective_finding_unbound"
    selective_finding_unavailable = "selective_finding_unavailable"
    selective_finding_budget = "selective_finding_budget"
    accepted_unsupported_unit = "accepted_unsupported_unit"
    ambiguous_scope = "ambiguous_scope"
    claim_source_mismatch = "claim_source_mismatch"
    corpus_absent = "corpus_absent"
    explicit_limitation_missing = "explicit_limitation_missing"
    hidden_contradiction = "hidden_contradiction"
    incomplete_document_evidence_coverage = "incomplete_document_evidence_coverage"
    incomplete_limitation_review = "incomplete_limitation_review"
    incomplete_requirement_review = "incomplete_requirement_review"
    invalid_conditional_procedure = "invalid_conditional_procedure"
    unnecessary_partial_publication = "unnecessary_partial_publication"
    incomplete_unit_review = "incomplete_unit_review"
    invalid_arithmetic = "invalid_arithmetic"
    invalid_evidence_role = "invalid_evidence_role"
    invented_fact = "invented_fact"
    invented_numeric_value = "invented_numeric_value"
    material_requirement_omitted = "material_requirement_omitted"
    missing_omitted_evidence_alias = "missing_omitted_evidence_alias"
    missing_partial_requirement_alias = "missing_partial_requirement_alias"
    missing_premise = "missing_premise"
    new_retrieval = "new_retrieval"
    none = "none"
    qualifier_loss = "qualifier_loss"
    quote_not_in_evidence = "quote_not_in_evidence"
    quote_recovered_from_verbatim_claim_text = (
        "quote_recovered_from_verbatim_claim_text"
    )
    same_evidence = "same_evidence"
    semantic_answer_rejected = "semantic_answer_rejected"
    unexpected_omitted_evidence_alias = "unexpected_omitted_evidence_alias"
    unit_error = "unit_error"
    unjustified_precision = "unjustified_precision"
    unknown_answer_unit = "unknown_answer_unit"
    unknown_claim_alias = "unknown_claim_alias"
    unknown_evidence_alias = "unknown_evidence_alias"
    unknown_requirement_alias = "unknown_requirement_alias"
    unknown_unused_claim_alias = "unknown_unused_claim_alias"
    unsupported_calculation = "unsupported_calculation"
    unsupported_generalization = "unsupported_generalization"
    unsupported_inference = "unsupported_inference"
    unstructured_reason = "unstructured_reason"
    widened_claim_binding = "widened_claim_binding"
    widened_requirement_binding = "widened_requirement_binding"


class SemanticDecisionRecord(BaseModel):
    """Content-safe evidence of why the controller accepted, retried, or stopped.

    The record deliberately stores closed identifiers rather than source text,
    prompts, answer text, or free-form model explanations.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi-semantic-decision.v1"] = "ragi-semantic-decision.v1"
    sequence: int = Field(ge=1)
    stage: SemanticDecisionStage
    round_number: int = Field(ge=1, le=20)
    proposed_action: SemanticDecisionAction | None = None
    selected_action: SemanticDecisionAction
    reason_codes: tuple[SemanticDecisionReasonCode, ...] = Field(
        default_factory=tuple,
        max_length=20,
    )
    requirement_aliases: tuple[str, ...] = Field(default_factory=tuple, max_length=8)
    answer_unit_indexes: tuple[int, ...] = Field(default_factory=tuple, max_length=100)
    release_checkpoint_available: bool = False

    @field_validator("requirement_aliases")
    @classmethod
    def _requirements_are_closed_aliases(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(re.fullmatch(r"R[1-8]", item) is None for item in value):
            raise ValueError("semantic decision requirements must be closed aliases")
        return value


class SemanticWorkloadLimits(BaseModel):
    """Profile-owned semantic breadth and context limits.

    Schema classes retain generous absolute safety ceilings.  A selected profile
    supplies the smaller operational limits enforced for each request.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    maximum_requirements: int = Field(default=8, ge=1, le=8)
    maximum_evidence_items: int = Field(default=24, ge=1, le=64)
    maximum_evidence_items_per_requirement: int = Field(default=6, ge=1, le=24)
    maximum_claims: int = Field(default=32, ge=1, le=64)
    maximum_follow_up_queries_per_wave: int = Field(default=3, ge=1, le=8)
    maximum_answer_compositions: int = Field(default=3, ge=1, le=3)
    maximum_evidence_pack_chars: int = Field(default=500_000, ge=1, le=1_000_000)


class ModelExecutionIdentity(BaseModel):
    """Separate client admission from the requested service or local model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: SemanticProviderKind
    requested_model_id: str = Field(min_length=1, max_length=300)
    locality: SemanticLocality
    client_name: str = Field(min_length=1, max_length=300)
    client_revision: str = Field(min_length=1, max_length=300)
    client_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    local_model_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    endpoint: str | None = Field(default=None, max_length=2_000)
    reasoning_effort: str | None = Field(default=None, max_length=100)
    service_tier: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def _identity_matches_provider(self) -> ModelExecutionIdentity:
        if self.provider == SemanticProviderKind.codex_cli:
            if self.locality != SemanticLocality.service_backed:
                raise ValueError("Codex CLI semantic execution must be service-backed")
            if self.local_model_digest is not None or self.endpoint is not None:
                raise ValueError("Codex service identity cannot claim a local model or endpoint")
        elif self.provider == SemanticProviderKind.ollama:
            if self.locality != SemanticLocality.loopback_local:
                raise ValueError("Ollama semantic execution must be loopback-local")
            if self.local_model_digest is None or self.endpoint is None:
                raise ValueError("Ollama identity requires an endpoint and model digest")
        elif self.provider == SemanticProviderKind.openai_compatible:
            if (
                not self.endpoint or self.locality != compatible_locality(self.endpoint)
                or self.local_model_digest is not None or self.reasoning_effort is not None
                or self.service_tier is not None
            ):
                raise ValueError("compatible model identity differs from its endpoint or claims unverified properties")
        elif self.provider == SemanticProviderKind.llama_cpp:
            if self.locality != SemanticLocality.in_process_local:
                raise ValueError("llama.cpp semantic execution must be in-process-local")
            if self.local_model_digest is None or self.endpoint is not None:
                raise ValueError("llama.cpp identity requires local weights and no endpoint")
        elif self.locality != SemanticLocality.in_process_test:
            raise ValueError("test stubs must use in-process-test locality")
        return self


class SemanticTaskBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_kind: SemanticTaskKind
    task_contract_version: str = Field(min_length=1, max_length=300)
    prompt_version: str = Field(min_length=1, max_length=300)
    output_schema_version: str = Field(min_length=1, max_length=300)
    maximum_input_chars: int = Field(ge=1, le=2_000_000)
    maximum_output_chars: int = Field(ge=1, le=2_000_000)
    timeout_seconds: float = Field(gt=0, le=600)
    initial_duration_seconds: float = Field(default=30, gt=0, le=600)
    initial_input_tokens: int = Field(default=4_000, ge=1)
    initial_output_tokens: int = Field(default=1_000, ge=1)
    maximum_retries: int = Field(default=0, ge=0, le=1)
    allow_format_fallback: bool = Field(default=True, strict=True, exclude_if=lambda value: value)
    reasoning_effort: str | None = Field(
        default=None,
        pattern=r"^(low|medium|high|xhigh|max|ultra)$",
    )
    disclosure_class: SemanticDisclosureClass


__all__ = [
    "ModelExecutionIdentity",
    "SemanticConversationRelationship",
    "SemanticConversationResolutionProposal",
    "SemanticDecisionAction",
    "SemanticDecisionReasonCode",
    "SemanticDecisionRecord",
    "SemanticDecisionStage",
    "SemanticDisclosureClass",
    "SemanticLocality",
    "SemanticProviderKind",
    "SemanticTaskBinding",
    "SemanticTaskKind",
    "SemanticWikiQueryRelationship",
    "SemanticWikiQueryRelationshipProposal",
    "SemanticWorkloadLimits",
]
