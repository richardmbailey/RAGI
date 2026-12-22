"""Durable claim bindings for released answers over saved topics."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.ragi.contracts import ChatMessageView, CitationView
from super_rag.retrieval.contracts import TerminalOutcomeKind, canonical_digest, text_digest
from super_rag.retrieval.contracts.base import SHA256_PATTERN
from super_rag.retrieval.semantic_answer_slice import MAXIMUM_SEMANTIC_CLAIMS

Digest = Annotated[str, Field(pattern=SHA256_PATTERN)]


def saved_citation_digest(citation: CitationView) -> str:
    """Bind the complete saved citation, independent of its current availability."""
    return canonical_digest(citation.model_dump(mode="json", exclude={"current"}))


class ReviewedClaimBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_alias: str = Field(pattern=r"^C[0-9]{1,3}$")
    claim_text: str = Field(min_length=1, max_length=4_000)
    evidence_ids: tuple[str, ...] = Field(min_length=1, max_length=20)
    displayed_evidence_ids: tuple[str, ...] | None = Field(
        default=None, max_length=20, exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def _validate_displayed_evidence(self) -> ReviewedClaimBinding:
        displayed = self.displayed_evidence_ids
        if displayed is not None and (
            len(set(displayed)) != len(displayed) or not set(displayed) <= set(self.evidence_ids)
        ):
            raise ValueError("displayed evidence must be a unique subset of the reviewed claim's evidence")
        return self


class ReviewedAnswerClaims(BaseModel):
    """One released answer's reviewed claims and exact citation identities."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi-reviewed-answer-claims.v1"] = "ragi-reviewed-answer-claims.v1"
    request_id: str = Field(min_length=1, max_length=200)
    answer_digest: Digest
    claims: tuple[ReviewedClaimBinding, ...] = Field(min_length=1, max_length=MAXIMUM_SEMANTIC_CLAIMS)
    citation_digests: dict[str, Digest] = Field(min_length=1, max_length=600)

    @model_validator(mode="after")
    def _validate_claim_closure(self) -> ReviewedAnswerClaims:
        if len({claim.claim_alias for claim in self.claims}) != len(self.claims):
            raise ValueError("reviewed answer repeats a claim")
        if any(len(set(claim.evidence_ids)) != len(claim.evidence_ids) for claim in self.claims):
            raise ValueError("reviewed claim repeats evidence")
        cited_ids = {evidence_id for claim in self.claims for evidence_id in claim.evidence_ids}
        if cited_ids != self.citation_digests.keys():
            raise ValueError("reviewed claims and evidence bindings differ")
        return self

    def validate_message_binding(self, message: ChatMessageView) -> None:
        scope = message.project_scope
        if (
            scope is None
            or message.job.chat_outcome not in {TerminalOutcomeKind.completed, TerminalOutcomeKind.partial_answer}
            or message.request_id != self.request_id
            or message.job.result_id != self.request_id
            or message.answer_text is None
            or text_digest(message.answer_text) != self.answer_digest
            or not self.citation_digests.keys() <= set(message.evidence_ids)
        ):
            raise ValueError("reviewed claim record belongs to another released answer")
        citations = {citation.evidence_id: citation for citation in message.citations}
        if len(citations) != len(message.citations) or any(
            evidence_id not in citations
            or citations[evidence_id].saved_project not in scope.projects
            or saved_citation_digest(citations[evidence_id]) != digest
            for evidence_id, digest in self.citation_digests.items()
        ):
            raise ValueError("reviewed claim record differs from the saved citations")
        for claim in self.claims:
            if claim.displayed_evidence_ids is None:
                if any(
                    citations[evidence_id].excerpt_ranges or citations[evidence_id].passage_unavailable
                    for evidence_id in claim.evidence_ids
                ):
                    raise ValueError("source-anchored citations require explicit claim-level displayed evidence")
            elif any(not citations[evidence_id].excerpt_ranges for evidence_id in claim.displayed_evidence_ids):
                raise ValueError("displayed evidence requires source-anchored citation ranges")
