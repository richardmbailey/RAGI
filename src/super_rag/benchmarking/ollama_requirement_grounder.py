"""Pinned local-Ollama proposer for source-bound requirement grounding."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from super_rag.benchmarking.execution import (
    LocalModelInputError,
    LocalModelUnavailableError,
    ModelPin,
    OllamaGenerator,
    count_reference_tokens,
)
from super_rag.retrieval.claim_verification import ClaimEvidence
from super_rag.retrieval.contracts import (
    QuestionRequirementPlan,
    RelationSupport,
    VerifiedClaimGraph,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.requirement_planning import RequirementProposalItem
from super_rag.retrieval.semantic_control import SemanticGroundingControl
from super_rag.retrieval.semantic_requirement_grounder import (
    IndexedClaimAllocationProposal,
    IndexedSourceSpanProposal,
    SemanticRequirementGrounderOutput,
    SupportingEvidencePolicy,
)

OLLAMA_REQUIREMENT_GROUNDER_VERSION = "ollama-requirement-grounder.v1"
OLLAMA_ALL_DIRECT_SUPPORT_GROUNDER_VERSION = (
    "ollama-requirement-grounder-all-direct-support.v1"
)
_CompactIndex = Annotated[int, Field(ge=0, le=4_999)]


class _CompactModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _CompactClaimSelection(_CompactModel):
    requirement_slots: tuple[Annotated[int, Field(ge=1, le=500)], ...] = Field(
        min_length=1,
        max_length=100,
    )
    claim_indices: tuple[_CompactIndex, ...] = Field(min_length=1, max_length=500)


class _CompactGroundingOutput(_CompactModel):
    query_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    answer_shape: str = Field(min_length=1, max_length=4_000)
    requirements: tuple[RequirementProposalItem, ...] = Field(
        min_length=1,
        max_length=500,
    )
    claim_selections: tuple[_CompactClaimSelection, ...] = Field(
        default_factory=tuple,
        max_length=500,
    )
    proposer_version: str = Field(min_length=1, max_length=200)


class OllamaStructuredFormatUnsupportedError(LocalModelInputError):
    """The local provider could not compile the supplied JSON Schema grammar."""


class OllamaRequirementProposer:
    """Use one pinned, local-only structured model call for requirement grounding."""

    def __init__(
        self,
        pin: ModelPin,
        *,
        timeout_seconds: float = 300,
        maximum_input_tokens: int = 100_000,
        context_tokens: int = 65_536,
        maximum_output_tokens: int = 8_192,
        seed: int = 17,
        pin_verifier: OllamaGenerator | None = None,
        supporting_evidence_policy: SupportingEvidencePolicy = (
            SupportingEvidencePolicy.minimum_complete
        ),
    ) -> None:
        if pin.provider != "ollama":
            raise ValueError("Ollama requirement grounding requires a local Ollama pin")
        if context_tokens < 1_000 or maximum_output_tokens < 1:
            raise ValueError("Ollama grounding token budgets must be positive")
        self.pin = pin
        self.timeout_seconds = timeout_seconds
        self.maximum_input_tokens = maximum_input_tokens
        self.context_tokens = context_tokens
        self.maximum_output_tokens = maximum_output_tokens
        self.seed = seed
        self.pin_verifier = pin_verifier or OllamaGenerator(timeout_seconds=timeout_seconds)
        self.supporting_evidence_policy = supporting_evidence_policy
        self.proposer_version = (
            OLLAMA_ALL_DIRECT_SUPPORT_GROUNDER_VERSION
            if supporting_evidence_policy == SupportingEvidencePolicy.all_direct_sources
            else OLLAMA_REQUIREMENT_GROUNDER_VERSION
        )
        self.call_count = 0
        self.last_diagnostics: dict[str, object] = {}

    def propose(
        self,
        *,
        user_query: str,
        graph: VerifiedClaimGraph,
        evidence: tuple[ClaimEvidence, ...],
        control: SemanticGroundingControl,
    ) -> SemanticRequirementGrounderOutput:
        return self._propose(
            user_query=user_query,
            requirement_plan=None,
            graph=graph,
            evidence=evidence,
            control=control,
        )

    def propose_with_plan(
        self,
        *,
        user_query: str,
        requirement_plan: QuestionRequirementPlan,
        graph: VerifiedClaimGraph,
        evidence: tuple[ClaimEvidence, ...],
        control: SemanticGroundingControl,
    ) -> SemanticRequirementGrounderOutput:
        return self._propose(
            user_query=user_query,
            requirement_plan=requirement_plan,
            graph=graph,
            evidence=evidence,
            control=control,
        )

    def _propose(
        self,
        *,
        user_query: str,
        requirement_plan: QuestionRequirementPlan | None,
        graph: VerifiedClaimGraph,
        evidence: tuple[ClaimEvidence, ...],
        control: SemanticGroundingControl,
    ) -> SemanticRequirementGrounderOutput:
        control.raise_if_stopped()
        self.pin_verifier.verify_model(self.pin)
        prompt = _compact_grounding_prompt(
            user_query=user_query,
            graph=graph,
            evidence=evidence,
            requirement_plan=requirement_plan,
            proposer_version=self.proposer_version,
            supporting_evidence_policy=self.supporting_evidence_policy,
        )
        reference_tokens = count_reference_tokens(prompt)
        if reference_tokens > min(self.maximum_input_tokens, self.context_tokens):
            raise LocalModelInputError(
                "Ollama requirement-grounder input exceeds its fixed token budget"
            )
        schema = _compact_ollama_schema()
        generation_output_limit = min(self.maximum_output_tokens, 1_024)
        started = time.perf_counter_ns()
        request_payload: dict[str, Any] = {
            "model": self.pin.model_id,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "format": schema,
            "keep_alive": "10m",
            "options": {
                "temperature": 0,
                "top_p": 1,
                "seed": self.seed,
                "num_predict": generation_output_limit,
                "num_ctx": self.context_tokens,
            },
        }
        format_mode = "json_schema"
        try:
            payload = self._request(
                self.pin.endpoint + "/api/generate",
                request_payload,
                timeout_seconds=min(self.timeout_seconds, control.remaining_seconds()),
            )
        except OllamaStructuredFormatUnsupportedError:
            # Some local llama.cpp grammar builds reject otherwise valid JSON
            # Schema constructs. The first request produced no model output, so
            # one JSON-object fallback remains a single bounded generation.
            control.raise_if_stopped()
            format_mode = "json_object"
            payload = self._request(
                self.pin.endpoint + "/api/generate",
                {**request_payload, "format": "json"},
                timeout_seconds=min(self.timeout_seconds, control.remaining_seconds()),
            )
        control.raise_if_stopped()
        response = payload.get("response")
        if not isinstance(response, str):
            raise RuntimeError("Ollama requirement grounding response lacks generated JSON")
        self.call_count += 1
        repair_attempted = False
        try:
            output, output_contract = _parse_and_close_output(
                response,
                graph=graph,
                evidence=evidence,
            )
        except (ValidationError, ValueError) as first_error:
            control.raise_if_stopped()
            repair_attempted = True
            repair_prompt = _structured_repair_prompt(
                original_prompt=prompt,
                invalid_response=response,
                validation_error=first_error,
            )
            repair_tokens = count_reference_tokens(repair_prompt)
            if repair_tokens > min(self.maximum_input_tokens, self.context_tokens):
                raise LocalModelInputError(
                    "Ollama grounding repair input exceeds its fixed token budget"
                ) from first_error
            repair_payload = self._request(
                self.pin.endpoint + "/api/generate",
                {
                    **request_payload,
                    "prompt": repair_prompt,
                    "format": schema,
                },
                timeout_seconds=min(self.timeout_seconds, control.remaining_seconds()),
            )
            control.raise_if_stopped()
            repaired_response = repair_payload.get("response")
            if not isinstance(repaired_response, str):
                raise RuntimeError(
                    "Ollama requirement grounding repair lacks generated JSON"
                ) from first_error
            self.call_count += 1
            try:
                output, output_contract = _parse_and_close_output(
                    repaired_response,
                    graph=graph,
                    evidence=evidence,
                )
            except (ValidationError, ValueError) as repair_error:
                raise RuntimeError(
                    "Ollama requirement grounder returned invalid structured output "
                    "after one bounded repair"
                ) from repair_error
            response = repaired_response
            payload = repair_payload
        if output.proposer_version != self.proposer_version:
            raise ValueError("Ollama requirement grounding used an unexpected proposer version")
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
        input_tokens = _nonnegative_integer(
            payload.get("prompt_eval_count"),
            fallback=reference_tokens,
        )
        output_tokens = _nonnegative_integer(
            payload.get("eval_count"),
            fallback=count_reference_tokens(response),
        )
        if input_tokens > self.maximum_input_tokens:
            raise LocalModelInputError("Ollama reported an over-budget grounding input")
        if output_tokens > generation_output_limit:
            raise LocalModelInputError("Ollama reported an over-budget grounding output")
        self.last_diagnostics = {
            "proposer_version": self.proposer_version,
            "supporting_evidence_policy": self.supporting_evidence_policy.value,
            "model_id": self.pin.model_id,
            "model_digest": self.pin.model_digest,
            "query_digest": text_digest(user_query),
            "evidence_digest": canonical_digest(
                [item.model_dump(mode="json") for item in evidence]
            ),
            "graph_digest": canonical_digest(graph.model_dump(mode="json")),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "maximum_generation_tokens": generation_output_limit,
            "duration_ms": elapsed_ms,
            "call_count": self.call_count,
            "format_mode": format_mode,
            "structured_repair_attempted": repair_attempted,
            "output_contract": output_contract,
        }
        return output

    def _request(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        timeout_seconds: float,
    ) -> dict[str, Any]:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                parsed = json.load(response)
        except TimeoutError:
            raise
        except urllib.error.HTTPError as exc:
            message = f"HTTP {exc.code}"
            try:
                error_payload = json.loads(exc.read(4_096))
                if isinstance(error_payload, Mapping) and isinstance(
                    error_payload.get("error"), str
                ):
                    message = str(error_payload["error"])
            except (OSError, TypeError, ValueError):
                pass
            if exc.code == 400:
                if "failed to parse grammar" in message.casefold():
                    raise OllamaStructuredFormatUnsupportedError(
                        "Ollama could not compile the structured-output grammar"
                    ) from exc
                raise LocalModelInputError(
                    f"Ollama requirement grounding rejected the input: {message}"
                ) from exc
            raise LocalModelUnavailableError(
                f"local Ollama service returned HTTP {exc.code}"
            ) from exc
        except OSError as exc:
            raise LocalModelUnavailableError("local Ollama service is unavailable") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("Ollama requirement grounding response must be an object")
        return parsed


def _nonnegative_integer(value: object, *, fallback: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return fallback
    return value


def _parse_and_close_output(
    response: str,
    *,
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
) -> tuple[SemanticRequirementGrounderOutput, str]:
    try:
        compact = _CompactGroundingOutput.model_validate_json(response)
    except ValidationError as compact_error:
        # Accept the original, stricter contract for compatibility with recorded
        # callers and test doubles. Production Ollama requests use the compact
        # contract because all source spans can be derived more safely in code.
        try:
            return (
                SemanticRequirementGrounderOutput.model_validate_json(response),
                "explicit-spans.v1",
            )
        except ValidationError:
            raise compact_error from None

    requirement_slots = {item.slot for item in compact.requirements}
    accepted_claim_ids = set(graph.verified_claim_ids)
    claims = tuple(claim for claim in graph.claims if claim.claim_id in accepted_claim_ids)
    selected_slots_by_claim: dict[int, set[int]] = {}
    for selection in compact.claim_selections:
        unknown_slots = sorted(set(selection.requirement_slots) - requirement_slots)
        if unknown_slots:
            raise ValueError(
                f"compact Ollama grounding references unknown requirement slots: {unknown_slots}"
            )
        for claim_index in selection.claim_indices:
            if claim_index >= len(claims):
                raise ValueError("compact Ollama grounding references an unknown claim index")
            selected_slots_by_claim.setdefault(claim_index, set()).update(
                selection.requirement_slots
            )

    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    evidence_order = {
        item.source_leaf.evidence_id: index for index, item in enumerate(evidence)
    }
    spans: list[IndexedSourceSpanProposal] = []
    allocations: list[IndexedClaimAllocationProposal] = []
    for claim_index, slots in sorted(selected_slots_by_claim.items()):
        claim = claims[claim_index]
        supporting_ids = sorted(
            claim.source_evidence_ids,
            key=lambda evidence_id: evidence_order.get(evidence_id, 1_000_000),
        )
        matching = [
            (evidence_id, exact_quote)
            for evidence_id in supporting_ids
            if evidence_id in evidence_by_id
            for exact_quote in (
                _unique_whitespace_equivalent_source_quote(
                    source_text=evidence_by_id[evidence_id].source_text,
                    normalized_claim=claim.text,
                ),
            )
            if exact_quote is not None
        ]
        if len(matching) != 1:
            raise ValueError(
                "selected verified claim does not resolve to one unique current source"
            )
        evidence_id, exact_quote = matching[0]
        span_index = len(spans)
        ordered_slots = tuple(sorted(slots))
        spans.append(
            IndexedSourceSpanProposal(
                evidence_index=evidence_order[evidence_id],
                exact_quote=exact_quote,
                requirement_slots=ordered_slots,
                relation_support=RelationSupport.supports,
            )
        )
        allocations.append(
            IndexedClaimAllocationProposal(
                claim_index=claim_index,
                requirement_slots=ordered_slots,
                span_indices=(span_index,),
            )
        )
    return (
        SemanticRequirementGrounderOutput(
            query_digest=compact.query_digest,
            answer_shape=compact.answer_shape,
            requirements=compact.requirements,
            spans=tuple(spans),
            claim_allocations=tuple(allocations),
            proposer_version=compact.proposer_version,
        ),
        "compact-claim-selection.v1",
    )


def _unique_whitespace_equivalent_source_quote(
    *,
    source_text: str,
    normalized_claim: str,
) -> str | None:
    """Recover one exact source substring after extractive whitespace normalization."""

    parts = normalized_claim.split()
    if not parts:
        return None
    pattern = re.compile(r"\s+".join(re.escape(part) for part in parts))
    matches = tuple(pattern.finditer(source_text))
    if len(matches) != 1:
        return None
    return matches[0].group(0)


def _compact_grounding_prompt(
    *,
    user_query: str,
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
    requirement_plan: QuestionRequirementPlan | None = None,
    proposer_version: str,
    supporting_evidence_policy: SupportingEvidencePolicy = (
        SupportingEvidencePolicy.minimum_complete
    ),
) -> str:
    evidence_by_id = {item.source_leaf.evidence_id: item for item in evidence}
    accepted_claim_ids = set(graph.verified_claim_ids)
    claims = tuple(claim for claim in graph.claims if claim.claim_id in accepted_claim_ids)

    def source_label(claim: object) -> str:
        source_ids = getattr(claim, "source_evidence_ids", ())
        if not source_ids:
            return "[verified premise chain without direct source]"
        source = evidence_by_id.get(source_ids[0])
        if source is None:
            return "[verified source unavailable to this request]"
        return source.source_leaf.citation_label

    claim_text = "\n".join(
        (
            f"CLAIM INDEX {index}: {claim.text} | SOURCE {source_label(claim)}"
        )
        for index, claim in enumerate(claims)
    )
    selection_instruction = (
        "select the minimum complete set of CLAIM INDEX values that directly answers it; "
        "for a narrow question, one to three claims will normally be enough, so do not "
        "collect every true fact about the requested subject and stop once the declared "
        "requirements are directly and completely answered"
        if supporting_evidence_policy == SupportingEvidencePolicy.minimum_complete
        else "examine every supplied source and select every CLAIM INDEX from a distinct source that directly establishes at least one requested fact or relation; do not stop after the first sufficient source"
    )
    fixed_requirement_instruction = (
        "Break the question into the smallest distinct material requirements needed for "
        "a complete answer. Every query_anchor must be copied exactly from the question. "
        "Use unique integer slots starting at 1. Do not add requirements the question did "
        "not ask for. Keep a comparison over the same entities as one requirement even "
        "when it names several axes; comparison_axis can name all those axes."
        if requirement_plan is None
        else (
            "The requirements were already planned before retrieval. Copy the following "
            "JSON requirements exactly, including slots and nullable fields. Do not merge, "
            "split, rename, omit, or add a requirement:\n"
            + json.dumps(
                [
                    RequirementProposalItem(
                        kind=item.kind,
                        query_anchor=item.query_anchor,
                        requested_value=item.requested_value,
                        relation=item.relation,
                        comparison_axis=item.comparison_axis,
                        slot=item.slot,
                        material=item.material,
                        citation_decision=item.citation_decision,
                    ).model_dump(mode="json")
                    for item in requirement_plan.requirements
                ],
                ensure_ascii=False,
            )
        )
    )
    return f"""You are the source-grounding stage of a retrieval system.

Use only the question and the already verified extractive claims below. Do not
answer from outside knowledge. Return exactly one JSON object matching the
requested schema.

{fixed_requirement_instruction}

For each material requirement, {selection_instruction}. A comparison normally needs claims for every
compared entity. Select a complete row claim when it contains several requested
values. Do not select titles, headings, partial labels, merely related claims, or
claims that do not directly supply a requested value. Do not select stale,
speculative, or contradictory claims as support. One claim can support more
than one requirement. Group requirements with the same selected claims in one
claim_selections item. Use only requirement slots and claim indices that you
actually declared or were given. Empty claim_selections is valid only when none
of the verified claims answers any material requirement.

For a definition, a claim that merely says the requested term is also called
another name is not a complete definition when a verified claim explaining the
phenomenon is available. For a comparison, select claims that establish the
contrasting properties of the requested entities; do not substitute an example
that discusses only one side.

Set query_digest to {text_digest(user_query)} and proposer_version to
{proposer_version}. answer_shape must be a short string.

QUESTION
{user_query}

VERIFIED EXTRACTIVE CLAIMS
{claim_text}
"""


def _compact_ollama_schema() -> dict[str, Any]:
    requirement = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "kind",
            "query_anchor",
            "requested_value",
            "relation",
            "comparison_axis",
            "slot",
            "material",
            "citation_decision",
        ],
        "properties": {
            "kind": {
                "type": "string",
                "enum": [
                    "requested_item",
                    "relation",
                    "comparison_axis",
                    "list_slot",
                    "answer_shape",
                ],
            },
            "query_anchor": {"type": "string"},
            "requested_value": {"type": "string"},
            "relation": {"type": ["string", "null"]},
            "comparison_axis": {"type": ["string", "null"]},
            "slot": {"type": "integer"},
            "material": {"type": "boolean"},
            "citation_decision": {
                "type": "string",
                "enum": ["citation_required"],
            },
        },
    }
    selection = {
        "type": "object",
        "additionalProperties": False,
        "required": ["requirement_slots", "claim_indices"],
        "properties": {
            "requirement_slots": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 1,
                "maxItems": 16,
            },
            "claim_indices": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 1,
                "maxItems": 64,
            },
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "query_digest",
            "answer_shape",
            "requirements",
            "claim_selections",
            "proposer_version",
        ],
        "properties": {
            "query_digest": {"type": "string"},
            "answer_shape": {"type": "string"},
            "requirements": {
                "type": "array",
                "items": requirement,
                "minItems": 1,
                "maxItems": 16,
            },
            "claim_selections": {
                "type": "array",
                "items": selection,
                "maxItems": 32,
            },
            "proposer_version": {"type": "string"},
        },
    }


def _structured_repair_prompt(
    *,
    original_prompt: str,
    invalid_response: str,
    validation_error: ValidationError | ValueError,
) -> str:
    error_summary = (
        json.dumps(
            [
                {
                    "location": list(item["loc"]),
                    "type": item["type"],
                    "message": item["msg"],
                }
                for item in validation_error.errors(
                    include_url=False,
                    include_input=False,
                )
            ],
            sort_keys=True,
        )
        if isinstance(validation_error, ValidationError)
        else json.dumps([{"type": "semantic_contract", "message": str(validation_error)}])
    )
    return f"""{original_prompt}

Your previous JSON object was rejected by deterministic schema validation.
Correct it once. Use only the original question, sources, and claims above. Do
not add evidence, claims, requirements, or facts. Return only the five requested
top-level fields: query_digest, answer_shape, requirements, claim_selections,
and proposer_version. Every claim_selections item has exactly two fields:
requirement_slots and claim_indices. Do not emit spans, quotes, span_indices, or
alternative field names. Use the allowed requirement kinds and citation_decision
values printed in the original instructions. Return one concise corrected JSON
object.

VALIDATION ERRORS
{error_summary}

REJECTED JSON
{invalid_response}
"""


__all__ = [
    "OLLAMA_ALL_DIRECT_SUPPORT_GROUNDER_VERSION",
    "OLLAMA_REQUIREMENT_GROUNDER_VERSION",
    "OllamaRequirementProposer",
    "OllamaStructuredFormatUnsupportedError",
]
