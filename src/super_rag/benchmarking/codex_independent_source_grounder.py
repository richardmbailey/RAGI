"""Pinned Codex adapter for query planning and isolated source assessment."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from threading import Lock
from typing import Protocol, TypeVar

from pydantic import BaseModel

from super_rag.benchmarking.codex_requirement_grounder import _run_bounded_process
from super_rag.benchmarking.codex_retrieval_planner import (
    _completed_agent_message,
    _safe_cli_error,
    _strict_output_schema,
    _usage_integer,
)
from super_rag.benchmarking.execution import (
    CodexCliGenerator,
    CodexCliUnavailableError,
    ModelPin,
    count_reference_tokens,
)
from super_rag.retrieval.claim_verification import ClaimEvidence
from super_rag.retrieval.contracts import (
    AtomicClaim,
    QuestionRequirementPlan,
    text_digest,
)
from super_rag.retrieval.independent_source_grounder import (
    FrozenRequirementPlanOutput,
    IndependentSourceAssessmentOutput,
)
from super_rag.retrieval.semantic_control import SemanticGroundingControl

CODEX_INDEPENDENT_REQUIREMENT_PLANNER_VERSION = (
    "codex-independent-requirement-planner.v1"
)
CODEX_INDEPENDENT_SOURCE_ASSESSOR_VERSION = "codex-independent-source-assessor.v1"
_OutputT = TypeVar("_OutputT", bound=BaseModel)


class _PinVerifier(Protocol):
    def verify_model(self, pin: ModelPin) -> Path: ...


class CodexCliIndependentSourceProposer:
    """Run one query-only plan call and stateless calls over individual sources."""

    def __init__(
        self,
        pin: ModelPin,
        *,
        timeout_seconds: float = 600,
        maximum_input_tokens: int = 100_000,
        pin_verifier: _PinVerifier | None = None,
    ) -> None:
        if pin.provider != "codex-cli":
            raise ValueError("independent source assessment requires a Codex CLI model pin")
        if timeout_seconds <= 0:
            raise ValueError("independent source assessment timeout must be positive")
        if maximum_input_tokens < 1:
            raise ValueError("independent source assessment token budget must be positive")
        self.pin = pin
        self.timeout_seconds = timeout_seconds
        self.maximum_input_tokens = maximum_input_tokens
        self.pin_verifier = pin_verifier or CodexCliGenerator(timeout_seconds=timeout_seconds)
        self.call_count = 0
        self.last_diagnostics: dict[str, object] = {"attempts": []}
        self._state_lock = Lock()

    def plan(
        self,
        *,
        user_query: str,
        control: SemanticGroundingControl,
    ) -> FrozenRequirementPlanOutput:
        output = self._call(
            prompt=independent_requirement_plan_prompt(user_query=user_query),
            output_type=FrozenRequirementPlanOutput,
            control=control,
            stage="requirement-plan",
        )
        if output.planner_version != CODEX_INDEPENDENT_REQUIREMENT_PLANNER_VERSION:
            raise ValueError("Codex used an unexpected independent planner version")
        return output

    def assess_source(
        self,
        *,
        user_query: str,
        plan: QuestionRequirementPlan,
        evidence: ClaimEvidence,
        verified_claims: tuple[AtomicClaim, ...],
        control: SemanticGroundingControl,
    ) -> IndependentSourceAssessmentOutput:
        output = self._call(
            prompt=independent_source_assessment_prompt(
                user_query=user_query,
                plan=plan,
                evidence=evidence,
                verified_claims=verified_claims,
            ),
            output_type=IndependentSourceAssessmentOutput,
            control=control,
            stage="source-assessment",
        )
        if output.assessor_version != CODEX_INDEPENDENT_SOURCE_ASSESSOR_VERSION:
            raise ValueError("Codex used an unexpected independent assessor version")
        return output

    def _call(
        self,
        *,
        prompt: str,
        output_type: type[_OutputT],
        control: SemanticGroundingControl,
        stage: str,
    ) -> _OutputT:
        control.raise_if_stopped()
        with self._state_lock:
            binary = self.pin_verifier.verify_model(self.pin)
        reference_tokens = count_reference_tokens(prompt)
        if reference_tokens > self.maximum_input_tokens:
            raise ValueError(f"Codex independent {stage} input exceeds its token budget")
        schema = _strict_output_schema(output_type.model_json_schema())
        started = time.perf_counter_ns()
        with tempfile.TemporaryDirectory(prefix=f"ragi-codex-independent-{stage}-") as temporary:
            root = Path(temporary)
            schema_path = root / "output-schema.json"
            schema_path.write_text(json.dumps(schema, sort_keys=True), encoding="utf-8")
            command = [
                str(binary),
                "exec",
                "--ephemeral",
                "--json",
                "--sandbox",
                "read-only",
                "--ignore-user-config",
                "--ignore-rules",
                "--skip-git-repo-check",
                "--model",
                self.pin.model_id,
                "--config",
                'model_reasoning_effort="high"',
                "--config",
                'service_tier="priority"',
                "--output-schema",
                str(schema_path),
                prompt,
            ]
            returncode, stdout, stderr = _run_bounded_process(
                command,
                cwd=root,
                control=control,
                maximum_timeout_seconds=self.timeout_seconds,
            )
        if returncode != 0:
            detail = _safe_cli_error(stderr + "\n" + stdout)
            raise CodexCliUnavailableError(
                f"Codex independent {stage} failed with exit code {returncode}: {detail}"
            )
        answer, usage = _completed_agent_message(stdout)
        with self._state_lock:
            self.call_count += 1
            call_number = self.call_count
            attempts = self.last_diagnostics.setdefault("attempts", [])
            if not isinstance(attempts, list):
                raise RuntimeError("independent proposer diagnostics are corrupted")
            attempts.append(
                {
                    "call_number": call_number,
                    "stage": stage,
                    "prompt_digest": text_digest(prompt),
                    "input_tokens": _usage_integer(
                        usage.get("input_tokens"), fallback=reference_tokens
                    ),
                    "output_tokens": _usage_integer(
                        usage.get("output_tokens"),
                        fallback=count_reference_tokens(answer),
                    ),
                    "duration_ms": (time.perf_counter_ns() - started) / 1_000_000,
                }
            )
            self.last_diagnostics.update(
                {"model_id": self.pin.model_id, "call_count": self.call_count}
            )
        try:
            output = output_type.model_validate_json(answer)
        except ValueError as exc:
            raise RuntimeError(f"Codex independent {stage} returned invalid output") from exc
        return output


def independent_requirement_plan_prompt(*, user_query: str) -> str:
    """Build the source-free planning prompt used once for a query."""

    digest = text_digest(user_query)
    return f"""You are the query-planning stage of a retrieval system.

Use only the question below. Do not answer it and do not use outside knowledge.
Break it into the smallest distinct material requirements needed for a complete
answer. Every query_anchor must be copied exactly from the question. Give the
requirements unique integer slots starting at 1. Do not add anything the
question does not request. Use citation_required for a factual answer slot and
unresolved only when the citation policy itself cannot be determined.

Set query_digest to {digest} and planner_version to
{CODEX_INDEPENDENT_REQUIREMENT_PLANNER_VERSION}.

Return exactly one JSON object with this shape and no other keys:
{{
  "query_digest": "{digest}",
  "answer_shape": "short description of the requested answer form",
  "requirements": [
    {{
      "kind": "requested_item | relation | comparison_axis | list_slot | answer_shape",
      "query_anchor": "exact question substring",
      "requested_value": "what this slot must answer",
      "relation": "requested relation or null",
      "comparison_axis": "requested comparison axis or null",
      "slot": 1,
      "material": true,
      "citation_decision": "citation_required | citation_not_required | unresolved"
    }}
  ],
  "planner_version": "{CODEX_INDEPENDENT_REQUIREMENT_PLANNER_VERSION}"
}}

QUESTION
{user_query}
"""


def independent_source_assessment_prompt(
    *,
    user_query: str,
    plan: QuestionRequirementPlan,
    evidence: ClaimEvidence,
    verified_claims: tuple[AtomicClaim, ...],
) -> str:
    """Build a stateless prompt containing one source and one immutable plan."""

    claims = "\n".join(
        f"CLAIM INDEX {index}\n{claim.text}" for index, claim in enumerate(verified_claims)
    ) or "(none)"
    plan_json = plan.model_dump_json()
    source_digest = text_digest(evidence.source_text)
    return f"""You are assessing one isolated source for a retrieval system.

Use only the question, immutable requirement plan, source, and verified
extractive claims below. Do not answer the question and do not use outside
knowledge. You have no information about the rest of the retrieval result.

Choose direct-support only when a complete listed claim clearly establishes at
least one requested fact or relation. Choose clearly-not-direct only when you
are confident this source cannot establish a requested fact or relation. Choose
uncertain-retain whenever support is plausible, partial, ambiguous, or unsafe
to discard. An uncertain-retain decision may include valid allocations, and it
may be empty when no exact allocation can be established.

For retained support, copy the complete text of a listed claim as exact_quote.
It must occur exactly once in the source. Point to requirements by their frozen
integer slots and to claims by the local CLAIM INDEX. Every span must be used by
an allocation. Every allocation must use spans that support its requirements.
Do not emit background text, shortened quotes, paraphrases, or claims that are
not listed. A direct-support decision requires at least one span and allocation.
A clearly-not-direct decision requires empty spans and allocations.

Set query_digest to {plan.query_digest}, plan_id to {plan.plan_id},
source_text_digest to {source_digest}, and assessor_version to
{CODEX_INDEPENDENT_SOURCE_ASSESSOR_VERSION}.

Return exactly one JSON object with this shape and no other keys:
{{
  "query_digest": "{plan.query_digest}",
  "plan_id": "{plan.plan_id}",
  "source_text_digest": "{source_digest}",
  "decision": "direct-support | clearly-not-direct | uncertain-retain",
  "spans": [
    {{"exact_quote": "complete listed claim", "requirement_slots": [1]}}
  ],
  "claim_allocations": [
    {{"claim_index": 0, "requirement_slots": [1], "span_indices": [0]}}
  ],
  "assessor_version": "{CODEX_INDEPENDENT_SOURCE_ASSESSOR_VERSION}"
}}

QUESTION
{user_query}

IMMUTABLE REQUIREMENT PLAN
{plan_json}

SOURCE
{evidence.source_text}

SOURCE-LOCAL VERIFIED EXTRACTIVE CLAIMS
{claims}
"""


__all__ = [
    "CODEX_INDEPENDENT_REQUIREMENT_PLANNER_VERSION",
    "CODEX_INDEPENDENT_SOURCE_ASSESSOR_VERSION",
    "CodexCliIndependentSourceProposer",
    "independent_requirement_plan_prompt",
    "independent_source_assessment_prompt",
]
