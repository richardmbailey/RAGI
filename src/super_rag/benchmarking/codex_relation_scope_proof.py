"""Pinned Codex CLI adapter for exact-span relation and scope proofs."""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from super_rag.benchmarking.codex_requirement_grounder import _run_bounded_process
from super_rag.benchmarking.codex_sufficiency_assessor import (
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
from super_rag.retrieval.contracts import ReasoningPlan
from super_rag.retrieval.relation_scope_proof import (
    PROPOSAL_VERSION,
    RelationScopeProofProposal,
    relation_scope_coverage_digest,
    relation_scope_plan_digest,
    relation_scope_requirements_digest,
    relation_scope_source_digest,
)
from super_rag.retrieval.semantic_control import (
    SemanticGroundingCancelledError,
    SemanticGroundingControl,
)
from super_rag.retrieval.source_bound_spans import segment_source_text
from super_rag.retrieval.sufficiency import CoverageReport, EvidenceRequirement

CODEX_RELATION_SCOPE_PROOF_VERSION = "codex-relation-scope-proof.v2"


class _PinVerifier(Protocol):
    def verify_model(self, pin: ModelPin) -> Path: ...


class CodexCliRelationScopeProofAssessor:
    """Produce proof labels over an exact, closed source-span registry."""

    def __init__(
        self,
        pin: ModelPin,
        *,
        timeout_seconds: float = 600,
        maximum_input_tokens: int = 100_000,
        maximum_attempts: int = 2,
        pin_verifier: _PinVerifier | None = None,
    ) -> None:
        if pin.provider != "codex-cli":
            raise ValueError("relation-scope proof requires a Codex CLI pin")
        if maximum_attempts not in {1, 2}:
            raise ValueError("relation-scope proof allows one or two bounded attempts")
        self.pin = pin
        self.timeout_seconds = timeout_seconds
        self.maximum_input_tokens = maximum_input_tokens
        self.maximum_attempts = maximum_attempts
        self.pin_verifier = pin_verifier or CodexCliGenerator(timeout_seconds=timeout_seconds)
        self.call_count = 0
        self.attempt_count = 0
        self.completed_count = 0
        self.last_diagnostics: dict[str, object] = {}

    def assess(
        self,
        *,
        plan: ReasoningPlan,
        requirements: tuple[EvidenceRequirement, ...],
        coverage: CoverageReport,
        source_text_by_evidence_id: Mapping[str, str],
        control: SemanticGroundingControl,
    ) -> RelationScopeProofProposal:
        control.raise_if_stopped()
        if not requirements:
            raise ValueError("relation-scope proof requires at least one requirement")
        covered_evidence = {
            evidence_id for item in coverage.requirements for evidence_id in item.evidence_ids
        }
        supplied_evidence = set(source_text_by_evidence_id)
        escaped = sorted(supplied_evidence - covered_evidence)
        missing = sorted(covered_evidence - supplied_evidence)
        if escaped:
            raise ValueError(f"relation-scope source text escapes covered evidence: {escaped}")
        if missing:
            raise ValueError(f"relation-scope proof omits covered evidence: {missing}")
        binary = self.pin_verifier.verify_model(self.pin)
        prompt = codex_relation_scope_proof_prompt(
            plan=plan,
            requirements=requirements,
            coverage=coverage,
            source_text_by_evidence_id=source_text_by_evidence_id,
        )
        reference_tokens = count_reference_tokens(prompt)
        if reference_tokens > self.maximum_input_tokens:
            raise ValueError("relation-scope proof input exceeds its fixed token budget")
        schema = _strict_output_schema(RelationScopeProofProposal.model_json_schema())
        self.call_count += 1
        call_started = time.perf_counter_ns()
        attempted_model_calls = 0
        total_input_tokens = 0
        total_output_tokens = 0
        estimated_input_attempts = 0
        estimated_output_attempts = 0
        unaccounted_output_attempts = 0
        attempt_failures: list[dict[str, object]] = []
        self.last_diagnostics = {
            "assessor_version": CODEX_RELATION_SCOPE_PROOF_VERSION,
            "model_id": self.pin.model_id,
            "plan_digest": relation_scope_plan_digest(plan),
            "requirements_digest": relation_scope_requirements_digest(requirements),
            "coverage_digest": relation_scope_coverage_digest(coverage),
            "source_scope_digest": relation_scope_source_digest(source_text_by_evidence_id),
            "input_tokens": 0,
            "output_tokens": 0,
            "token_accounting_status": "exact",
            "estimated_input_attempts": 0,
            "estimated_output_attempts": 0,
            "unaccounted_output_attempts": 0,
            "duration_ms": 0.0,
            "call_count": self.call_count,
            "attempted_model_calls": 0,
            "completed_model_calls": 0,
            "maximum_attempts": self.maximum_attempts,
            "retry_count": 0,
            "attempt_failures": attempt_failures,
            "cumulative_attempt_count": self.attempt_count,
            "cumulative_completed_count": self.completed_count,
        }

        def refresh_token_diagnostics() -> None:
            self.last_diagnostics.update(
                {
                    "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens,
                    "token_accounting_status": (
                        "exact"
                        if estimated_input_attempts == 0
                        and estimated_output_attempts == 0
                        and unaccounted_output_attempts == 0
                        else "estimated_incomplete"
                    ),
                    "estimated_input_attempts": estimated_input_attempts,
                    "estimated_output_attempts": estimated_output_attempts,
                    "unaccounted_output_attempts": unaccounted_output_attempts,
                }
            )

        with tempfile.TemporaryDirectory(prefix="ragi-codex-relation-proof-") as temporary:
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
            for attempt in range(1, self.maximum_attempts + 1):
                control.raise_if_stopped()
                self.attempt_count += 1
                attempted_model_calls += 1
                total_input_tokens += reference_tokens
                estimated_input_attempts += 1
                self.last_diagnostics.update(
                    {
                        "attempted_model_calls": attempted_model_calls,
                        "retry_count": attempted_model_calls - 1,
                        "cumulative_attempt_count": self.attempt_count,
                    }
                )
                refresh_token_diagnostics()
                try:
                    returncode, stdout, stderr = _run_bounded_process(
                        command,
                        cwd=root,
                        control=control,
                        maximum_timeout_seconds=self.timeout_seconds,
                    )
                except (TimeoutError, SemanticGroundingCancelledError) as exc:
                    failure_kind = (
                        "timeout" if isinstance(exc, TimeoutError) else "cancelled"
                    )
                    unaccounted_output_attempts += 1
                    attempt_failures.append(
                        {"attempt": attempt, "failure_kind": failure_kind}
                    )
                    refresh_token_diagnostics()
                    self.last_diagnostics.update(
                        {
                            "attempt_failures": attempt_failures,
                            "failure_detail": failure_kind,
                            "duration_ms": (time.perf_counter_ns() - call_started) / 1_000_000,
                        }
                    )
                    raise
                finally:
                    self.last_diagnostics["duration_ms"] = (
                        time.perf_counter_ns() - call_started
                    ) / 1_000_000
                if returncode != 0:
                    detail = _safe_cli_error(stderr + "\n" + stdout)
                    unaccounted_output_attempts += 1
                    attempt_failures.append(
                        {
                            "attempt": attempt,
                            "failure_kind": "cli_nonzero_exit",
                            "returncode": returncode,
                            "failure_detail": detail,
                        }
                    )
                    refresh_token_diagnostics()
                    self.last_diagnostics.update(
                        {
                            "returncode": returncode,
                            "failure_detail": detail,
                            "attempt_failures": attempt_failures,
                        }
                    )
                    if attempt < self.maximum_attempts:
                        continue
                    raise CodexCliUnavailableError(
                        "Codex CLI relation-scope proof failed with "
                        f"exit code {returncode}: {detail}"
                    )
                control.raise_if_stopped()
                try:
                    answer, usage = _completed_agent_message(stdout)
                except (RuntimeError, ValueError) as exc:
                    unaccounted_output_attempts += 1
                    attempt_failures.append(
                        {"attempt": attempt, "failure_kind": "invalid_output_envelope"}
                    )
                    refresh_token_diagnostics()
                    self.last_diagnostics.update(
                        {
                            "failure_detail": "invalid_output_envelope",
                            "attempt_failures": attempt_failures,
                        }
                    )
                    if attempt < self.maximum_attempts:
                        continue
                    raise RuntimeError(
                        "Codex relation-scope assessor returned an invalid output envelope"
                    ) from exc
                raw_input_tokens = usage.get("input_tokens")
                raw_output_tokens = usage.get("output_tokens")
                input_usage_is_exact = _usage_value_is_exact(raw_input_tokens)
                output_usage_is_exact = _usage_value_is_exact(raw_output_tokens)
                attempt_input_tokens = _usage_integer(
                    raw_input_tokens, fallback=reference_tokens
                )
                attempt_output_tokens = _usage_integer(
                    raw_output_tokens, fallback=count_reference_tokens(answer)
                )
                total_input_tokens += attempt_input_tokens - reference_tokens
                total_output_tokens += attempt_output_tokens
                if input_usage_is_exact:
                    estimated_input_attempts -= 1
                if not output_usage_is_exact:
                    estimated_output_attempts += 1
                refresh_token_diagnostics()
                try:
                    output = RelationScopeProofProposal.model_validate_json(answer)
                except ValueError as exc:
                    failure: dict[str, object] = {
                        "attempt": attempt,
                        "failure_kind": "invalid_proof_schema",
                    }
                    if isinstance(exc, ValidationError):
                        failure["validation_errors"] = _safe_validation_errors(exc)
                    attempt_failures.append(failure)
                    self.last_diagnostics.update(
                        {
                            "input_tokens": total_input_tokens,
                            "output_tokens": total_output_tokens,
                            "failure_detail": "invalid_proof_schema",
                            "attempt_failures": attempt_failures,
                        }
                    )
                    if attempt < self.maximum_attempts:
                        continue
                    raise RuntimeError(
                        "Codex relation-scope assessor returned invalid structured output"
                    ) from exc
                self.completed_count += 1
                self.last_diagnostics.pop("returncode", None)
                self.last_diagnostics.pop("failure_detail", None)
                self.last_diagnostics.update(
                    {
                        "completed_model_calls": 1,
                        "attempt_failures": attempt_failures,
                        "cumulative_completed_count": self.completed_count,
                    }
                )
                return output
        raise AssertionError("bounded relation-scope proof attempts were not exhausted")


def _usage_value_is_exact(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


def _safe_validation_errors(error: ValidationError) -> list[dict[str, object]]:
    return [
        {
            "type": str(item.get("type", "unknown")),
            "location": [str(part) for part in item.get("loc", ())],
        }
        for item in error.errors(include_url=False, include_context=False)
    ]


def codex_relation_scope_proof_prompt(
    *,
    plan: ReasoningPlan,
    requirements: tuple[EvidenceRequirement, ...],
    coverage: CoverageReport,
    source_text_by_evidence_id: Mapping[str, str],
) -> str:
    """Render a proof-only task over exact allow-listed sentence spans."""

    questions = [{"hop_id": hop.hop_id, "question": hop.question} for hop in plan.hops]
    spans = [
        span.model_dump(mode="json")
        for evidence_id, source_text in sorted(source_text_by_evidence_id.items())
        for span in segment_source_text(evidence_id=evidence_id, source_text=source_text)
    ]
    bindings = {item.requirement_id: list(item.evidence_ids) for item in coverage.requirements}
    input_bindings = {
        "proposal_version": PROPOSAL_VERSION,
        "plan_digest": relation_scope_plan_digest(plan),
        "requirements_digest": relation_scope_requirements_digest(requirements),
        "coverage_digest": relation_scope_coverage_digest(coverage),
        "source_scope_digest": relation_scope_source_digest(source_text_by_evidence_id),
    }
    return f"""You classify whether exact supplied source sentences prove each declared relation.

Use only the declared questions, requirements, evidence bindings, and exact
source spans below. Do not answer the question. Do not decide whether the
system should answer, abstain, or release text. Do not assign a sufficiency
status or an answerability issue. Do not use outside knowledge. Return only the
required JSON proof object.

Produce exactly one proof for every requirement. Copy INPUT BINDINGS exactly.
Reference only allow-listed span_id values whose evidence_id is assigned to
that requirement. Never invent or paraphrase a span.

Use established only when an exact span explicitly establishes the requested
relation. Use refuted only when an exact span explicitly contradicts it. Use
sources_conflict only with at least one supporting and one contradicting span.
Use not_established when the supplied spans do not state the requested
relation. Use unresolved when ambiguity prevents a reliable classification.

The span-role contract is strict. For established, provide one or more
supporting spans and no contradicting spans. For refuted, provide one or more
contradicting spans and no supporting spans. For sources_conflict, provide at
least one span in each role. For not_established and unresolved, leave both
span arrays empty because nearby text is not proof of the requested relation.

Classify scope as exact, broader, narrower, different, or unresolved. Classify
material qualifiers as complete, material_missing, not_applicable, or
unresolved. Confidence is between zero and one. Reason codes are optional and
must come only from relation_not_stated, scope_mismatch,
material_qualifier_missing, incompatible_source_claims, or ambiguous_reference.

INPUT BINDINGS
{json.dumps(input_bindings, sort_keys=True)}

QUESTIONS
{json.dumps(questions, sort_keys=True)}

REQUIREMENTS
{json.dumps([item.model_dump(mode="json") for item in requirements], sort_keys=True)}

REQUIREMENT TO EVIDENCE BINDINGS
{json.dumps(bindings, sort_keys=True)}

EXACT SOURCE SPANS
{json.dumps(spans, sort_keys=True)}
"""


__all__ = [
    "CODEX_RELATION_SCOPE_PROOF_VERSION",
    "CodexCliRelationScopeProofAssessor",
    "codex_relation_scope_proof_prompt",
]
