"""Pinned Codex CLI adapter for source-local post-draft claim assessment."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from threading import Lock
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
from super_rag.retrieval.contracts.base import text_digest
from super_rag.retrieval.contracts.requirements import AnswerRequirement
from super_rag.retrieval.post_draft_verification import (
    SOURCE_LOCAL_DRAFT_ASSESSMENT_VERSION,
    ClosedDraftAtomicClaim,
    SourceLocalDraftClaimAssessmentProposal,
    close_source_local_draft_assessment,
    draft_requirements_digest,
    source_span_registry_digest,
)
from super_rag.retrieval.semantic_control import (
    SemanticGroundingCancelledError,
    SemanticGroundingControl,
)
from super_rag.retrieval.source_bound_spans import (
    SourceBoundEvidenceSpan,
    segment_source_text,
)

CODEX_POST_DRAFT_ASSESSOR_VERSION = "codex-post-draft-source-assessor.v1"


class _PinVerifier(Protocol):
    def verify_model(self, pin: ModelPin) -> Path: ...


class CodexCliPostDraftClaimAssessor:
    """Classify one claim using one exact source and no outside knowledge."""

    source_isolated_reentrant = True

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
            raise ValueError("post-draft assessment requires a Codex CLI pin")
        if timeout_seconds <= 0:
            raise ValueError("post-draft assessment timeout must be positive")
        if maximum_input_tokens < 1:
            raise ValueError("post-draft assessment input budget must be positive")
        if maximum_attempts not in {1, 2}:
            raise ValueError("post-draft assessment allows one or two bounded attempts")
        self.pin = pin
        self.timeout_seconds = timeout_seconds
        self.maximum_input_tokens = maximum_input_tokens
        self.maximum_attempts = maximum_attempts
        self.pin_verifier = pin_verifier or CodexCliGenerator(timeout_seconds=timeout_seconds)
        self.assessor_identity = (
            f"{CODEX_POST_DRAFT_ASSESSOR_VERSION}:{pin.model_id}:sha256:{pin.model_digest}"
        )
        self.call_count = 0
        self.attempt_count = 0
        self.completed_count = 0
        self.last_diagnostics: dict[str, object] = {}
        self._state_lock = Lock()

    def assess_source(
        self,
        *,
        claim: ClosedDraftAtomicClaim,
        assessment_text: str,
        requirements: tuple[AnswerRequirement, ...],
        evidence_id: str,
        source_text: str,
        spans: tuple[SourceBoundEvidenceSpan, ...],
        control: SemanticGroundingControl,
    ) -> SourceLocalDraftClaimAssessmentProposal:
        control.raise_if_stopped()
        canonical_spans = segment_source_text(evidence_id=evidence_id, source_text=source_text)
        if spans != canonical_spans:
            raise ValueError("post-draft assessor received a non-canonical source span registry")
        if not assessment_text or not assessment_text.strip():
            raise ValueError("post-draft assessor requires material claim text")
        requirement_ids = tuple(item.requirement_id for item in requirements)
        if len(requirement_ids) != len(set(requirement_ids)) or set(requirement_ids) != set(
            claim.requirement_ids
        ):
            raise ValueError("post-draft assessor requirements differ from the draft claim")
        binary = self.pin_verifier.verify_model(self.pin)
        prompt = codex_post_draft_claim_prompt(
            claim=claim,
            assessment_text=assessment_text,
            requirements=requirements,
            evidence_id=evidence_id,
            source_text=source_text,
            spans=spans,
        )
        reference_tokens = count_reference_tokens(prompt)
        if reference_tokens > self.maximum_input_tokens:
            raise ValueError("post-draft assessment input exceeds its fixed token budget")
        schema = _strict_output_schema(
            SourceLocalDraftClaimAssessmentProposal.model_json_schema()
        )
        with self._state_lock:
            self.call_count += 1
        call_started = time.perf_counter_ns()
        total_input_tokens = 0
        total_output_tokens = 0
        estimated_input_attempts = 0
        estimated_output_attempts = 0
        unaccounted_output_attempts = 0
        attempt_failures: list[dict[str, object]] = []
        diagnostics: dict[str, object] = {
            "assessor_version": CODEX_POST_DRAFT_ASSESSOR_VERSION,
            "model_id": self.pin.model_id,
            "claim_id": claim.claim_id,
            "claim_closure_digest": claim.closure_digest,
            "assessment_text_digest": text_digest(assessment_text),
            "requirements_digest": draft_requirements_digest(requirements),
            "evidence_id": evidence_id,
            "source_text_digest": text_digest(source_text),
            "span_registry_digest": source_span_registry_digest(spans),
            "input_tokens": 0,
            "output_tokens": 0,
            "token_accounting_status": "exact",
            "attempted_model_calls": 0,
            "completed_model_calls": 0,
            "maximum_attempts": self.maximum_attempts,
            "retry_count": 0,
            "attempt_failures": attempt_failures,
        }
        with self._state_lock:
            self.last_diagnostics = dict(diagnostics)

        def refresh_diagnostics() -> None:
            diagnostics.update(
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
                    "duration_ms": (time.perf_counter_ns() - call_started) / 1_000_000,
                    "attempt_failures": list(attempt_failures),
                }
            )
            with self._state_lock:
                self.last_diagnostics = dict(diagnostics)

        with tempfile.TemporaryDirectory(prefix="ragi-codex-post-draft-") as temporary:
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
                with self._state_lock:
                    self.attempt_count += 1
                total_input_tokens += reference_tokens
                estimated_input_attempts += 1
                diagnostics.update(
                    {
                        "attempted_model_calls": attempt,
                        "retry_count": attempt - 1,
                    }
                )
                refresh_diagnostics()
                try:
                    returncode, stdout, stderr = _run_bounded_process(
                        command,
                        cwd=root,
                        control=control,
                        maximum_timeout_seconds=self.timeout_seconds,
                    )
                except (TimeoutError, SemanticGroundingCancelledError) as exc:
                    kind = "timeout" if isinstance(exc, TimeoutError) else "cancelled"
                    unaccounted_output_attempts += 1
                    attempt_failures.append({"attempt": attempt, "failure_kind": kind})
                    refresh_diagnostics()
                    raise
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
                    refresh_diagnostics()
                    if attempt < self.maximum_attempts:
                        continue
                    raise CodexCliUnavailableError(
                        "Codex CLI post-draft assessment failed with "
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
                    refresh_diagnostics()
                    if attempt < self.maximum_attempts:
                        continue
                    raise RuntimeError(
                        "Codex post-draft assessor returned an invalid output envelope"
                    ) from exc
                raw_input_tokens = usage.get("input_tokens")
                raw_output_tokens = usage.get("output_tokens")
                exact_input = _usage_value_is_exact(raw_input_tokens)
                exact_output = _usage_value_is_exact(raw_output_tokens)
                total_input_tokens += _usage_integer(
                    raw_input_tokens,
                    fallback=reference_tokens,
                ) - reference_tokens
                total_output_tokens += _usage_integer(
                    raw_output_tokens,
                    fallback=count_reference_tokens(answer),
                )
                if exact_input:
                    estimated_input_attempts -= 1
                if not exact_output:
                    estimated_output_attempts += 1
                refresh_diagnostics()
                try:
                    output = SourceLocalDraftClaimAssessmentProposal.model_validate_json(
                        answer
                    )
                except ValueError as exc:
                    failure: dict[str, object] = {
                        "attempt": attempt,
                        "failure_kind": "invalid_assessment_schema",
                    }
                    if isinstance(exc, ValidationError):
                        failure["validation_errors"] = _safe_validation_errors(exc)
                    attempt_failures.append(failure)
                    refresh_diagnostics()
                    if attempt < self.maximum_attempts:
                        continue
                    raise RuntimeError(
                        "Codex post-draft assessor returned invalid structured output"
                    ) from exc
                if output.assessor_version != CODEX_POST_DRAFT_ASSESSOR_VERSION:
                    attempt_failures.append(
                        {"attempt": attempt, "failure_kind": "assessor_version_mismatch"}
                    )
                    refresh_diagnostics()
                    if attempt < self.maximum_attempts:
                        continue
                    raise RuntimeError(
                        "Codex post-draft assessor returned another assessor version"
                    )
                try:
                    close_source_local_draft_assessment(
                        claim=claim,
                        evidence_id=evidence_id,
                        source_text=source_text,
                        proposal=output,
                        requirements=requirements,
                        assessment_text=assessment_text,
                    )
                except ValueError as exc:
                    attempt_failures.append(
                        {
                            "attempt": attempt,
                            "failure_kind": "proposal_closure_failure",
                            "detail_digest": text_digest(str(exc)),
                        }
                    )
                    refresh_diagnostics()
                    if attempt < self.maximum_attempts:
                        continue
                    raise RuntimeError(
                        "Codex post-draft assessor returned a proposal that did not "
                        "close over its immutable inputs"
                    ) from exc
                try:
                    control.raise_if_stopped()
                except (TimeoutError, SemanticGroundingCancelledError) as exc:
                    attempt_failures.append(
                        {
                            "attempt": attempt,
                            "failure_kind": (
                                "timeout_after_closure"
                                if isinstance(exc, TimeoutError)
                                else "cancelled_after_closure"
                            ),
                            "detail_digest": text_digest(str(exc)),
                        }
                    )
                    refresh_diagnostics()
                    raise
                with self._state_lock:
                    self.completed_count += 1
                diagnostics["completed_model_calls"] = 1
                refresh_diagnostics()
                return output
        raise AssertionError("bounded post-draft assessment attempts were not exhausted")


def codex_post_draft_claim_prompt(
    *,
    claim: ClosedDraftAtomicClaim,
    assessment_text: str,
    requirements: tuple[AnswerRequirement, ...],
    evidence_id: str,
    source_text: str,
    spans: tuple[SourceBoundEvidenceSpan, ...],
) -> str:
    """Render a generic proof-only task over one claim and one source."""

    canonical_spans = segment_source_text(evidence_id=evidence_id, source_text=source_text)
    if spans != canonical_spans:
        raise ValueError("post-draft prompt requires the canonical source span registry")
    requirement_ids = tuple(item.requirement_id for item in requirements)
    if len(requirement_ids) != len(set(requirement_ids)) or set(requirement_ids) != set(
        claim.requirement_ids
    ):
        raise ValueError("post-draft prompt requirements differ from the draft claim")
    bindings = {
        "proposal_version": SOURCE_LOCAL_DRAFT_ASSESSMENT_VERSION,
        "claim_id": claim.claim_id,
        "claim_closure_digest": claim.closure_digest,
        "assessment_text_digest": text_digest(assessment_text),
        "requirements_digest": draft_requirements_digest(requirements),
        "evidence_id": evidence_id,
        "source_text_digest": text_digest(source_text),
        "span_registry_digest": source_span_registry_digest(spans),
        "assessor_version": CODEX_POST_DRAFT_ASSESSOR_VERSION,
    }
    return f"""Assess whether one draft claim is supported by one supplied source.

Use only the MATERIAL CLAIM and EXACT SOURCE SPANS below. Do not answer a user
question, decide whether an answer should be released, or use outside
knowledge. Copy every INPUT BINDING exactly. Return only the required JSON
assessment object. Reference only the allow-listed span_id values and never
invent, widen, or paraphrase a source span.

Use supported only when the source explicitly establishes the same material
entities, relation, scope, and qualifiers. Then relation_alignment,
entity_alignment, and scope_alignment must be exact; qualifier_support must be
complete or not_applicable; material_coverage must be complete; provide
supporting spans only. Mark a bound
requirement satisfied only when this claim and these same spans directly supply
the value or relation requested by that requirement. A relevant background
fact does not satisfy a requirement. A claim can therefore be factually
supported while satisfying zero bound requirements; in that case put every
bound requirement in unsatisfied_requirement_ids.

Use contradicted only when the source explicitly states the opposing relation
for the same entities, scope, and material qualifiers. Then relation_alignment
must be contradicted; entity_alignment and scope_alignment must be exact;
qualifier_support must be complete or not_applicable; provide contradicting
spans only. Do not call a merely different entity, scope, or qualifier a
contradiction.

Use conflicting only when this one source contains explicit proof in both
roles, with at least one span in each role. Use not_addressed when it does not
state the claim. Use unresolved only when genuine ambiguity prevents a reliable
classification. For not_addressed and unresolved, leave both span arrays empty.

Classify relation as exact, contradicted, different, or unresolved. Classify
entity as exact, different, or unresolved. Classify scope as exact, broader,
narrower, different, or unresolved. Classify qualifiers as complete,
material_missing, not_applicable, or unresolved. Classify material_coverage as
complete only when every factual assertion in the sentence is established by
the cited spans; use partial when one conjunct or clause is not established,
none when no material assertion is established, and unresolved when this
cannot be decided reliably. Confidence is between zero
and one. Reason codes may only be relation_not_stated, relation_differs,
entity_differs, scope_differs, material_qualifier_missing, source_conflicts, or
ambiguous_reference.

Classify every BOUND REQUIREMENT exactly once. Put directly answered
requirement IDs in satisfied_requirement_ids and every other bound requirement
ID in unsatisfied_requirement_ids. Only a supported verdict may satisfy a
requirement; all other verdicts must leave satisfied_requirement_ids empty.

INPUT BINDINGS
{json.dumps(bindings, sort_keys=True)}

MATERIAL CLAIM
{json.dumps(assessment_text)}

BOUND REQUIREMENTS
{json.dumps([item.model_dump(mode="json") for item in requirements], sort_keys=True)}

EXACT SOURCE SPANS
{json.dumps([item.model_dump(mode="json") for item in spans], sort_keys=True)}
"""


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


__all__ = [
    "CODEX_POST_DRAFT_ASSESSOR_VERSION",
    "CodexCliPostDraftClaimAssessor",
    "codex_post_draft_claim_prompt",
]
