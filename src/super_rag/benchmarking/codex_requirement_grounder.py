"""Pinned Codex CLI proposer for source-bound requirement grounding."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Protocol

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
from super_rag.retrieval.contracts import VerifiedClaimGraph, canonical_digest, text_digest
from super_rag.retrieval.semantic_control import (
    SemanticGroundingCancelledError,
    SemanticGroundingControl,
)
from super_rag.retrieval.semantic_requirement_grounder import (
    SemanticRequirementGrounderOutput,
    SupportingEvidencePolicy,
    semantic_requirement_grounding_prompt,
)

CODEX_REQUIREMENT_GROUNDER_VERSION = "codex-requirement-grounder.v1"
CODEX_ALL_DIRECT_SUPPORT_GROUNDER_VERSION = (
    "codex-requirement-grounder-all-direct-support.v1"
)
CODEX_CONSERVATIVE_TRIAGE_GROUNDER_VERSION = (
    "codex-requirement-grounder-conservative-source-triage.v1"
)


class _PinVerifier(Protocol):
    def verify_model(self, pin: ModelPin) -> Path: ...


class _ProposalSourceClosureError(ValueError):
    """A typed, content-free model-proposal closure failure."""

    def __init__(self, message: str, *, diagnostics: dict[str, object]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


class CodexCliRequirementProposer:
    """Obtain one structured proposal; local code resolves every source identity."""

    def __init__(
        self,
        pin: ModelPin,
        *,
        timeout_seconds: float = 600,
        maximum_input_tokens: int = 100_000,
        pin_verifier: _PinVerifier | None = None,
        maximum_attempts: int = 2,
        supporting_evidence_policy: SupportingEvidencePolicy = (
            SupportingEvidencePolicy.minimum_complete
        ),
    ) -> None:
        if pin.provider != "codex-cli":
            raise ValueError("Codex requirement grounding requires a Codex CLI model pin")
        if maximum_attempts < 1 or maximum_attempts > 3:
            raise ValueError("Codex requirement grounding attempts must be between one and three")
        self.pin = pin
        self.timeout_seconds = timeout_seconds
        self.maximum_input_tokens = maximum_input_tokens
        self.pin_verifier = pin_verifier or CodexCliGenerator(timeout_seconds=timeout_seconds)
        self.maximum_attempts = maximum_attempts
        self.supporting_evidence_policy = supporting_evidence_policy
        self.proposer_version = (
            CODEX_ALL_DIRECT_SUPPORT_GROUNDER_VERSION
            if supporting_evidence_policy == SupportingEvidencePolicy.all_direct_sources
            else (
                CODEX_CONSERVATIVE_TRIAGE_GROUNDER_VERSION
                if supporting_evidence_policy
                == SupportingEvidencePolicy.conservative_source_triage
                else CODEX_REQUIREMENT_GROUNDER_VERSION
            )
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
        control.raise_if_stopped()
        binary = self.pin_verifier.verify_model(self.pin)
        prompt = codex_requirement_grounder_prompt(
            user_query=user_query,
            graph=graph,
            evidence=evidence,
            supporting_evidence_policy=self.supporting_evidence_policy,
        )
        reference_tokens = count_reference_tokens(prompt)
        if reference_tokens > self.maximum_input_tokens:
            raise ValueError("Codex requirement-grounder input exceeds its token budget")
        schema = _strict_output_schema(
            SemanticRequirementGrounderOutput.model_json_schema()
        )
        started = time.perf_counter_ns()
        total_input_tokens = 0
        total_output_tokens = 0
        estimated_input_attempts = 0
        estimated_output_attempts = 0
        unaccounted_output_attempts = 0
        attempt_failures: list[dict[str, object]] = []
        diagnostics: dict[str, object] = {
            "proposer_version": self.proposer_version,
            "supporting_evidence_policy": self.supporting_evidence_policy.value,
            "model_id": self.pin.model_id,
            "query_digest": text_digest(user_query),
            "evidence_digest": canonical_digest(
                [item.model_dump(mode="json") for item in evidence]
            ),
            "graph_digest": canonical_digest(graph.model_dump(mode="json")),
            "attempted_model_calls": 0,
            "completed_model_calls": 0,
            "maximum_attempts": self.maximum_attempts,
            "retry_count": 0,
            "attempt_failures": attempt_failures,
        }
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
                    "duration_ms": (time.perf_counter_ns() - started) / 1_000_000,
                    "call_count": self.call_count,
                    "attempt_failures": list(attempt_failures),
                }
            )
            self.last_diagnostics = dict(diagnostics)

        with tempfile.TemporaryDirectory(prefix="ragi-codex-requirement-grounder-") as temporary:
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
                self.call_count += 1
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
                    control.raise_if_stopped()
                except (SemanticGroundingCancelledError, TimeoutError) as exc:
                    unaccounted_output_attempts += 1
                    attempt_failures.append(
                        {
                            "attempt": attempt,
                            "failure_code": (
                                "cancelled"
                                if isinstance(exc, SemanticGroundingCancelledError)
                                else "timeout"
                            ),
                            "detail_digest": text_digest(str(exc)),
                        }
                    )
                    refresh_diagnostics()
                    raise
                if returncode != 0:
                    detail = _safe_cli_error(stderr + "\n" + stdout)
                    unaccounted_output_attempts += 1
                    attempt_failures.append(
                        {
                            "attempt": attempt,
                            "failure_code": "cli_nonzero_exit",
                            "returncode": returncode,
                            "detail_digest": text_digest(detail),
                        }
                    )
                    refresh_diagnostics()
                    if attempt < self.maximum_attempts:
                        continue
                    raise CodexCliUnavailableError(
                        "Codex CLI requirement grounding failed with "
                        f"exit code {returncode}: {detail}"
                    )
                completed_envelope = False
                try:
                    answer, usage = _completed_agent_message(stdout)
                    completed_envelope = True
                    input_value = usage.get("input_tokens")
                    if _usage_value_is_exact(input_value):
                        total_input_tokens += (
                            _usage_integer(input_value, fallback=reference_tokens)
                            - reference_tokens
                        )
                        estimated_input_attempts -= 1
                    output_value = usage.get("output_tokens")
                    if _usage_value_is_exact(output_value):
                        total_output_tokens += _usage_integer(output_value, fallback=0)
                    else:
                        total_output_tokens += count_reference_tokens(answer)
                        estimated_output_attempts += 1
                    try:
                        output = SemanticRequirementGrounderOutput.model_validate_json(answer)
                    except ValueError as exc:
                        raise RuntimeError(
                            "Codex requirement grounder returned invalid structured output"
                        ) from exc
                    if output.proposer_version != self.proposer_version:
                        raise ValueError(
                            "Codex requirement grounding used an unexpected proposer version"
                        )
                    _validate_proposal_source_closure(output=output, evidence=evidence)
                except (RuntimeError, ValueError) as exc:
                    if not completed_envelope:
                        unaccounted_output_attempts += 1
                    failure: dict[str, object] = {
                        "attempt": attempt,
                        "failure_code": "invalid_structured_proposal",
                        "detail_digest": text_digest(str(exc)),
                    }
                    if isinstance(exc, _ProposalSourceClosureError):
                        failure.update(exc.diagnostics)
                    attempt_failures.append(failure)
                    refresh_diagnostics()
                    if attempt < self.maximum_attempts:
                        continue
                    raise
                try:
                    control.raise_if_stopped()
                except (SemanticGroundingCancelledError, TimeoutError) as exc:
                    attempt_failures.append(
                        {
                            "attempt": attempt,
                            "failure_code": (
                                "cancelled_after_parse"
                                if isinstance(exc, SemanticGroundingCancelledError)
                                else "timeout_after_parse"
                            ),
                            "detail_digest": text_digest(str(exc)),
                        }
                    )
                    refresh_diagnostics()
                    raise
                diagnostics.update(
                    {
                        "completed_model_calls": 1,
                    }
                )
                refresh_diagnostics()
                return output
        raise AssertionError("bounded requirement-grounder attempts did not terminate")


def _validate_proposal_source_closure(
    *,
    output: SemanticRequirementGrounderOutput,
    evidence: tuple[ClaimEvidence, ...],
) -> None:
    """Require every echoed quote to identify one exact selected-source span."""

    for ordinal, proposed_span in enumerate(output.spans):
        if proposed_span.evidence_index >= len(evidence):
            raise _ProposalSourceClosureError(
                "semantic source span references unselected evidence",
                diagnostics={
                    "failure_code": "evidence_index_out_of_range",
                    "span_ordinal": ordinal,
                    "evidence_index": proposed_span.evidence_index,
                    "evidence_count": len(evidence),
                    "quote_digest": text_digest(proposed_span.exact_quote),
                    "quote_length": len(proposed_span.exact_quote),
                },
            )
        source_text = evidence[proposed_span.evidence_index].source_text
        first = source_text.find(proposed_span.exact_quote)
        occurrence_count = 0
        cursor = 0
        while True:
            match = source_text.find(proposed_span.exact_quote, cursor)
            if match < 0:
                break
            occurrence_count += 1
            cursor = match + 1
        diagnostics = {
            "span_ordinal": ordinal,
            "evidence_index": proposed_span.evidence_index,
            "quote_digest": text_digest(proposed_span.exact_quote),
            "quote_length": len(proposed_span.exact_quote),
            "exact_occurrence_count": occurrence_count,
        }
        if first < 0:
            raise _ProposalSourceClosureError(
                "semantic exact quote is absent from its selected source",
                diagnostics={**diagnostics, "failure_code": "exact_quote_absent"},
            )
        if occurrence_count != 1:
            raise _ProposalSourceClosureError(
                "semantic exact quote is ambiguous within its selected source",
                diagnostics={**diagnostics, "failure_code": "exact_quote_ambiguous"},
            )


def _usage_value_is_exact(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _run_bounded_process(
    command: list[str],
    *,
    cwd: Path,
    control: SemanticGroundingControl,
    maximum_timeout_seconds: float,
) -> tuple[int, str, str]:
    """Run Codex with file-backed pipes so cancellation cannot deadlock on output."""

    stdout_path = cwd / "codex.stdout"
    stderr_path = cwd / "codex.stderr"
    deadline_ns = min(
        control.deadline_ns,
        time.monotonic_ns() + int(maximum_timeout_seconds * 1_000_000_000),
    )
    try:
        with stdout_path.open("w", encoding="utf-8") as stdout_stream, stderr_path.open(
            "w", encoding="utf-8"
        ) as stderr_stream:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                stdout=stdout_stream,
                stderr=stderr_stream,
                text=True,
            )
            while process.poll() is None:
                if control.cancel_requested():
                    _terminate_process(process)
                    raise SemanticGroundingCancelledError(
                        "Codex requirement grounding was cancelled"
                    )
                if time.monotonic_ns() >= deadline_ns:
                    _terminate_process(process)
                    raise TimeoutError("Codex requirement grounding timed out")
                time.sleep(min(0.05, max(0.001, control.remaining_seconds())))
            returncode = process.returncode
    except (SemanticGroundingCancelledError, TimeoutError):
        raise
    except OSError as exc:
        raise CodexCliUnavailableError(
            "Codex CLI requirement grounding could not execute"
        ) from exc
    return (
        returncode,
        stdout_path.read_text(encoding="utf-8"),
        stderr_path.read_text(encoding="utf-8"),
    )


def _terminate_process(process: subprocess.Popen[str]) -> None:
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def codex_requirement_grounder_prompt(
    *,
    user_query: str,
    graph: VerifiedClaimGraph,
    evidence: tuple[ClaimEvidence, ...],
    supporting_evidence_policy: SupportingEvidencePolicy = (
        SupportingEvidencePolicy.minimum_complete
    ),
) -> str:
    """Build a benchmark-neutral prompt that can only point into selected sources."""

    proposer_version = (
        CODEX_ALL_DIRECT_SUPPORT_GROUNDER_VERSION
        if supporting_evidence_policy == SupportingEvidencePolicy.all_direct_sources
        else (
            CODEX_CONSERVATIVE_TRIAGE_GROUNDER_VERSION
            if supporting_evidence_policy
            == SupportingEvidencePolicy.conservative_source_triage
            else CODEX_REQUIREMENT_GROUNDER_VERSION
        )
    )
    return semantic_requirement_grounding_prompt(
        user_query=user_query,
        graph=graph,
        evidence=evidence,
        proposer_version=proposer_version,
        supporting_evidence_policy=supporting_evidence_policy,
    )


__all__ = [
    "CODEX_ALL_DIRECT_SUPPORT_GROUNDER_VERSION",
    "CODEX_CONSERVATIVE_TRIAGE_GROUNDER_VERSION",
    "CODEX_REQUIREMENT_GROUNDER_VERSION",
    "CodexCliRequirementProposer",
    "codex_requirement_grounder_prompt",
]
