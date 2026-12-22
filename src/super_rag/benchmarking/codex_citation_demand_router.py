"""Pinned Codex adapter for one query-only citation-demand proposal."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Protocol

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
from super_rag.retrieval.citation_demand_router import CitationDemandProposal
from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.semantic_control import SemanticGroundingControl

CODEX_CITATION_DEMAND_PROPOSER_VERSION = "codex-citation-demand-proposer.v1"


class _PinVerifier(Protocol):
    def verify_model(self, pin: ModelPin) -> Path: ...


class CodexCliCitationDemandProposer:
    """Make at most one typed call containing only the user's query."""

    def __init__(
        self,
        pin: ModelPin,
        *,
        timeout_seconds: float = 600,
        maximum_input_tokens: int = 20_000,
        pin_verifier: _PinVerifier | None = None,
    ) -> None:
        if pin.provider != "codex-cli":
            raise ValueError("citation demand routing requires a Codex CLI model pin")
        if timeout_seconds <= 0:
            raise ValueError("citation demand routing timeout must be positive")
        if maximum_input_tokens < 1:
            raise ValueError("citation demand routing token budget must be positive")
        self.pin = pin
        self.timeout_seconds = timeout_seconds
        self.maximum_input_tokens = maximum_input_tokens
        self.pin_verifier = pin_verifier or CodexCliGenerator(timeout_seconds=timeout_seconds)
        self.call_count = 0
        self.attempt_count = 0
        self.completed_count = 0
        self.last_diagnostics: dict[str, object] = {}

    def propose(
        self,
        *,
        user_query: str,
        control: SemanticGroundingControl,
    ) -> CitationDemandProposal:
        control.raise_if_stopped()
        binary = self.pin_verifier.verify_model(self.pin)
        prompt = citation_demand_prompt(user_query=user_query)
        reference_tokens = count_reference_tokens(prompt)
        if reference_tokens > self.maximum_input_tokens:
            raise ValueError("citation demand query exceeds its token budget")
        schema = _strict_output_schema(CitationDemandProposal.model_json_schema())
        with tempfile.TemporaryDirectory(prefix="ragi-citation-demand-") as temporary:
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
            started = time.perf_counter_ns()
            self.call_count += 1
            self.attempt_count += 1
            self.last_diagnostics = {
                "proposer_version": CODEX_CITATION_DEMAND_PROPOSER_VERSION,
                "model_id": self.pin.model_id,
                "query_digest": text_digest(user_query),
                "prompt_digest": text_digest(prompt),
                "input_tokens": reference_tokens,
                "output_tokens": 0,
                "duration_ms": 0.0,
                "call_count": self.call_count,
                "attempted_model_calls": 1,
                "completed_model_calls": 0,
                "cumulative_attempt_count": self.attempt_count,
                "cumulative_completed_count": self.completed_count,
            }
            try:
                returncode, stdout, stderr = _run_bounded_process(
                    command,
                    cwd=root,
                    control=control,
                    maximum_timeout_seconds=self.timeout_seconds,
                )
            finally:
                self.last_diagnostics["duration_ms"] = (
                    time.perf_counter_ns() - started
                ) / 1_000_000
        if returncode != 0:
            detail = _safe_cli_error(stderr + "\n" + stdout)
            raise CodexCliUnavailableError(
                "Codex CLI citation demand routing failed with "
                f"exit code {returncode}: {detail}"
            )
        answer, usage = _completed_agent_message(stdout)
        self.last_diagnostics.update(
            {
                "input_tokens": _usage_integer(
                    usage.get("input_tokens"), fallback=reference_tokens
                ),
                "output_tokens": _usage_integer(
                    usage.get("output_tokens"),
                    fallback=count_reference_tokens(answer),
                ),
            }
        )
        try:
            output = CitationDemandProposal.model_validate_json(answer)
        except ValueError as exc:
            raise RuntimeError("Codex citation demand routing returned invalid output") from exc
        if output.proposer_version != CODEX_CITATION_DEMAND_PROPOSER_VERSION:
            raise ValueError("Codex used an unexpected citation demand proposer version")
        self.completed_count += 1
        self.last_diagnostics["completed_model_calls"] = 1
        self.last_diagnostics["cumulative_completed_count"] = self.completed_count
        return output


def citation_demand_prompt(*, user_query: str) -> str:
    """Build the single-call prompt with no retrieved material."""

    digest = text_digest(user_query)
    return f"""Classify the visible-citation requirement of the request below.

Use only the request. Do not answer it and do not use outside knowledge.
Choose required when visible citations are requested or normally necessary for
the requested output. Choose not_required only when an exact substring explicitly
asks for an output without visible citations. When there is no such exact request,
choose required or unresolved. Uncertainty must never become not_required.

Every not_required decision must use explicit_user_format and copy the nonempty
exact substring into query_anchor. Otherwise use inferred_output_contract or
ambiguous and set query_anchor to null.

Set query_digest to {digest} and proposer_version to
{CODEX_CITATION_DEMAND_PROPOSER_VERSION}.

Return exactly one JSON object with this shape and no other keys:
{{
  "query_digest": "{digest}",
  "decision": "required | not_required | unresolved",
  "basis": "explicit_user_format | inferred_output_contract | ambiguous",
  "query_anchor": "exact request substring or null",
  "proposer_version": "{CODEX_CITATION_DEMAND_PROPOSER_VERSION}"
}}

REQUEST
{user_query}
"""


__all__ = [
    "CODEX_CITATION_DEMAND_PROPOSER_VERSION",
    "CodexCliCitationDemandProposer",
    "citation_demand_prompt",
]
