"""Pinned Codex CLI proposer for source-bound joint evidence recovery."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, cast

from super_rag.benchmarking.execution import (
    CodexCliGenerator,
    CodexCliUnavailableError,
    ModelPin,
    count_reference_tokens,
)
from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.evidence_recovery import RetrievalQueryPlan
from super_rag.retrieval.semantic_evidence_planner import (
    EvidenceCandidateView,
    SemanticEvidencePlannerOutput,
)

CODEX_EVIDENCE_PLANNER_VERSION = "codex-joint-evidence-proposer.v3"


class _PinVerifier(Protocol):
    def verify_model(self, pin: ModelPin) -> Path: ...


class CodexCliEvidenceSetProposer:
    """Request one typed proposal; deterministic validators retain authority."""

    def __init__(
        self,
        pin: ModelPin,
        *,
        timeout_seconds: float = 600,
        maximum_input_tokens: int = 100_000,
        pin_verifier: _PinVerifier | None = None,
    ) -> None:
        if pin.provider != "codex-cli":
            raise ValueError("Codex evidence planning requires a Codex CLI model pin")
        self.pin = pin
        self.timeout_seconds = timeout_seconds
        self.maximum_input_tokens = maximum_input_tokens
        self.pin_verifier = pin_verifier or CodexCliGenerator(
            timeout_seconds=timeout_seconds
        )
        self.call_count = 0
        self.last_diagnostics: dict[str, object] = {}
        self.call_diagnostics: list[dict[str, object]] = []

    def propose(
        self,
        *,
        query: str,
        candidates: tuple[EvidenceCandidateView, ...],
    ) -> SemanticEvidencePlannerOutput:
        if not candidates:
            raise ValueError("Codex evidence planning requires retrieved candidates")
        prompt = codex_evidence_planner_prompt(query=query, candidates=candidates)
        return self._execute(
            query=query,
            candidates=candidates,
            prompt=prompt,
            planning_mode="decompose-and-select",
        )

    def propose_with_query_plan(
        self,
        *,
        query: str,
        query_plan: RetrievalQueryPlan,
        candidates: tuple[EvidenceCandidateView, ...],
    ) -> SemanticEvidencePlannerOutput:
        """Select from an expanded pool without allowing query-plan revision."""

        if not candidates:
            raise ValueError("Codex evidence planning requires retrieved candidates")
        if query_plan.query_digest != text_digest(query):
            raise ValueError("frozen retrieval query plan belongs to another query")
        prompt = codex_query_plan_bound_evidence_prompt(
            query=query,
            query_plan=query_plan,
            candidates=candidates,
        )
        return self._execute(
            query=query,
            candidates=candidates,
            prompt=prompt,
            planning_mode="frozen-plan-select",
        )

    def _execute(
        self,
        *,
        query: str,
        candidates: tuple[EvidenceCandidateView, ...],
        prompt: str,
        planning_mode: str,
    ) -> SemanticEvidencePlannerOutput:
        binary = self.pin_verifier.verify_model(self.pin)
        reference_tokens = count_reference_tokens(prompt)
        if reference_tokens > self.maximum_input_tokens:
            raise ValueError("Codex evidence-planner input exceeds its fixed token budget")
        schema = _strict_output_schema(SemanticEvidencePlannerOutput.model_json_schema())
        started = time.perf_counter_ns()
        with tempfile.TemporaryDirectory(prefix="ragi-codex-evidence-plan-") as temporary:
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
            try:
                completed = subprocess.run(
                    command,
                    cwd=root,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                )
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("Codex evidence planning timed out") from exc
            except OSError as exc:
                raise CodexCliUnavailableError(
                    "Codex CLI evidence planning could not execute"
                ) from exc
        if completed.returncode != 0:
            detail = _safe_cli_error(completed.stderr + "\n" + completed.stdout)
            raise CodexCliUnavailableError(
                "Codex CLI evidence planning failed with "
                f"exit code {completed.returncode}: {detail}"
            )
        answer, usage = _completed_agent_message(completed.stdout)
        try:
            output = SemanticEvidencePlannerOutput.model_validate_json(answer)
        except ValueError as exc:
            raise RuntimeError("Codex evidence planner returned invalid structured output") from exc
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
        self.call_count += 1
        self.last_diagnostics = {
            "planner_version": CODEX_EVIDENCE_PLANNER_VERSION,
            "planning_mode": planning_mode,
            "model_id": self.pin.model_id,
            "query_digest": text_digest(query),
            "candidate_pool_digest": canonical_digest(
                [item.model_dump(mode="json") for item in candidates]
            ),
            "input_tokens": _usage_integer(
                usage.get("input_tokens"), fallback=reference_tokens
            ),
            "output_tokens": _usage_integer(
                usage.get("output_tokens"), fallback=count_reference_tokens(answer)
            ),
            "duration_ms": elapsed_ms,
            "call_count": self.call_count,
        }
        self.call_diagnostics.append(dict(self.last_diagnostics))
        return output


def codex_evidence_planner_prompt(
    *, query: str, candidates: tuple[EvidenceCandidateView, ...]
) -> str:
    """Build a generic, benchmark-agnostic evidence-planning prompt."""

    sources = _render_sources(candidates)
    return f"""You are the semantic planning stage of a retrieval system.

Use only the question and the retrieved source passages below. Do not answer the
question. Do not use outside knowledge. Produce the required JSON object.

Identify the smallest set of material information requirements explicitly asked
by the question. Give them stable IDs such as requirement_1. Each optional
subquery must state missing information, cite one or more exact substrings from
the original question as query_anchors, and refer only to declared requirement
IDs. The original question is automatically retained as the primary retrieval
lane. For each material requirement, create a concise additional retrieval
subquery when a separate view can distinguish evidence for that requirement.
Use terminology present in the question or supplied sources, and do not merely
repeat the original question. Omit a subquery only when the original lane is
already the most specific retrieval expression for that requirement.

When the question asks for multiple items, main factors, challenges,
differences, comparisons, or a synthesis, create a separate requirement for
each distinct material answer facet that is actually supported by the supplied
sources. Multiple facet requirements may use the same exact plural or synthesis
phrase from the question as their query anchor. Do not collapse distinct facets
into one broad requirement, and do not invent a facet that the sources do not
support.

For candidate assessments, use only listed candidate IDs. Mark a candidate
direct only when it can establish the requirement on its own, partial when it
supplies a necessary premise but needs another passage, contradicts when it
provides contrary evidence, relevant_only when it is topically related without
establishing the requested relation, and none otherwise. You may omit none
assessments.
Assess every candidate that materially establishes a requirement, not only the
first or highest-ranked example.

Create a jointly_sufficient evidence set only when its members together
establish one or more requirements and no member does so alone. Prefer the
smallest group, never repeat a source, and never include more than eight
candidates. Use partial for an incomplete group, contradictory for a conflict,
and unresolved when the sources do not permit a decision. Do not invent facts,
requirements, source IDs, or evidence.

Set query_digest to {text_digest(query)} and proposer_version to
{CODEX_EVIDENCE_PLANNER_VERSION}.

QUESTION
{query}

RETRIEVED SOURCES
{sources}
"""


def codex_query_plan_bound_evidence_prompt(
    *,
    query: str,
    query_plan: RetrievalQueryPlan,
    candidates: tuple[EvidenceCandidateView, ...],
) -> str:
    """Build a source-bound selection prompt whose retrieval plan is immutable."""

    sources = _render_sources(candidates)
    frozen_requirements = json.dumps(list(query_plan.requirement_ids), sort_keys=True)
    frozen_subqueries = json.dumps(
        [
            {
                "subquery_id": lane.lane_id,
                "query": lane.query,
                "missing_information": lane.missing_information,
                "query_anchors": list(lane.query_anchors),
                "requirement_ids": list(lane.requirement_ids),
            }
            for lane in query_plan.lanes
            if not lane.original_query
        ],
        sort_keys=True,
    )
    return f"""You are the evidence-selection stage of a retrieval system.

Use only the question and retrieved source passages below. Do not answer the
question. Do not use outside knowledge. Produce the required JSON object.

The retrieval plan has already been validated and executed. Copy the frozen
requirement_ids and subqueries below exactly. You must not add, remove, rename,
or rewrite any requirement or subquery. Assess the expanded source pool against
that frozen plan.

For candidate assessments, use only listed candidate IDs. Mark a candidate
direct only when it can establish the requirement on its own, partial when it
supplies a necessary premise but needs another passage, contradicts when it
provides contrary evidence, relevant_only when it is topically related without
establishing the requested relation, and none otherwise. You may omit none
assessments. Assess every candidate that materially establishes a requirement.

Create a jointly_sufficient evidence set only when its members together
establish one or more requirements and no member does so alone. Prefer the
smallest group, never repeat a source, and never include more than eight
candidates. Use partial for an incomplete group, contradictory for a conflict,
and unresolved when the sources do not permit a decision.

Set query_digest to {text_digest(query)} and proposer_version to
{CODEX_EVIDENCE_PLANNER_VERSION}.

FROZEN REQUIREMENT IDS
{frozen_requirements}

FROZEN SUBQUERIES
{frozen_subqueries}

QUESTION
{query}

RETRIEVED SOURCES
{sources}
"""


def _render_sources(candidates: tuple[EvidenceCandidateView, ...]) -> str:
    return "\n\n".join(
        (
            f"SOURCE {item.candidate_id}\n"
            f"lexical_rank={item.lexical_rank}\n"
            f"content_digest={item.content_digest}\n"
            f"{item.source_text}"
        )
        for item in candidates
    )


def _completed_agent_message(stdout: str) -> tuple[str, Mapping[str, object]]:
    answer: str | None = None
    usage: Mapping[str, object] = {}
    try:
        for line in stdout.splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, Mapping):
                continue
            item = event.get("item")
            if (
                event.get("type") == "item.completed"
                and isinstance(item, Mapping)
                and item.get("type") == "agent_message"
                and isinstance(item.get("text"), str)
            ):
                answer = str(item["text"])
            if event.get("type") == "turn.completed" and isinstance(
                event.get("usage"), Mapping
            ):
                usage = cast(Mapping[str, object], event["usage"])
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise RuntimeError("Codex evidence-planner JSONL output was malformed") from exc
    if answer is None:
        raise RuntimeError("Codex CLI returned no evidence-planner message")
    return answer, usage


def _usage_integer(value: object, *, fallback: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return fallback
    return value


def _safe_cli_error(stderr: str) -> str:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    rendered = " | ".join(lines[-5:])
    return rendered[-2_000:] if rendered else "no stderr"


def _strict_output_schema(schema: dict[str, object]) -> dict[str, object]:
    """Make every structured-output property explicit, including empty arrays."""

    def visit(value: object) -> None:
        if isinstance(value, dict):
            # OpenAI strict structured outputs require every field explicitly and
            # reject JSON Schema defaults, including a default beside ``$ref``.
            value.pop("default", None)
            properties = value.get("properties")
            if isinstance(properties, dict):
                value["required"] = list(properties)
                value["additionalProperties"] = False
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    visit(schema)
    return schema


__all__ = [
    "CODEX_EVIDENCE_PLANNER_VERSION",
    "CodexCliEvidenceSetProposer",
    "codex_evidence_planner_prompt",
    "codex_query_plan_bound_evidence_prompt",
]
