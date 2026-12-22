"""Pinned Codex CLI adapter for source-bound sufficiency assessment."""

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
from super_rag.retrieval.contracts import (
    ReasoningPlan,
    ReferencedFigureObservation,
    canonical_digest,
)
from super_rag.retrieval.sufficiency import (
    CoverageReport,
    EvidenceRequirement,
    SemanticSufficiencyProposal,
)

CODEX_SUFFICIENCY_ASSESSOR_VERSION = "codex-source-bound-sufficiency.v2"


class _PinVerifier(Protocol):
    def verify_model(self, pin: ModelPin) -> Path: ...


class CodexCliSufficiencyAssessor:
    """Judge relation support inside a closed admitted-evidence scope."""

    def __init__(
        self,
        pin: ModelPin,
        *,
        timeout_seconds: float = 600,
        maximum_input_tokens: int = 100_000,
        pin_verifier: _PinVerifier | None = None,
    ) -> None:
        if pin.provider != "codex-cli":
            raise ValueError("Codex sufficiency assessment requires a Codex CLI pin")
        self.pin = pin
        self.timeout_seconds = timeout_seconds
        self.maximum_input_tokens = maximum_input_tokens
        self.pin_verifier = pin_verifier or CodexCliGenerator(
            timeout_seconds=timeout_seconds
        )
        self.call_count = 0
        self.last_diagnostics: dict[str, object] = {}

    def assess(
        self,
        *,
        plan: ReasoningPlan,
        requirements: tuple[EvidenceRequirement, ...],
        coverage: CoverageReport,
        admitted_evidence_ids: tuple[str, ...],
        source_text_by_evidence_id: Mapping[str, str],
        source_document_id_by_evidence_id: Mapping[str, str] | None = None,
        supplemental_figure_evidence: tuple[ReferencedFigureObservation, ...] = (),
    ) -> SemanticSufficiencyProposal:
        if not requirements:
            raise ValueError("Codex sufficiency assessment requires a requirement")
        if not set(source_text_by_evidence_id) <= set(admitted_evidence_ids):
            raise ValueError("Codex sufficiency source text escapes admitted evidence")
        if source_document_id_by_evidence_id is not None and set(
            source_document_id_by_evidence_id
        ) != set(source_text_by_evidence_id):
            raise ValueError("Codex sufficiency document identities differ from source text")
        if any(
            item.request_id != coverage.request_id
            or item.generation_id != coverage.generation_id
            for item in supplemental_figure_evidence
        ):
            raise ValueError("Codex figure evidence belongs to another request or generation")
        binary = self.pin_verifier.verify_model(self.pin)
        prompt = codex_sufficiency_prompt(
            plan=plan,
            requirements=requirements,
            coverage=coverage,
            admitted_evidence_ids=admitted_evidence_ids,
            source_text_by_evidence_id=source_text_by_evidence_id,
            supplemental_figure_evidence=supplemental_figure_evidence,
        )
        reference_tokens = count_reference_tokens(prompt)
        if reference_tokens > self.maximum_input_tokens:
            raise ValueError("Codex sufficiency input exceeds its fixed token budget")
        schema = _strict_output_schema(SemanticSufficiencyProposal.model_json_schema())
        started = time.perf_counter_ns()
        with tempfile.TemporaryDirectory(prefix="ragi-codex-sufficiency-") as temporary:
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
                raise TimeoutError("Codex sufficiency assessment timed out") from exc
            except OSError as exc:
                raise CodexCliUnavailableError(
                    "Codex CLI sufficiency assessment could not execute"
                ) from exc
        if completed.returncode != 0:
            detail = _safe_cli_error(completed.stderr + "\n" + completed.stdout)
            raise CodexCliUnavailableError(
                "Codex CLI sufficiency assessment failed with "
                f"exit code {completed.returncode}: {detail}"
            )
        answer, usage = _completed_agent_message(completed.stdout)
        try:
            output = SemanticSufficiencyProposal.model_validate_json(answer)
        except ValueError as exc:
            raise RuntimeError(
                "Codex sufficiency assessor returned invalid structured output"
            ) from exc
        self.call_count += 1
        self.last_diagnostics = {
            "assessor_version": CODEX_SUFFICIENCY_ASSESSOR_VERSION,
            "model_id": self.pin.model_id,
            "plan_id": canonical_digest(plan.model_dump(mode="json")),
            "coverage_id": canonical_digest(coverage.model_dump(mode="json")),
            "evidence_scope": canonical_digest(sorted(admitted_evidence_ids)),
            "input_tokens": _usage_integer(
                usage.get("input_tokens"), fallback=reference_tokens
            ),
            "output_tokens": _usage_integer(
                usage.get("output_tokens"), fallback=count_reference_tokens(answer)
            ),
            "duration_ms": (time.perf_counter_ns() - started) / 1_000_000,
            "call_count": self.call_count,
        }
        return output


def codex_sufficiency_prompt(
    *,
    plan: ReasoningPlan,
    requirements: tuple[EvidenceRequirement, ...],
    coverage: CoverageReport,
    admitted_evidence_ids: tuple[str, ...],
    source_text_by_evidence_id: Mapping[str, str],
    supplemental_figure_evidence: tuple[ReferencedFigureObservation, ...] = (),
) -> str:
    """Render only the question, declared requirements and admitted sources."""

    questions = "\n".join(
        f"- {hop.hop_id}: {hop.question}" for hop in plan.hops
    )
    if set(source_text_by_evidence_id) & {
        item.evidence_id for item in supplemental_figure_evidence
    }:
        raise ValueError("figure evidence cannot be passed as native source text")
    figure_ids = [item.evidence_id for item in supplemental_figure_evidence]
    if len(figure_ids) != len(set(figure_ids)):
        raise ValueError("Codex figure evidence IDs contain duplicates")
    if not set(figure_ids) <= set(admitted_evidence_ids):
        raise ValueError("Codex figure evidence escapes admitted evidence")
    sources = "\n\n".join(
        f"SOURCE {evidence_id}\n{source_text_by_evidence_id.get(evidence_id, '[no text]')}"
        for evidence_id in admitted_evidence_ids
        if evidence_id in source_text_by_evidence_id
    )
    visual_evidence = "\n\n".join(
        f"VISUAL EVIDENCE {item.evidence_id} (document {item.document_id})\n"
        f"{item.rendered_observation_text}"
        for item in sorted(supplemental_figure_evidence, key=lambda item: item.evidence_id)
    )
    return f"""You are the answerability stage of a retrieval-augmented system.

Use only the question, declared requirements, coverage record and admitted
native source passages and typed visual evidence below. Do not answer the question. Do not use outside
knowledge. Return only the required JSON object.

Visual evidence is displayed in a separate block and is not native PDF text.
Do not quote it as if it were extracted wording from the source document.

Set status to sufficient only when the admitted sources establish every
material relation requested by every requirement. Topical overlap, a shared
entity, a plausible inference, or an answer found in your own knowledge is not
enough. Set partial when at least one requested requirement is established but
another is not. Set insufficient when the sources do not establish the
requested answer. Set conflicting when admitted sources make materially
incompatible claims within the requested scope. Set unknown when ambiguity in
scope or reasoning prevents a reliable decision.

Set disposition to answer only with sufficient. Set it to qualified_answer
only with partial, and only when the sources establish the core value requested
by the question but a separable qualifier, precision level, side premise, or
peripheral conflict must be stated as a limitation or correction. A qualified
answer must not guess the unsupported part. Set disposition to abstain for
insufficient, conflicting, unknown, and any partial case where releasing the
supported portion would be misleading. This distinction is generic: do not
assume a query premise is true merely because it appears in the question.

Use only declared requirement, evidence and document IDs. Refer to the exact
source IDs that determine the decision. Classify the dominant issue as none,
retrieval_absence, conflicting_evidence, stale_evidence, ambiguous_scope,
reasoning_uncertainty, or evidence_below_floor. The deterministic runtime may
reject any attempted scope widening or upgrade of a hard evidence floor.

QUESTIONS AND PLANNED HOPS
{questions}

REQUIREMENTS
{json.dumps([item.model_dump(mode='json') for item in requirements], sort_keys=True)}

COVERAGE
{coverage.model_dump_json()}

ADMITTED SOURCES
{sources}

VISUAL EVIDENCE (NOT NATIVE PDF TEXT)
{visual_evidence}
"""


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
        raise RuntimeError("Codex sufficiency JSONL output was malformed") from exc
    if answer is None:
        raise RuntimeError("Codex CLI returned no sufficiency message")
    return answer, usage


def _strict_output_schema(schema: dict[str, object]) -> dict[str, object]:
    def visit(value: object) -> None:
        if isinstance(value, dict):
            # Structured-output schemas reject a default alongside a $ref.
            # The runtime proposal model may keep Python defaults, but every
            # field is required at the model boundary below.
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


def _usage_integer(value: object, *, fallback: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return fallback
    return value


def _safe_cli_error(stderr: str) -> str:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    rendered = " | ".join(lines[-5:])
    return rendered[-2_000:] if rendered else "no stderr"


__all__ = [
    "CODEX_SUFFICIENCY_ASSESSOR_VERSION",
    "CodexCliSufficiencyAssessor",
    "codex_sufficiency_prompt",
]
