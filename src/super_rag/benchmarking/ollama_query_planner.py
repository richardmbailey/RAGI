"""Pinned local-Ollama proposer for query-only requirement planning."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from super_rag.benchmarking.execution import (
    LocalModelInputError,
    LocalModelUnavailableError,
    ModelPin,
    OllamaGenerator,
    count_reference_tokens,
)
from super_rag.retrieval.contracts import (
    CitationDecision,
    RequirementKind,
    RequirementOrigin,
    RequirementTaskRole,
    text_digest,
)
from super_rag.retrieval.query_planning import (
    QueryClassification,
    QueryEffortClass,
    QueryPlanningProposal,
    QueryRequirementMetadataProposal,
    QueryScopeStatus,
    QueryTaskType,
    StructureDiscoveryRecord,
)
from super_rag.retrieval.requirement_planning import (
    RequirementProposalItem,
    SemanticRequirementProposal,
)

OLLAMA_QUERY_PLANNER_VERSION = "ollama-query-requirement-planner.v1"


class OllamaQueryPlannerStructuredFormatUnsupportedError(LocalModelInputError):
    """The local Ollama build could not compile the planner JSON grammar."""


class _CompactModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _CompactRequirement(_CompactModel):
    query_anchor: str = Field(min_length=1, max_length=2_000)
    requested_value: str = Field(min_length=1, max_length=2_000)
    slot: int = Field(ge=1, le=6)
    origin: RequirementOrigin
    task_role: RequirementTaskRole
    dependency_slots: tuple[int, ...] = Field(default_factory=tuple, max_length=5)
    discovery_record_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=12)
    expected_contribution: str = Field(min_length=1, max_length=2_000)
    completion_criterion: str = Field(min_length=1, max_length=2_000)


class _CompactPlanningOutput(_CompactModel):
    task_type: QueryTaskType
    scope_status: QueryScopeStatus
    expected_answer_shape: str = Field(min_length=1, max_length=4_000)
    structure_discovery_permitted: bool
    clarification_recommended: bool
    effort_class: QueryEffortClass
    requirements: tuple[_CompactRequirement, ...] = Field(min_length=1, max_length=6)


class OllamaQueryPlanningProposer:
    """Use a pinned local model without giving it evidence or answer text."""

    def __init__(
        self,
        pin: ModelPin,
        *,
        timeout_seconds: float = 60,
        maximum_input_tokens: int = 16_000,
        context_tokens: int = 16_384,
        maximum_output_tokens: int = 2_048,
        seed: int = 17,
        pin_verifier: OllamaGenerator | None = None,
    ) -> None:
        if pin.provider != "ollama":
            raise ValueError("Ollama query planning requires a local Ollama pin")
        if timeout_seconds <= 0 or context_tokens < 1_000 or maximum_output_tokens < 1:
            raise ValueError("Ollama query-planning budgets must be positive")
        self.pin = pin
        self.timeout_seconds = timeout_seconds
        self.maximum_input_tokens = maximum_input_tokens
        self.context_tokens = context_tokens
        self.maximum_output_tokens = maximum_output_tokens
        self.seed = seed
        self.pin_verifier = pin_verifier or OllamaGenerator(timeout_seconds=timeout_seconds)
        self.call_count = 0
        self.attempt_count = 0
        self.last_diagnostics: dict[str, object] = {}

    def propose(
        self,
        *,
        user_query: str,
        structure_records: tuple[StructureDiscoveryRecord, ...],
        proposal_round: int,
    ) -> QueryPlanningProposal:
        if proposal_round not in {1, 2}:
            raise ValueError("query planning permits at most two proposal rounds")
        if proposal_round == 1 and structure_records:
            raise ValueError("the initial query-only proposal cannot receive structure records")
        if proposal_round == 2 and not structure_records:
            raise ValueError("the second proposal requires authenticated structure records")
        if len(structure_records) > 12:
            raise ValueError("query planning received too many structure records")
        self.pin_verifier.verify_model(self.pin)
        prompt = _planning_prompt(
            user_query=user_query,
            structure_records=structure_records,
            proposal_round=proposal_round,
        )
        reference_tokens = count_reference_tokens(prompt)
        if reference_tokens > min(self.maximum_input_tokens, self.context_tokens):
            raise LocalModelInputError("query-planner input exceeds its fixed token budget")
        self.attempt_count += 1
        started = time.perf_counter_ns()
        schema = _compact_query_planning_schema()
        request_payload = {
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
                "num_predict": self.maximum_output_tokens,
                "num_ctx": self.context_tokens,
            },
        }
        format_mode = "json_schema"
        try:
            payload = self._request(
                self.pin.endpoint + "/api/generate",
                request_payload,
            )
        except OllamaQueryPlannerStructuredFormatUnsupportedError:
            format_mode = "json_object"
            payload = self._request(
                self.pin.endpoint + "/api/generate",
                {
                    **request_payload,
                    "prompt": (
                        prompt
                        + "\nJSON SCHEMA\n"
                        + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
                    ),
                    "format": "json",
                },
            )
        response = payload.get("response")
        if not isinstance(response, str):
            raise RuntimeError("Ollama query-planner response lacks generated JSON")
        try:
            compact = _CompactPlanningOutput.model_validate_json(response)
        except ValidationError as exc:
            raise LocalModelInputError("Ollama query-planner returned invalid output") from exc
        proposal = _close_compact_output(
            user_query=user_query,
            output=compact,
            structure_records=structure_records,
            proposal_round=proposal_round,
        )
        self.call_count += 1
        self.last_diagnostics = {
            "planner_version": OLLAMA_QUERY_PLANNER_VERSION,
            "proposal_round": proposal_round,
            "input_tokens": int(payload.get("prompt_eval_count", reference_tokens)),
            "output_tokens": int(payload.get("eval_count", count_reference_tokens(response))),
            "duration_ms": (time.perf_counter_ns() - started) / 1_000_000,
            "structure_record_count": len(structure_records),
            "format_mode": format_mode,
        }
        return proposal

    def _request(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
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
                    raise OllamaQueryPlannerStructuredFormatUnsupportedError(
                        "Ollama could not compile the query-planner grammar"
                    ) from exc
                raise LocalModelInputError(
                    f"Ollama query planning rejected the input: {message}"
                ) from exc
            raise LocalModelUnavailableError(
                f"local Ollama service returned HTTP {exc.code}"
            ) from exc
        except OSError as exc:
            raise LocalModelUnavailableError("local Ollama service is unavailable") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("Ollama query-planner response must be a JSON object")
        return parsed


def _planning_prompt(
    *,
    user_query: str,
    structure_records: tuple[StructureDiscoveryRecord, ...],
    proposal_round: int,
) -> str:
    structure_payload = [item.model_dump(mode="json") for item in structure_records]
    return f"""You plan retrieval requirements for a local document RAG system.
Return only one JSON object matching the supplied schema. Do not answer the question.
Do not add facts, entities, constraints, aliases, or terminology that are absent from
the exact user query or the authenticated structure records below.

Classify the request as fact, definition, explanation, comparison, list, calculation,
broad_overview, or multi_hop. Mark materially ambiguous requests for clarification.
Scope status describes whether the wording identifies the information being requested;
it does not predict whether the corpus contains the answer. Use clear for a specific,
well-formed request even when the answer is unknown. Use materially_ambiguous only
when an unresolved pronoun, missing referent, or multiple materially different scopes
prevent one safe retrieval plan. Use unsupported only for input that is not a document
question and set clarification_recommended for that case.
Keep simple questions to one requirement. Use at most six requirements. Each
requirement must describe one independently assessable information need. Split
distinct assertions, comparison axes, actors, time periods, and requested outputs.
Keep qualifiers that determine one assertion with that assertion.

proposal_round: {proposal_round}
user_query: {json.dumps(user_query, ensure_ascii=False)}
authenticated_structure_records: {json.dumps(structure_payload, ensure_ascii=False)}

For explicit or inferred requirements, copy query_anchor and requested_value as exact,
contiguous substrings of the user query. Do not use ellipses or paraphrases. For
structure_discovered requirements, use the whole user query as query_anchor and copy
requested_value exactly from one supplied structure label. Structure records only
justify search categories and are not answer evidence. Use only supplied record IDs.
Dependencies refer to requirement slots and must be acyclic.
"""


def _close_compact_output(
    *,
    user_query: str,
    output: _CompactPlanningOutput,
    structure_records: tuple[StructureDiscoveryRecord, ...],
    proposal_round: int,
) -> QueryPlanningProposal:
    output = _normalize_compact_output(
        user_query=user_query,
        output=output,
        structure_records=structure_records,
        proposal_round=proposal_round,
    )
    query_digest = text_digest(user_query)
    effort_class = output.effort_class
    if len(output.requirements) > 1 and effort_class == QueryEffortClass.simple:
        effort_class = QueryEffortClass.standard
    classification = QueryClassification(
        query_digest=query_digest,
        task_type=output.task_type,
        scope_status=output.scope_status,
        expected_answer_shape=output.expected_answer_shape,
        structure_discovery_permitted=output.structure_discovery_permitted,
        clarification_recommended=output.clarification_recommended,
        effort_class=effort_class,
        max_requirements=len(output.requirements),
        classifier_version=OLLAMA_QUERY_PLANNER_VERSION,
    )
    requirement_items = []
    metadata = []
    for item in output.requirements:
        kind = (
            RequirementKind.comparison_axis
            if item.task_role == RequirementTaskRole.comparison
            else RequirementKind.requested_item
        )
        requirement_items.append(
            RequirementProposalItem(
                kind=kind,
                query_anchor=item.query_anchor,
                requested_value=item.requested_value,
                comparison_axis=(
                    item.requested_value if kind == RequirementKind.comparison_axis else None
                ),
                slot=item.slot,
                citation_decision=CitationDecision.required,
            )
        )
        metadata.append(
            QueryRequirementMetadataProposal(
                slot=item.slot,
                origin=item.origin,
                task_role=item.task_role,
                expected_contribution=item.expected_contribution,
                dependency_slots=item.dependency_slots,
                discovery_record_ids=item.discovery_record_ids,
                completion_criterion=item.completion_criterion,
            )
        )
    return QueryPlanningProposal(
        classification=classification,
        requirement_proposal=SemanticRequirementProposal(
            query_digest=query_digest,
            answer_shape=output.expected_answer_shape,
            requirements=tuple(requirement_items),
            proposer_version=OLLAMA_QUERY_PLANNER_VERSION,
        ),
        proposal_round=proposal_round,
        structure_record_ids=tuple(item.record_id for item in structure_records),
        proposer_version=OLLAMA_QUERY_PLANNER_VERSION,
        requirement_metadata=tuple(metadata),
    )


_UNRESOLVED_REFERENCE = re.compile(
    r"^\s*(?:tell\s+me\s+)?(?:how|why|what)\s+"
    r"(?:(?:does|did|can|will)\s+)?(?:it|this|that|they|them)\b",
    flags=re.IGNORECASE,
)
_BROAD_ANALYSIS_REQUEST = re.compile(
    r"^\s*(?:how\s+can|what\s+(?:methods|ways)\s+(?:can|could))\s+"
    r"(?P<subject>.+?)\s+(?:be\s+)?(?:analysed|analyzed|modelled|modeled|"
    r"studied|evaluated|assessed|investigated)\b",
    flags=re.IGNORECASE,
)
_BROAD_APPROACH_REQUEST = re.compile(
    r"^\s*what\s+(?:are\s+)?(?:the\s+)?(?:main\s+)?(?:approaches|methods|ways)\s+"
    r"(?:for|to)\s+(?:analysing|analyzing|modelling|modeling|studying|evaluating|"
    r"assessing|investigating)\s+(?P<subject>.+?)[?.!]*\s*$",
    flags=re.IGNORECASE,
)
_INDEPENDENT_CLAUSE_BOUNDARY = re.compile(
    r"\s*(?:,|;)\s*(?:and\s+)?(?=(?:what|who|how|why|where|when|which)\b)",
    flags=re.IGNORECASE,
)
_AND_QUESTION_BOUNDARY = re.compile(
    r"\s+and\s+(?=(?:what|who|how|why|where|when|which)\b)",
    flags=re.IGNORECASE,
)
_THEN_REQUEST_BOUNDARY = re.compile(
    r"\s*(?:,|;)\s*then\s+(?=(?:identify|explain|describe|state|list|compare)\b)",
    flags=re.IGNORECASE,
)


def _normalize_compact_output(
    *,
    user_query: str,
    output: _CompactPlanningOutput,
    structure_records: tuple[StructureDiscoveryRecord, ...],
    proposal_round: int,
) -> _CompactPlanningOutput:
    """Apply query-only safety controls to a fallible semantic proposal.

    The model decides semantic intent, while these controls preserve explicit request
    clauses and authenticated headings. They never introduce corpus facts or answer
    content.
    """

    material = " ".join(user_query.split()).strip()
    if _UNRESOLVED_REFERENCE.search(material):
        return output.model_copy(
            update={
                "scope_status": QueryScopeStatus.materially_ambiguous,
                "clarification_recommended": True,
                "structure_discovery_permitted": False,
                "effort_class": QueryEffortClass.simple,
                "requirements": (_safe_requirement(output.requirements[0], material),),
            }
        )
    broad_match = _BROAD_ANALYSIS_REQUEST.search(material) or _BROAD_APPROACH_REQUEST.search(
        material
    )
    if broad_match is not None and broad_match.group("subject").casefold() not in {
        "it",
        "this",
        "that",
        "they",
        "them",
    }:
        if proposal_round == 1:
            return output.model_copy(
                update={
                    "scope_status": QueryScopeStatus.broad_but_answerable,
                    "clarification_recommended": False,
                    "structure_discovery_permitted": True,
                    "effort_class": QueryEffortClass.complex,
                    "requirements": (_safe_requirement(output.requirements[0], material),),
                }
            )
        if structure_records:
            return output.model_copy(
                update={
                    "scope_status": QueryScopeStatus.broad_but_answerable,
                    "clarification_recommended": False,
                    "structure_discovery_permitted": True,
                    "effort_class": QueryEffortClass.complex,
                    "requirements": tuple(
                        _structure_requirement(record, query=material, slot=slot)
                        for slot, record in enumerate(structure_records[:6], start=1)
                    ),
                }
            )
    anchors = _explicit_requirement_anchors(material)
    requirements = tuple(_safe_requirement(item, material) for item in output.requirements)
    if len(anchors) > len(requirements):
        requirements = tuple(
            _explicit_requirement(anchor, slot=slot, task_type=output.task_type)
            for slot, anchor in enumerate(anchors[:6], start=1)
        )
    clearly_anchored = bool(anchors) and all(
        anchor.casefold() in material.casefold() for anchor in anchors
    )
    updates: dict[str, object] = {"requirements": requirements}
    if clearly_anchored:
        updates.update(
            {
                "scope_status": QueryScopeStatus.clear,
                "clarification_recommended": False,
                "structure_discovery_permitted": False,
            }
        )
    return output.model_copy(update=updates)


def _safe_requirement(item: _CompactRequirement, query: str) -> _CompactRequirement:
    folded = query.casefold()
    anchor = item.query_anchor if item.query_anchor.casefold() in folded else query
    requested = item.requested_value
    if requested.casefold() not in folded:
        requested = anchor
    return item.model_copy(
        update={
            "query_anchor": anchor,
            "requested_value": requested,
            "discovery_record_ids": (),
            "origin": (
                item.origin
                if item.origin != RequirementOrigin.structure_discovered
                else RequirementOrigin.inferred_query_intent
            ),
        }
    )


def _structure_requirement(
    record: StructureDiscoveryRecord,
    *,
    query: str,
    slot: int,
) -> _CompactRequirement:
    return _CompactRequirement(
        query_anchor=query,
        requested_value=record.label,
        slot=slot,
        origin=RequirementOrigin.structure_discovered,
        task_role=RequirementTaskRole.method,
        discovery_record_ids=(record.record_id,),
        expected_contribution=f"Cover authenticated structure category {slot}.",
        completion_criterion=f"Source evidence resolves structure category {slot}.",
    )


def _explicit_requirement(
    anchor: str,
    *,
    slot: int,
    task_type: QueryTaskType,
) -> _CompactRequirement:
    role = (
        RequirementTaskRole.comparison
        if task_type == QueryTaskType.comparison
        else RequirementTaskRole.direct
    )
    return _CompactRequirement(
        query_anchor=anchor,
        requested_value=anchor,
        slot=slot,
        origin=RequirementOrigin.explicit_query,
        task_role=role,
        expected_contribution=f"Address explicit requested item {slot}.",
        completion_criterion=f"Source evidence resolves explicit requested item {slot}.",
    )


def _explicit_requirement_anchors(query: str) -> tuple[str, ...]:
    material = query.strip().rstrip("?.!")
    list_match = re.match(r"^list\s+(.+)$", material, flags=re.IGNORECASE)
    if list_match is not None:
        body = list_match.group(1)
        parts = tuple(
            part.strip(" ,;")
            for part in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", body)
            if part.strip(" ,;")
        )
        if len(parts) > 1:
            return parts
    comparison_match = re.search(r"\bby\s+(.+)$", material, flags=re.IGNORECASE)
    if material.casefold().startswith("compare ") and comparison_match is not None:
        parts = tuple(
            part.strip(" ,;")
            for part in re.split(
                r"\s*,\s*(?:and\s+)?|\s+and\s+",
                comparison_match.group(1),
            )
            if part.strip(" ,;")
        )
        if len(parts) > 1:
            return parts
    clauses: tuple[str, ...] = (material,)
    for boundary in (
        _INDEPENDENT_CLAUSE_BOUNDARY,
        _AND_QUESTION_BOUNDARY,
        _THEN_REQUEST_BOUNDARY,
    ):
        clauses = tuple(
            str(piece) for clause in clauses for piece in boundary.split(clause) if piece
        )
    normalized = tuple(clause.strip(" ,;") for clause in clauses if clause.strip(" ,;"))
    return normalized if len(normalized) > 1 else (material,)


def explicit_clause_baseline_count(query: str) -> int:
    """Return the deterministic query-only comparison baseline used in evaluation."""

    return len(_explicit_requirement_anchors(" ".join(query.split()).strip()))


def _compact_query_planning_schema() -> dict[str, Any]:
    requirement = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "query_anchor",
            "requested_value",
            "slot",
            "origin",
            "task_role",
            "dependency_slots",
            "discovery_record_ids",
            "expected_contribution",
            "completion_criterion",
        ],
        "properties": {
            "query_anchor": {"type": "string"},
            "requested_value": {"type": "string"},
            "slot": {"type": "integer"},
            "origin": {"type": "string", "enum": [item.value for item in RequirementOrigin]},
            "task_role": {"type": "string", "enum": [item.value for item in RequirementTaskRole]},
            "dependency_slots": {"type": "array", "items": {"type": "integer"}},
            "discovery_record_ids": {"type": "array", "items": {"type": "string"}},
            "expected_contribution": {"type": "string"},
            "completion_criterion": {"type": "string"},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "task_type",
            "scope_status",
            "expected_answer_shape",
            "structure_discovery_permitted",
            "clarification_recommended",
            "effort_class",
            "requirements",
        ],
        "properties": {
            "task_type": {"type": "string", "enum": [item.value for item in QueryTaskType]},
            "scope_status": {"type": "string", "enum": [item.value for item in QueryScopeStatus]},
            "expected_answer_shape": {"type": "string"},
            "structure_discovery_permitted": {"type": "boolean"},
            "clarification_recommended": {"type": "boolean"},
            "effort_class": {"type": "string", "enum": [item.value for item in QueryEffortClass]},
            "requirements": {
                "type": "array",
                "items": requirement,
                "minItems": 1,
                "maxItems": 6,
            },
        },
    }


__all__ = [
    "OLLAMA_QUERY_PLANNER_VERSION",
    "OllamaQueryPlannerStructuredFormatUnsupportedError",
    "OllamaQueryPlanningProposer",
    "explicit_clause_baseline_count",
]
