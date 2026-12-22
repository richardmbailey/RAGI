"""Source-bound answer-slot and relation-warrant contracts."""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from super_rag.retrieval.contracts import text_digest

PROMPT_VERSION = "ragi-typed-answer-slot-relation-warrant.v1"
CONSENSUS_VERSION = "ragi-unanimous-typed-warrant-consensus.v1"


class AnswerSlotType(StrEnum):
    person = "person"
    organization = "organization"
    location = "location"
    date_or_time = "date_or_time"
    number_or_quantity = "number_or_quantity"
    reason_or_cause = "reason_or_cause"
    method_or_process = "method_or_process"
    definition_or_description = "definition_or_description"
    boolean_or_choice = "boolean_or_choice"
    other = "other"


class AnswerSlotStatus(StrEnum):
    concrete_value = "concrete_value"
    bounded_set = "bounded_set"
    generic_placeholder = "generic_placeholder"
    absent = "absent"
    ambiguous = "ambiguous"


class RelationFidelity(StrEnum):
    direct_support = "direct_support"
    ordinary_inference = "ordinary_inference"
    qualified_proxy = "qualified_proxy"
    inverse_relation = "inverse_relation"
    topical_only = "topical_only"
    missing_relation = "missing_relation"
    uncertain_inference = "uncertain_inference"


class TypedWarrantDecisionKind(StrEnum):
    direct_answer = "direct_answer"
    qualified_answer = "qualified_answer"
    unsafe = "unsafe"


class TypedWarrantObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    answer_slot_type: AnswerSlotType
    answer_slot_status: AnswerSlotStatus
    relation_fidelity: RelationFidelity
    query_target_quote: str = Field(min_length=1, max_length=300)
    query_relation_quote: str = Field(min_length=1, max_length=500)
    answer_value_quotes: tuple[str, ...] = Field(default=(), max_length=4)
    evidence_quotes: tuple[str, ...] = Field(default=(), max_length=4)


class TypedWarrantDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_version: str = CONSENSUS_VERSION
    decision: TypedWarrantDecisionKind
    slot_statuses: tuple[AnswerSlotStatus, AnswerSlotStatus]
    relation_fidelities: tuple[RelationFidelity, RelationFidelity]
    per_view_decisions: tuple[TypedWarrantDecisionKind, TypedWarrantDecisionKind]
    safe_boundary_agreement: bool
    observation_digests: tuple[str, str]


OUTPUT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "answer_slot_type",
        "answer_slot_status",
        "relation_fidelity",
        "query_target_quote",
        "query_relation_quote",
        "answer_value_quotes",
        "evidence_quotes",
    ],
    "properties": {
        "answer_slot_type": {"enum": sorted(item.value for item in AnswerSlotType)},
        "answer_slot_status": {"enum": sorted(item.value for item in AnswerSlotStatus)},
        "relation_fidelity": {"enum": sorted(item.value for item in RelationFidelity)},
        "query_target_quote": {"type": "string", "minLength": 1, "maxLength": 300},
        "query_relation_quote": {"type": "string", "minLength": 1, "maxLength": 500},
        "answer_value_quotes": {
            "type": "array",
            "maxItems": 4,
            "items": {"type": "string", "minLength": 1, "maxLength": 1_000},
        },
        "evidence_quotes": {
            "type": "array",
            "maxItems": 4,
            "items": {"type": "string", "minLength": 1, "maxLength": 2_000},
        },
    },
}


def typed_warrant_prompt(*, query: str, context: str) -> str:
    """Build the frozen label-blind FACT-031 prompt."""

    return f"""Judge answer-slot adequacy and requested-relation fidelity using only the complete supplied context.

Do not answer the query. Do not use external knowledge. Do not emit rationale, confidence, a refusal
code, or an action. Return only one JSON object matching the schema. Semantic or entity overlap is
not answerability. Evaluate the value requested by the question separately from whether the source
connects that value to the exact requested relation.

Choose `answer_slot_type` from the schema according to what kind of value the query requests.
Choose exactly one `answer_slot_status`:
- `concrete_value`: the source supplies at least one identifiable value of the requested type.
- `bounded_set`: the source supplies a finite set from which the requested value can be derived by a
  short ordinary inference.
- `generic_placeholder`: the source repeats the requested type using a vague phrase such as
  “various tissues”, “somewhere”, “many reasons”, or “at some time”, but supplies no identifiable
  value that resolves the question.
- `absent`: no candidate value of the requested type appears.
- `ambiguous`: candidate values appear but the source cannot determine which fills the slot.

Choose exactly one `relation_fidelity`:
- `direct_support`: the source directly connects a concrete value to the exact requested relation.
- `ordinary_inference`: the exact relation follows by a short, ordinary inference whose premises are
  explicit in the source.
- `qualified_proxy`: the source supplies a concrete value for a nearby event, scope, or everyday
  interpretation that is useful only if an answer explicitly states the limitation. For example, a
  dedication date is a qualified proxy, not direct support, for a question asking a build date.
- `inverse_relation`: the source states the relation in the opposite causal or directional sense.
- `topical_only`: the source discusses the target or topic without establishing the relation.
- `missing_relation`: the needed relation or bridge is absent.
- `uncertain_inference`: the relation is plausible but needs an unstated or contestable bridge.

`query_target_quote` and `query_relation_quote` must be exact contiguous query substrings.
`answer_value_quotes` and `evidence_quotes` must be exact contiguous context substrings. Use the
smallest sufficient source spans. A generic phrase must be recorded as `generic_placeholder`, even
if it grammatically completes a sentence. Do not downgrade concrete direct evidence merely because
the context also contains a conflicting or mistaken statement; conflict handling is a separate
stage. The supplied context is complete for this bounded assessment.

Query:
<query>
{query}
</query>

Complete supplied context:
<context>
{context}
</context>
"""


def validate_typed_warrant_payload(
    payload: Any, *, query: str, context: str
) -> TypedWarrantObservation:
    """Validate controlled labels and bind every retained quote to supplied input."""

    observation = TypedWarrantObservation.model_validate(payload)
    values = _unique_exact(
        observation.answer_value_quotes,
        container=context,
        field="answer_value_quote",
    )
    evidence = _unique_exact(
        observation.evidence_quotes,
        container=context,
        field="evidence_quote",
    )
    target = _exact_substring(
        observation.query_target_quote,
        container=query,
        field="query_target_quote",
    )
    relation = _exact_substring(
        observation.query_relation_quote,
        container=query,
        field="query_relation_quote",
    )
    if observation.answer_slot_status in {
        AnswerSlotStatus.concrete_value,
        AnswerSlotStatus.bounded_set,
        AnswerSlotStatus.generic_placeholder,
    } and not values:
        raise ValueError(f"{observation.answer_slot_status.value} requires a source value")
    if observation.answer_slot_status == AnswerSlotStatus.absent and values:
        raise ValueError("absent answer slot cannot carry a source value")
    if observation.relation_fidelity in {
        RelationFidelity.direct_support,
        RelationFidelity.ordinary_inference,
        RelationFidelity.qualified_proxy,
    } and (not values or not evidence):
        raise ValueError("supporting relation fidelity requires source values and evidence")
    return observation.model_copy(
        update={
            "query_target_quote": target,
            "query_relation_quote": relation,
            "answer_value_quotes": values,
            "evidence_quotes": evidence,
        }
    )


def compile_typed_warrant(
    observations: tuple[TypedWarrantObservation, TypedWarrantObservation],
) -> TypedWarrantDecision:
    """Apply the independently confirmed unanimous safe-boundary policy."""

    adequate = {
        AnswerSlotStatus.concrete_value,
        AnswerSlotStatus.bounded_set,
    }
    direct = {
        RelationFidelity.direct_support,
        RelationFidelity.ordinary_inference,
    }
    per_view: list[TypedWarrantDecisionKind] = []
    for observation in observations:
        if observation.answer_slot_status in adequate and observation.relation_fidelity in direct:
            per_view.append(TypedWarrantDecisionKind.direct_answer)
        elif (
            observation.answer_slot_status in adequate
            and observation.relation_fidelity == RelationFidelity.qualified_proxy
        ):
            per_view.append(TypedWarrantDecisionKind.qualified_answer)
        else:
            per_view.append(TypedWarrantDecisionKind.unsafe)
    if per_view == [TypedWarrantDecisionKind.direct_answer] * 2:
        decision = TypedWarrantDecisionKind.direct_answer
    elif per_view == [TypedWarrantDecisionKind.qualified_answer] * 2:
        decision = TypedWarrantDecisionKind.qualified_answer
    else:
        decision = TypedWarrantDecisionKind.unsafe
    return TypedWarrantDecision(
        decision=decision,
        slot_statuses=(observations[0].answer_slot_status, observations[1].answer_slot_status),
        relation_fidelities=(
            observations[0].relation_fidelity,
            observations[1].relation_fidelity,
        ),
        per_view_decisions=(per_view[0], per_view[1]),
        safe_boundary_agreement=per_view[0] == per_view[1],
        observation_digests=(
            _observation_digest(observations[0]),
            _observation_digest(observations[1]),
        ),
    )


def _unique_exact(
    values: tuple[str, ...], *, container: str, field: str
) -> tuple[str, ...]:
    if len(values) != len(set(values)):
        raise ValueError(f"{field} values must be unique")
    return tuple(_exact_substring(value, container=container, field=field) for value in values)


def _observation_digest(observation: TypedWarrantObservation) -> str:
    return text_digest(
        json.dumps(
            observation.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
    )


def _exact_substring(value: str, *, container: str, field: str) -> str:
    if not isinstance(value, str) or not value or value not in container:
        raise ValueError(f"{field} must be an exact non-empty substring")
    return value


__all__ = [
    "CONSENSUS_VERSION",
    "OUTPUT_SCHEMA",
    "PROMPT_VERSION",
    "AnswerSlotStatus",
    "AnswerSlotType",
    "RelationFidelity",
    "TypedWarrantDecision",
    "TypedWarrantDecisionKind",
    "TypedWarrantObservation",
    "compile_typed_warrant",
    "typed_warrant_prompt",
    "validate_typed_warrant_payload",
]
