"""Additional structural constraints for answer review and the llama.cpp grammar.

These supplement, rather than replace, the typed and semantic output validators.
Apply after strict schema normalization: each union branch is a complete object.
"""
from copy import deepcopy
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RequirementClaimBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_alias: str = Field(pattern=r"^R[1-8]$")
    claim_aliases: tuple[str, ...] = Field(max_length=64)


class RequirementReviewContext(BaseModel):
    """Trusted draft bindings, independent of the reviewer's textual prompt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    requirements: tuple[RequirementClaimBinding, ...] = Field(max_length=8)
    known_claim_aliases: tuple[str, ...] = Field(max_length=64)
    limitation_count: int | None = Field(
        default=None, ge=0, le=20, strict=True, exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def _bindings_are_closed(self) -> "RequirementReviewContext":
        aliases = [item.requirement_alias for item in self.requirements]
        if len(aliases) != len(set(aliases)):
            raise ValueError("review requirement aliases must be unique")
        if len(self.known_claim_aliases) != len(set(self.known_claim_aliases)):
            raise ValueError("known review claim aliases must be unique")
        for item in self.requirements:
            if set(item.claim_aliases) - set(self.known_claim_aliases):
                raise ValueError("review bindings must use known claims")
            if len(item.claim_aliases) != len(set(item.claim_aliases)):
                raise ValueError("review claim bindings must be unique")
        return self


def bind_limitation_count(schema: dict[str, Any], context: RequirementReviewContext) -> None:
    """Constrain a fresh provider schema to the supplied draft, without choosing any finding."""
    count = context.limitation_count
    if count is None:
        return
    nested = schema.get("properties", {}).get("usefulness_review")
    template = schema if nested is None else schema["$defs"][nested["$ref"].split("/")[-1]]
    findings = template.get("properties", {}).get("limitation_findings")
    if not findings or findings.get("type") != "array" or count > findings.get("maxItems", 20):
        raise ValueError("limitation count requires a compatible review schema")
    findings.update(minItems=count, maxItems=count)


def local_generation_schema(
    schema: dict[str, Any], *, review_unit_count: int | None = None,
    requirement_review: RequirementReviewContext | None = None,
    approved_draft_claim_aliases: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    constrained = deepcopy(schema)
    definitions = constrained.get("$defs", {})
    if approved_draft_claim_aliases is not None:
        if (not 1 <= len(approved_draft_claim_aliases) <= 64
                or len(set(approved_draft_claim_aliases)) != len(approved_draft_claim_aliases)
                or any(not alias for alias in approved_draft_claim_aliases)):
            raise ValueError("draft requires a nonempty, unique approved claim roster")
        found = False
        for name in ("SemanticAnswerDraftUnit", "SemanticDerivedAnswerDraftUnit", "ConditionalProcedureDraftUnit", "CheckedCalculationDraftUnit"):
            if name not in definitions:
                continue
            found = True
            properties = definitions[name]["properties"]
            for field in ("claim_aliases", "premise_claim_aliases"):
                if field in properties:
                    properties[field] = _closed_alias_array(properties[field], approved_draft_claim_aliases)
        if not found:
            raise ValueError("approved draft claims require an answer draft schema")
    for name in ("SemanticDerivedAnswerDraftUnit", "ConditionalProcedureDraftUnit", "CheckedCalculationDraftUnit"):
        if name not in definitions:
            continue
        absent = deepcopy(definitions[name])
        present = deepcopy(definitions[name])
        for field in ("derived_explanation_kind", "derivation_description"):
            absent["properties"][field] = {"type": "null"}
            present["properties"][field] = next(
                branch for branch in present["properties"][field]["anyOf"]
                if branch.get("type") != "null"
            )
        absent["properties"]["premise_claim_aliases"]["maxItems"] = 0
        present["properties"]["premise_claim_aliases"]["minItems"] = 1
        definitions[name] = {"anyOf": [absent, present]}

    if review_unit_count is not None:
        if not 1 <= review_unit_count <= 100:
            raise ValueError("review unit count must be between 1 and 100")
        review = definitions.get("SemanticFactualReviewProposal", constrained)
        properties = review.get("properties", {})
        if "unit_reviews" not in properties or "SemanticUnitFactualReview" not in definitions:
            raise ValueError("review unit count requires a factual review schema")
        ordered_reviews = []
        for index in range(review_unit_count):
            unit = deepcopy(definitions["SemanticUnitFactualReview"])
            unit["properties"]["unit_index"] = {"type": "integer", "const": index}
            ordered_reviews.append(unit)
        properties["unit_reviews"] = {
            "type": "array", "prefixItems": ordered_reviews, "items": False,
            "minItems": review_unit_count, "maxItems": review_unit_count,
        }
        for field in ("retained_unit_indexes", "unsupported_unit_indexes"):
            properties[field]["items"] = {"type": "integer", "enum": list(range(review_unit_count))}
            properties[field]["maxItems"] = review_unit_count
    if requirement_review is not None:
        review_model = constrained.get("properties", {}).get("usefulness_review", {}).get("$ref", "").split("/")[-1]
        if review_model in definitions:
            definitions[review_model] = _constrain_requirement_review(
                definitions[review_model], definitions, requirement_review,
            )
        else:
            constrained = _constrain_requirement_review(constrained, definitions, requirement_review)
            constrained["$defs"] = definitions
    return constrained


def _closed_alias_array(template: dict[str, Any], aliases: tuple[str, ...]) -> dict[str, Any]:
    result = deepcopy(template)
    if aliases:
        result["items"] = {"type": "string", "enum": list(aliases)}
    else:
        result["items"] = {"type": "string"}
        result["maxItems"] = 0
    return result


def _constrain_requirement_review(
    schema: dict[str, Any], definitions: dict[str, Any], context: RequirementReviewContext,
) -> dict[str, Any]:
    base = deepcopy(schema)
    base.pop("$defs", None)
    if "requirement_findings" not in base.get("properties", {}):
        raise ValueError("requirement bindings require a usefulness review schema")
    finding_model = base["properties"]["requirement_findings"]["items"]["$ref"].split("/")[-1]
    finding_template = definitions[finding_model]
    findings = []
    fulfilled_findings = []
    for binding in context.requirements:
        finding = deepcopy(finding_template)
        props = finding["properties"]
        props["requirement_alias"] = {"type": "string", "const": binding.requirement_alias}
        props["used_claim_aliases"] = _closed_alias_array(props["used_claim_aliases"], binding.claim_aliases)
        props["supported_but_unused_claim_aliases"] = _closed_alias_array(
            props["supported_but_unused_claim_aliases"], context.known_claim_aliases,
        )
        unfulfilled = deepcopy(finding)
        unfulfilled["properties"]["decision"] = {
            "type": "string", "enum": ["under_explained", "unsupported", "omitted", "not_answerable"],
        }
        choices = [unfulfilled]
        if binding.claim_aliases:
            fulfilled = deepcopy(finding)
            fulfilled["properties"]["decision"] = {"type": "string", "const": "fulfilled"}
            fulfilled["properties"]["used_claim_aliases"]["minItems"] = 1
            choices.append(fulfilled)
            partial = deepcopy(fulfilled)
            partial["properties"]["decision"] = {"type": "string", "const": "partly_fulfilled"}
            choices.append(partial)
            if finding_model in {"ExplicitUncertaintyRequirementFinding", "VisibleRequirementFinding", "ConditionalRequirementFinding"}:
                uncertainty = deepcopy(fulfilled)
                uncertainty["properties"]["decision"] = {"type": "string", "const": "explicitly_unspecified"}
                choices.append(uncertainty)
            if finding_model in {"VisibleRequirementFinding", "ConditionalRequirementFinding"}:
                conditional = deepcopy(fulfilled)
                conditional["properties"]["decision"] = {"type": "string", "const": "conditional_result"}
                choices.append(conditional)
            fulfilled_findings.append(fulfilled)
        findings.append({"anyOf": choices})
    count = len(context.requirements)
    base["properties"]["requirement_findings"] = {
        "type": "array", "items": False, "minItems": count, "maxItems": count,
        **({"prefixItems": findings} if count else {}),
    }
    base["properties"]["missing_requirement_aliases"] = _closed_alias_array(
        base["properties"]["missing_requirement_aliases"],
        tuple(item.requirement_alias for item in context.requirements),
    )
    base["properties"]["supported_but_unused_claim_aliases"] = _closed_alias_array(
        base["properties"]["supported_but_unused_claim_aliases"], context.known_claim_aliases,
    )
    nonaccept = deepcopy(base)
    nonaccept["properties"]["action"] = {"type": "string", "enum": [
        "recompose_same_evidence", "retrieve_named_gap", "clarify_scope", "expand_claims_same_evidence",
        "publish_partial", "insufficient_evidence", "reject_invalid",
    ]}
    branches = [nonaccept]
    if len(fulfilled_findings) == count:
        accepted = deepcopy(base)
        accepted["properties"]["action"] = {"type": "string", "const": "accept"}
        accepted["properties"]["missing_requirement_aliases"]["maxItems"] = 0
        if count:
            accepted["properties"]["requirement_findings"]["prefixItems"] = fulfilled_findings
        branches.append(accepted)
    return {"anyOf": branches}
