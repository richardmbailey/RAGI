"""Deterministic user-facing projection of typed answer-to-evidence bindings."""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.library.contracts import QuestionCitationBinding
from super_rag.retrieval.answer_pipeline import DisclosureStatus
from super_rag.retrieval.citation_windows import DisplayedQuotes, project_reviewed_quotes
from super_rag.retrieval.contracts import text_digest

if TYPE_CHECKING:
    from super_rag.retrieval.semantic_answer_slice import SemanticClaimProposal
    from super_rag.runtime.executor import DeterministicRunResult


class _FrozenPresentation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CitationPresentationSource(_FrozenPresentation):
    """The minimum authenticated source identity needed for display grouping."""

    evidence_id: str = Field(min_length=1, max_length=300)
    document_id: str = Field(min_length=1, max_length=300)
    document_name: str = Field(min_length=1, max_length=500)
    page_index: int | None = Field(default=None, ge=0)
    source_leaf_id: str = Field(min_length=1, max_length=300)
    named_locator: str | None = Field(default=None, min_length=1, max_length=500)
    saved_project_version_id: str | None = Field(
        default=None, min_length=1, max_length=300, exclude_if=lambda value: value is None,
    )


class QuestionAnswerPresentationUnit(_FrozenPresentation):
    unit_index: int = Field(ge=0)
    text: str = Field(min_length=1, max_length=8_000)
    text_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    evidence_ids: tuple[str, ...] = Field(min_length=1, max_length=100)
    reference_numbers: tuple[int, ...] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _unit_is_closed(self) -> QuestionAnswerPresentationUnit:
        if text_digest(self.text) != self.text_digest:
            raise ValueError("answer presentation unit text digest does not match")
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("answer presentation unit evidence IDs must be unique")
        if len(self.reference_numbers) != len(set(self.reference_numbers)):
            raise ValueError("answer presentation unit reference numbers must be unique")
        return self


class QuestionAnswerReference(_FrozenPresentation):
    reference_number: int = Field(ge=1)
    document_id: str = Field(min_length=1, max_length=300)
    document_name: str = Field(min_length=1, max_length=500)
    page_index: int | None = Field(default=None, ge=0)
    named_locator: str | None = Field(default=None, min_length=1, max_length=500)
    saved_project_version_id: str | None = Field(
        default=None, min_length=1, max_length=300, exclude_if=lambda value: value is None,
    )
    display_text: str = Field(min_length=1, max_length=1_200)
    evidence_ids: tuple[str, ...] = Field(min_length=1, max_length=600)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=600)

    @model_validator(mode="after")
    def _reference_is_closed(self) -> QuestionAnswerReference:
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("answer presentation reference repeats evidence")
        if len(self.source_leaf_ids) != len(set(self.source_leaf_ids)):
            raise ValueError("answer presentation reference repeats source leaves")
        expected = _reference_display_text(
            document_name=self.document_name,
            page_index=self.page_index,
            named_locator=self.named_locator,
        )
        if self.display_text != expected:
            raise ValueError("answer presentation reference display text differs")
        return self


class QuestionAnswerPresentation(_FrozenPresentation):
    schema_version: Literal["ragi-answer-presentation.v1"] = (
        "ragi-answer-presentation.v1"
    )
    units: tuple[QuestionAnswerPresentationUnit, ...] = Field(
        min_length=1,
        max_length=100,
    )
    references: tuple[QuestionAnswerReference, ...] = Field(
        min_length=1,
        max_length=600,
    )
    plain_text: str = Field(min_length=1, max_length=200_000)

    @model_validator(mode="after")
    def _presentation_is_closed(self) -> QuestionAnswerPresentation:
        unit_indexes = [item.unit_index for item in self.units]
        if unit_indexes != list(range(len(self.units))):
            raise ValueError("answer presentation unit indexes must be contiguous")
        reference_numbers = [item.reference_number for item in self.references]
        if reference_numbers != list(range(1, len(self.references) + 1)):
            raise ValueError("answer presentation reference numbers must be contiguous")
        used = {number for unit in self.units for number in unit.reference_numbers}
        if used != set(reference_numbers):
            raise ValueError("answer presentation marker and reference sets differ")
        evidence_owners: dict[str, int] = {}
        location_owners: dict[tuple[object, ...], int] = {}
        for reference in self.references:
            location = (
                reference.saved_project_version_id,
                reference.document_id,
                reference.page_index,
                reference.named_locator,
                reference.source_leaf_ids[0] if reference.page_index is None else None,
            )
            prior_location = location_owners.setdefault(location, reference.reference_number)
            if prior_location != reference.reference_number:
                raise ValueError("answer presentation repeats a display location")
            for evidence_id in reference.evidence_ids:
                prior = evidence_owners.setdefault(evidence_id, reference.reference_number)
                if prior != reference.reference_number:
                    raise ValueError("answer presentation evidence has multiple references")
        for unit in self.units:
            try:
                expected_numbers = tuple(
                    dict.fromkeys(evidence_owners[evidence_id] for evidence_id in unit.evidence_ids)
                )
            except KeyError as exc:
                raise ValueError(
                    "answer presentation unit names unreferenced evidence"
                ) from exc
            if expected_numbers != unit.reference_numbers:
                raise ValueError("answer presentation unit evidence and references differ")
        if self.plain_text != _plain_text_projection(self.units, self.references):
            raise ValueError("answer presentation plain text differs")
        return self


def released_reviewed_claims(result: DeterministicRunResult) -> tuple[SemanticClaimProposal, ...]:
    """Return only claims bound to the units in the released, factually reviewed answer."""
    outcome, run, answer = result.terminal_outcome, result.canonical_run, result.semantic_answer
    if (
        run is None or run.outcome != outcome
        or answer is None or answer.answer_text != outcome.answer_text
        or not answer.audit_passed or not answer.factual_review.accepted
        or result.semantic_disclosure is None
        or result.semantic_disclosure.status != DisclosureStatus.approved
    ):
        raise ValueError("the released answer lacks accepted review and disclosure")

    claims = {claim.claim_alias: claim for claim in answer.claims.claims}
    reviewed_claims: dict[str, SemanticClaimProposal] = {}
    expected_indexes = tuple(range(len(answer.draft.units)))
    if (
        tuple(binding.unit_index for binding in answer.assurance_bindings) != expected_indexes
        or tuple(review.unit_index for review in answer.factual_review.unit_reviews) != expected_indexes
    ):
        raise ValueError("final review does not cover the released answer units")

    for unit, assurance, review in zip(
        answer.draft.units, answer.assurance_bindings, answer.factual_review.unit_reviews, strict=True,
    ):
        if (
            not assurance.factual_review_accepted or assurance.factual_review_decision != review.decision
            or assurance.claim_aliases != unit.claim_aliases
            or assurance.evidence_pack_digest != answer.evidence_pack.pack_digest
            or review.decision not in {"supported", "supported_with_qualification", "non_material"}
        ):
            raise ValueError("final factual review differs from the released claim bindings")
        unit_evidence = {alias for claim in unit.claim_aliases for alias in claims[claim].evidence_aliases}
        if unit_evidence != set(assurance.evidence_aliases):
            raise ValueError("final review evidence differs from its claim bindings")
        if review.decision == "non_material":
            continue
        for alias in assurance.claim_aliases:
            reviewed_claims[alias] = claims[alias]
    return tuple(reviewed_claims.values())


def reviewed_quote_bindings(run: DeterministicRunResult) -> list[tuple[str, tuple[str, ...]]]:
    """Account for every released quotation under its cited source identities."""
    if run.semantic_answer is None:
        final, graph = run.final_answer_artifacts, run.verified_claim_graph
        if (
            final is None or graph is None or not final.releasable
            or final.binding.answer_text != run.terminal_outcome.answer_text
        ):
            return []
        accepted = {d.claim_id: set(d.source_evidence_ids) for d in graph.support_decisions if d.status == "accepted"}
        by_id = {claim.claim_id: claim for claim in graph.claims}
        bindings: list[tuple[str, tuple[str, ...]]] = []
        for sentence in final.binding.sentences:
            for claim_id in sentence.claim_ids:
                atomic = by_id.get(claim_id)
                if atomic is None:
                    continue
                evidence_ids = tuple(eid for eid in sentence.evidence_ids if eid in accepted.get(claim_id, ()))
                bindings.append((atomic.exact_quote or atomic.text, evidence_ids))
        return bindings
    try:
        return [
            (claim.exact_quote, tuple(run.semantic_evidence_id_by_alias[a] for a in claim.evidence_aliases))
            for claim in released_reviewed_claims(run)
        ]
    except (KeyError, ValueError):
        return []


def reviewed_citation_quotes(run: DeterministicRunResult) -> dict[str, tuple[str, ...]]:
    quotes: dict[str, list[str]] = {}
    for quote, evidence_ids in reviewed_quote_bindings(run):
        for eid in evidence_ids:
            quotes.setdefault(eid, []).append(quote)
    return {eid: tuple(dict.fromkeys(items)) for eid, items in quotes.items()}


def reviewed_source_context_ranges(
    run: DeterministicRunResult, sources: dict[str, str],
) -> dict[str, tuple[int, int]]:
    """Keep inspected context for released bindings without inventing quote attribution.

    A bound caption, condition or speaker introduction need not contain the claim's
    primary quotation. Preserve its inspected text independently of quote matching.
    The existing release validation and source-range authentication still apply.
    """
    bound_ids = {eid for _, ids in reviewed_quote_bindings(run) for eid in ids}
    result = {}
    for eid in sources.keys() & bound_ids:
        bounds = reviewed_citation_source_range(run, eid, sources[eid])
        if bounds is not None and 0 < bounds[1] - bounds[0] <= 100_000:
            result[eid] = bounds
    return result


def reviewed_passage_projections(run: DeterministicRunResult, sources: dict[str, str]) -> dict[str, DisplayedQuotes]:
    """Return leaf-relative display ranges only for authenticated, inspected text."""
    inspected = {}
    offsets = {}
    bindings = reviewed_quote_bindings(run)
    bound_ids = {eid for _, evidence_ids in bindings for eid in evidence_ids}
    for eid in sources.keys() & bound_ids:
        source = sources[eid]
        bounds = reviewed_citation_source_range(run, eid, source)
        if bounds is not None:
            start, end = bounds
            inspected[eid] = source[start:end]
            offsets[eid] = start
    projections = {}
    for eid, view in project_reviewed_quotes(inspected, bindings).items():
        ranges = tuple((left + offsets[eid], right + offsets[eid]) for left, right in view.ranges)
        projections[eid] = DisplayedQuotes(ranges, view.visible_quotes)
    return projections


def reviewed_citation_source_range(
    run: DeterministicRunResult, evidence_id: str, source: str,
) -> tuple[int, int] | None:
    """Limit the display to verified source material inside the writer's evidence scope."""
    answer = run.semantic_answer
    canonical = run.canonical_run
    if canonical is None or evidence_id not in run.terminal_outcome.evidence_ids:
        return None
    leaf = next((leaf for leaf in canonical.evidence.source_leaves if leaf.evidence_id == evidence_id), None)
    if leaf is None or leaf.content_digest != text_digest(source):
        return None
    if answer is None:
        final = run.final_answer_artifacts
        if final is None or not final.releasable:
            return None
        expected = (leaf.citation_label + "\n" + source).encode("utf-8")
        context = final.context.rendered_context.encode("utf-8")
        if any(
            op.operation == "include_mandatory_source" and op.evidence_ids == (evidence_id,)
            and context[op.output_start_byte:op.output_end_byte] == expected
            for op in final.context.operations
        ):
            return 0, len(source)
        return None
    pack = answer.evidence_pack
    aliases = [a for a in pack.evidence_aliases if run.semantic_evidence_id_by_alias.get(a) == evidence_id]
    if len(aliases) != 1:
        return None
    alias = aliases[0]
    if pack.size_adjustment is not None:
        binding = next((b for b in pack.source_bindings if b.evidence_alias == alias), None)
        if (binding is None or binding.source_artifact_id != evidence_id
                or binding.source_digest != leaf.content_digest or binding.document_id != leaf.document_id
                or binding.generation_id != leaf.generation_id):
            return None
        for excerpt in pack.size_adjustment.excerpts:
            if excerpt.evidence_alias == alias:
                if excerpt.source_digest != leaf.content_digest or not 0 <= excerpt.start < excerpt.end <= len(source):
                    return None
                retained = source[excerpt.start:excerpt.end].encode("utf-8")
                if excerpt.retained_digest != "sha256:" + sha256(retained).hexdigest():
                    return None
                return excerpt.start, excerpt.end
    return 0, len(source)


def run_citation_bindings(run: DeterministicRunResult) -> tuple[QuestionCitationBinding, ...]:
    """Project the released answer units and their reviewed evidence in either Chat route."""

    if run.semantic_answer is not None:
        alias_to_evidence = run.semantic_evidence_id_by_alias
        return tuple(
            QuestionCitationBinding(
                unit_index=binding.unit_index,
                unit_text=binding.answer_text,
                unit_digest=binding.answer_text_digest,
                evidence_ids=tuple(
                    dict.fromkeys(alias_to_evidence[alias] for alias in binding.evidence_aliases)
                ),
            )
            for binding in run.semantic_answer.assurance_bindings
        )
    if run.final_answer_artifacts is not None:
        return tuple(
            QuestionCitationBinding(
                unit_index=index,
                unit_text=sentence.text,
                unit_digest=text_digest(sentence.text),
                evidence_ids=tuple(sentence.evidence_ids),
            )
            for index, sentence in enumerate(run.final_answer_artifacts.binding.sentences)
            if sentence.evidence_ids
        )
    return ()


def build_question_answer_presentation(
    *,
    bindings: Sequence[QuestionCitationBinding],
    sources: Sequence[CitationPresentationSource],
) -> QuestionAnswerPresentation:
    """Number typed locations by first use without interpreting answer prose."""

    if not bindings:
        raise ValueError("answer presentation requires citation bindings")
    source_by_evidence_id = {item.evidence_id: item for item in sources}
    if len(source_by_evidence_id) != len(sources):
        raise ValueError("answer presentation source evidence IDs must be unique")

    ordered_bindings = sorted(bindings, key=lambda item: item.unit_index)
    if [item.unit_index for item in ordered_bindings] != list(range(len(ordered_bindings))):
        raise ValueError("answer presentation citation unit indexes must be contiguous")

    number_by_location: dict[tuple[object, ...], int] = {}
    reference_sources: dict[int, list[CitationPresentationSource]] = {}
    reference_evidence_ids: dict[int, set[str]] = {}
    units: list[QuestionAnswerPresentationUnit] = []
    for binding in ordered_bindings:
        if binding.unit_text is None:
            raise ValueError("answer presentation requires clean unit text")
        unit_numbers: list[int] = []
        for evidence_id in binding.evidence_ids:
            source = source_by_evidence_id.get(evidence_id)
            if source is None:
                raise ValueError(f"answer presentation referenced unknown evidence: {evidence_id}")
            # Unknown-page passages stay distinct because no authenticated display location
            # exists at which they could safely be collapsed.
            location = (
                source.saved_project_version_id,
                source.document_id,
                source.page_index,
                source.named_locator,
                source.source_leaf_id if source.page_index is None else None,
            )
            number = number_by_location.get(location)
            if number is None:
                number = len(number_by_location) + 1
                number_by_location[location] = number
                reference_sources[number] = []
                reference_evidence_ids[number] = set()
            if source.evidence_id not in reference_evidence_ids[number]:
                reference_sources[number].append(source)
                reference_evidence_ids[number].add(source.evidence_id)
            if number not in unit_numbers:
                unit_numbers.append(number)
        units.append(
            QuestionAnswerPresentationUnit(
                unit_index=binding.unit_index,
                text=binding.unit_text,
                text_digest=binding.unit_digest,
                evidence_ids=tuple(dict.fromkeys(binding.evidence_ids)),
                reference_numbers=tuple(unit_numbers),
            )
        )

    references: list[QuestionAnswerReference] = []
    for number in range(1, len(reference_sources) + 1):
        grouped = reference_sources[number]
        first = grouped[0]
        references.append(
            QuestionAnswerReference(
                reference_number=number,
                document_id=first.document_id,
                document_name=first.document_name,
                saved_project_version_id=first.saved_project_version_id,
                page_index=first.page_index,
                named_locator=first.named_locator,
                display_text=_reference_display_text(
                    document_name=first.document_name,
                    page_index=first.page_index,
                    named_locator=first.named_locator,
                ),
                evidence_ids=tuple(item.evidence_id for item in grouped),
                source_leaf_ids=tuple(dict.fromkeys(item.source_leaf_id for item in grouped)),
            )
        )

    return QuestionAnswerPresentation(
        units=tuple(units),
        references=tuple(references),
        plain_text=_plain_text_projection(units, references),
    )


def _reference_display_text(
    *,
    document_name: str,
    page_index: int | None,
    named_locator: str | None,
) -> str:
    parts = [document_name]
    if named_locator is not None:
        parts.append(named_locator)
    parts.append(f"p. {page_index + 1}." if page_index is not None else "page not recorded.")
    return ", ".join(parts)


def _plain_text_projection(
    units: Sequence[QuestionAnswerPresentationUnit],
    references: Sequence[QuestionAnswerReference],
) -> str:
    unit_lines = [
        f"{unit.text} [{', '.join(str(number) for number in unit.reference_numbers)}]"
        for unit in units
    ]
    reference_lines = [
        f"[{reference.reference_number}] {reference.display_text}"
        for reference in references
    ]
    return "\n\n".join(unit_lines) + "\n\nReferences\n" + "\n".join(reference_lines)


__all__ = [
    "CitationPresentationSource",
    "QuestionAnswerPresentation",
    "QuestionAnswerPresentationUnit",
    "QuestionAnswerReference",
    "build_question_answer_presentation",
    "run_citation_bindings",
]
