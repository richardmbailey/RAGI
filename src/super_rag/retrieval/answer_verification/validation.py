"""Interpret explicit findings, keeping a missing review separate from a negative one."""

from __future__ import annotations

from dataclasses import dataclass

from super_rag.retrieval.semantic_answer_slice import (
    CheckedCalculationDraftUnit,
    SemanticAnswerDraftProposal,
    SemanticFactualReviewProposal,
    SemanticUnitFactualReview,
)

from .review import Anchor, EvidenceReview, Finding


class InvalidReviewError(ValueError):
    """The reviewer did not give a decision about the submitted material."""


@dataclass(frozen=True)
class Judgement:
    factual: SemanticFactualReviewProposal
    issues: tuple[str, ...]
    outcome: str
    improvement: str | None
    leads: tuple[Anchor, ...]
    unsafe_notes: tuple[int, ...]
    omission_note: str | None
    preferred: str | None

    @property
    def acceptable(self) -> bool:
        return not self.issues and self.factual.accepted and self.outcome in {"complete", "partial"}


def _cover(label: str, rows: tuple[Finding, ...], count: int) -> None:
    if sorted(r.index for r in rows) != list(range(count)):
        raise InvalidReviewError(f"Review each of the {count} {label} once, indexed from zero.")


def assess(
    draft: SemanticAnswerDraftProposal,
    result: EvidenceReview,
    concerns: tuple[str, ...],
    *,
    comparing: bool = False,
) -> Judgement:
    """No string similarity test, implicit approval, or reliance on just the overall verdict."""
    _cover("units", result.units, len(draft.units))
    _cover("notes", result.notes, len(draft.limitations))
    _cover("prior concerns", result.resolutions, len(concerns))
    issues: list[str] = []
    rejected: list[int] = []
    rows = []
    for row in sorted(result.units, key=lambda v: v.index):
        unit = draft.units[row.index]
        if sorted(row.claims) != sorted(unit.claim_aliases) or len(set(row.claims)) != len(
            row.claims
        ):
            raise InvalidReviewError(f"Check exactly the cited claim labels for unit {row.index}.")
        calculation = isinstance(unit, CheckedCalculationDraftUnit) and unit.calculation is not None
        failed = row.support != "supported" or row.correction is not None
        if row.arithmetic != ("checked" if calculation else "none"):
            failed = True
            issues.append(f"Unit {row.index} needs a checked calculation or removal of the result.")
        if failed:
            rejected.append(row.index)
            issues.append(
                f"Earlier unit {row.index} ({unit.text}). {row.reason} {row.correction or ''}".strip()
            )
        rows.append(
            SemanticUnitFactualReview(
                unit_index=row.index,
                decision="unsupported" if failed else "supported",
                claim_aliases=unit.claim_aliases,
                reasons=(row.reason,),
                publication_credits=row.credits,
            )
        )
    for note in result.notes:
        if note.status == "unsafe":
            issues.append(
                f"Earlier note {note.index} ({draft.limitations[note.index]}). {note.reason}"
            )
    for resolution in result.resolutions:
        if (
            len(set(resolution.units)) != len(resolution.units)
            or any(i < 0 or i >= len(draft.units) for i in resolution.units)
            or len(set(resolution.notes)) != len(resolution.notes)
            or any(i < 0 or i >= len(draft.limitations) for i in resolution.notes)
            or (resolution.status == "addressed" and not (resolution.units or resolution.notes))
            or (resolution.status == "removed" and (resolution.units or resolution.notes))
        ):
            raise InvalidReviewError(
                "Identify the current units or notes addressing each concern. Use [] for removal."
            )
        if resolution.status == "open":
            issues.append(concerns[resolution.index])
    if result.outcome in ("unsafe", "unhelpful"):
        issues.append(result.explanation)
    if comparing != (result.preferred is not None):
        raise InvalidReviewError("Compare coverage only when an alternative was supplied.")
    if len(set(result.gap_units)) != len(result.gap_units) or any(
        i < 0 or i >= len(draft.units) for i in result.gap_units
    ):
        raise InvalidReviewError("Identify actual units expressing the missing parts once.")
    gap = bool(result.gap_units) or any(row.status == "gap" for row in result.notes)
    if not issues and (result.outcome == "partial") != gap:
        raise InvalidReviewError(
            "A useful partial must identify a material gap. A complete answer has none."
        )
    factual = SemanticFactualReviewProposal(
        accepted=not issues,
        unit_reviews=tuple(rows),
        reasons=(result.explanation,),
        unsupported_unit_indexes=tuple(rejected),
    )
    return Judgement(
        factual,
        tuple(issues),
        result.outcome,
        result.improvement,
        result.leads,
        tuple(row.index for row in result.notes if row.status == "unsafe"),
        result.omission_note,
        result.preferred,
    )
