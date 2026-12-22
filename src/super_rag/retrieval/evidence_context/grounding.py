"""Check the local backing for each finding without deciding the meaning of the words."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from super_rag.retrieval.answer_verification.review import Anchor, EvidenceReview, Unit
from super_rag.retrieval.answer_verification.validation import InvalidReviewError

from .binding import authenticate, interval, overlaps
from .lines import Reading

if TYPE_CHECKING:
    from super_rag.retrieval.semantic_answer_slice import (
        SemanticAnswerSliceEvidence as Evidence,
    )
    from super_rag.retrieval.semantic_answer_slice import (
        SemanticClaimProposal as Claim,
    )

VERSION = "answer-verification-context.v1"

Role = Literal["subject", "finding", "measure", "comparison", "condition", "qualification", "link"]


class Basis(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence: str = Field(pattern=r"^E[1-9][0-9]{0,3}$")
    quote: str = Field(min_length=1, max_length=1200, pattern=r"\S")
    roles: tuple[Role, ...] = Field(min_length=1, max_length=7)


class ContextUnit(Unit):
    needs: tuple[Role, ...] = Field(max_length=7)
    basis: tuple[Basis, ...] = Field(max_length=32)


class ContextReview(EvidenceReview):
    units: tuple[ContextUnit, ...] = Field(min_length=1, max_length=100)


RULES = """
For each unit identify the premises it actually needs. In needs include subject (what this
is about) and finding (what the source establishes) for every unit. Add measure for a quantity
or definition, comparison for the baseline or contrast, condition for limits such as place,
sample or timing, qualification for a caveat or exception and link for the evidence connecting
separate accounts when applicable. Check every instance of each role, including explicit
premises of an inference. For a gap, identify the actual record and what it does establish.

In basis give the E label and a short unique contiguous quote copied exactly from that passage
for each necessary premise, with the roles it supports. A quote may cover several roles.
Use several separate quotes for a split sentence. Never splice words, invent a quote or give
a C label in place of an E label. On a supported unit every necessary role must be grounded
in that unit's own cited passages. Include the evidence that defines a quantity alongside
the observation. Inspect the full passages for limits and contradictory evidence.
If a needed line is missing or shortened, do not infer its contents. Explain any resulting
defect, give only the real basis available (or []) and use improvement and leads for repairs.
The order guide below is about possible line breaks only. Check the meaning independently.
"""


def _missing(
    key: str,
    row: ContextUnit,
    inventory: Mapping[str, Claim],
    text: str,
    leads: list[Anchor],
) -> str:
    existing = [name for name, c in inventory.items() if key in c.evidence_aliases]
    if existing:
        return f"Cite {key} here using {' or '.join(existing[:3])} if relevant."
    # Only the native words may become a suggested extract. New anchors are
    # checked again and can be used only in a newly written and reviewed draft.
    if len(leads) < 4 and 0 < len(text) <= 1200 and not any(a.evidence == key for a in leads):
        leads.append(Anchor(unit=row.index, evidence=key, quote=text))
    return f"Missing premise from {key}. Cite the needed source here or narrow the statement."


def ground(
    result: ContextReview,
    reading: Reading,
    inventory: Mapping[str, Claim],
    evidence: Mapping[str, Evidence],
) -> ContextReview:
    """A mismatch can veto a positive reading. It can never change a rejection into support."""
    authenticate(reading, evidence)
    rows = []
    leads = list(result.leads)
    for row in result.units:
        if not set(row.claims) <= inventory.keys():
            raise InvalidReviewError("Unknown cited claim in context check.")
        cited = {key for name in row.claims for key in inventory[name].evidence_aliases}
        problems = []
        roles: set[Role] = set()
        if not {"subject", "finding"} <= set(row.needs):
            problems.append("Identify both the subject and the finding with their evidence.")
        for part in row.basis:
            key = part.evidence
            item = evidence.get(key)
            if not item or " ".join(part.quote.split()) not in " ".join(item.source_text.split()):
                raise InvalidReviewError("Untraceable source quotation in context check.")
            span = interval(item.source_text, part.quote)
            if not span:
                problems.append(f"The quoted words in {key} are ambiguous.")
                continue
            if key in reading.clipped:
                problems.append(f"The line in {key} was shortened. Use other complete evidence.")
                continue
            if key not in cited:
                problems.append(
                    _missing(key, row, inventory, item.source_text[slice(*span)], leads)
                )
            for group in overlaps(reading, key, span):
                if not group.bounded:
                    problems.append(
                        f"Check the incomplete statement at {key}. Use a complete source."
                    )
                    continue
                for piece in group.parts:
                    if piece.key not in cited and piece.key != key:
                        original = evidence[piece.key].source_text[piece.start : piece.end]
                        problems.append(_missing(piece.key, row, inventory, original, leads))
            roles.update(part.roles)
        if uncovered := set(row.needs) - roles:
            problems.append("No cited basis for " + ", ".join(sorted(uncovered)) + ".")
        if problems and row.support == "supported":
            reason = " ".join(dict.fromkeys(problems))
            row = row.model_copy(
                update=dict(
                    support="uncited",
                    reason="The cited evidence does not establish all the required premises.",
                    correction=(reason + " " + (row.correction or ""))[:900].strip(),
                )
            )
        rows.append(row)
    return result.model_copy(update=dict(units=tuple(rows), leads=tuple(leads)))
