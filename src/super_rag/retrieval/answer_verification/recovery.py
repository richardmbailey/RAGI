"""Give the writer specific objections. Only a fresh review can authorise a different answer."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from super_rag.retrieval import semantic_answer_slice as answers
from super_rag.retrieval.associative_evidence import session as study
from super_rag.retrieval.associative_evidence.policy import digest, exact_digest
from super_rag.semantic.contracts import SemanticTaskKind as Task

from .material import MaterialError
from .process import Checked, Verification
from .review import REVISION, Anchor

Draft = answers.SemanticAnswerDraftProposal
Claims = answers.SemanticClaimExtractionProposal
Answer = answers.SemanticVerticalAnswer


def new_anchors(
    leads: Iterable[Anchor],
    draft: Draft,
    claims: dict[str, answers.SemanticClaimProposal],
    evidence: dict[str, answers.SemanticAnswerSliceEvidence],
    maximum: int,
) -> tuple[answers.SemanticClaimProposal, ...]:
    """Find exact words in the current fitted evidence. Never import the reviewer's interpretation."""
    known = {(key, c.exact_quote) for c in claims.values() for key in c.evidence_aliases}
    aliases = set(claims)
    extra: list[answers.SemanticClaimProposal] = []
    number = len(aliases) + 1
    for lead in leads:
        if len(aliases) >= maximum or len(extra) >= 4:
            break
        source = evidence.get(lead.evidence)
        if (
            not 0 <= lead.unit < len(draft.units)
            or not source
            or source.evidence_alias != lead.evidence
            or exact_digest(source.source_text) != source.source_digest
            or lead.quote not in source.source_text
            or (lead.evidence, lead.quote) in known
        ):
            continue
        while f"C{number}" in aliases:
            number += 1
        extra.append(
            answers.SemanticClaimProposal(
                claim_alias=f"C{number}",
                text=lead.quote,
                exact_quote=lead.quote,
                evidence_aliases=(lead.evidence,),
                requirement_aliases=draft.units[lead.unit].requirement_aliases,
            )
        )
        known.add((lead.evidence, lead.quote))
        aliases.add(f"C{number}")
    return tuple(extra)


@dataclass(frozen=True)
class Alternative:
    draft: Draft
    claims: Claims
    previously_supported: bool


def _subset(draft: Draft, checked: Checked) -> Draft | None:
    dropped = {i for row in checked.readings for i in row.factual.unsupported_unit_indexes}
    excluded = {i for row in checked.readings for i in row.unsafe_notes}
    keep = tuple(u for i, u in enumerate(draft.units) if i not in dropped)
    if not keep or not (dropped or excluded):
        return None
    notes = tuple(n for i, n in enumerate(draft.limitations) if i not in excluded)
    omission = next((row.omission_note for row in checked.readings if row.omission_note), None)
    if omission and omission not in notes:
        if len(notes) >= 20:
            return None
        notes += (omission,)
    return draft.model_copy(update={"units": keep, "limitations": notes})


@dataclass
class Revision:
    verifier: Verification
    rounds: int
    limit: int
    requirements: dict[str, answers.SemanticAnswerRequirement]
    concerns: tuple[str, ...] = ()
    seen: set[str] = field(default_factory=set)
    reserve: Alternative | None = None
    recovered: bool = False
    cycle: int = 0
    failed_closure: set[str] = field(default_factory=set)

    _rechecks: tuple[str, ...] = field(init=False, default=())

    def _reader_questions(self) -> tuple[str, ...]:
        return self._rechecks if self.verifier.session.scientific_synthesis else self.concerns

    def _can_revise(self, serial: int) -> bool:
        return (
            serial < min(3, self.rounds)
            and self.verifier.session.runtime.optional_work_decision(
                Task.answer_draft,
                protected_task_kinds=(Task.factual_review, Task.factual_review),
            ).admitted
        )

    def _recover(self, reason: str) -> Answer:
        """No old approval is transferable, even to the identical earlier words."""
        v = self.verifier
        v.session.guard()
        alt = self.reserve
        if alt is None or self.recovered:
            study.observe("withheld", dict(reason=reason))
            raise answers.SemanticAnswerRejectedError("The proposed answer lacks verified support.")
        self.recovered = True
        if not v.session.runtime.optional_work_decision(
            Task.factual_review, protected_task_kinds=(Task.factual_review,)
        ).admitted:
            raise answers._incomplete_review("revision")
        study.observe("reconsider", dict(reason=reason, earlier=alt.previously_supported))
        v.alternative = None
        v.claims = alt.claims
        answers._validate_claim_closure(v.claims, v.evidence, self.requirements)
        checked = v.check(alt.draft, 4, self._reader_questions())
        return v.release(alt.draft, checked)

    def _feedback(self, draft: Draft, extra: tuple[str, ...]) -> tuple[str, ...]:
        return (
            REVISION,
            "Earlier draft " + draft.model_dump_json(),
            *dict.fromkeys(self.concerns + extra),
        )

    def invalid(
        self, draft: Draft, serial: int, error: answers.SemanticAnswerRejectedError
    ) -> Answer | tuple[str, ...]:
        """Only a local source or draft check reached this point. A service failure ends the request."""
        study.observe("mechanical", dict(serial=serial, reason=str(error)))
        key = digest(draft.model_dump(mode="json"))
        if self.reserve is not None or key in self.failed_closure or not self._can_revise(serial):
            return self._recover("mechanical")
        self.failed_closure.add(key)
        return self._feedback(draft, (str(error),))

    def consider(self, draft: Draft, serial: int, claims: Claims) -> Answer | tuple[str, ...]:
        v = self.verifier
        v.session.guard()
        if self.recovered or serial <= self.cycle or serial > min(3, self.rounds):
            raise answers._incomplete_review("revision")
        self.cycle = serial
        v.claims = claims
        key = digest(
            [(answers._render_unit_text(u, v.layout), u.claim_aliases) for u in draft.units],
            draft.limitations,
        )
        if key in self.seen:
            return self._recover("repeated")
        self.seen.add(key)
        if self.reserve and self.reserve.previously_supported:
            v.alternative = self.reserve.draft
        try:
            checked = v.check(draft, serial, self._reader_questions())
        except MaterialError as exc:
            return self.invalid(draft, serial, exc)

        suggestions = tuple(dict.fromkeys(j.improvement for j in checked.readings if j.improvement))
        leads = tuple(a for row in checked.readings for a in row.leads)
        if not checked.problems:
            if any(row.preferred == "alternative" for row in checked.readings):
                return self._recover("loss_of_coverage")
            if checked.complete or not (suggestions or leads) or not self._can_revise(serial):
                return v.release(draft, checked)
            if (
                not self.reserve
                or not self.reserve.previously_supported
                or any(row.preferred == "current" for row in checked.readings)
            ):
                self.reserve = Alternative(draft, claims, True)
        else:
            self.concerns = tuple(dict.fromkeys(self.concerns + checked.problems))
            if v.session.scientific_synthesis:
                from super_rag.retrieval.scientific_synthesis.policy import rechecks

                self._rechecks = rechecks(draft, checked, self._rechecks)
            if max(len(self.concerns), len(self._rechecks)) > 100:
                raise answers._incomplete_review("revision")
            if self.reserve is None:
                subset = _subset(draft, checked)
                if subset:
                    self.reserve = Alternative(subset, claims, False)
            if not self._can_revise(serial):
                return self._recover("rounds_or_reserve")

        additions = new_anchors(leads, draft, v.inventory, v.evidence, self.limit)
        if additions:
            if v.session.context is not None:
                from super_rag.retrieval.evidence_context.binding import attach

                additions = attach(v.session.context_reading, v.evidence, Claims(claims=additions)).claims
            v.claims = Claims(claims=claims.claims + additions)
            answers._validate_claim_closure(v.claims, v.evidence, self.requirements)
            suggestions += (
                "Additional checked source extracts "
                + ", ".join(f"{c.claim_alias} from {c.evidence_aliases[0]}" for c in additions),
            )
        study.observe(
            "revise",
            dict(
                serial=serial,
                concerns=self.concerns,
                suggestions=suggestions,
                extracts=[c.model_dump(mode="json") for c in additions],
            ),
        )
        return self._feedback(draft, suggestions)
