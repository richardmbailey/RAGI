"""Correct a direct or claim-based draft. Never let an editor authorise its own change."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from super_rag.retrieval.associative_evidence import session as study
from super_rag.retrieval.associative_evidence.policy import digest
from super_rag.retrieval.semantic_answer_slice import SemanticAnswerRejectedError
from super_rag.semantic.contracts import SemanticTaskKind as Task

from . import exploration, modes
from .preview import prepare
from .publication import release
from .review import EDIT, Edits, InquiryDraft, Reading, Review, canonical, directions, evaluate
from .workflow import _packet
from .writer import Draft, instructions, invoke, ordered

if TYPE_CHECKING:
    from collections.abc import Mapping

    from super_rag.retrieval.semantic_answer_slice import (
        SemanticAnswerDraftProposal,
        SemanticClaimProposal,
        SemanticEvidencePack,
        SemanticVerticalAnswer,
    )

    from .writer import Evidence


def from_claims(
    session: study.Session,
    prefix: str,
    pack: SemanticEvidencePack,
    sources: Mapping[str, Evidence],
    draft: SemanticAnswerDraftProposal,
    claims: Mapping[str, SemanticClaimProposal],
    records: tuple[str, ...],
    inherited: tuple[str, ...],
    limit: int,
    rounds: int,
) -> SemanticVerticalAnswer:
    """Use the ordinary source-closed first draft, then review against the original passages."""
    from super_rag.retrieval.semantic_answer_slice import _render_unit_text

    from .writer import Paragraph

    if session.direct_answer not in modes.CLAIM_BASED or not session.corrections:
        raise ValueError("unregistered claim-based draft")
    if not records or records[-1] not in {receipt for _, receipt in session.writers.values()}:
        raise ValueError("the claim-based writer lacks a receipt")
    proposal = Draft(
        paragraphs=tuple(
            Paragraph(
                text=_render_unit_text(unit, False),
                sources=tuple(
                    dict.fromkeys(a for c in unit.claim_aliases for a in claims[c].evidence_aliases)
                ),
            )
            for unit in draft.units
        )
    )
    session.corrections.limitations = draft.limitations
    study.observe("direct_sources", dict(pack=pack.pack_digest, order=list(pack.evidence_aliases)))
    return assess(session, prefix, pack, sources, proposal, records, inherited, limit, rounds)


def _attempt_error(previous: Reading, edits: Edits) -> str:
    wanted = set(dict(previous.defects))
    supplied = [x.paragraph for x in edits.changes]
    return (
        f"The last edit failed. Submitted paragraph numbers {supplied}. "
        f"Unaddressed objections {sorted(wanted.difference(supplied))}. "
        f"Outside permission {sorted(set(supplied).difference(previous.permitted))}. "
        "Replace each challenged paragraph once. Preserve each sound paragraph. "
        "Avoid unchanged replacements or deleting the entire answer."
    )


def _rebound(previous: Reading, draft: Draft, reopened: dict[str, object], fresh: bool) -> Reading:
    # An editing instruction only. Its old approval and seal can never be reused.
    earlier = reopened["previous_issues"]
    if not isinstance(earlier, dict):
        raise ValueError("missing review history after the lookup")
    issues = {int(i): tuple(v) for i, v in earlier.items()}
    for i, p in enumerate(draft.paragraphs, 1):
        if any(key.startswith("missing-") for key in p.sources):
            issues[i] = (
                *issues.get(i, ()),
                "Replace the lost citation using only current passages.",
            )
    suggestion = reopened["suggestion"] or (reopened["specific_need"] if fresh else None)
    anchor = previous.review.gap.source if previous.review.gap else None
    affected = tuple(
        i
        for i, p in enumerate(previous.draft.paragraphs, 1)
        if fresh and anchor and anchor in p.sources
    )
    return replace(
        previous,
        draft=draft,
        seal="",
        display=None,
        reconsider=affected,
        defects=tuple(sorted(issues.items())),
        review=previous.review.model_copy(update={"addition": suggestion, "gap": None}),
    )


def reconsideration(previous: Review, defects: dict[int, tuple[str, ...]]) -> str:
    """Keep the unchanged candidate separate from the independent check of a conflict."""
    if defects:
        title = "Recheck the arithmetic on the unchanged answer"
        issue = (
            "The previous review approved the science but its arithmetic check failed. "
            "Verify the original operands, roles, signs, operation and actual display afresh. "
            "Retain every calculation. If the review misread the operation, correct the review. "
            "If the answer needs to change, give a specific correction. Check every paragraph."
        )
    else:
        title = "Clarify the conflicting review of this unchanged answer"
        issue = (
            "The previous review judged the text publishable and every paragraph supported, "
            "but reported an open objection. Reassess the full answer, links and previous "
            "corrections independently. Distinguish an open research question from an "
            "unresolved fault in this answer. A useful partial may acknowledge a gap. "
            "Use resolved only if all necessary corrections are satisfied. If there is still "
            "a material problem, identify its consequence and the necessary change or search. "
            "Record any damage as loss. Retain and check every calculation."
        )
    return _packet(
        title,
        dict(
            issue=issue,
            checks=defects,
            earlier_decision=previous.model_dump(mode="json", exclude={"paragraphs"}),
            previous=[p.model_dump(mode="json") for p in previous.paragraphs if p.calculations],
        ),
    )


def assess(
    session: study.Session,
    prefix: str,
    pack: SemanticEvidencePack,
    sources: Mapping[str, Evidence],
    first: Draft,
    initial_records: tuple[str, ...],
    inherited: tuple[str, ...],
    limit: int,
    rounds: int,
    reopened: dict[str, object] | None = None,
) -> SemanticVerticalAnswer:
    budget = session.corrections
    if not budget or session.direct_answer not in modes.BOUNDED or budget.scope != session.scope():
        raise ValueError("missing question revision allowance")
    inherited = tuple(dict.fromkeys((*inherited, *budget.limitations)))
    records = list(initial_records)
    rows = ordered(session, pack, sources)
    inquiry = None
    if isinstance(first, InquiryDraft) and first.gap:
        if session.direct_answer not in modes.INQUIRY or reopened is not None:
            raise ValueError("unexpected question during editing")
        idea = first.gap
        refusal = (
            "unseen location"
            if idea.source and idea.source not in sources
            else exploration._eligible(idea, session.question, rows)
        )
        study.observe("writer_question", dict(gap=idea.model_dump(mode="json"), declined=refusal))
        if not refusal:
            inquiry = idea.model_dump(mode="json")
    first = canonical(first)
    fallback: Reading | None = None

    def examine(
        draft: Draft, *, recovered: bool = False, recheck: Reading | None = None
    ) -> Reading:
        earlier = bool(budget.review_receipts)
        preview = prepare(session, draft, sources, limit)
        body = _packet("Numbered Chat reply", preview.packet(draft))
        body += _packet(
            "Current limitations",
            dict(
                evidence=inherited,
                unresolved=pack.unresolved_requirement_aliases,
                partial_notice="The answer covers the supported parts of the question.",
            ),
        )
        if inquiry and (not earlier or recheck):
            body += _packet(
                "A possible missing premise suggested by the writer (untrusted)", inquiry
            )
        if budget.history:
            body += _packet("Objections and changes to recheck", budget.history)
        body += "\nUse resolution " + ("resolved, open or loss." if earlier else "initial.")
        retain = None
        if recheck:
            if (
                recheck.draft != draft
                or recheck.display != preview.identity
                or recheck.receipt != records[-1]
            ):
                raise ValueError("a review correction cannot change an answer or its links")
            retain = recheck.review
            body += reconsideration(recheck.review, dict(recheck.defects))
        if recovered:
            body += (
                "\nReassess the exact earlier partial on its own after an unsuccessful "
                "expansion. Check that every original limitation still holds.\n"
            )
        study.observe(
            "direct_candidate",
            dict(
                draft=draft.model_dump(mode="json"),
                pack=pack.pack_digest,
                recovered=recovered,
                preceding=records[-1],
                display=preview.identity,
            ),
        )
        result = invoke(
            session,
            f"{prefix}:direct:review:{len(records)}",
            "review",
            directions(session.direct_answer),
            rows,
            Review,
            candidate=body,
        )
        if not isinstance(result.proposal, Review):
            raise ValueError("missing scientific decision")
        records.append(result.invocation_digest)
        reading = evaluate(
            session,
            draft,
            rows,
            result.proposal,
            result.invocation_digest,
            earlier=earlier,
            pack=pack,
            records=tuple(records),
            inherited=inherited,
            limit=limit,
            preview=preview,
            retain=retain,
        )
        if (
            reading.draft != draft
            or reading.review != result.proposal
            or reading.receipt != result.invocation_digest
            or reading.earlier != earlier
            or reading.display != preview.identity
            or rows != ordered(session, pack, sources)
        ):
            raise SemanticAnswerRejectedError("changed candidate, review or sources")
        budget.review_receipts.append(reading.receipt)
        return reading

    def read(draft: Draft, *, recovered: bool = False) -> Reading:
        first_review = examine(draft, recovered=recovered)
        assessment = first_review.review
        if (
            session.direct_answer not in modes.SCRUTINY
            or recovered
            or assessment.decision not in {"complete", "partial"}
            or any(p.finding != "supported" for p in assessment.paragraphs)
        ):
            return first_review
        # An unresolved correction blocks delivery even when every paragraph
        # was approved. Only the reviewer can disambiguate that judgement.
        if first_review.earlier and assessment.resolution == "open" and not first_review.defects:
            reason = "review clarification"
        elif first_review.review_calculation and assessment.resolution == (
            "resolved" if first_review.earlier else "initial"
        ):
            reason = "calculation verification"
        else:
            return first_review
        if budget.take(
            session,
            reason,
            task=Task.factual_review,
            visit=first_review.display,
            detail=dict(first_review.defects) or {"resolution": assessment.resolution},
        ):
            return examine(draft, recheck=first_review)
        if reason == "review clarification":
            from super_rag.retrieval.semantic_answer_slice import _incomplete_review

            raise _incomplete_review("review")
        return first_review

    def publish(checked: Reading) -> SemanticVerticalAnswer:
        return release(session, pack, sources, checked, tuple(records), inherited, limit)

    def conclude(reason: str, *, limited: bool = False) -> SemanticVerticalAnswer:
        session.guard()
        study.observe("revision_stop", dict(reason=reason, **budget.editor_position()))
        if (
            fallback
            and not budget.reconsidered
            and fallback.sound
            and fallback.review.decision == "partial"
            and session.runtime.optional_work_decision(Task.factual_review).admitted
        ):
            budget.reconsidered = True
            budget.history.append(
                dict(
                    final_objections=current.directions(),
                    outcome=current.review.decision,
                    explanation=current.review.explanation,
                    stopped=reason,
                )
            )
            checked = read(fallback.draft, recovered=True)
            if (
                checked.sound
                and checked.review.decision == "partial"
                and checked.display == fallback.display
            ):
                return publish(checked)
        if limited and session.direct_answer in modes.TEXTUAL:
            from super_rag.retrieval.semantic_answer_slice import _incomplete_review

            raise _incomplete_review("revision")
        raise SemanticAnswerRejectedError(reason)

    reserved = False
    if reopened is None:
        budget.start(rounds)
        if not budget.remember(first, sources):
            raise SemanticAnswerRejectedError("repeated initial draft")
        current = read(first)
    else:
        visit = session.revisit
        if (
            not visit
            or not session.revisited
            or budget.outstanding != visit.first.seal
            or not budget.started
            or not budget.lookup
            or visit.records != initial_records
        ):
            raise ValueError("a search cannot reset or replace the recorded correction")
        reserved = not budget.per_step
        fresh = bool(reopened["fresh"])
        if not budget.review_receipts or budget.review_receipts[-1] != visit.first.receipt:
            raise ValueError("missing review before the search")
        budget.finish_lookup(visit.first.seal, fresh=fresh, rounds=rounds)
        budget.history.append({"coverage": reopened})
        current = _rebound(visit.first, first, reopened, fresh)
        if (
            not fresh
            and visit.first.sound
            and visit.first.draft == first
            and reopened["unchanged"]
            and visit.first.review.decision == "partial"
        ):
            fallback = visit.first
        if not current.permitted and not current.expansion:
            return conclude("no new premise for the proposed addition")
        if not session.runtime.optional_work_decision(
            Task.answer_draft, protected_task_kinds=(Task.factual_review,)
        ).admitted:
            return conclude("no remaining reserve for editing and independent review", limited=True)

    retry: str | None = None
    while True:
        session.guard()
        if not reserved and not retry and reopened is None:
            request = current.review
            if current.sound and request.decision == "complete":
                return publish(current)
            if (
                budget.per_step
                and current.sound
                and (request.gap is None or session.direct_answer in modes.INQUIRY)
            ):
                # A useful partial already passed the exact display review. A
                # purely optional addition must not put that answer at risk.
                if request.addition or request.gap:
                    study.observe("direct_optional_deferred", dict(receipt=current.receipt))
                return publish(current)
            if current.sound:
                fallback = current
            elif fallback and (
                request.resolution == "loss"
                or request.decision in {"rewrite", "withhold"}
                or not current.defects
                or current.draft.paragraphs[: len(fallback.draft.paragraphs)]
                != fallback.draft.paragraphs
                or any(i <= len(fallback.draft.paragraphs) for i, _ in current.defects)
            ):
                fallback = None
            if request.decision == "withhold":
                return conclude("the scientific review could not support a correction")
            if budget.can_inquire(session) and request.gap and budget.edits_after_lookup > 0:
                exploration.offer(
                    session, pack, rows, current, tuple(records), 1 + budget.edits_after_lookup
                )
            if not (current.permitted or current.expansion):
                if current.sound:
                    return publish(current)
                return conclude("no specific supported correction was identified")
        if not reserved and not retry:
            if budget.per_step:
                # Check the effective request even on return from a lookup.
                # A fruitless search can change labels without adding evidence.
                remedy = digest(
                    current.defects,
                    current.review.addition,
                    current.reconsider,
                    budget.editor_visit,
                )
            else:
                remedy = digest(current.directions(), session.verification_source)
            if remedy in budget.remedies:
                return conclude("the same remedy already failed on this evidence")
            budget.remedies.add(remedy)

        if not reserved:
            if not budget.take(session, "edit", detail=retry or current.directions()):
                if current.sound and not retry:
                    return publish(current)
                return conclude(
                    "no remaining correction with independent review capacity", limited=True
                )
        reserved = False
        item = dict(
            **current.directions(),
            permitted=current.permitted,
            append=current.expansion,
            previous_failure=retry,
        )
        if reopened is not None:
            item["new_evidence_may_change"] = current.reconsider
            reopened = None
        body = _packet("Earlier version", current.draft.model_dump(mode="json"))
        body += _packet("Requested corrections", item)
        if budget.history:
            body += _packet("Earlier objections to retain", budget.history)
        budget.history.append(item)
        # Keep task IDs unique across visits, counting just the actual editor
        # requests. Earlier planning or retrieval cannot produce an edit ID.
        serial = budget.attempts.count("edit") if budget.per_step else budget.spent
        result = invoke(
            session,
            f"{prefix}:direct:edit:{serial}",
            "edit",
            instructions(session.direct_answer, EDIT),
            rows,
            Edits,
            candidate=body,
        )
        if not isinstance(result.proposal, Edits):
            raise ValueError("invalid correction response")
        records.append(result.invocation_digest)
        edits = result.proposal
        if not edits.changes and not edits.append:
            return conclude("the editor declined to change the answer")
        try:
            draft = current.changed(edits)
        except SemanticAnswerRejectedError:
            if not edits.append and all(
                1 <= c.paragraph <= len(current.draft.paragraphs)
                and c.replacement == current.draft.paragraphs[c.paragraph - 1]
                for c in edits.changes
            ):
                return conclude("the proposed correction changes nothing")
            retry = _attempt_error(current, edits)
            study.observe(
                "revision_edit_failed", dict(reason=retry, **budget.editor_position("attempt"))
            )
            continue
        if not budget.remember(draft, sources):
            return conclude("the edit repeats a previous candidate")
        item["original_wording_and_sources"] = {
            c.paragraph: current.draft.paragraphs[c.paragraph - 1].model_dump(mode="json")
            for c in edits.changes
        }
        item["changed"] = [c.paragraph for c in edits.changes]
        item["appended"] = len(edits.append)
        retry = None
        current = read(draft)
