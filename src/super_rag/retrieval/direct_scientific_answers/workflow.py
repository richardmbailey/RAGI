"""A single review, at most one targeted correction, and a fresh reading after any change."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from super_rag.retrieval.associative_evidence import session as study
from super_rag.retrieval.direct_scientific_answers import modes as direct_modes
from super_rag.retrieval.semantic_answer_slice import SemanticAnswerRejectedError
from super_rag.semantic.contracts import SemanticTaskKind as Task

from .publication import release
from .review import EDIT, Edits, Reading, Review, canonical, directions, evaluate
from .writer import Draft, instructions, invoke, ordered

if TYPE_CHECKING:
    from collections.abc import Mapping

    from super_rag.retrieval.semantic_answer_slice import (
        SemanticEvidencePack,
        SemanticVerticalAnswer,
    )

    from .writer import Evidence


def _packet(label: str, value: object) -> str:
    return "\n" + label + "\n" + json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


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
    records = list(initial_records)

    def read(draft: Draft, earlier: Reading | None = None, *, recovered: bool = False) -> Reading:
        rows = ordered(session, pack, sources)
        body = _packet("Current candidate", draft.model_dump(mode="json"))
        if reopened and not earlier:
            body += "\nReassess the earlier candidate after a bounded search. There may be no new material. "
            body += "Missing identifiers require a citation correction. Do not assume the gap was filled. "
            body += "If important new evidence can improve the reply, give precise changes or an addition.\n"
        if reopened:
            body += _packet("Earlier objections to recheck", reopened)
        if earlier:
            if not recovered:
                body += _packet(
                    "Earlier version for comparison", earlier.draft.model_dump(mode="json")
                )
            else:
                body += "\nReconsider the earlier partial answer on its own after an unsuccessful addition.\n"
            body += _packet("Objections and suggested changes to recheck", earlier.directions())
        study.observe(
            "direct_candidate",
            dict(
                draft=draft.model_dump(mode="json"),
                pack=pack.pack_digest,
                recovered=recovered,
                preceding=records[-1],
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
        records.append(result.invocation_digest)
        if not isinstance(result.proposal, Review):
            raise ValueError("missing scientific decision")
        reading = evaluate(
            session,
            draft,
            rows,
            result.proposal,
            result.invocation_digest,
            earlier=bool(earlier or reopened),
            pack=pack,
            records=tuple(records),
            inherited=inherited,
            limit=limit,
        )
        if (
            reading.draft != draft
            or reading.review != result.proposal
            or reading.receipt != result.invocation_digest
            or reading.earlier != bool(earlier or reopened)
            or rows != ordered(session, pack, sources)
        ):
            raise SemanticAnswerRejectedError(
                "assessment differs from the reviewed candidate or decision"
            )
        return reading

    original = read(canonical(first))
    # A second opinion on identical wording cannot by itself repair a rejection.
    # Require an actionable correction before retaining any previously disputed text.
    if reopened and session.revisit and not session.revisit.first.sound:
        prior = session.revisit.first
        if original.sound or not dict(prior.defects).keys() <= dict(original.defects).keys():
            raise SemanticAnswerRejectedError("an earlier objection lacks an explicit correction")
    if session.direct_answer == "explore" and not reopened:
        from .exploration import offer

        offer(session, pack, ordered(session, pack, sources), original, tuple(records), rounds)
    final = original
    request = original.review
    warranted = (
        request.decision in {"correct", "rewrite"}
        or bool(original.defects)
        or (request.decision == "partial" and original.expansion)
    )
    if (
        session.direct_answer in direct_modes.CORRECT
        and rounds > (0 if reopened else 1)
        and warranted
        and request.decision != "withhold"
        and (original.permitted or original.expansion)
    ):
        session.guard()
        reserve = session.runtime.optional_work_decision(
            Task.answer_draft, protected_task_kinds=(Task.factual_review,)
        )
        study.observe(
            "direct_revision",
            dict(
                permitted=original.permitted,
                append=original.expansion,
                admitted=reserve.admitted,
                seal=original.seal,
            ),
        )
        if reserve.admitted:
            packet = _packet("Earlier version", original.draft.model_dump(mode="json"))
            if reopened:
                packet += _packet("Objections before the further search", reopened)
            packet += _packet(
                "Requested corrections",
                dict(
                    **original.directions(), permitted=original.permitted, append=original.expansion
                ),
            )
            result = invoke(
                session,
                f"{prefix}:direct:edit",
                "edit",
                instructions(session.direct_answer, EDIT),
                ordered(session, pack, sources),
                Edits,
                candidate=packet,
            )
            if not isinstance(result.proposal, Edits):
                raise ValueError("invalid proposed changes")
            records.append(result.invocation_digest)
            declined = (
                original.sound
                and request.decision == "partial"
                and not result.proposal.changes
                and not result.proposal.append
            )
            if not declined:
                final = read(original.changed(result.proposal), original)
            # Only a separately approved partial may be reconsidered. A rejected
            # assertion, invalid response or timeout has no fallback path.
            if (
                (declined or not final.sound)
                and original.sound
                and original.review.decision == "partial"
                and session.runtime.optional_work_decision(Task.factual_review).admitted
            ):
                final = read(original.draft, final, recovered=True)
                if final.review.decision != "partial":
                    raise SemanticAnswerRejectedError("reconsideration cannot upgrade a partial")
            elif declined:
                raise SemanticAnswerRejectedError(
                    "insufficient budget to reconsider the previous answer"
                )
    if not final.sound:
        raise SemanticAnswerRejectedError("unresolved scientific objections or source checks")
    return release(session, pack, sources, final, tuple(records), inherited, limit)
