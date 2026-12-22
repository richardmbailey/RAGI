"""Plan one local search from an identified scientific gap and reopen the same candidate."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING

from super_rag.retrieval.associative_evidence import search
from super_rag.retrieval.associative_evidence import session as study
from super_rag.retrieval.associative_evidence.policy import digest
from super_rag.retrieval.semantic_answer_slice import SemanticUsefulnessActionError
from super_rag.retrieval.sufficiency import FollowUpProposal
from super_rag.runtime.budget import RunnerStage
from super_rag.semantic.contracts import SemanticTaskKind as Task

from . import modes
from .writer import Draft, Paragraph, occurrence

if TYPE_CHECKING:
    from super_rag.retrieval.semantic_answer_slice import SemanticEvidencePack

    from .review import Gap, Reading
    from .writer import Evidence


def coherence(session: study.Session, rows: tuple[Evidence, ...]) -> tuple[Evidence, ...]:
    """Group by first document appearance, then by native order. Keep every selected word."""
    ranks: dict[str, int] = {}

    def key(row: Evidence) -> tuple[int, int, int]:
        p = session.resolve(row.source_artifact_id).passage
        rank = ranks.setdefault(row.document_id, len(ranks))
        return (rank, p.page, p.order) if p else (rank, 0, 0)

    return tuple(sorted(rows, key=key))


def remap(
    draft: Draft, former: dict[str, str], rows: tuple[Evidence, ...]
) -> tuple[Draft, dict[str, str]]:
    """Never transfer an E number to new words or a similar occurrence in another edition."""
    available = {occurrence(e): e.evidence_alias for e in rows}
    if len(available) != len(rows) or len(set(former.values())) != len(former):
        raise ValueError("ambiguous source after further reading")
    mapping = {label: available[ref] for label, ref in former.items() if ref in available}
    # Missing links force a local citation correction. No automatic reattachment.
    return Draft(
        paragraphs=tuple(
            Paragraph(text=p.text, sources=tuple(mapping.get(a, "missing-" + a) for a in p.sources))
            for p in draft.paragraphs
        )
    ), mapping


def newly_read(previous: tuple[tuple[str, str], ...], rows: tuple[Evidence, ...]) -> list[str]:
    """Trimming an already disclosed passage is a link change, not a new premise."""
    earlier = dict(previous)
    return [
        row.evidence_alias
        for row in rows
        if row.source_artifact_id not in earlier
        or row.source_text not in earlier[row.source_artifact_id]
    ]


@dataclass(frozen=True)
class Revisit:
    first: Reading
    references: tuple[tuple[str, str], ...]
    proposal: FollowUpProposal
    records: tuple[str, ...]
    anchor: str | None
    adjacent: bool
    supplied: tuple[tuple[str, str], ...] = ()

    def binding(self, session: study.Session) -> str:
        return digest(
            session.scope(),
            self.first.seal,
            self.first.draft.model_dump(mode="json"),
            self.first.review.model_dump(mode="json"),
            self.first.defects,
            self.references,
            self.proposal.model_dump(mode="json"),
            self.records,
            self.anchor,
            self.adjacent,
            *((self.supplied,) if session.direct_answer in modes.STEPWISE else ()),
        )

    def require(self, session: study.Session) -> None:
        session.guard()
        if (
            session.direct_answer not in modes.LOOKUP
            or session.revisit is not self
            or session.revisited
            or session.revisit_digest != self.binding(session)
        ):
            raise ValueError("unregistered or repeated direct search")

    def reopen(
        self, session: study.Session, rows: tuple[Evidence, ...]
    ) -> tuple[Draft, dict[str, object]]:
        self.require(session)
        draft, links = remap(self.first.draft, dict(self.references), rows)
        session.revisited = True

        def relabel(text: str) -> str:
            return re.sub(r"\bE\d+\b", lambda m: links.get(m[0], "unavailable"), text)

        gap = self.first.review.gap
        assert gap
        changes: dict[str, object] = {
            "specific_need": relabel(gap.need),
            "previous_issues": {
                n: [relabel(item) for item in details] for n, details in self.first.defects
            },
            "suggestion": relabel(self.first.review.addition or ""),
        }
        fresh = (
            newly_read(self.supplied, rows)
            if session.direct_answer in modes.STEPWISE
            else [e.evidence_alias for e in rows if e.evidence_alias not in links.values()]
        )
        study.observe(
            "direct_reopened",
            dict(
                links=links,
                prior=self.first.seal,
                query=self.proposal.query,
                fresh=fresh,
            ),
        )
        if session.corrections:

            def rebound(value: object) -> object:
                # Keep quoted historical wording intact. E numbers in feedback and
                # identity lists must resolve only to the current source occurrences.
                if isinstance(value, str):
                    return relabel(value)
                if isinstance(value, dict):
                    return {k: v if k == "text" else rebound(v) for k, v in value.items()}
                if isinstance(value, (list, tuple)):
                    return [rebound(v) for v in value]
                return value

            session.corrections.history = [
                {k: rebound(v) for k, v in objection.items()}
                for objection in session.corrections.history
            ]
            if session.direct_answer in modes.INQUIRY:
                changes.update(
                    search_terms=self.proposal.query,
                    result="Check these new passages against the original question."
                    if fresh
                    else (
                        "No new eligible text reached this edit. Do not infer absence. "
                        "Keep supported content and acknowledge what remains unresolved."
                    ),
                )
            changes.update(
                fresh=fresh,
                unchanged=self.references == tuple((e.evidence_alias, occurrence(e)) for e in rows),
            )
        return draft, changes


_TIME = re.compile(r"(?<![\w:])([01]?\d|2[0-3]):([0-5]\d)(?![\w:])")


def _query(query: str) -> str:
    """Keep the same local index terms for clock times. All other colons still fail."""
    plain = unicodedata.normalize("NFKC", search._terms(query))
    return _TIME.sub(r"\1 \2", plain)


def _eligible(gap: Gap, question: str, rows: tuple[Evidence, ...]) -> str:
    if gap.location not in {"adjacent", "document", "selection"}:
        return "address within current material"
    if gap.location != "selection" and not gap.source:
        return "unspecified original"
    query = _query(gap.query)
    if (
        not search._PLAIN.fullmatch(query)
        or search._ACTION.search(query)
        or len(search._words(query)) > 32
    ):
        return "invalid search terms"
    if search._normal(question) == search._normal(query):
        return "question already searched"
    terms = search._clues(query)
    material = " ".join(
        row.source_text for row in rows if not gap.source or row.evidence_alias == gap.source
    )
    if not terms or not terms.intersection(search._clues(material + " " + question)):
        return "unconnected search"
    return ""


def offer(
    session: study.Session,
    pack: SemanticEvidencePack,
    rows: tuple[Evidence, ...],
    first: Reading,
    records: tuple[str, ...],
    rounds: int,
) -> None:
    """Reuse the ordinary executor for admission, duplicate checks and re-assessment."""
    session.guard()
    if session.revisit or session.revisited or session.direct_answer not in modes.LOOKUP:
        raise ValueError("invalid further search")
    gap = first.review.gap
    if not gap or first.review.decision in {"complete", "withhold"}:
        return
    reason = _eligible(gap, session.question, rows)
    if not reason and search._normal(gap.query) in session.direct_queries:
        reason = "query already tried"
    if not reason and (
        rounds < 2
        or not session.control
        or session.control.ledger.available_for(RunnerStage.retrieval) <= 0
        or not session.runtime.optional_work_decision(
            Task.evidence_assessment,
            protected_task_kinds=(Task.factual_review, Task.answer_draft, Task.factual_review),
        ).admitted
    ):
        reason = "no time for admission, correction and review"
    study.observe(
        "direct_gap", dict(gap=gap.model_dump(mode="json"), declined=reason, seal=first.seal)
    )
    if reason:
        return
    anchor = next((row for row in rows if row.evidence_alias == gap.source), None)
    if gap.source and anchor is None:
        raise ValueError("unseen gap location")
    documents = (anchor.document_id,) if anchor and gap.location != "selection" else ()
    related = (
        tuple(
            item.requirement_alias
            for item in pack.requirement_coverage
            if gap.source and gap.source in item.evidence_aliases
        )
        or pack.requirement_aliases
    )
    requirements = tuple(key for key, alias in session.needs.items() if alias in related)
    if not requirements:
        raise ValueError("missing question scope")
    proposal = FollowUpProposal(
        proposal_id="direct-" + first.seal[7:31],
        query=_query(gap.query),
        requirement_ids=requirements,
        document_ids=documents,
    )
    resume = Revisit(
        first,
        tuple((row.evidence_alias, occurrence(row)) for row in rows),
        proposal,
        records,
        anchor.source_artifact_id if anchor else None,
        gap.location == "adjacent",
        tuple((row.source_artifact_id, row.source_text) for row in rows)
        if session.direct_answer in modes.STEPWISE
        else (),
    )
    compositions = 1
    if session.corrections:
        if not session.corrections.take(
            session, "missing evidence", coverage=True, detail=gap.model_dump(mode="json")
        ):
            return
        session.corrections.outstanding = first.seal
        if session.direct_answer in modes.INQUIRY:
            # Preserve the passages the reviewer actually saw, including
            # additions. Re-admission can still remove a superseded source.
            previous = tuple(key for key, _ in resume.supplied)
            session.corrections.reading_priority = previous
            session.corrections.supplements = tuple(
                g for g in session.corrections.supplements if set(g).isdisjoint(previous)
            )
        compositions += sum(":direct:edit:" in name for name in session.raw_responses)
        if session.corrections.per_step:
            compositions += session.corrections.attempts.count("draft closure")
    session.revisit = resume
    session.revisit_digest = resume.binding(session)
    raise SemanticUsefulnessActionError(
        "retrieve_named_gap",
        (gap.need,),
        missing_requirement_aliases=related,
        composition_count=compositions,
        private_review=True,
    )
