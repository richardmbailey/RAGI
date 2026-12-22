"""Track corrections made during a question, including attempts that fail."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from super_rag.retrieval.associative_evidence import session as study
from super_rag.retrieval.associative_evidence.policy import digest
from super_rag.retrieval.semantic_answer_slice import SemanticAnswerRejectedError
from super_rag.semantic.contracts import SemanticTaskKind as Task

from . import modes

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .writer import Draft, Evidence


def identity(draft: Draft, sources: Mapping[str, Evidence]) -> str:
    """Renaming or reordering citations alone cannot turn a rejection into a new answer."""
    from .writer import occurrence

    return digest(
        tuple(
            (
                p.text,
                sorted(
                    occurrence(sources[a]) if a in sources else "absent:" + a for a in p.sources
                ),
            )
            for p in draft.paragraphs
        )
    )


# Only the application names a loop. Neither a different objection nor a new
# paragraph from the reviewer can allocate an extra attempt.
_LOOPS = {
    "question interpretation": ("planning", Task.question_plan),
    "question anchor": ("planning", Task.question_plan),
    "evidence assessment": ("assessment", Task.evidence_assessment),
    "claim closure": ("claims", Task.claim_extraction),
    "draft closure": ("drafting", Task.answer_draft),
    "edit": ("editing", Task.answer_draft),
    "calculation verification": ("calculation", Task.factual_review),
    "review clarification": ("clarification", Task.factual_review),
    "restore display": ("display", Task.answer_draft),
    "initial coverage": ("lookup", Task.answer_draft),
    "missing evidence": ("lookup", Task.answer_draft),
}


@dataclass(slots=True)
class _Visit:
    number: int
    used: int = 0


@dataclass(slots=True)
class Corrections:
    scope: tuple[str | bool, ...]
    maximum: int = modes.MAX_REVISIONS
    per_step: bool = False
    attempts: tuple[str, ...] = ()
    lookup: bool = False
    started: bool = False
    limitations: tuple[str, ...] = ()
    outstanding: str = ""
    seen: set[str] = field(default_factory=set)
    review_receipts: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    history: list[dict[str, object]] = field(default_factory=list)
    remedies: set[str] = field(default_factory=set)
    supplements: tuple[tuple[str, ...], ...] = ()
    reading_priority: tuple[str, ...] = ()
    reading_limit: int = 64
    focus_hits: frozenset[str] = frozenset()
    reconsidered: bool = False
    _visits: dict[str, dict[object, _Visit]] = field(default_factory=dict, init=False, repr=False)
    _editor: _Visit = field(default_factory=lambda: _Visit(1), init=False)
    _compositions_left: int = field(default=0, init=False)

    @property
    def spent(self) -> int:
        """Chronological count for audit and unique task IDs."""
        return len(self.attempts)

    @property
    def edits_left(self) -> int:
        if self.per_step:
            return max(0, min(self.maximum - self._editor.used, self._compositions_left))
        return max(0, self.maximum - self.spent)

    @property
    def edits_after_lookup(self) -> int:
        """Allow a new visit only if the request can still afford a composition."""
        return min(self.maximum, self._compositions_left) if self.per_step else self.edits_left

    @property
    def editor_visit(self) -> int:
        return self._editor.number

    def editor_position(self, key: str = "spent") -> dict[str, object]:
        if self.per_step:
            return {
                "loop": "editing",
                "visit": self._editor.number,
                key: self._editor.used,
                "total": self.spent,
            }
        return {key: self.spent}

    def start(self, rounds: int) -> None:
        if self.started or self.outstanding or rounds < 1:
            raise SemanticAnswerRejectedError("a new draft cannot restart this question")
        self.started = True
        if self.per_step:
            # The caller already subtracted failed full drafts. Keep this
            # profile-owned resource separate from the editor's local count.
            self._compositions_left = rounds - 1
        else:
            self.maximum = min(self.maximum, self.spent + rounds - 1)

    def finish_lookup(self, seal: str, *, fresh: bool, rounds: int) -> None:
        """Only an authenticated handover with new evidence opens a new editing visit."""
        with self._lock:
            if not self.started or not seal or self.outstanding != seal or not self.lookup:
                raise ValueError("no matching correction awaiting evidence")
            self.outstanding = ""
            if self.per_step:
                self._compositions_left = min(self._compositions_left, max(0, rounds))
                if fresh:
                    self._editor = _Visit(self._editor.number + 1)

    def can_inquire(self, session: study.Session) -> bool:
        """A question about a drafted interpretation can arise after initial coverage."""
        if session.direct_answer not in modes.INQUIRY:
            return not self.lookup
        return bool(
            self.per_step
            and self.started
            and self.edits_after_lookup > 0
            and not self.outstanding
            and not self.reconsidered
            and "missing evidence" not in self.attempts
        )

    def _counter(
        self,
        reason: str,
        task: Task,
        coverage: bool,
        visit: object | None,
        *,
        separate_inquiry: bool,
    ) -> tuple[str, _Visit, int]:
        limit = min(self.maximum, modes.MAX_REVISIONS)
        if not self.per_step:
            # The sealed pilot charged all corrective actions to the question.
            return "question", _Visit(1, self.spent), limit
        if reason not in _LOOPS:
            raise ValueError("unregistered correction")
        loop, expected = _LOOPS[reason]
        if task != expected or coverage != (loop == "lookup"):
            raise ValueError("wrong correction route")
        if visit is not None and loop not in {"assessment", "calculation", "clarification"}:
            raise ValueError("only scoped readers can own an assessment visit")
        if separate_inquiry:
            loop = "inquiry"
            limit = min(limit, 1)
        if loop == "editing":
            return loop, self._editor, limit
        if loop in {"lookup", "display", "calculation", "clarification"}:
            limit = min(limit, 1)
        # Parallel readers retain their own token across all attempts in the
        # same assessment. A different reader may finish while one is retrying.
        visits = self._visits.setdefault(loop, {})
        return loop, visits.setdefault(visit, _Visit(len(visits) + 1)), limit

    def _denial(
        self,
        session: study.Session,
        loop: str,
        counter: _Visit,
        limit: int,
        coverage: bool,
        task: Task,
    ) -> str:
        session.guard()
        if self.scope != session.scope() or self is not session.corrections:
            raise ValueError("the correction allowance belongs to a different question")
        if self.outstanding and task != Task.evidence_assessment:
            return "pending evidence request"
        if self.reconsidered and loop != "display":
            return "earlier answer already reconsidered"
        if loop in {"calculation", "clarification"} and (
            not self.started or session.direct_answer not in modes.SCRUTINY
        ):
            return "no review correction available"
        if loop == "inquiry":
            if not self.can_inquire(session):
                return "no additional inquiry available"
        elif coverage and (
            self.lookup or (self.started and session.direct_answer in modes.INQUIRY)
        ):
            return "lookup already attempted"
        if counter.used >= limit:
            return "step limit" if self.per_step else "question limit"
        if loop == "editing" and self._compositions_left <= 0:
            return "composition limit"
        if loop == "display":
            # No model work. The display code requires a current approval and
            # resolves every source before comparing the rebuilt digest.
            return ""
        next_task = Task.evidence_assessment if coverage else task
        reserve: tuple[Task, ...] = (Task.factual_review,)
        if next_task != Task.answer_draft:
            reserve = (Task.answer_draft, *reserve)
            if (
                not self.started
                and session.direct_answer in modes.CLAIM_BASED
                and next_task != Task.claim_extraction
            ):
                reserve = (Task.claim_extraction, *reserve)
            if next_task == Task.question_plan:
                reserve = (Task.answer_contract_review, Task.evidence_assessment, *reserve)
        if coverage and not self.started:
            # The pre-draft proposer may have to ask the reader for search terms.
            reserve = (next_task, *reserve)
            next_task = Task.follow_up
        decision = session.runtime.optional_work_decision(next_task, protected_task_kinds=reserve)
        return "" if decision.admitted else getattr(decision, "reason", "insufficient reserve")

    def take(
        self,
        session: study.Session,
        reason: str,
        *,
        coverage: bool = False,
        task: Task = Task.answer_draft,
        detail: object = None,
        visit: object | None = None,
    ) -> bool:
        with self._lock:
            loop, counter, limit = self._counter(
                reason,
                task,
                coverage,
                visit,
                separate_inquiry=reason == "missing evidence"
                and session.direct_answer in modes.INQUIRY,
            )
            denied = self._denial(session, loop, counter, limit, coverage, task)
            labels = (
                dict(loop=loop, visit=counter.number, total=self.spent) if self.per_step else {}
            )
            if loop == "editing":
                labels["compositions_left"] = self._compositions_left
            if denied:
                study.observe(
                    "revision_stop",
                    dict(
                        reason=denied if self.per_step else "limit or reserve",
                        spent=counter.used,
                        proposed=reason,
                        lookup=self.lookup,
                        **labels,
                    ),
                )
                return False
            self.attempts += (reason,)
            self.lookup |= coverage
            counter.used += 1
            if loop == "editing":
                self._compositions_left -= 1
                labels["compositions_left"] = self._compositions_left
            if self.per_step:
                labels["total"] = self.spent
            study.observe(
                "revision_attempt",
                dict(
                    attempt=counter.used,
                    maximum=limit,
                    reason=reason,
                    lookup=coverage,
                    detail=detail,
                    **labels,
                ),
            )
            return True

    def remember(self, draft: Draft, sources: Mapping[str, Evidence]) -> bool:
        key = identity(draft, sources)
        if key in self.seen:
            study.observe(
                "revision_stop", dict(reason="repeated candidate", **self.editor_position())
            )
            return False
        self.seen.add(key)
        return True
