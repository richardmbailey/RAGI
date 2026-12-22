"""A direct, replayable manuscript review. The caller owns the model and source access."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Literal, TypeVar

from pydantic import BaseModel

from super_rag.library.citation_presentation import CitationPresentationSource

from . import (
    checks,
    curation,
    manuscript,
    modes,
    reading,
    reference_repair,
    review_questions,
    science,
    sentence_edits,
)

MAX_CALLS = 14  # Registered studies retain their original allowance.
CHAT_CALLS = 16
MAX_REREADINGS = 2
T = TypeVar("T", bound=BaseModel)
Observe = Callable[[str, dict[str, object]], None]
Invoke = Callable[[science.Call], BaseModel]
Reader = Literal["reader", "writer", "reviewer"]
ReviewPlan = Callable[[], review_questions.Prepared | None]


@dataclass(frozen=True, slots=True)
class LocalSearch:
    """Only the application knows the permitted papers and can admit more originals."""

    remaining: Callable[[], tuple[dict[str, int], int]]
    expand: Callable[
        [tuple[science.Need, ...], Reader],
        tuple[reading.Reading, Mapping[str, CitationPresentationSource]],
    ]


def _new_locations(before: reading.Reading, after: reading.Reading) -> list[str]:
    """Name additions by the exact labels in the new reading, splitting at page breaks."""
    ranges: list[str] = []
    start = ""
    previous = None
    for key, line in after.index.items():
        if key in before.index:
            continue
        if previous != (line.paper, line.page, line.order):
            start = key
            ranges.append(start)
        else:
            ranges[-1] = f"{start}-{line.order}"
        previous = line.paper, line.page, line.order + 1
    return ranges


@dataclass(frozen=True, slots=True)
class Result:
    decision: str
    reason: str
    shown: manuscript.Shown | None = None
    review: science.Review | None = None
    capacity_exceeded: bool = False
    coverage: tuple[science.Attention, ...] = ()


class _StopError(Exception):
    pass


class OptionalReadingError(Exception):
    """An optional check failed without changing the preceding verified state."""


def approved(review: science.Review, faults: dict[int, tuple[str, ...]]) -> bool:
    return (
        not faults
        and review.decision in {"complete", "partial"}
        and not review.request
        and all(x.kind in {"limitation", "optional"} for x in review.issues)
    )


def _owners(draft: reading.Draft, changes: list[manuscript.Change]) -> list[int]:
    """Original paragraph number for each paragraph after a split or removal."""
    counts = {c.paragraph: len(c.replacement) for c in changes}
    return [
        i for i in range(1, len(draft.paragraphs) + 1) for _ in range(counts.get(i, 1))
    ]


def corrected_direction(
    old: tuple[checks.Calculation, ...],
    declared: tuple[checks.Calculation, ...],
    text: str,
) -> bool:
    """Recognise a reviewer changing only the sign convention of a final difference.

    Nothing downstream may depend on it. Keep the same sources and the exact
    preceding steps. All current declarations still require full verification.
    """
    prefix = declared[:-1]
    current = declared[-1]
    i = len(prefix)
    if len(old) <= i or old[:i] != prefix or old[i + 1 :] not in ((), (current,)):
        return False
    earlier = old[i]
    if (
        len(current.inputs) != 2
        or not re.fullmatch(r"\s*x1\s*-\s*x2\s*", current.expression)
        or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", current.result)
        or earlier
        != current.model_copy(
            update={"inputs": current.inputs[::-1], "result": "-" + current.result}
        )
        or checks.still_displayed(earlier, text)
        or not checks.still_displayed(current, text)
    ):
        return False
    # A failed sign match alone does not prove absence. Restrict this exception
    # to unsigned prose. A lone operand cannot stand in for a displayed result.
    plain = re.sub(r"(?<=[a-z])-(?=[a-z])", "", text.casefold())
    if re.search(r"\b(?:negative|minus)\b", plain) or any(
        unicodedata.category(ch) in {"Pd", "Sm", "Cf"} and ch != "\u00f7" for ch in plain
    ):
        return False
    return all(
        re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", operand.value)
        and Decimal(operand.value) != Decimal(current.result)
        for operand in current.inputs
    )


@dataclass(slots=True)
class _Question:
    question: str
    full: reading.Reading
    book: reading.Reading
    anchors: Mapping[str, CitationPresentationSource]
    invoke: Invoke
    observe: Observe
    guidance: science.Guidance | None = None
    full_text_chat: bool = False
    pending: dict[int, tuple[checks.Calculation, ...]] = field(default_factory=dict)
    requests: set[tuple[str, str]] = field(default_factory=set)
    searches: list[dict[str, object]] = field(default_factory=list)
    earlier: tuple[dict[str, object], ...] = ()
    calls: int = 0
    seen: set[str] = field(default_factory=set)
    corrections: int = 0
    last: tuple[tuple[int, str], ...] = ()
    edited: set[int] = field(default_factory=set)
    concerns: dict[int, tuple[str, ...]] = field(default_factory=dict)
    sentence_revisions: dict[int, dict[int, int]] = field(default_factory=dict)
    prior_display: manuscript.Shown | None = None
    failed: dict[int, list[checks.Calculation]] = field(default_factory=dict)

    request_calls: Callable[[], int] | None = None
    token_room: Callable[[], bool] | None = None
    extra_calls: int = 0
    local: LocalSearch | None = None
    searched: set[tuple[str, str]] = field(default_factory=set)

    @property
    def limit(self) -> int:
        return CHAT_CALLS + self.extra_calls if self.full_text_chat else MAX_CALLS

    def ensure_room(self, count: int = 1) -> bool:
        if self.calls + count <= self.limit and (not self.token_room or self.token_room()):
            return True
        if not self.full_text_chat or not self.request_calls:
            return False
        extra = self.request_calls()
        if extra <= 0:
            return False
        self.extra_calls += extra
        return self.calls + count <= self.limit and (not self.token_room or self.token_room())

    def ask(self, call: science.Call, model: type[T]) -> T:
        if call.model is not model or call.prompt in self.seen:
            raise _StopError("repeated or ambiguous request")
        if not self.ensure_room():
            raise _StopError("question call allowance exhausted")
        self.seen.add(call.prompt)
        self.calls += 1
        value = self.invoke(call)
        if type(value) is not model:
            raise ValueError("unexpected response schema")
        return value

    def context(self) -> tuple[dict[str, object], ...]:
        remaining = Counter(key[0] for key in self.full.index)
        remaining.subtract(key[0] for key in self.book.index)
        coverage: dict[str, object] = dict(
            available_beyond_this_reading=dict(remaining),
            rereadings_left=min(
                MAX_REREADINGS - len(self.requests), max(0, (self.limit - self.calls - 2) // 2)
            ),
        )
        if self.local:
            counts, others = self.local.remaining()
            coverage.update(
                available_beyond_this_reading=counts, other_indexed_documents=others,
            )
        return (coverage, *self.earlier, *self.searches)

    def review_context(self) -> tuple[dict[str, object], ...]:
        if not self.guidance:
            return self.context()
        # Editor explanations and the writer's rereading notes may repeat a
        # preferred interpretation. Only the reviewer's own enquiries belong here.
        return (self.context()[0], *(s for s in self.searches if s["by"] == "reviewer"))

    def seek(self, needs: list[science.Need], by: Reader) -> bool:
        if not self.local:
            return False
        available, others = self.local.remaining()
        queries = []
        for need in needs:
            key = need.article, " ".join(need.question.casefold().split())
            if (
                not key[1] or not need.importance.strip()
                or max(len(need.question), len(need.importance)) > 500
                or key in self.searched or key[1] == " ".join(self.question.casefold().split())
                or not (available.get(need.article) or (
                    need.article == "all" and (others or any(available.values()))
                ))
            ):
                continue
            queries.append(need)
            self.searched.add(key)
            if len(queries) == 3:
                break
        if not queries:
            return False
        updated, anchors = self.local.expand(tuple(queries), by)
        updated.validate()
        if (any(updated.index.get(k) != x for k, x in self.full.index.items())
                or any(anchors.get(k) != x for k, x in self.anchors.items())
                or set(anchors) != {x.source for x in updated.index.values()}):
            raise ValueError("a follow-up cannot replace an earlier source or location")
        new = _new_locations(self.full, updated)
        record: dict[str, object] = dict(
            by=by, questions=[q.model_dump() for q in queries],
            new_lines=len(updated.index) - len(self.full.index), new_locations=new,
        )
        self.observe("follow_up", record)
        self.searches.append(record)
        if not new:
            return False
        self.full = self.book = updated
        self.anchors = anchors
        return True

    def check_gaps(self) -> None:
        if not self.local:
            return
        remaining, _ = self.local.remaining()
        if any(remaining.values()):
            try:
                check = self.ask(science.gaps(self.question, self.book, self.context()[0]), science.Gaps)
            except OptionalReadingError:
                self.observe("gaps", dict(unresolved="invalid search suggestion"))
                return
            self.observe("gaps", check.model_dump())
            self.seek(check.needs, "reader")

    def investigate(self, request: science.Need, role: Reader) -> bool:
        """Reread only originals in scope. Retain the request even if the reading fails."""
        key = request.article, " ".join(request.question.casefold().split())
        record: dict[str, object] = dict(request=request.model_dump(), by=role)
        inspected = False
        if key in self.requests:
            record["unresolved"] = "repeated scientific question"
        elif len(self.requests) >= MAX_REREADINGS or not self.ensure_room(3):
            record["unresolved"] = "insufficient remaining allowance"
        else:
            self.requests.add(key)
            if self.seek([request], role):
                return True
            try:
                task = science.reread(self.question, self.full, request)
            except ValueError as error:
                record["unresolved"] = str(error)
            else:
                # Bind to the original question, article and purpose even if
                # another article in this collection is also authorised.
                if (
                    task.role != "read"
                    or task.question != self.question
                    or task.book != science.requested_book(self.full, request)
                    or task.prompt
                    != curation.request(
                        self.question, task.book, need=request.question, reason=request.importance
                    )
                ):
                    raise ValueError("the focused request changed")
                supplied = self.ask(task, curation.Selection)
                inspected = True
                try:
                    expanded, report = science.retain(self.full, self.book, task.book, supplied)
                except ValueError as error:
                    record.update(unresolved=str(error), requested=supplied.model_dump())
                else:
                    record.update(report)
                    if not supplied.groups:
                        record["unresolved"] = "no additional passage identified"
                    else:
                        self.book = expanded
        self.observe("reread", record)
        # The exact choices and reasons are already in the expanded reading.
        self.searches.append(
            {
                k: v
                for k, v in record.items()
                if k in {"request", "by", "unresolved", "new_lines", "previously_supplied"}
            }
        )
        if self.guidance and role == "reviewer" and "reasons" in record:
            self.searches[-1]["focused_reading"] = record["reasons"]
        return inspected

    def candidate(self, draft: reading.Draft) -> None:
        self.observe("candidate", dict(call=self.calls, draft=draft.model_dump()))

    def write(self) -> reading.Draft:
        for _ in range(1 + modes.MAX_REVISIONS):
            offer = self.ask(
                science.write(
                    self.question, self.book, self.context(),
                    guidance=self.guidance, full_text_chat=self.full_text_chat,
                    search=self.local is not None,
                ),
                science.Draft,
            )
            draft = reading.Draft(paragraphs=offer.paragraphs)
            self.candidate(draft)
            if offer.request:
                self.investigate(offer.request, "writer")
            if draft.paragraphs:
                return draft
            self.earlier = (
                {
                    "problem": "No paragraphs were supplied. Give a useful supported partial if possible.",
                    "attempt": self.calls,
                },
            )
        raise _StopError("no supported draft")

    def retains_result(self, calculation: checks.Calculation, text: str) -> bool:
        if checks.still_displayed(calculation, text):
            return True
        # A scale can be part of the declared unit but part of the printed
        # number in the parser. An unchanged literal must still carry its
        # proof obligation. This match can never establish a calculation.
        if not self.full_text_chat or calculation.unit == "1":
            return False
        literal = " ".join(f"{calculation.result} {calculation.unit}".casefold().split())
        return bool(literal and re.search(
            rf"(?<![\w.]){re.escape(literal)}(?!\w)", " ".join(text.casefold().split())
        ))

    def apply(
        self, draft: reading.Draft, edits: science.Edits, permitted: set[int],
        issues: tuple[science.Issue, ...] = (),
        guard: sentence_edits.Guard | None = None,
    ) -> reading.Draft:
        updated = manuscript.edit(draft, edits.changes, permitted)
        if guard:
            audit = guard.check(self.book, draft, updated)
            if updated == draft:
                raise ValueError("The proposed changes leave the answer unchanged.")
            self.observe("sentence_edit", dict(call=self.calls, **audit))
        changes = {item.paragraph: item.replacement for item in edits.changes}
        # Carry each declaration to its own replacement whenever the quantity
        # survives there. Look elsewhere only on a move, split or merge.
        owners = _owners(draft, edits.changes)
        # Track the last repair separately from the proofs still required.
        # The reviewer may repeat a failed declaration even if its result
        # was never written. Retain the paragraph's history across edits.
        attempted = {j: list(self.failed[i]) for j, i in enumerate(owners, 1) if i in self.failed}
        pending = {
            j: self.pending[i]
            for j, i in enumerate(owners, 1)
            if i not in changes and i in self.pending
        }
        changed = [
            (j, i, new.text)
            for j, (i, new) in enumerate(zip(owners, updated.paragraphs, strict=True), 1)
            if i in changes
        ]
        for i, previous in self.pending.items():
            old = draft.paragraphs[i - 1].text
            repeated: Counter[checks.Calculation] = Counter()
            for c in previous:
                repeated[c] += 1
                own = [
                    j
                    for j, k, t in changed
                    if k == i and (old in t or self.retains_result(c, t))
                ]
                # Check a verbatim copy even if the number also survives in
                # its original location. Do not attach one group's calculation
                # to another group's already present, identical wording.
                literal = [
                    j
                    for j, k, t in changed
                    if k != i and old in t and old not in draft.paragraphs[k - 1].text
                ]
                destinations = own + literal
                if not own and i in changes:
                    destinations = [
                        j
                        for j, k, t in changed
                        if k != i and (old in t or self.retains_result(c, t))
                    ]
                for j in destinations:
                    # A move or merge can carry a proof into a different paragraph.
                    if c in self.failed.get(i, ()) and c not in attempted.get(j, ()):
                        attempted.setdefault(j, []).append(c)
                    kept = pending.get(j, ())
                    # A split then a merge cannot replicate an obligation.
                    if kept.count(c) < repeated[c]:
                        pending[j] = (*kept, c)
        if self.full_text_chat:
            if guard:
                self.sentence_revisions = guard.revisions(self.sentence_revisions)
            else:
                self.sentence_revisions = {
                    j: self.sentence_revisions[i] for j, i in enumerate(owners, 1)
                    if i not in changes and i in self.sentence_revisions
                }
            # Preserve the origin of a repair when a split or removal renumbers the text.
            self.edited = {
                j for j, i in enumerate(owners, 1)
                if i in self.edited or updated.paragraphs[j - 1] != draft.paragraphs[i - 1]
            }
            # Preserve the reason for a correction across a split or renumbering.
            # An old proposed remedy is neither evidence nor a new instruction.
            prior = self.concerns.copy()

            def remember(i: int, note: str) -> None:
                if note and len(note.encode()) <= 768:
                    recent = tuple(item for item in prior.get(i, ()) if item != note)
                    prior[i] = (*recent[-2:], note)

            for issue in issues:
                if issue.kind not in {"limitation", "optional"}:
                    remember(issue.paragraph, issue.consequence.strip())
            # Once an optional calculation is removed there is no proof
            # obligation for it. A later editor can still be asked to add
            # the same calculation again. Retain that history for the editor.
            for i, failed in self.failed.items():
                for calculation in failed:
                    remember(i, (
                        f"Previous calculation failed verification ({calculation.result} {calculation.unit}). "
                        "Check the cited inputs, scale and denominator before restoring a derivation. "
                        "Prefer the reported comparison when it answers the question."
                    ))
            self.concerns = {j: prior[i] for j, i in enumerate(owners, 1) if i in prior}
            self.failed = attempted
        self.pending = pending
        return updated

    def format_text(
        self, draft: reading.Draft, allowed: set[int] | None = None,
    ) -> tuple[reading.Draft, set[int] | None]:
        """A presentation problem is independent of the next scientific judgement."""
        for attempt in range(modes.MAX_REVISIONS + 1):
            faults: dict[int, object] = {
                i: "Use a nonempty paragraph of at most 8000 characters with no leading or trailing whitespace."
                for i, p in enumerate(draft.paragraphs, 1)
                if not p.text.strip() or p.text != p.text.strip() or len(p.text) > 8000
            }
            if (
                len(draft.paragraphs) > 100
                or len("\n\n".join(p.text for p in draft.paragraphs)) > 100_000
            ):
                faults = {
                    i: "The complete display has room for 100 paragraphs and 100000 characters. Preserve the explanation and support."
                    for i in range(1, len(draft.paragraphs) + 1)
                }
            if not faults:
                return draft, allowed
            if allowed is not None and not faults.keys() <= allowed:
                raise _StopError("formatting would affect a protected paragraph")
            if attempt == modes.MAX_REVISIONS:
                break
            edits = self.ask(
                science.correct(
                    self.question,
                    self.book,
                    draft,
                    faults,
                    (*self.context(), {"format attempt": attempt + 1}),
                    guidance=self.guidance,
                    full_text_chat=self.full_text_chat,
                ),
                science.Edits,
            )
            try:
                original = draft
                draft = self.apply(draft, edits, set(faults))
                if allowed is not None:
                    owners = _owners(original, edits.changes)
                    allowed = {j for j, i in enumerate(owners, 1) if i in allowed}
            except ValueError:
                continue
            self.candidate(draft)
        raise _StopError("unresolved display problem")

    def bind(self, draft: reading.Draft) -> tuple[reading.Draft, manuscript.Shown]:
        checked = self.fix_references(*self.format_text(draft))
        if checked.can_edit and self.ensure_room(2):
            # An otherwise supported paragraph may need a split or a qualification.
            # Give the editor one local opportunity and reserve a new scientific review.
            self.observe("reference_edit", dict(affected=sorted(checked.problems)))
            edits = self.ask(
                science.correct(
                    self.question, self.book, checked.draft, checked.problems,
                    (*self.context(), {
                        "problem": "Reference-only correction could not support this wording. "
                        "Split or qualify only the affected passages. Keep supported content, "
                        "including essential conditions. Cite each claim precisely. "
                        "If the evidence is insufficient, state the relevant limit."
                    }),
                    guidance=self.guidance,
                    full_text_chat=self.full_text_chat,
                ),
                science.Edits,
            )
            try:
                edited = self.apply(checked.draft, edits, set(checked.problems))
            except ValueError as error:
                raise _StopError("invalid local edit after reference correction") from error
            if edited != checked.draft:
                self.candidate(edited)
                # A split or removal renumbers the affected paragraphs.
                owners = _owners(checked.draft, edits.changes)
                allowed = {j for j, i in enumerate(owners, 1) if i in checked.problems}
                checked = self.fix_references(*self.format_text(edited, allowed))
        if checked.problems:
            raise _StopError("no verified set of references after local correction")
        return checked.draft, manuscript.present(self.book, self.anchors, checked.draft)

    def fix_references(
        self, draft: reading.Draft, allowed: set[int] | None = None,
    ) -> reference_repair.Inspection:
        retry = ""
        for attempt in range(1 + modes.MAX_REVISIONS):
            if self.full_text_chat:
                checked = reference_repair.inspect(self.book, draft)
                if checked.page_splits:
                    draft = checked.draft
                    self.observe("reference_split", dict(count=checked.page_splits))
                    self.candidate(draft)
            else:
                # Preserve the registered study's tasks and decisions on replay.
                checked = reference_repair.Inspection(draft, manuscript.link_problems(self.book, draft))
            problems = checked.problems
            if not problems:
                return checked
            if self.full_text_chat:
                if allowed is not None and not problems.keys() <= allowed:
                    raise _StopError("reference repair would affect a protected paragraph")
                allowed = set(problems)
            report: dict[str, object] = dict(problems=problems, attempt=attempt)
            if self.full_text_chat:
                report.update(
                    invalid=checked.invalid, over_limit=checked.over_limit,
                    edited=not self.edited.isdisjoint(problems), has_gap=checked.has_gap,
                )
            self.observe("link_problem", report)
            if attempt == modes.MAX_REVISIONS:
                return checked
            task = science.links(
                self.question, self.book, draft, {k: v + retry for k, v in problems.items()},
                attempt=attempt + 1 if self.full_text_chat else 0,
            )
            choice = self.ask(task, science.Links)
            if self.full_text_chat and not choice.changes:
                retry = (
                    " No replacement was proposed. Check whether more precise citations suffice. "
                    "Leave changes empty if the wording itself needs correction."
                )
                continue
            try:
                changed = manuscript.relink(draft, choice.changes, set(problems))
            except ValueError:
                retry = " The last response did not identify a valid correction. Use only the listed paragraphs."
                continue
            if allowed is not None and not (
                reference_repair.inspect(self.book, changed).problems.keys() <= allowed
            ):
                retry = " Keep the new citations within the line limits of this paragraph and the answer."
            elif changed == draft:
                retry = (
                    " The last choice still exceeded a line limit. Count distinct supporting "
                    "lines, preserving all essential qualifications."
                    if self.full_text_chat and checked.over_limit and not checked.invalid
                    else " The last choice left the same unbound location. Use the exact visible labels."
                )
            else:
                draft = changed
                self.candidate(draft)
                retry = ""
        raise AssertionError("unreachable reference check")

    def measure(
        self, shown: manuscript.Shown, assessment: science.Review
    ) -> dict[int, tuple[str, ...]]:
        """Record every declared derivation before acting on any other review outcome."""
        proposals: dict[int, tuple[checks.Calculation, ...]] = {}
        for item in assessment.calculations:
            if 1 <= item.paragraph <= len(shown.labels):
                proposals[item.paragraph] = (*proposals.get(item.paragraph, ()), item.calculation)
        for i, declared in proposals.items():
            old = self.pending.get(i, ())
            # A reviewer can correct an earlier declaration but cannot erase a
            # computation by omitting it. Preserve repetitions and operand order.
            if corrected_direction(old, declared, shown.presentation.units[i - 1].text):
                self.pending[i] = declared
                continue
            remaining = Counter(map(checks.stated_result, declared))
            keep = []
            for previous in old:
                value = checks.stated_result(previous)
                if remaining[value]:
                    remaining[value] -= 1
                else:
                    keep.append(previous)
            self.pending[i] = (*declared, *keep)
        self.failed = {}
        faults = manuscript.faults(
            shown, self.book, self.question, self.pending,
            failed=self.failed if self.full_text_chat else None,
            full_text_chat=self.full_text_chat,
            preferences=tuple(v for _, v in self.guidance.sections) if self.guidance else (),
        )
        self.observe(
            "mechanical",
            dict(
                problems=faults,
                call=self.calls,
                proofs={k: [p.model_dump() for p in v] for k, v in self.pending.items()},
            ),
        )
        return faults

    def assess(
        self, shown: manuscript.Shown, layout: sentence_edits.Layout | None = None,
        reconsider: sentence_edits.Reconsider | None = None,
        *, advice: dict[str, object] | None = None,
    ) -> tuple[science.Review, dict[int, tuple[str, ...]]]:
        attempts = 0
        selection_attempts = 0
        feedback: tuple[dict[str, object], ...] = ()
        scope: tuple[dict[str, object], ...] = ()
        if layout and self.prior_display:
            # No prior verdict, editor rationale or provisional questions. Compare
            # actual words and source lines even when reference numbers have moved.
            prior = self.prior_display
            scope = (dict(
                unchanged_paragraphs=[
                    i for i, unit in enumerate(shown.presentation.units, 1)
                    if i <= len(prior.labels) and prior.labels[i - 1] == shown.labels[i - 1]
                    and prior.presentation.units[i - 1].text == unit.text
                ],
                sentence_revisions=self.sentence_revisions,
            ),)
        if reconsider:
            scope += ({
                **reconsider.feedback(), "outstanding": reconsider.outstanding,
                "distinct_lines_in_use": sentence_edits.counts(shown),
            },)
        model: type[science.Review] = science.ScopedReview if layout else science.Review

        def review(context: tuple[dict[str, object], ...]) -> science.Call:
            return science.review(
                self.question, self.full if self.guidance else self.book, shown, context,
                full_text_chat=self.full_text_chat, search=self.local is not None, layout=layout,
            )

        while True:
            context = self.review_context() + scope + feedback
            if advice:
                # Only the first review, even if the reviewer retries the same draft.
                try:
                    call = review((*context, advice))
                except reading.ReadingCapacityError:
                    # Never make room for suggestions by dropping evidence or citations.
                    self.observe("advice_omitted", {"reviewer": True, "reason": "reading size"})
                    call = review(context)
                else:
                    self.observe("advice_supplied", {})
                advice = None
            else:
                call = review(context)
            assessment = self.ask(call, model)
            self.observe(
                "assessment",
                dict(call=self.calls, review=assessment.model_dump(), checking=shown.checking()),
            )
            faults = self.measure(shown, assessment)
            issues = assessment.issues
            if assessment.decision == "withhold":
                if (
                    not assessment.request
                    or not self.investigate(assessment.request, "reviewer")
                    or "unresolved" in self.searches[-1]
                ):
                    raise _StopError("independent review found no useful supported answer")
                feedback = (
                    {
                        "reconsider": assessment.request.model_dump(),
                        "initial judgement": assessment.judgement,
                    },
                )
                attempts = 0
                continue
            numbers = {x.paragraph for x in issues} | {
                item.paragraph for item in assessment.calculations
            }
            if (
                not assessment.judgement.strip()
                or not numbers <= set(range(1, len(shown.labels) + 1))
                or (
                    assessment.decision == "revise"
                    and not assessment.request
                    and not (layout and faults)
                    and not any(i.kind not in {"optional", "limitation"} for i in issues)
                )
            ):
                if attempts == modes.MAX_REVISIONS:
                    raise _StopError("unresolved scientific judgement")
                attempts += 1
                feedback = (
                    {
                        "attempt": attempts,
                        "problem": "Give a judgement on the listed paragraphs. Require revision only for a consequential problem and identify its paragraph.",
                    },
                )
                continue
            if assessment.request:
                fresh = self.investigate(assessment.request, "reviewer")
                if fresh or assessment.decision in {"complete", "partial"}:
                    if not fresh and attempts == modes.MAX_REVISIONS:
                        raise _StopError("unresolved review request")
                    if fresh:
                        selection_attempts = 0
                    attempts = 0 if fresh else attempts + 1
                    feedback = (
                        {
                            "reconsider": assessment.request.model_dump(),
                            "initial judgement": assessment.judgement,
                            "objections": assessment.model_dump()["issues"],
                            "task": "Review the answer in light of the outcome. If you can now decide, return null for request.",
                        },
                    )
                    continue
            if not attempts and (self.failed or any(
                item.paragraph in faults for item in assessment.calculations
            )):
                # An error in the assessor's operands may leave the answer itself sound.
                feedback = (
                    {
                        "arithmetic": faults,
                        **self.proof_feedback(),
                        "earlier declarations": assessment.model_dump()["calculations"],
                        "other objections": assessment.model_dump()["issues"],
                        "check": "Recheck the unchanged answer. Correct any misread calculation or require a local edit. Distinguish a directly reported result from a new calculation.",
                    },
                )
                attempts += 1
                continue
            if layout and isinstance(assessment, science.ScopedReview):
                required = set(faults) | {
                    i.paragraph for i in issues if i.kind not in {"optional", "limitation"}
                }
                try:
                    sentence_edits.validate(layout, self.book, assessment.targets, required)
                    if reconsider and not reconsider.required <= required:
                        raise ValueError("The original necessary corrections remain unresolved.")
                except ValueError as error:
                    # Rechecking an operand does not consume a chance to identify
                    # the sentence to correct. Both still cost a model call.
                    if selection_attempts == modes.MAX_REVISIONS:
                        raise _StopError("unresolved boundaries for a scientific correction") from error
                    selection_attempts += 1
                    supplied = {target.paragraph for target in assessment.targets}
                    forgotten = reconsider.required - required if reconsider else set()
                    missing = (required - supplied) | forgotten
                    if (
                        selection_attempts == modes.MAX_REVISIONS
                        and missing and missing <= self.failed.keys()
                        and supplied <= required
                        and (not reconsider or reconsider.required <= required)
                    ):
                        # Spend the last selection attempt on the missing
                        # locations only. No judgement or proof can change.
                        return self.locate_calculations(
                            shown, layout, assessment, missing, required,
                        ), faults
                    feedback = ({
                        "attempt": selection_attempts, "problem": str(error),
                        "missing_targets": sorted(missing),
                        "unexpected_targets": sorted(supplied - required - forgotten),
                        "omitted_objections": sorted(forgotten),
                        "technical_checks": faults, **self.proof_feedback(),
                        "previous_issues": assessment.model_dump()["issues"],
                        "task": (
                            "Recheck the displayed answer. Each unresolved technical check "
                            "requires a target even if the paragraph also states a limitation. "
                            "If the calculation cannot be verified, select the sentence that "
                            "uses it for local correction. Keep the independently supported facts."
                        ),
                    },)
                    continue
            return assessment, faults

    def locate_calculations(
        self, shown: manuscript.Shown, layout: sentence_edits.Layout,
        assessment: science.ScopedReview, missing: set[int], required: set[int],
    ) -> science.ScopedReview:
        context: tuple[dict[str, object], ...] = ({
            "missing_targets": sorted(missing),
            "unverified_derivations": {
                i: [c.model_dump() for c in self.failed[i]] for i in sorted(missing)
            },
        },)
        selection = self.ask(
            science.review(
                self.question, self.full if self.guidance else self.book, shown, context,
                full_text_chat=True, layout=layout, locate_calculations=True,
            ),
            science.ScopedReview,
        )
        self.observe("calculation_locations", dict(call=self.calls, response=selection.model_dump()))
        targets = assessment.targets + selection.targets
        try:
            if (
                selection.decision != "revise" or not selection.judgement.strip()
                or selection.request or selection.calculations or selection.issues
                or any(not t.sentences or t.remove for t in selection.targets)
            ):
                raise ValueError("Only a local calculation correction is permitted.")
            sentence_edits.validate(layout, self.book, targets, required)
        except ValueError as error:
            raise _StopError("unresolved boundaries for a scientific correction") from error
        return assessment.model_copy(update={"targets": targets})

    def proof_feedback(self) -> dict[str, object]:
        if not self.failed:
            return {}
        return {
            "unverified_derivations": {
                i: [c.model_dump() for c in values] for i, values in self.failed.items()
            },
            "verification": (
                "A failed derivation may be a mistake in the proof. Check each operand, "
                "its actual role, sign, unit, scale and line in this paragraph's citations. "
                "For a wrapped measure use the line with the value and cite both lines. "
                "Never infer a missing power or substitute a different quantity. If only "
                "the declaration is wrong, the reviewer must supply a corrected proof. "
                "Omitting a declaration cannot clear the failure. If the text cannot be "
                "verified, require a local correction even when the scientific idea is sound."
            ),
        }

    def revise(
        self,
        draft: reading.Draft,
        shown: manuscript.Shown,
        assessment: science.Review,
        faults: dict[int, tuple[str, ...]],
        previous_failures: dict[int, list[checks.Calculation]],
        layout: sentence_edits.Layout | None = None,
        *, requests: tuple[sentence_edits.Reconsider, ...] = (),
    ) -> reading.Draft | sentence_edits.Reconsider:
        problems: dict[int, list[object]] = {i: list(v) for i, v in faults.items()}
        keys = {(i, "technical") for i in faults}
        for issue in assessment.issues:
            if issue.kind not in {"limitation", "optional"}:
                problems.setdefault(issue.paragraph, []).append(issue.model_dump())
                keys.add((issue.paragraph, issue.kind))
        if not problems:
            raise _StopError("review found no defensible release or local remedy")
        targets = assessment.targets if isinstance(assessment, science.ScopedReview) else []
        editable = None
        if layout:
            sentence_edits.validate(layout, self.book, targets, set(problems))
            editable = sentence_edits.permitted(layout, targets)
            for target in targets:
                # A failed calculation is the same problem even when the
                # paragraph changes length or the reviewer chooses other words.
                if target.paragraph not in faults and target.sentences is not None:
                    keys.add((target.paragraph, science.encode(sorted(target.sentences))))
        current = tuple(sorted(keys))
        if current != self.last or (not requests and self.failed != previous_failures):
            self.corrections = 0
            self.last = current
        # Another objection may have changed, even in the same paragraph.
        # Only a calculation that failed again warrants immediate recovery.
        repeated = {}
        for i, failed in self.failed.items():
            same = [c for c in failed if c in previous_failures.get(i, ())]
            if same:
                repeated[i] = same
        # A scoped editor already has the complete draft, its original references
        # and the objections. Avoid duplicating the manuscript in its history.
        prior = {} if layout else {"previous": shown.checking(), "objections": problems}
        context_entry = {**prior, "reason": assessment.judgement, **self.proof_feedback()}
        if layout:
            context_entry["distinct_lines_in_use"] = sentence_edits.counts(shown)
            context_entry["wider_requests_remaining"] = modes.MAX_REVISIONS - len(requests)
            repeat = {}
            for target in targets:
                prior_edits = self.sentence_revisions.get(target.paragraph, {})
                touched = {n: prior_edits[n] for n in target.sentences or () if n in prior_edits}
                if touched:
                    repeat[target.paragraph] = touched
            if repeat:
                context_entry["repeat_edits"] = repeat
            if requests:
                context_entry["outstanding"] = requests[-1].outstanding
                context_entry["scope_reviewed"] = (
                    "The reviewer has reconsidered the unchanged draft. Use the current "
                    "editable targets. Do not repeat the same request."
                )
        review_history = self.earlier
        self.earlier = (context_entry,)
        feedback: tuple[dict[str, object], ...] = ()
        while self.corrections < modes.MAX_REVISIONS:
            self.corrections += 1
            recover = self.failed if self.corrections == modes.MAX_REVISIONS else repeated
            if recover:
                feedback += ({
                    "remove_only_derivation": sorted(recover),
                    "failed_proofs_to_remove": {
                        i: [c.model_dump() for c in values] for i, values in recover.items()
                    },
                    "task": (
                        "The previous attempt did not resolve the failed proof. Supply a "
                        "replacement for each affected paragraph without the unverifiable "
                        "calculation or any conclusions that require it. If the failed number "
                        "appears only in the review, state the supported comparison in the "
                        "authors' terms and attribute it. Keep the reported "
                        "measurements, definitions, comparisons, qualifications and citations. "
                        "Preserve all other sound reasoning. If the missing result is essential, "
                        "explain the precise limitation. Do not delete the paragraph. "
                        "Address any separate scientific objections too."
                    ),
                },)
                self.observe("calculation_recovery", dict(affected=sorted(recover)))
            task = science.correct(
                self.question, self.book, draft, problems, self.context() + feedback,
                guidance=self.guidance, full_text_chat=self.full_text_chat,
                earlier_concerns=self.concerns, editable=editable,
            )
            proposal = (
                self.ask(task, sentence_edits.Proposal) if layout else self.ask(task, science.Edits)
            )
            self.observe(
                "edit",
                dict(
                    call=self.calls,
                    visit_attempt=self.corrections,
                    affected=sorted(problems),
                    response=proposal.model_dump(),
                ),
            )
            try:
                guard = None
                if isinstance(proposal, sentence_edits.Proposal):
                    assert layout
                    if proposal.request:
                        request = sentence_edits.request(layout, self.book, targets, proposal)
                        if len(requests) >= modes.MAX_REVISIONS or not request.additions.difference(
                            *(prior_request.additions for prior_request in requests)
                        ):
                            raise ValueError("Use the approved scope. No further review of this request is available.")
                        # A valid request leaves the draft unchanged and uses a
                        # separate allowance. It still costs a model call.
                        self.corrections -= 1
                        self.observe("scope_request", dict(call=self.calls, **request.feedback()))
                        self.earlier = review_history
                        outstanding = list(requests[-1].outstanding) if requests else []
                        for target in targets:
                            record: dict[str, object] = dict(
                                target=target.model_dump(), problems=problems[target.paragraph],
                            )
                            if record not in outstanding:
                                outstanding.append(record)
                        return replace(request, outstanding=tuple(outstanding))
                    changes, guard = sentence_edits.prepare(layout, self.book, targets, proposal)
                    if requests:
                        omitted = set(problems) - {c.paragraph for c in changes}
                        if omitted:
                            raise ValueError(
                                f"Include outstanding paragraphs {sorted(omitted)}, including citation-only repairs."
                            )
                    edits = science.Edits(changes=changes, reason=proposal.reason)
                else:
                    edits = proposal
                if self.failed and any(
                    item.paragraph in self.failed and not item.replacement for item in edits.changes
                ):
                    raise ValueError("preserve supported material in a local replacement")
                if recover:
                    replacements = {item.paragraph: item.replacement for item in edits.changes}
                    for i, failed in recover.items():
                        paragraphs = replacements.get(i)
                        if not paragraphs or any(
                            p.text == draft.paragraphs[i - 1].text
                            or any(self.retains_result(c, p.text) for c in failed)
                            for p in paragraphs
                        ):
                            raise ValueError("the unverified calculation needs a local replacement")
                updated = self.apply(draft, edits, set(problems), tuple(assessment.issues), guard)
                if updated == draft:
                    raise ValueError("the edit left the answer unchanged")
            except ValueError as error:
                if layout:
                    self.observe("sentence_rejected", dict(call=self.calls, problem=str(error)))
                feedback = ({"problem": str(error), "attempt": self.corrections},)
                continue
            if self.full_text_chat:
                self.prior_display = shown
                # The next reviewer needs to detect losses during editing.
                # Show the old passages and their exact support, without the
                # other reader's verdict, proposed solution or editor's defence.
                self.earlier = ({"previously_reviewed": [
                    {
                        "old_paragraph": i,
                        "text": shown.presentation.units[i - 1].text,
                        "lines": shown.labels[i - 1],
                    }
                    for i in sorted(problems)
                ]},)
            else:
                self.earlier = ({**context_entry, "editor": edits.reason},)
            self.candidate(updated)
            return updated
        raise _StopError("local scientific correction allowance exhausted")

    def check_coverage(
        self, shown: manuscript.Shown, guidance: science.Guidance, *,
        allow_addition: bool, before_conclusion: bool = False,
    ) -> science.Coverage:
        report = self.ask(
            science.coverage(
                self.question, self.full, shown, guidance,
                allow_addition=allow_addition, before_conclusion=before_conclusion,
            ),
            science.Coverage,
        )
        if sorted(c.section for c in report.checks) != sorted(dict(guidance.sections)):
            raise _StopError("missing, repeated or unknown guidance section")
        return report

    def consider_guidance(
        self, draft: reading.Draft, baseline: Result, guidance: science.Guidance
    ) -> Result:
        """One optional addition. Keep the original paragraphs, references and proofs intact."""
        assert baseline.shown
        retained = baseline
        try:
            # An optional improvement must never pause an approved answer.
            if self.calls >= self.limit:
                return retained
            room = self.calls <= self.limit - 3
            paragraphs = draft.paragraphs
            before_conclusion = self.full_text_chat and len(paragraphs) > 1
            report = self.check_coverage(
                baseline.shown, guidance, allow_addition=room, before_conclusion=before_conclusion,
            )
            retained = replace(baseline, coverage=tuple(report.checks))
            addition = report.addition
            if (
                not room or not addition or not any(c.status == "omitted" for c in report.checks)
                or len(addition.text) > 8000 or any(p.text == addition.text for p in draft.paragraphs)
            ):
                return retained
            at = len(paragraphs) - 1 if before_conclusion else len(paragraphs)
            expanded = reading.Draft(paragraphs=[*paragraphs[:at], addition, *paragraphs[at:]])
            if len("\n\n".join(p.text for p in expanded.paragraphs)) > 100_000:
                return retained
            try:
                if self.full_text_chat:
                    references = reference_repair.inspect(self.full, expanded)
                    checked_paragraphs = references.draft.paragraphs
                    if references.problems or (
                        checked_paragraphs[:at] + checked_paragraphs[at + 1:] != paragraphs
                    ):
                        return retained
                    if references.page_splits:
                        self.observe("reference_split", dict(count=references.page_splits))
                        expanded = references.draft
                shown = manuscript.present(self.full, self.anchors, expanded)
            except ValueError:
                return retained
            self.candidate(expanded)
            # Recheck the whole numbered answer. No guidance, judgement about
            # coverage or proposed edit is supplied to the factual reviewer.
            review = self.ask(
                science.review(
                    self.question, self.full, shown, self.review_context(),
                    full_text_chat=self.full_text_chat,
                ),
                science.Review,
            )
            # Calculations belong to the original paragraphs. Check the optional
            # revision separately so a failed addition cannot change their proofs.
            expanded_check = replace(self, pending={
                (i + 1 if i > at else i): proof for i, proof in self.pending.items()
            })
            if (
                not review.judgement.strip()
                or any(not 1 <= i.paragraph <= len(shown.labels) for i in review.issues)
                or any(not 1 <= c.paragraph <= len(shown.labels) for c in review.calculations)
                or not approved(review, expanded_check.measure(shown, review))
                or (baseline.decision == "complete" and review.decision != "complete")
            ):
                return retained
            checked = self.check_coverage(shown, guidance, allow_addition=False)
            before = {c.section: c.status for c in report.checks}
            after = {c.section: c.status for c in checked.checks}
            changed = [key for key in before if before[key] != after[key]]
            if not changed or any(
                before[key] != "omitted" or after[key] != "discussed" for key in changed
            ):
                return retained
            return Result(
                review.decision, review.judgement, shown, review, coverage=tuple(checked.checks)
            )
        except (_StopError, reading.ReadingCapacityError, OptionalReadingError):
            return retained

    def run(self, first: reading.Draft | None, review_plan: ReviewPlan | None = None) -> Result:
        if first is not None:
            draft = first.model_copy(deep=True)
            self.candidate(draft)
        else:
            self.check_gaps()
            draft = self.write()
        visited = set()
        while True:
            draft, shown = self.bind(draft)
            labels = tuple(tuple(sorted(group)) for group in shown.labels)
            key = self.book.fingerprint, shown.text, labels
            if key in visited:
                raise _StopError("correction would repeat a candidate on unchanged evidence")
            visited.add(key)
            # Each measurement replaces the failure record. Compare across
            # edits, never across two judgements of the same unchanged text.
            previous_failures = self.failed
            layout = sentence_edits.locate(draft) if self.full_text_chat else None
            advice = None
            if review_plan:
                # The optional proposal cannot claim the review's last call or trigger a grant.
                prepared = review_plan() if self.calls + 2 <= self.limit else None
                review_plan = None
                if prepared is None:
                    self.observe("advice_omitted", {"reviewer": True, "reason": "review allowance"})
                else:
                    self.calls += 1  # Includes a rejected or empty proposal.
                    prepared.check(self.question)
                    advice = prepared.advice()
            assessment, faults = self.assess(shown, layout, advice=advice)
            visited.add((self.book.fingerprint, shown.text, labels))
            if approved(assessment, faults):
                baseline = Result(assessment.decision, assessment.judgement, shown, assessment)
                if self.guidance:
                    return self.consider_guidance(draft, baseline, self.guidance)
                return baseline
            requests: tuple[sentence_edits.Reconsider, ...] = ()
            while True:
                revised = self.revise(
                    draft, shown, assessment, faults, previous_failures, layout, requests=requests,
                )
                if isinstance(revised, reading.Draft):
                    draft = revised
                    break
                requests += (revised,)
                assessment, faults = self.assess(shown, layout, revised)
                visited.add((self.book.fingerprint, shown.text, labels))


def decide(
    question: str,
    full: reading.Reading,
    book: reading.Reading,
    anchors: Mapping[str, CitationPresentationSource],
    invoke: Invoke,
    observe: Observe,
    *,
    first: reading.Draft | None = None,
    guidance: science.Guidance | None = None,
    full_text_chat: bool = False,
    request_calls: Callable[[], int] | None = None,
    token_room: Callable[[], bool] | None = None,
    local: LocalSearch | None = None,
    review_plan: ReviewPlan | None = None,
) -> Result:
    """Return approvals only for the reviewed text. Operational failures must propagate."""
    full.validate()
    book.validate()
    if not question.strip() or any(full.index.get(k) != v for k, v in book.index.items()):
        raise ValueError("different question or source set")
    if guidance and (book != full or first is not None):
        raise ValueError("guided Chat must start with the complete original reading")
    if full_text_chat and book != full:
        raise ValueError("full-text Chat requires the complete original reading")
    if local and (not full_text_chat or first or not book.text.startswith(reading.SEARCH_NOTE)):
        raise ValueError("local follow-up requires a selected Chat reading")
    if review_plan and (not full_text_chat or first is not None):
        raise ValueError("review questions require a fresh full-text answer")
    work = _Question(
        question, full, book, anchors, invoke, observe,
        guidance=guidance, full_text_chat=full_text_chat, request_calls=request_calls,
        token_room=token_room, local=local,
    )
    try:
        result = work.run(first, review_plan)
    except (_StopError, reading.ReadingCapacityError) as error:
        result = Result("withhold", str(error), capacity_exceeded=isinstance(error, reading.ReadingCapacityError))
    observe("decision", dict(decision=result.decision, reason=result.reason, calls=work.calls))
    return result
