"""Local corrections to reviewed prose. A model selects locations, never offsets."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256

from pydantic import BaseModel, ConfigDict

from super_rag.retrieval.source_bound_spans import (
    ExactSentenceOffset,
    segment_exact_sentence_offsets,
)

from . import manuscript, reading, reference_repair


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Target(_Record):
    """A reviewer's permission for one paragraph. Empty means references alone."""

    paragraph: int
    sentences: list[int] | None
    remove: list[str]
    reason: str


class Replacement(_Record):
    sentence: int
    text: str


class Patch(_Record):
    paragraph: int
    edits: list[Replacement]
    add: list[str]
    remove: list[str]
    restructure: list[reading.Paragraph] | None


class Proposal(_Record):
    changes: list[Patch]
    request: list[Target]
    reason: str


@dataclass(frozen=True, slots=True)
class Row:
    text: str
    references: tuple[str, ...]
    spans: tuple[ExactSentenceOffset, ...]


Layout = tuple[Row, ...]


def locate(draft: reading.Draft) -> Layout:
    """Keep exact text, including all gaps between sentences, before the first review."""
    rows = []
    for p in draft.paragraphs:
        try:
            spans = segment_exact_sentence_offsets(p.text)
        except (ValueError, IndexError, RecursionError):
            # No guessed offsets. Require express permission for structural editing.
            spans = ()
        rows.append(Row(p.text, tuple(p.references), spans))
    return tuple(rows)


def index(layout: Layout) -> dict[int, dict[int, str]]:
    return {
        i: {j: part.text[:64] for j, part in enumerate(row.spans, 1)}
        for i, row in enumerate(layout, 1)
        if len(row.spans) != 1
    }


def _sources(book: reading.Reading, refs: Iterable[str]) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            line.source
            for ref in refs
            for page in reference_repair.on_pages(book, ref)
            for line in book.lookup(page)
        )
    )


def validate(
    layout: Layout,
    book: reading.Reading,
    targets: list[Target],
    required: set[int],
) -> None:
    """Never interpret a missing, ambiguous or optional objection as permission."""
    if len(targets) != len(required) or {t.paragraph for t in targets} != required:
        raise ValueError("Give one target per paragraph requiring correction, and no others.")
    for t in targets:
        if not 1 <= t.paragraph <= len(layout) or not t.reason.strip():
            raise ValueError("Identify the paragraph and explain why this scope is necessary.")
        row = layout[t.paragraph - 1]
        if t.sentences is None:
            if t.remove:
                raise ValueError("Use no line removals for a structural replacement.")
            continue
        if len(set(t.sentences)) != len(t.sentences) or any(
            not 1 <= number <= len(row.spans) for number in t.sentences
        ):
            raise ValueError("Use distinct original sentence numbers from the affected paragraph.")
        if t.remove and not set(_sources(book, t.remove)) <= set(_sources(book, row.references)):
            raise ValueError("Only the existing lines of this paragraph can be removed.")


def locations(targets: list[Target]) -> list[dict[str, object]]:
    """Reconsider locations without disclosing the editor's interpretation or guidance."""
    return [dict(paragraph=t.paragraph, sentences=t.sentences, remove=t.remove) for t in targets]


def counts(shown: manuscript.Shown) -> dict[str, object]:
    """Report actual distinct lines, including the effect of overlapping ranges."""
    return dict(
        answer=len(shown.sources),
        answer_limit=manuscript.ANSWER_LINES,
        paragraphs={i: len(lines) for i, lines in enumerate(shown.labels, 1)},
        paragraph_limit=manuscript.PARAGRAPH_LINES,
    )


@dataclass(frozen=True, slots=True)
class Reconsider:
    required: frozenset[int]
    original: list[dict[str, object]]
    requested: list[dict[str, object]]
    additions: frozenset[tuple[int, str]]
    # Only scientific reviewers can supply these. Editor requests carry no authority.
    outstanding: tuple[dict[str, object], ...] = ()

    def feedback(self) -> dict[str, object]:
        return dict(
            original_problems=sorted(self.required),
            original_targets=self.original,
            proposed_targets=self.requested,
            task=(
                "The answer has not changed. Recheck every outstanding issue, including "
                "reference-only repairs outside the proposed change. Keep every necessary "
                "issue and its target in the response. Check each proposed "
                "location independently against the sources. Identify every sentence affected "
                "by the same factual problem. Give the narrowest sufficient targets for the "
                "whole correction. Check distinct_lines_in_use. If needed citations would not "
                "fit, identify precisely which redundant lines may safely be removed or "
                "authorise a split. Keep the support for all retained claims."
            ),
        )


def request(
    layout: Layout,
    book: reading.Reading,
    targets: list[Target],
    proposal: Proposal,
) -> Reconsider:
    if proposal.changes or not proposal.request or not proposal.reason.strip():
        raise ValueError("Do not combine a request for wider review with any edits.")
    validate(layout, book, proposal.request, {t.paragraph for t in proposal.request})
    permitted_by_id = {t.paragraph: t for t in targets}
    additions: set[tuple[int, str]] = set()
    for new in proposal.request:
        old = permitted_by_id.get(new.paragraph)
        if old and old.sentences is None:
            continue
        if not old:
            additions.add((new.paragraph, "references"))
        if new.sentences is None:
            additions.add((new.paragraph, "structure"))
            continue
        authorised = set(old.sentences) if old and old.sentences else set()
        for number in set(new.sentences) - authorised:
            additions.add((new.paragraph, f"sentence:{number}"))
        previous = _sources(book, old.remove) if old else ()
        for source in set(_sources(book, new.remove)) - set(previous):
            additions.add((new.paragraph, "remove:" + source))
    if not additions:
        raise ValueError("The requested scope is already available.")
    return Reconsider(
        frozenset(permitted_by_id),
        locations(targets),
        locations(proposal.request),
        frozenset(additions),
    )


def permitted(layout: Layout, targets: list[Target]) -> list[dict[str, object]]:
    return [
        dict(
            paragraph=t.paragraph,
            sentences=None
            if t.sentences is None
            else {n: layout[t.paragraph - 1].spans[n - 1].text for n in t.sentences},
            removable_lines=t.remove,
            reason=t.reason,
        )
        for t in targets
    ]


def _pieces(
    text: str, spans: tuple[ExactSentenceOffset, ...], exclude: set[int]
) -> tuple[str, ...]:
    """Distinct chunks prevent a move across an editable gap from passing the comparison."""
    kept: list[str] = []
    last = 0
    for i in sorted(exclude):
        s = spans[i - 1]
        kept.append(text[last : s.start_char])
        last = s.end_char
    return (*kept, text[last:])


def _substitute(row: Row, edits: dict[int, str]) -> str:
    text = row.text
    for number in sorted(edits, reverse=True):
        part = row.spans[number - 1]
        replacement = edits[number]
        if (
            not replacement
            or replacement != replacement.strip()
            or any(c in replacement for c in "\r\n\u0085\u2028\u2029")
        ):
            raise ValueError("Provide one nonempty sentence with no surrounding whitespace.")
        text = text[: part.start_char] + replacement + text[part.end_char :]
    return text


def _keep(book: reading.Reading, row: Row, removed: set[str]) -> list[str]:
    """Preserve exact ranges where possible. A partial removal keeps every other line."""
    if not removed:
        return list(row.references)
    kept: list[str] = []
    for ref in row.references:
        lines = book.lookup(ref)
        if any(x.source in removed for x in lines):
            kept.extend(ref[0] + str(x.order) for x in lines if x.source not in removed)
        else:
            kept.append(ref)
    return kept


def _digest(record: object) -> str:
    wire = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode()
    return "sha256:" + sha256(wire).hexdigest()


@dataclass(frozen=True, slots=True)
class Guard:
    layout: Layout
    book_id: str
    patches: tuple[Patch, ...]

    def revisions(self, previous: dict[int, dict[int, int]]) -> dict[int, dict[int, int]]:
        """Count actual wording changes after check() has proved sentence identity."""
        counts = {}
        by_id = {p.paragraph: p for p in self.patches}
        new = 1
        for i, row in enumerate(self.layout, 1):
            patch = by_id.get(i)
            if patch and patch.restructure is not None:
                # Structural edits break local identity. Later paragraphs still map exactly.
                new += len(patch.restructure)
                continue
            current = previous.get(i, {}).copy()
            if patch:
                for op in patch.edits:
                    if op.text != row.spans[op.sentence - 1].text:
                        current[op.sentence] = current.get(op.sentence, 0) + 1
            if current:
                counts[new] = current
            new += 1
        return counts

    def check(
        self,
        book: reading.Reading,
        draft: reading.Draft,
        result: reading.Draft,
    ) -> dict[str, object]:
        """Inspect the actual reconstructed result before carrying over any proof or history."""
        if book.fingerprint != self.book_id or len(draft.paragraphs) != len(self.layout):
            raise ValueError("The reviewed material changed.")
        book.validate()
        if (
            any(
                not p.text or p.text.strip() != p.text or len(p.text) > 8000
                for p in result.paragraphs
            )
            or len("\n\n".join(p.text for p in result.paragraphs)) > 100_000
        ):
            raise ValueError("The correction must fit the display without reformatting other text.")
        structural: set[int] = set()
        by_id = {p.paragraph: p for p in self.patches}
        before: list[object] = []
        after: list[object] = []
        at = 0
        for i, (row, old) in enumerate(zip(self.layout, draft.paragraphs, strict=True), 1):
            if row.text != old.text or row.references != tuple(old.references):
                raise ValueError("The draft changed after review.")
            patch = by_id.get(i)
            if patch and patch.restructure is not None:
                n = len(patch.restructure)
                if result.paragraphs[at : at + n] != patch.restructure:
                    raise ValueError("Unexpected structural replacement.")
                structural.update(range(at + 1, at + n + 1))
                at += n
                continue
            if at >= len(result.paragraphs):
                raise ValueError("A protected paragraph went missing.")
            new = result.paragraphs[at]
            at += 1
            if patch is None:
                before.append((i, row.text, row.references))
                after.append((i, new.text, tuple(new.references)))
                continue
            edits = {op.sentence: op.text for op in patch.edits}
            try:
                spans = segment_exact_sentence_offsets(new.text) if edits else row.spans
            except (IndexError, RecursionError) as e:
                raise ValueError("Could not verify the sentence boundaries.") from e
            if len(spans) != len(row.spans) or any(
                spans[j - 1].text != value for j, value in edits.items()
            ):
                raise ValueError("A replacement must occupy one sentence. Check its punctuation.")
            removed = set(_sources(book, patch.remove))
            retained = tuple(x for x in _sources(book, row.references) if x not in removed)
            actual = _sources(book, new.references)
            if actual != tuple(dict.fromkeys((*retained, *_sources(book, patch.add)))):
                raise ValueError("The updated references do not match the approved changes.")
            if row.text == new.text and set(actual) == set(_sources(book, row.references)):
                raise ValueError("This correction changes neither the text nor its support.")
            before.append((i, _pieces(row.text, row.spans, set(edits)), retained))
            after.append((i, _pieces(new.text, spans, set(edits)), actual[: len(retained)]))
        if at != len(result.paragraphs):
            raise ValueError("Unexpected additional paragraph.")
        # Only approved structural replacements own a completely new set
        # of references. They can use the ordinary reference repair loop.
        inspected = reference_repair.inspect(book, result)
        outside = inspected.problems.keys() - structural
        if outside:
            i = min(outside)
            raise ValueError(f"Check the new citations. Paragraph {i}: {inspected.problems[i]}")
        prior, updated = _digest((self.book_id, before)), _digest((self.book_id, after))
        if before != after or prior != updated:
            raise ValueError("Protected text or references changed outside the correction.")
        return dict(
            before=prior,
            after=updated,
            sentences={p.paragraph: [op.sentence for op in p.edits] for p in self.patches},
            structural=[p.paragraph for p in self.patches if p.restructure is not None],
        )


def prepare(
    layout: Layout,
    book: reading.Reading,
    targets: list[Target],
    proposal: Proposal,
) -> tuple[list[manuscript.Change], Guard]:
    """Translate permitted edits into local paragraph changes for the existing proof checks."""
    allowed = {t.paragraph: t for t in targets}
    validate(layout, book, targets, set(allowed))
    if proposal.request or not proposal.changes or len(proposal.changes) > len(allowed):
        raise ValueError(
            "Return only the requested changes, or a separate request for wider review."
        )
    changes = []
    seen: set[int] = set()
    for patch in proposal.changes:
        i = patch.paragraph
        if i in seen or i not in allowed:
            raise ValueError("Use one entry for each affected paragraph only.")
        seen.add(i)
        target = allowed[i]
        if patch.restructure is not None:
            if target.sentences is not None or patch.edits or patch.add or patch.remove:
                raise ValueError(
                    "Only explicit structural permission allows paragraph replacement."
                )
            replacements = patch.restructure
        else:
            if target.sentences is None:
                raise ValueError("Use restructure for an authorised structural correction.")
            row = layout[i - 1]
            edits = {op.sentence: op.text for op in patch.edits}
            if len(edits) != len(patch.edits) or not set(edits) <= set(target.sentences):
                raise ValueError("Use only distinct sentence numbers authorised by the reviewer.")
            removed = set(_sources(book, patch.remove))
            if not removed <= set(_sources(book, target.remove)):
                raise ValueError("Keep every original line except explicitly removable lines.")
            kept = _keep(book, row, removed)
            included = set(_sources(book, kept))
            for ref in patch.add:
                for part in reference_repair.on_pages(book, ref):
                    extra = {line.source for line in book.lookup(part)}
                    if not extra <= included:
                        kept.append(part)
                        included.update(extra)
            replacements = [
                reading.Paragraph(
                    text=_substitute(row, edits),
                    references=kept,
                )
            ]
        changes.append(manuscript.Change(paragraph=i, replacement=replacements))
    return changes, Guard(
        layout, book.fingerprint, tuple(p.model_copy(deep=True) for p in proposal.changes)
    )
