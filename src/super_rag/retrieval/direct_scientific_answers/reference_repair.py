"""Explain failed locations to the editor. Only manuscript.present can bind an answer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import groupby

from . import manuscript, reading


@dataclass(frozen=True, slots=True)
class Inspection:
    draft: reading.Draft
    problems: dict[int, str]
    page_splits: int = 0
    invalid: int = 0
    over_limit: bool = False
    can_edit: bool = False
    has_gap: bool = False


def _span(letter: str, start: int, end: int) -> str:
    return f"{letter}{start}" if start == end else f"{letter}{start}-{end}"


def _ranges(
    book: reading.Reading, reference: str
) -> tuple[list[str], list[str], set[str]]:
    """Find original runs and gaps, without crossing a paper, version or page.

    A gap makes every run advisory only. Never truncate a reference to fit.
    """
    match = reading.LOCATION.fullmatch(reference)
    if not match:
        return [], [], set()
    paper, lo, hi = match.groups()
    start, end = int(lo), int(hi or lo)
    # Never iterate to an arbitrary endpoint supplied by the writer.
    if not 1 <= end - start + 1 <= len(book.index) + 1:
        return [], [], set()
    runs, gaps = [], []
    sources = set()
    identity = None
    previous_page = 0

    def page(i: int) -> int | None:
        line = book.index.get(paper + str(i))
        return line.page if line else None

    for number, group in groupby(range(start, end + 1), key=page):
        indices = list(group)
        span = _span(paper, indices[0], indices[-1])
        if number is None:
            gaps.append(span)
            continue
        lines = book.lookup(span)
        for i, line in zip(indices, lines, strict=True):
            if identity is None:
                identity = line.paper, line.version
            if (
                identity != (line.paper, line.version)
                or line.order != i
                or line.page < previous_page
                or line.source in sources
            ):
                raise ValueError("inconsistent original reference range")
            sources.add(line.source)
            previous_page = line.page
        runs.append(span)
    return runs, gaps, sources


def on_pages(book: reading.Reading, reference: str) -> list[str]:
    """Keep an exact reference, splitting it only at verified page boundaries."""
    try:
        book.lookup(reference)
    except ValueError:
        runs, gaps, _ = _ranges(book, reference)
        if not runs or gaps:
            raise
        return runs
    return [reference]


def _examples(spans: list[str]) -> str:
    return ", ".join(spans[:6]) + (" (and others)" if len(spans) > 6 else "")


def inspect(book: reading.Reading, draft: reading.Draft) -> Inspection:
    """Check all entries, including those after a bad one, before either repair attempt."""
    issues: dict[int, str] = {}
    paragraphs = []
    all_bound: set[str] = set()
    all_visible: set[str] = set()
    splits = invalid = 0
    over_limit = False
    can_edit = True
    has_gap = False
    for i, paragraph in enumerate(draft.paragraphs, 1):
        refs: list[str] = []
        bound: set[str] = set()
        visible: set[str] = set()
        errors = []
        if not paragraph.references:
            errors.append("No supporting locations.")
            invalid += 1
        for j, ref in enumerate(paragraph.references, 1):
            try:
                lines = book.lookup(ref)
            except ValueError as error:
                runs, gaps, available = _ranges(book, ref)
                if runs and not gaps:
                    # All labels are present. Only page boundaries change.
                    refs.extend(runs)
                    bound.update(available)
                    splits += 1
                    continue
                invalid += 1
                visible.update(available)
                label = f" ({ref})" if re.fullmatch(r"[A-Za-z0-9\u2013-]{1,24}", ref) else ""
                detail = f"Entry {j}{label}: {error}."
                if gaps and runs:
                    has_gap = True
                    detail += f" Missing {_examples(gaps)}. Visible runs to check: {_examples(runs)}."
                errors.append(detail)
            else:
                bound.update(line.source for line in lines)
            refs.append(ref)
        paragraphs.append(reading.Paragraph(text=paragraph.text, references=refs))
        visible.update(bound)
        all_bound.update(bound)
        all_visible.update(visible)
        if errors or len(bound) > manuscript.PARAGRAPH_LINES:
            # Bound the explanation without deleting anything from draft or originals.
            notes = errors[:8]
            if len(errors) > len(notes):
                notes.append(f"Check {len(errors) - len(notes)} further invalid entries.")
            notes.append(f"{len(bound)} distinct lines already bound.")
            if len(visible) > len(bound):
                notes.append(f"{len(visible)} distinct lines including visible parts of broken ranges.")
            if len(visible) > manuscript.PARAGRAPH_LINES:
                over_limit = True
                notes.append(f"Select at most {manuscript.PARAGRAPH_LINES} precise lines here.")
            can_edit &= bool(visible)
            issues[i] = " ".join(notes)
    limit = manuscript.ANSWER_LINES
    if len(all_visible) > limit:
        over_limit = True
        # A speculative part of a broken range cannot authorise edits elsewhere.
        affected = range(1, len(paragraphs) + 1) if len(all_bound) > limit else list(issues)
        for i in affected:
            issues[i] = (
                issues.get(i, "") + f" Answer has {len(all_bound)} bound lines, "
                f"{len(all_visible)} including visible portions. Use at most {limit} overall."
            ).strip()
    result = reading.Draft(paragraphs=paragraphs) if splits else draft
    return Inspection(
        result, issues, page_splits=splits, invalid=invalid, over_limit=over_limit,
        can_edit=can_edit and bool(issues), has_gap=has_gap,
    )
