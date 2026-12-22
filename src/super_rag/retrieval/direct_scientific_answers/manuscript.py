"""Bind a proposed answer to actual Chat references before reviewing or publishing it."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from super_rag.library.citation_presentation import (
    CitationPresentationSource,
    QuestionAnswerPresentation,
    build_question_answer_presentation,
)
from super_rag.library.contracts import QuestionCitationBinding
from super_rag.retrieval.contracts import text_digest

from . import checks, quantities, reading, tabular

PARAGRAPH_LINES = 100
ANSWER_LINES = 600


class References(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    paragraph: int
    references: list[str]


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    paragraph: int
    replacement: list[reading.Paragraph]


def _affected(draft: reading.Draft, numbers: list[int], permitted: set[int]) -> None:
    if (
        not numbers
        or len(numbers) != len(set(numbers))
        or not set(numbers) <= permitted <= set(range(1, len(draft.paragraphs) + 1))
    ):
        raise ValueError("edit refers to an unaffected or unknown paragraph")


def relink(
    draft: reading.Draft, revisions: Sequence[References], permitted: set[int]
) -> reading.Draft:
    _affected(draft, [item.paragraph for item in revisions], permitted)
    result = draft.model_copy(deep=True)
    for item in revisions:
        before = draft.paragraphs[item.paragraph - 1]
        result.paragraphs[item.paragraph - 1] = reading.Paragraph(
            text=before.text, references=item.references
        )
    return result


def edit(draft: reading.Draft, changes: Sequence[Change], permitted: set[int]) -> reading.Draft:
    _affected(draft, [c.paragraph for c in changes], permitted)
    updated = {c.paragraph: c.replacement for c in changes}
    result = [p for i, old in enumerate(draft.paragraphs, 1) for p in updated.get(i, [old])]
    if not 1 <= len(result) <= 100:
        raise ValueError("edit leaves no usable manuscript or too many paragraphs")
    return reading.Draft(paragraphs=result).model_copy(deep=True)


def _cited(book: reading.Reading, p: reading.Paragraph) -> tuple[reading.Line, ...]:
    if not p.references:
        raise ValueError("no supporting locations")
    return tuple(dict.fromkeys(line for ref in p.references for line in book.lookup(ref)))


def link_problems(book: reading.Reading, draft: reading.Draft) -> dict[int, str]:
    missing = {}
    all_ids: set[str] = set()
    for i, p in enumerate(draft.paragraphs, 1):
        try:
            group = _cited(book, p)
        except ValueError as exc:
            missing[i] = str(exc)
            continue
        if len(group) > PARAGRAPH_LINES:
            missing[i] = f"{len(group)} individual lines cited here. At most {PARAGRAPH_LINES} can be displayed."
        all_ids.update(line.source for line in group)
    if len(all_ids) > ANSWER_LINES:
        for i in range(1, len(draft.paragraphs) + 1):
            missing.setdefault(
                i, f"{len(all_ids)} different lines overall. At most {ANSWER_LINES} can be displayed."
            )
    return missing


@dataclass(frozen=True, slots=True)
class Shown:
    text: str
    sources: tuple[str, ...]
    presentation: QuestionAnswerPresentation
    bindings: tuple[QuestionCitationBinding, ...]
    labels: tuple[tuple[str, ...], ...]
    originals: tuple[tuple[reading.Line, ...], ...]

    def checking(self) -> dict[str, object]:
        """Disclose only a paragraph's own support even if another paragraph cites the same page."""
        numbers = {
            key: str(ref.reference_number)
            for ref in self.presentation.references
            for key in ref.evidence_ids
        }
        links = []
        for unit, labels in zip(self.presentation.units, self.labels, strict=True):
            per_number: dict[str, list[str]] = {}
            for key, label in zip(unit.evidence_ids, labels, strict=True):
                per_number.setdefault(numbers[key], []).append(label)
            if tuple(per_number) != tuple(map(str, unit.reference_numbers)):
                raise ValueError("reference numbering changed")
            links.append(per_number)
        return dict(shown=self.presentation.plain_text, links=links)

    def material(self, book: reading.Reading, number: int) -> dict[str, reading.Line]:
        if not 1 <= number <= len(self.labels):
            raise ValueError("no such paragraph")
        seen = dict(zip(self.labels[number - 1], self.originals[number - 1], strict=True))
        if not seen or any(book.index.get(k) != v for k, v in seen.items()):
            raise ValueError("original unavailable or altered")
        return seen


def present(
    book: reading.Reading, anchors: Mapping[str, CitationPresentationSource], draft: reading.Draft
) -> Shown:
    if (
        not 1 <= len(draft.paragraphs) <= 100
        or any(not p.text.strip() or p.text.strip() != p.text for p in draft.paragraphs)
        or link_problems(book, draft)
    ):
        raise ValueError("incomplete or unbound manuscript")
    named = {x.source: k for k, x in book.index.items()}
    if len(named) != len(book.index):
        raise ValueError("ambiguous source")
    originals = tuple(_cited(book, p) for p in draft.paragraphs)
    ids: dict[str, CitationPresentationSource] = {}
    bindings = []
    for i, (rows, p) in enumerate(zip(originals, draft.paragraphs, strict=True)):
        for line in rows:
            line.check()
            anchor = anchors.get(line.source)
            if (
                not line.leaf
                or not line.version
                or not anchor
                or anchor.named_locator is not None
                or (line.source, line.paper, line.title, line.page - 1, line.leaf, line.version)
                != (
                    anchor.evidence_id,
                    anchor.document_id,
                    anchor.document_name,
                    anchor.page_index,
                    anchor.source_leaf_id,
                    anchor.saved_project_version_id,
                )
            ):
                raise ValueError("citation address changed")
            ids[line.source] = anchor
        bindings.append(
            QuestionCitationBinding(
                unit_index=i,
                unit_text=p.text,
                unit_digest=text_digest(p.text),
                evidence_ids=tuple(x.source for x in rows),
            )
        )
    text = "\n\n".join(p.text for p in draft.paragraphs)
    if len(text) > 100_000:
        raise ValueError("display text exceeds capacity")
    presentation = build_question_answer_presentation(
        bindings=bindings, sources=tuple(ids.values())
    )
    labels = tuple(tuple(named[x.source] for x in group) for group in originals)
    return Shown(text, tuple(ids), presentation, tuple(bindings), labels, originals)


def _repeated_measures(shown: Shown) -> dict[int, set[tuple[str, str]]]:
    """Find a repeated value linked to different lines of the same original page."""
    if len(shown.originals) < 2:
        return {}
    by_page: dict[tuple[str, int], set[tuple[str, str]]] = {}
    candidates = {}
    paragraphs = zip(shown.presentation.units, shown.originals, strict=True)
    for number, (unit, rows) in enumerate(paragraphs, 1):
        claims = quantities.measures(unit.text)
        if not claims:
            continue
        missing = claims.copy()
        pages = set()
        for line in rows:
            page = (line.paper, line.page)
            pages.add(page)
            stated = claims & quantities.measures(line.text)
            by_page.setdefault(page, set()).update(stated)
            missing -= stated
        if missing:
            candidates[number] = missing, pages
    return {
        i: missing & set().union(*(by_page[p] for p in pages))
        for i, (missing, pages) in candidates.items()
    }


def faults(
    shown: Shown,
    book: reading.Reading,
    question: str,
    calculations: Mapping[int, tuple[checks.Calculation, ...]],
    *,
    preferences: tuple[str, ...] = (),
    full_text_chat: bool = False,
    failed: dict[int, list[checks.Calculation]] | None = None,
) -> dict[int, tuple[str, ...]]:
    book.validate()
    if not set(calculations) <= set(range(1, len(shown.labels) + 1)):
        raise ValueError("calculation has no bound paragraph")
    errors = {}
    # A number suggested by the researcher is never a source. This is a
    # provenance check only. The reviewer still checks units and scientific role.
    proposed = checks.numeric_literals("\n".join(preferences)) if preferences else set()
    if proposed:
        proposed -= checks.supported_numbers(question)
    shared = _repeated_measures(shown) if full_text_chat else {}
    for number, unit in enumerate(shown.presentation.units, 1):
        local = shown.material(book, number)
        rejected: list[checks.Calculation] = []
        problems, _ = checks.check_text(
            unit.text,
            {k: x.text for k, x in local.items()},
            {k: f"[{x.title}, page {x.page}]" for k, x in local.items()},
            calculations.get(number, ()),
            question,
            interpreted=True,
            measured=True,
            bounded=True,
            ratios=True,
            precise=True,
            named_units=True,
            column_units=tabular.units(book, local),
            continuations={a: b for a, b in book.continuations if a in local and b in local},
            failed=rejected,
        )
        if failed is not None and rejected:
            failed[number] = rejected
        # A printed reference can be shared even when its linked lines differ.
        # A checked calculation or a local number in words can explain the difference.
        # A proof of an unrelated count cannot supply a measured value.
        if not problems and (missing := shared.get(number)):
            for calculation in calculations.get(number, ()):
                missing -= quantities.measures(f"{calculation.result} {calculation.unit}")
            local_values = set().union(*(checks.supported_numbers(line.text) for line in local.values()))
            if any(checks.numeric_literals(value) - local_values for value, _ in missing):
                problems += (
                    "A repeated measurement lacks a value in this paragraph's own linked lines. "
                    "Cite the original line here or supply a verifiable calculation. "
                    "Preserve supported wording and qualifications.",
                )
        if proposed and not problems:
            copied = proposed & checks.numeric_literals(unit.text)
            if copied:
                for line in local.values():
                    copied -= checks.supported_numbers(line.text)
                for calculation in calculations.get(number, ()):
                    copied -= checks.supported_numbers(calculation.result)
                if copied:
                    problems += (
                        "A numerical value lacks support here. Cite its original passage, "
                        "show a verifiable calculation or remove the value.",
                    )
        if re.search(
            r"[\u0085\u2028\u2029]|\[\s*[A-Z][0-9]+(?:\s*[-\u2013,;\]]|\s+[A-Z])", unit.text
        ):
            problems += ("Use one plain paragraph. Put location labels only in references.",)
        if problems:
            errors[number] = problems
    return errors
