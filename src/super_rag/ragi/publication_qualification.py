"""Reconcile public qualifications with publication fields on the answer's own citations."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime
from html import unescape

from super_rag.library.contracts import QuestionCitationBinding
from super_rag.ragi.contracts import PASSAGE_UNAVAILABLE, CitationView

# Only this closed, single-proposition grammar may replace an entire qualification.
# Unrestricted prose can receive a scoped record alongside it, never be erased.
_WHETHER = re.compile(
    r"(?:it (?:is|remains) (?:unclear|unknown|uncertain|unverified)|"
    r"(?:the )?(?:(?:supplied|available|cited|displayed) )?"
    r"(?:excerpts?|passages?|extracts?|text) (?:leaves? (?:open|unverified)|"
    r"(?:do|does) not (?:establish|confirm|show))) whether (.+)",
    re.I,
)
_EDITION = re.compile(
    r"(?:this|the)(?: (?:first|second|third|last|former|latter))? "
    r"(?:article|account|report|story|piece|catalogue|paper|document|bulletin|edition)",
    re.I,
)
_SCOPED = re.compile(
    r"^(?:the )?(?:(?:cited|supplied|available|displayed|quoted) )?"
    r"(?:passages?|extracts?|excerpts?|article text)\b",
    re.I,
)
_EDITION_INTRO = "For the cited editions, the publication records establish the following. "


def _mentions(text: str, name: str) -> bool:
    return bool(name and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I))


def _day(text: str) -> str | None:
    for fmt in ("%Y-%m-%d", "%d %B %Y", "%B %d, %Y", "%d %b %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _outlet_names(card: CitationView) -> tuple[str, ...]:
    publisher = card.publication.publisher if card.publication else None
    if not publisher:
        return ()
    # Mastheads sometimes register a display name followed by a pipe and a tagline.
    return tuple(dict.fromkeys((publisher, publisher.partition(" | ")[0])))


def _bound_sources(
    bindings: tuple[QuestionCitationBinding, ...],
    citations: tuple[CitationView, ...],
) -> tuple[list[CitationView], dict[str, list[str]]]:
    """Use the writer's verified answer-unit bindings, including every competing source."""
    by_evidence = {c.evidence_id: c for c in citations}
    if len(by_evidence) != len(citations):
        return [], {}
    identities = defaultdict(set)
    titles = defaultdict(set)
    for c in citations:
        identities[c.document_id].add((c.saved_project, c.document_name, c.publication, c.current))
        titles[c.document_name.casefold()].add(c.document_id)
    bound = {}
    singles: dict[str, list[str]] = defaultdict(list)
    for unit in bindings:
        if not unit.unit_text or any(e not in by_evidence for e in unit.evidence_ids):
            continue
        cards = [by_evidence[e] for e in unit.evidence_ids]
        one_document = len({c.document_id for c in cards}) == 1
        for c in cards:
            if (
                len(identities[c.document_id]) != 1
                or len(titles[c.document_name.casefold()]) != 1
                or not c.current
                or not c.publication
                or c.passage_unavailable
                or c.excerpt == PASSAGE_UNAVAILABLE
            ):
                continue
            bound[c.evidence_id] = c
            if one_document:
                singles[c.evidence_id].append(unit.unit_text)
    return list(bound.values()), singles


def _topic_in_unit_and_excerpt(topic: str, unit: str, card: CitationView) -> bool:
    # This overlap selects a relevant record to *display*. It never licenses erasure
    # of a qualification or an assertion about who originated the reporting.
    words = re.findall(r"[^\W_]+", topic.casefold())
    ignore = {"the", "and", "for", "that", "this", "with", "article", "report", "story"}
    return any(
        len(word) >= 3
        and word not in ignore
        and _mentions(unit, word)
        and _mentions(card.excerpt, word)
        for word in words
    )


def _statement(c: CitationView, *, include_date: bool) -> str:
    assert c.publication
    title = f"“{unescape(c.document_name)}”"
    publisher = c.publication.publisher
    when = c.publication.published_at
    if include_date and when:
        subject = f"{publisher} published {title}" if publisher else f"{title} was published"
        return f"{subject} {'on' if when.precision == 'date' else 'at'} {when.value}."
    return f"{publisher} is the registered publisher of {title}."


def reconcile_publication_qualifications(
    limitations: tuple[str, ...],
    citations: tuple[CitationView, ...],
    *,
    answer_text: str,
    bindings: tuple[QuestionCitationBinding, ...],
) -> tuple[str, ...]:
    """Use only public fields and explicit inline citation bindings; keep all other uncertainty."""
    if not limitations or not answer_text or not any(c.publication for c in citations):
        return limitations
    cards, singles = _bound_sources(bindings, citations)

    def reconcile(note: str) -> str:
        if _EDITION_INTRO in note:
            return note
        proposition = _WHETHER.fullmatch(note.removesuffix("."))
        if proposition and (
            match := re.fullmatch(
                r"(.+?) published (.+?) on (.+)",
                proposition[1],
                re.I,
            )
        ):
            outlet, referent, when = match.groups()
            matches = [
                c for c in cards if outlet.casefold() in {s.casefold() for s in _outlet_names(c)}
            ]
            by_title = [
                c for c in cards if c.document_name.casefold() == referent.strip('“”"').casefold()
            ]
            if by_title:
                identified = by_title
            elif _EDITION.fullmatch(referent):
                identified = [
                    c
                    for c in cards
                    if any(
                        re.match(re.escape(referent) + r"\b", p, re.I)
                        for p in singles[c.evidence_id]
                    )
                ]
            else:
                return note
            if (
                identified
                and len({c.document_id for c in identified}) == 1
                and identified[0] in matches
            ):
                c = identified[0]
                stamp = c.publication.published_at if c.publication else None
                if stamp and _day(when) == stamp.value[:10]:
                    record = _statement(c, include_date=True)
                    if by_title and stamp.precision == "date":
                        return record
                    # A unit can be *about* a different work. A normalized timestamp
                    # also cannot establish a civil date in an unspecified time zone.
                    return f"{note} {_EDITION_INTRO}{record}"
            return note

        if not _SCOPED.search(note):
            return note
        # For a publication-date lookup the document must be named explicitly.
        # Only add its own reported value. Never interpret a date mentioned in the text.
        date_cards = [
            c
            for c in cards
            if c.publication and c.publication.published_at and _mentions(note, c.document_name)
        ]
        if len({c.document_id for c in date_cards}) == 1 and re.search(
            r"\bpublication date (?:of|for)\s+", note, re.I
        ):
            c = date_cards[0]
            if (
                note.rstrip(".")
                .casefold()
                .endswith(("of " + c.document_name.casefold(), "for " + c.document_name.casefold()))
            ):
                return f"{note} {_EDITION_INTRO}{_statement(c, include_date=True)}"

        # A masthead establishes the publisher of this edition, not the author of a
        # claim or the role of an outlet cited in its text. Preserve the prose on
        # reporting and any other credits verbatim. Link each record to its answer
        # paragraph only when that paragraph cites a single document.
        records: dict[str, str] = {}
        for c in cards:
            for name in _outlet_names(c):
                mention = re.search(
                    r"(?<!\w)"
                    + re.escape(name)
                    + r" (?:reported (?:on|that)|covered|discussed)\s+(.+)",
                    note,
                    re.I,
                )
                if not mention:
                    continue
                topic = re.split(r"\s+(?:or|and)\s+|[.;!?]", mention[1], maxsplit=1, flags=re.I)[0]
                relevant = [
                    p for p in singles[c.evidence_id] if _topic_in_unit_and_excerpt(topic, p, c)
                ]
                if not relevant:
                    continue
                words = relevant[0].split()
                lead = " ".join(words[:12]) + ("…" if len(words) > 12 else "")
                records[c.document_id] = (
                    f"{_statement(c, include_date=False)} The answer cites this article for “{lead}”."
                )
                break
        return f"{note} {_EDITION_INTRO}{' '.join(records.values())}" if records else note

    return tuple(reconcile(item) for item in limitations)
