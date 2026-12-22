"""Use Chat's actual presentation rules before the independent scientific reading."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from super_rag.retrieval.contracts import canonical_digest, text_digest

from .checks import source_groups

if TYPE_CHECKING:
    from collections.abc import Mapping

    from super_rag.retrieval.associative_evidence.session import Session

    from .writer import Draft, Evidence


@dataclass(frozen=True)
class Preview:
    text: str
    links: tuple[tuple[int, tuple[str, ...]], ...]
    identity: str
    defects: tuple[tuple[int, str], ...] = ()

    def packet(self, draft: Draft) -> dict[str, object]:
        if self.defects:
            return {"blocked": self.defects, "unapproved_draft": draft.model_dump(mode="json")}
        return {
            "plain_text": self.text,
            "number_to_passages": dict(self.links),
            "local_passages_in_paragraph_order": [p.sources for p in draft.paragraphs],
        }


def prepare(session: Session, draft: Draft, sources: Mapping[str, Evidence], limit: int) -> Preview:
    from super_rag.library.citation_presentation import build_question_answer_presentation
    from super_rag.library.contracts import QuestionCitationBinding

    from .publication import references

    session.guard()
    faults = []
    size = 0
    for i, p in enumerate(draft.paragraphs, 1):
        try:
            source_groups(p.sources, sources)
        except ValueError as exc:
            faults.append((i, str(exc)))
            continue
        size += (
            len(p.text)
            + sum(
                1 + len(label)
                for label in dict.fromkeys(sources[key].citation_label for key in p.sources)
            )
            + (2 if i > 1 else 0)
        )
        if size > limit:
            faults.append(
                (
                    i,
                    f"Fit the answer and original citation labels in {limit} characters. "
                    "Keep the necessary references and limitations.",
                )
            )
    if not faults:
        try:
            references(draft, sources)
        except ValueError:
            faults.extend(
                (i, "Regroup the local citations by page without losing support.")
                for i in range(1, len(draft.paragraphs) + 1)
            )
    if faults:
        return Preview("", (), "", tuple(faults))

    locations = {}
    keys: dict[str, list[str]] = {}
    bindings = []
    for i, paragraph in enumerate(draft.paragraphs):
        ids = []
        for alias in paragraph.sources:
            eid = sources[alias].source_artifact_id
            if eid not in locations:
                location = session.resolve(eid).location
                if not location or location.evidence_id != eid:
                    raise ValueError("missing or changed citation location")
                locations[eid] = location
            ids.append(eid)
            if alias not in keys.setdefault(eid, []):
                keys[eid].append(alias)
        bindings.append(
            QuestionCitationBinding(
                unit_index=i,
                unit_text=paragraph.text,
                unit_digest=text_digest(paragraph.text),
                evidence_ids=tuple(dict.fromkeys(ids)),
            )
        )
    display = build_question_answer_presentation(
        bindings=bindings, sources=tuple(locations.values())
    )
    links = tuple(
        (r.reference_number, tuple(a for eid in r.evidence_ids for a in keys[eid]))
        for r in display.references
    )
    return Preview(display.plain_text, links, canonical_digest(display.model_dump(mode="json")))
