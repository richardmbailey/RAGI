"""Resolve printed figure references to mapped caption text in a single paper.

An image association records layout only. No pixels, plotted values or new
source text are supplied by this route.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TypedDict

from super_rag.ingestion.contracts import (
    DocumentElement,
    DocumentIR,
    ElementType,
    ExtractionAssurance,
)
from super_rag.library.source_layout import SourceLayout
from super_rag.retrieval.contracts import (
    DerivedRepresentationRef,
    RepresentationGranularity,
    RepresentationKind,
    RepresentationModality,
    RepresentationUse,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.internal_reference_contracts import (
    ReferenceMentionSpan,
    ReferenceTargetAnchor,
    ReferenceTargetKind,
    SemanticReferenceProposal,
)
from super_rag.retrieval.local_index import IndexedLeaf
from super_rag.retrieval.representations import RepresentationArtifact
from super_rag.text_mapping import SourceTextRange, TextMappingOperation, TextMappingSegment

_NUMBER = r"\d+(?:\.\d+)*"
_TITLE = re.compile(rf"^\s*(?i:fig(?:ure)?\.?)\s+({_NUMBER})(?:\s*([.:|\u2013—])\s+|\s+(?=[A-Z]))(?=\S)")
_LABEL = re.compile(rf"\bfig(?:ure)?s?\.?\s+({_NUMBER})", re.I)
_NEXT = re.compile(rf"\s*(?:,\s*(?:(?:and|or)\s+)?|(?:and|or)\s+|&\s*)({_NUMBER})", re.I)
_PANEL = re.compile(
    r"(?:\s*\(([a-z])(?:\s*[-\u2013—]\s*([a-z]))?\)|([a-z])(?:\s*[-\u2013—]\s*([a-z]))?\b)", re.I | re.ASCII
)
_SIDE = r"(?:left|right|upper|lower|top|bottom)"
_PANEL_WORD = re.compile(r"\bpanels?\b\s*[:=]?\s*", re.I)
_PANEL_NAME = re.compile(
    rf"\(([a-z])(?:\s*[-\u2013—]\s*([a-z]))?\)|\b({_SIDE}|[a-z])\b", re.I | re.ASCII
)
_PANEL_JOIN = re.compile(
    r"\s*(?:([-\u2013—]|(?:through|to)\b)|[,;]\s*(?:(?:and|or)\b|&)?|[&/+]|"
    r"(?:and/or|and|or|plus|compared\s+with|with|versus|vs)\b\.?)\s*", re.I
)
_UNSUPPORTED_NAME = re.compile(r"[(\d]|[a-z]\d|\b[ivx]{2,}\b", re.I)
_CAPTION_TYPES = {ElementType.caption, ElementType.paragraph}
_MAX_LINES = 24
_MAX_LABELS = 4
_END = re.compile(r"""[.?!]["'\u2019”)\]]*\s*$""")


@dataclass(frozen=True)
class FigureCaption:
    number: str
    panels: frozenset[str]
    runs: tuple[tuple[IndexedLeaf, ...], ...]
    image_id: str | None = None


@dataclass(frozen=True)
class CaptionMatch:
    anchor: ReferenceTargetAnchor
    views: tuple[RepresentationArtifact, ...]
    captions: tuple[FigureCaption, ...]

    def limitation(self) -> str:
        noun = "caption was" if len(self.captions) == 1 else "captions were"
        message = f"The printed figure {noun} retrieved. The plotted data have not been inspected."
        if any(len(c.runs) > 1 for c in self.captions):
            message += " The caption text is incomplete. A line awaiting review separates the passages."
        elif any(not _END.search(c.runs[-1][-1].text) for c in self.captions):
            message += " The caption text may be incomplete."
        return message

    def observations(self) -> list[dict[str, object]]:
        return [
            dict(
                number=c.number,
                panels=sorted(c.panels),
                page_index=c.runs[0][0].page_index,
                image_element_id=c.image_id,
                runs=len(c.runs),
            )
            for c in self.captions
        ]


def _panels(text: str) -> frozenset[str]:
    # Require a series of printed labels. A reference to another panel in
    # running prose or an isolated parenthesised variable is insufficient.
    names = set()
    for pattern in (r"(?:^|[.:;]\s+)\(([a-z])\)\s+", r"(?:^|[.:;]\s+)([a-z])\s+(?=[A-Z0-9])"):
        labels = re.findall(pattern, text)
        if len(labels) >= 2 and labels == list("abcdefghijklmnopqrstuvwxyz"[: len(labels)]):
            names.update(labels)
    for a, b in (("left", "right"), ("upper", "lower"), ("top", "bottom")):
        if all(re.search(rf"(?:^|[.;]\s+){side}\s*:", text, re.I) for side in (a, b)):
            names.update((a, b))
    return frozenset(names)


def _second_column(layout: SourceLayout, i: int, j: int) -> tuple[IndexedLeaf, ...]:
    """Accept two aligned blocks only when the right column completes the caption."""
    if j >= len(layout.lines) or j - i < 2:
        return ()
    start, last, first = layout.lines[i], layout.lines[j - 1], layout.lines[j]
    a, b, c = start.bounding_box, last.bounding_box, first.bounding_box
    if (
        not a
        or not b
        or not c
        or start.page_index != first.page_index
        or first.element_type != ElementType.paragraph
        or not layout.placed(first)
        or _END.search(last.text or "")
        or _TITLE.match(first.text or "")
        or re.match(r"(?i)^(?:fig(?:ure)?\.?|table)\s+\d", first.text or "")
        or layout.next.get(last.element_id) != first.element_id
    ):
        return ()
    h = a.y1 - a.y0
    if (
        abs(c.y0 - a.y0) > 0.5 * h
        or not 0 < c.x0 - b.x1 <= 6 * h
        or abs((c.x1 - c.x0) - (a.x1 - a.x0)) > 5 * h
        or abs((c.y1 - c.y0) - h) > 0.4 * h
    ):
        return ()
    runs = _caption_runs(layout, j, turn=False)
    if len(runs) != 1 or not 2 <= len(runs[0]) <= _MAX_LINES - (j - i):
        return ()
    end = layout.lines[j + len(runs[0]) - 1]
    if not end.bounding_box or abs(end.bounding_box.y1 - b.y1) > 1.6 * h or not _END.search(end.text or ""):
        return ()
    return runs[0]


def _caption_runs(layout: SourceLayout, i: int, *, turn: bool = True) -> tuple[tuple[IndexedLeaf, ...], ...]:
    first = layout.lines[i]
    item = layout.original(first)
    if not item:
        return ()
    runs = [[item]]
    previous = first
    for line in layout.lines[i + 1 : i + _MAX_LINES]:
        if (
            line.element_type not in {*_CAPTION_TYPES, ElementType.formula}
            or not layout.aligned(previous, line)
            or _TITLE.match(line.text or "")
            or re.match(r"(?i)^table\s+\d", line.text or "")
        ):
            break
        page, start, box = layout.pages[first.page_index], first.bounding_box, line.bounding_box
        if not page or not start or not box or box.x1 > start.x1 + 0.12 * (start.x1 - start.x0):
            break
        # A short last line of a full-width caption can inherit a column's
        # heading. Accept only its ending, never the rest of the column.
        last = line.section_path != first.section_path
        if last and not (
            start.x1 - start.x0 >= 0.6 * page.width
            and box.x1 < start.x1
            and _END.search(line.text or "")
            and not _END.search(previous.text or "")
        ):
            break
        if line.requires_review and line.element_type == ElementType.formula and len(runs) == 1:
            # Geometry alone can delimit a separate series of panel descriptions.
            # No text from a withheld line may enter a passage or panel label.
            runs.append([])
        elif (leaf := layout.original(line)) is not None and leaf.generation_id == item.generation_id:
            if runs[-1] and runs[-1][-1].source_order + 1 != leaf.source_order:
                break
            if not runs[-1] and runs[0][-1].source_order + 2 != leaf.source_order:
                break
            runs[-1].append(leaf)
        else:
            break
        if last:
            break
        previous = line
    if turn and len(runs) == 1:
        right = _second_column(layout, i, i + len(runs[0]))
        if (
            right
            and right[0].source_order == runs[0][-1].source_order + 1
            and right[0].generation_id == item.generation_id
        ):
            runs[0].extend(right)
    if len(runs) == 2 and not _panels(" ".join(leaf.text for leaf in runs[1])):
        runs.pop()
    return tuple(tuple(run) for run in runs)


def _directly_above(image: DocumentElement, title: DocumentElement, layout: SourceLayout) -> bool:
    a, b = image.bounding_box, title.bounding_box
    if not a or not b or not layout.placed(image) or not layout.placed(title):
        return False
    height = b.y1 - b.y0
    return (
        0 <= b.y0 - a.y1 <= 2 * height and abs(a.x0 - b.x0) <= 2 * height and abs(a.x1 - b.x1) <= 2 * height
    )


def read_captions(ir: DocumentIR, leaves: Iterable[IndexedLeaf]) -> tuple[FigureCaption, ...]:
    layout = SourceLayout(ir, leaves)
    images: dict[int, list[DocumentElement]] = defaultdict(list)
    declared: dict[str, set[str]] = defaultdict(set)
    owners: dict[str, set[str]] = defaultdict(set)
    for edge in ir.reading_order:
        if edge.relation == "caption_of":
            declared[edge.from_element_id].add(edge.to_element_id)
            owners[edge.to_element_id].add(edge.from_element_id)
    for e in layout.lines:
        if (
            e.element_type == ElementType.figure
            and not e.requires_review
            and e.extraction_assurance != ExtractionAssurance.unverified
        ):
            images[e.page_index].append(e)
    reserved = {t.caption_element_id for t in ir.tables}
    table_ids = {e.element_id for e in layout.lines if e.element_type == ElementType.table}
    reserved.update(key for key, targets in declared.items() if targets & table_ids)
    candidates = []
    for i, e in enumerate(layout.lines):
        if e.element_type not in _CAPTION_TYPES or e.element_id in reserved:
            continue
        title = _TITLE.match(e.text or "")
        if not title or (e.element_type != ElementType.caption and not layout.placed(e)):
            continue
        runs = _caption_runs(layout, i)
        if not runs:
            continue
        panels = frozenset(p for run in runs for p in _panels(" ".join(leaf.text for leaf in run)))
        if title[2] is None and e.element_type != ElementType.caption and not panels:
            # Some journals print no punctuation after the number. Require a
            # separate block of at least two lines for this weaker title form.
            if len(runs[0]) < 2 or (i and layout.aligned(layout.lines[i - 1], e)):
                continue
        if e.element_id in declared:
            links = declared[e.element_id]
            choices = [
                im
                for im in images[e.page_index]
                if im.element_id in links and len(links) == 1 and owners[im.element_id] == {e.element_id}
            ]
        else:
            choices = [
                im
                for im in images[e.page_index]
                if im.element_id not in owners and _directly_above(im, e, layout)
            ]
        image_id = None
        if len(choices) == 1:
            image = choices[0]
            printed = _LABEL.match(image.text or "")
            if (not printed or printed[1] == title[1]) and (
                e.element_id in declared or layout.next.get(image.element_id) == e.element_id
            ):
                image_id = image.element_id
        candidates.append(FigureCaption(title[1], panels, runs, image_id))
    counts = Counter(c.image_id for c in candidates)
    return tuple(
        replace(c, image_id=None) if c.image_id and counts[c.image_id] != 1 else c for c in candidates
    )


def _letter_range(first: str, last: str) -> set[str] | None:
    if len(first) != 1 or len(last) != 1 or first >= last:
        return None
    return {chr(n) for n in range(ord(first), ord(last) + 1)}


def _named_panels(text: str) -> set[str] | None:
    """Read each explicit panel list, including ranges and comparisons.

    Descriptions such as 'the panel comparing spectra' add no label. An
    incomplete range or an unsupported label must not narrow a comparison
    to the first panel or turn it into a request for the whole figure.
    """
    starts = {word.end() for word in _PANEL_WORD.finditer(text)}
    if not starts:
        return set()
    # The same list may precede the noun, as in 'left and right panels'.
    # Find its first label without treating the article in 'a panel' as a label.
    first = end = 0
    for item in _PANEL_NAME.finditer(text):
        if not end or not _PANEL_JOIN.fullmatch(text, end, item.start()):
            first = item.start()
        end = item.end()
        if text[first:end].lower() != "a" and re.match(r"\s+panels?\b", text[end:], re.I):
            starts.add(first)

    names: set[str] = set()
    for pos in starts:
        range_start = None
        while True:
            token = _PANEL_NAME.match(text, pos)
            if not token:
                if range_start or _UNSUPPORTED_NAME.match(text, pos):
                    return None
                break
            name = (token[1] or token[3]).lower()
            if token[2] or range_start:
                if token[2] and range_start:
                    return None
                span = _letter_range(range_start or name, token[2].lower() if token[2] else name)
                if not span:
                    return None
                names.update(span)
            else:
                names.add(name)
            join = _PANEL_JOIN.match(text, token.end())
            if not join:
                if re.match(r"\s*\([a-z]\)", text[token.end():], re.I):
                    return None
                break
            range_start = name if join[1] else None
            pos = join.end()
    return names


def _labels(text: str) -> dict[str, set[str]] | None:
    """Parse printed labels, lists and letter ranges. None denotes invalid syntax."""
    result: dict[str, set[str]] = {}
    for start in _LABEL.finditer(text):
        number: re.Match[str] | None = start
        while number:
            key = number[1]
            end = number.end()
            panels = result.setdefault(key, set())
            if m := _PANEL.match(text, end):
                a, b = (m[1] or m[3]).lower(), m[2] or m[4]
                if b:
                    span = _letter_range(a, b.lower())
                    if not span:
                        return None
                    panels.update(span)
                else:
                    panels.add(a)
                end = m.end()
            if re.match(r"\w|\s*[-\u2013—(]", text[end:]):
                return None
            join = _PANEL_JOIN.match(text, end)
            if join and re.match(r"\(?[a-z]\b", text[join.end():], re.I):
                return None
            number = _NEXT.match(text, end)
    return result


def requests_figure(mention: ReferenceMentionSpan, proposal: SemanticReferenceProposal) -> bool:
    return bool(
        proposal.expected_target_kind in {None, ReferenceTargetKind.figure}
        and _LABEL.search(mention.mention_text)
    )


def _requested(mention: ReferenceMentionSpan, proposal: SemanticReferenceProposal) -> dict[str, set[str]]:
    labels = _labels(mention.mention_text)
    requested = _labels(proposal.target_description)
    if (
        not labels
        or requested is None
        or requested.keys() - labels.keys()
        or proposal.quoted_mention != mention.mention_text
        or len(labels) > _MAX_LABELS
        or any(len(key) > 32 for key in labels)
    ):
        return {}
    for key, panels in requested.items():
        if labels[key] and panels and labels[key] != panels:
            return {}
        labels[key].update(panels)
    for text in (mention.mention_text, proposal.target_description):
        explicit = _named_panels(text)
        if explicit is None:
            return {}
        if not explicit:
            continue
        if len(labels) != 1:
            return {}
        panels = next(iter(labels.values()))
        if panels and panels != explicit:
            return {}
        panels.update(explicit)
    return labels


class _Lineage(TypedDict):
    mapping_digest: str
    source_element_lengths: tuple[tuple[str, int], ...]
    source_region_ids: tuple[str, ...]
    page_indexes: tuple[int, ...]
    upstream_artifact_digests: tuple[str, ...]


def _mapped_run(run: tuple[IndexedLeaf, ...]) -> RepresentationArtifact:
    """Map each printed character to a source. Only the line separators are new."""
    text = "\n".join(item.text for item in run)
    mappings: list[TextMappingSegment] = []
    pos = 0
    for item in run:
        if pos:
            mappings.append(
                TextMappingSegment(
                    output_start=pos,
                    output_end=pos + 1,
                    operation=TextMappingOperation.inserted_separator,
                )
            )
            pos += 1
        mappings.append(
            TextMappingSegment(
                output_start=pos,
                output_end=pos + len(item.text),
                operation=TextMappingOperation.exact_copy,
                source_ranges=(
                    SourceTextRange(
                        source_leaf_id=item.leaf_id,
                        source_element_id=item.element_ids[0],
                        start_char=0,
                        end_char=len(item.text),
                    ),
                ),
            )
        )
        pos += len(item.text)
    ids = [leaf.leaf_id for leaf in run]
    fields = _Lineage(
        mapping_digest=canonical_digest([m.model_dump(mode="json") for m in mappings]),
        source_element_lengths=tuple((leaf.element_ids[0], len(leaf.text)) for leaf in run),
        source_region_ids=tuple(dict.fromkeys(r for leaf in run for r in leaf.region_ids)),
        page_indexes=(run[0].page_index,),
        upstream_artifact_digests=tuple(leaf.content_digest for leaf in run),
    )
    scope = ["public"]
    digest = canonical_digest(dict(source_leaf_ids=ids, taint_access_scope=scope, **fields))
    identity = canonical_digest([run[0].generation_id, run[0].document_id, digest])
    return RepresentationArtifact(
        reference=DerivedRepresentationRef(
            representation_id="representation:caption:" + identity,
            generation_id=run[0].generation_id,
            kind=RepresentationKind.embedding_input,
            source_leaf_ids=ids,
            content_digest=text_digest(text),
            input_digest=digest,
            generator_type="figure_caption",
            generator_version="figure-caption.v1",
            permitted_use=RepresentationUse.retrieval_only,
            modality=RepresentationModality.text,
            granularity=RepresentationGranularity.passage,
            taint_access_scope=scope,
            specification_digest=canonical_digest({"profile": "figure-caption.v1"}),
        ),
        retrieval_text=text,
        text_mappings=tuple(mappings),
        source_element_ids=tuple(leaf.element_ids[0] for leaf in run),
        section_path=run[0].heading_path,
        **fields,
    )


def match_captions(
    mention: ReferenceMentionSpan,
    proposal: SemanticReferenceProposal,
    captions: tuple[FigureCaption, ...],
) -> CaptionMatch | None:
    if not requests_figure(mention, proposal):
        return None
    labels = _requested(mention, proposal)
    selected = []
    for key, panels in labels.items():
        matches = [c for c in captions if c.number == key]
        if len(matches) != 1 or not panels <= matches[0].panels:
            return None
        selected.append(matches[0])
    # One mention may select one target. A list can name a single block
    # of adjacent captions. Never use it to visit separate parts of a paper.
    if len(selected) > 1:
        selected.sort(key=lambda c: c.runs[0][0].source_order)
        if any(
            a.runs[-1][-1].page_index != b.runs[0][0].page_index
            or a.runs[-1][-1].source_order + 1 != b.runs[0][0].source_order
            for a, b in pairwise(selected)
        ):
            return None
    lines = [leaf for c in selected for run in c.runs for leaf in run]
    if not lines or any(
        leaf.document_id != mention.document_id
        or leaf.generation_id != mention.generation_id
        or leaf.leaf_id in mention.source_leaf_ids
        or mention.source_element_id in leaf.element_ids
        for leaf in lines
    ):
        return None
    if any(
        a.next_leaf_id not in (None, b.leaf_id) or b.previous_leaf_id not in (None, a.leaf_id)
        for a, b in pairwise(lines)
    ):
        return None
    if len(lines) > _MAX_LABELS * _MAX_LINES or sum(len(item.text) for item in lines) > 100_000:
        return None
    views = tuple(_mapped_run(run) for c in selected for run in c.runs)
    ids = tuple(view.reference.representation_id for view in views)
    label = ("caption for Figure " if len(labels) == 1 else "captions for Figures ") + " and ".join(labels)
    anchor = ReferenceTargetAnchor(
        anchor_id="caption:" + canonical_digest([ids, mention.mention_text]),
        document_id=mention.document_id,
        generation_id=mention.generation_id,
        target_kind=ReferenceTargetKind.figure,
        canonical_label=label,
        exact_aliases=(mention.mention_text,),
        target_element_ids=tuple(leaf.element_ids[0] for leaf in lines),
        source_leaf_ids=tuple(leaf.leaf_id for leaf in lines),
        target_representation_ids=ids,
        heading_path=lines[0].heading_path,
        source_order_start=min(leaf.source_order for leaf in lines),
        source_order_end=max(leaf.source_order for leaf in lines),
    )
    return CaptionMatch(anchor, views, tuple(selected))


def numbered_targets(
    anchors: tuple[ReferenceTargetAnchor, ...],
    mention: ReferenceMentionSpan,
    proposal: SemanticReferenceProposal,
) -> tuple[ReferenceTargetAnchor, ...]:
    """Never route a printed figure number to the most similar other figure."""
    wanted = _requested(mention, proposal)
    if not wanted:
        return ()
    result = []
    for a in anchors:
        if (
            a.target_kind != ReferenceTargetKind.figure
            or a.document_id != mention.document_id
            or a.generation_id != mention.generation_id
        ):
            continue
        if a.anchor_id.startswith("caption:"):
            if a.exact_aliases == (mention.mention_text,):
                result.append(a)
            continue
        if any(_LABEL.match(alias) and _labels(alias) == wanted for alias in a.exact_aliases):
            result.append(a)
    return tuple(result)
