"""Project the released claim quotations onto their authenticated source leaf."""

from __future__ import annotations

from super_rag.library.contracts import StoredDocument
from super_rag.library.publication import render_source_details
from super_rag.ragi.citation_windows import citation_windows, render_citation_windows
from super_rag.ragi.contracts import PASSAGE_UNAVAILABLE, CitationView
from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.local_index import IndexedLeaf


def publication_leaf_id(document: StoredDocument) -> str:
    return "source-publication:" + canonical_digest([document.document_id, document.raw_digest])


def citation_display_text(citation: CitationView) -> str:
    """Plain-text counterpart of the citation card, for exports and evaluation."""
    context = citation.reviewed_context
    if context and context != citation.excerpt:
        preview = (
            "No separate quotation was selected from this source. Its reviewed context is shown below."
            if citation.passage_unavailable else citation.excerpt
        )
        return preview + "\n\nSource context used for this answer\n" + context
    return citation.excerpt


def saved_source_text(
    citation: CitationView, document: StoredDocument | None, leaf: IndexedLeaf | None,
) -> str | None:
    """Reopen a citation against its pinned document or registered publication details."""
    if (document is None or document.document_id != citation.document_id
            or document.original_name != citation.document_name
            or document.publication != citation.publication):
        return None
    if (document.publication is not None and citation.page_index is None
            and citation.source_leaf_id == publication_leaf_id(document)):
        text = render_source_details(document.original_name, document.publication)
    elif (leaf is not None and leaf.document_id == document.document_id
            and leaf.page_index == citation.page_index and leaf.content_digest == citation.content_digest):
        text = leaf.text
    else:
        return None
    return text if text_digest(text) == citation.content_digest else None


def present_citation(
    citation: CitationView,
    source: str | None,
    quotes: tuple[str, ...],
    inspected: tuple[int, int] | None,
) -> CitationView:
    """Return original source slices, or an explicit indication that none could be anchored."""
    if source and quotes and inspected and text_digest(source) == citation.content_digest:
        start, end = inspected
        if 0 <= start < end <= len(source):
            windows = citation_windows(source[start:end], quotes)
            if windows:
                ranges = tuple((start + left, start + right) for left, right in windows)
                return render_citation(citation, source, ranges)
    return render_citation(citation, None, ())


def render_citation(
    citation: CitationView, source: str | None, ranges: tuple[tuple[int, int], ...],
    *, reviewed_range: tuple[int, int] | None = None,
) -> CitationView:
    context = None
    if source and reviewed_range and text_digest(source) == citation.content_digest:
        start, end = reviewed_range
        if 0 <= start < end <= len(source) and end - start <= 100_000:
            context = source[start:end]
    # Always clear an older context when the source can no longer be authenticated.
    citation = citation.model_copy(update={
        "reviewed_context": context,
        "reviewed_context_range": reviewed_range if context else None,
    })
    if source and ranges:
        return citation.model_copy(update={
            "excerpt": render_citation_windows(source, ranges),
            "excerpt_ranges": ranges,
            "passage_unavailable": False,
        })
    return citation.model_copy(update={
        "excerpt": PASSAGE_UNAVAILABLE, "excerpt_ranges": (), "passage_unavailable": True,
    })
