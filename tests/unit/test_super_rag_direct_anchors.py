"""Physical locations can carry several distinct, ordered pieces of reviewed evidence."""

from types import SimpleNamespace

import pytest

from super_rag.retrieval.direct_scientific_answers import checks, publication
from super_rag.retrieval.direct_scientific_answers.writer import Draft, Paragraph


def sources(n=24, width=4):
    return {
        f"E{i}": SimpleNamespace(
            document_id=f"doc{i // (width * 2)}",
            citation_label=f"[report{i // (width * 2)}.pdf, page {i // width % 2 + 1}]",
            source_text=f"Inspected entry {i}.",
        )
        for i in range(n)
    }


def candidate(*paragraphs):
    return Draft(
        paragraphs=tuple(
            Paragraph(text=f"Interpretation {i}.", sources=tuple(refs))
            for i, refs in enumerate(paragraphs, 1)
        )
    )


def test_keep_every_piece_and_its_order_even_when_there_are_more_than_twenty():
    rows = sources()
    all_ids = tuple(rows)
    draft = candidate(all_ids, all_ids[2:14], all_ids[::-1])
    assert not checks.mechanical(draft, rows, {})
    links, references = publication.references(draft, rows)
    assert len(links.claims) <= 64
    indexed = {c.claim_alias: c for c in links.claims}
    assert len(indexed) == len(links.claims)
    for paragraph, part in zip(draft.paragraphs, references, strict=True):
        assert 0 < len(part) <= 20
        assert tuple(a for k in part for a in indexed[k].evidence_aliases) == paragraph.sources
    assert len(references[1]) == 12
    for link in links.claims:
        same = [rows[k] for k in link.evidence_aliases]
        assert all(r.citation_label == link.text for r in same)
        assert len({r.document_id for r in same}) == 1
        assert link.exact_quote == same[0].source_text


def test_never_merge_across_documents_locations_or_other_intervening_pieces():
    rows = sources(21, width=1)
    ids = tuple(rows)
    for i, r in enumerate(rows.values()):
        r.citation_label = "[identical.pdf, page 1]"
        r.document_id = f"part{i % 2}"
    draft = candidate(ids)
    issues = checks.mechanical(draft, rows, {})
    assert "20" in str(issues)
    with pytest.raises(ValueError):
        publication.references(draft, rows)
    for i, r in enumerate(rows.values()):
        r.citation_label = f"[different.pdf, page {i % 2 + 1}]"
        r.document_id = "same"
    assert "20" in str(checks.mechanical(draft, rows, {}))
    with pytest.raises(ValueError):
        publication.references(draft, rows)


@pytest.mark.parametrize("last", ["E0", "E99"])
def test_large_lists_still_check_duplicate_and_unknown_identifiers(last):
    rows = sources()
    draft = candidate([*rows, last])
    assert checks.mechanical(draft, rows, {})
    with pytest.raises(ValueError):
        publication.references(draft, rows)


def test_global_bound_is_represented_without_changing_any_local_support():
    rows = sources(72, width=4)
    groups = [list(rows)[i : i + 12] for i in range(0, 72, 12)]
    draft = candidate(*groups)
    assert not checks.mechanical(draft, rows, {})
    links, references = publication.references(draft, rows)
    indexed = {c.claim_alias: c for c in links.claims}
    assert len(indexed) == len(links.claims) <= 64
    for paragraph, part in zip(draft.paragraphs, references, strict=True):
        assert tuple(a for k in part for a in indexed[k].evidence_aliases) == paragraph.sources


def test_do_not_expand_a_draft_that_already_fits():
    rows = sources(20)
    draft = candidate(rows, tuple(rows)[::-1])
    links, references = publication.references(draft, rows)
    assert [c.evidence_aliases for c in links.claims] == [(s,) for s in rows]
    assert references[0] == references[1][::-1]


def test_no_silent_truncation_or_untraceable_join():
    rows = sources(64, width=64)
    draft = candidate(rows)
    links, references = publication.references(draft, rows)
    indexed = {c.claim_alias: c for c in links.claims}
    assert 4 <= len(references[0]) <= 20
    assert tuple(a for k in references[0] for a in indexed[k].evidence_aliases) == tuple(rows)
    rows["E61"].source_text = "x" * 8001
    unchanged, _ = publication.references(draft, rows)
    assert unchanged == links
    with pytest.raises(ValueError):
        publication.references(candidate(["E61"]), rows)


def test_first_displayable_complete_piece_is_the_anchor_and_other_context_is_retained():
    from super_rag.retrieval.citation_windows import project_reviewed_quotes

    rows = sources(21, width=21)
    rows["E0"].source_text = "X" * 4001
    rows["E1"].source_text = "A" * 4000
    rows["E20"].source_text = "Y" * 8000
    links, parts = publication.references(candidate(rows), rows)
    assert [a for c in links.claims for a in c.evidence_aliases] == list(rows)
    assert len(parts) == 1
    displayed = project_reviewed_quotes(
        {k: row.source_text for k, row in rows.items()},
        [(c.exact_quote, c.evidence_aliases) for c in links.claims],
    )
    assert displayed.keys() == {"E1"}
    assert displayed["E1"].ranges == ((0, 4000),)
    assert links.claims[1].exact_quote == rows["E20"].source_text
