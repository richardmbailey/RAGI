"""Keep numerical displays as separately checked sources alongside their context."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from super_rag.ragi import direct_displays as display
from super_rag.ragi.saved_project_search import _Passage, _source_key
from tests.unit.test_super_rag_direct_paragraphs import atom, blocks, mapped


def fixture():
    rows = [
        atom(0, "Each estimate is"),
        atom(1, "given by"),
        atom(2, "x + y", modality="formula"),
        atom(3, "with a correction of"),
        atom(4, "z ± 0.2", modality="formula"),
        atom(5, "for the late readings"),
        atom(6, "only."),
    ]
    left = mapped(rows[:2], "Each estimate is given by", "intro")
    right = mapped(rows[-2:], "for the late readings only.", "end")
    owners = blocks(rows, (left, rows[:2]), (right, rows[-2:]))
    doc = SimpleNamespace(document_id="book")
    project = SimpleNamespace(project_id="p", version_id="v")
    source = SimpleNamespace(
        project=project,
        documents={"book": doc},
        snapshot=SimpleNamespace(generation=SimpleNamespace(generation_id="edition")),
        leaves={x.leaf_id: x for x in rows},
        read_together=owners,
        issued={"intro": left},
        prose_navigation=lambda d: {
            x.leaf_id: (
                rows[i - 1].leaf_id if i else None,
                rows[i + 1].leaf_id if i < len(rows) - 1 else None,
            )
            for i, x in enumerate(rows)
        },
        split_prose_companions=lambda leaf: (),
    )
    entries = [
        SimpleNamespace(
            element_id=entry.element_ids[0],
            text=entry.text,
            element_type=SimpleNamespace(value=entry.modality),
            page_index=entry.page_index,
            requires_review=False,
        )
        for entry in rows
    ]
    section = {e.element_id: () for e in entries}
    return source, entries, section, _Passage(project, doc, left)


def groups(source, entries, section):
    return display.groups(source, "book", entries, section)


def test_display_keeps_numbers_qualifiers_and_independent_evidence_ids():
    index, es, sec, _ = fixture()
    (group,) = groups(index, es, sec)
    assert [x.leaf_id for x in group] == ["intro", "line-2", "line-3", "line-4", "end"]
    assert [g.modality for g in group] == [
        "paragraph",
        "formula",
        "paragraph",
        "formula",
        "paragraph",
    ]
    assert group[3].text == "z ± 0.2"


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_section",
        "different_page",
        "not_text",
        "formula_digest",
        "needs_review",
        "reorder",
        "wrong_kind",
        "wrong_document",
        "other_generation",
        "unavailable",
        "ambiguous",
        "oversize",
        "split",
    ],
)
def test_never_cross_a_boundary_or_invent_a_join(fault):
    idx, es, sec, _ = fixture()
    es = es[:4]
    x = idx.leaves["line-2"]
    if fault == "wrong_section":
        sec[es[2].element_id] = ("other",)
    if fault == "different_page":
        es[2].page_index += 1
    if fault == "not_text":
        es[2].text = "x - y"
    if fault == "formula_digest":
        idx.leaves[x.leaf_id] = x.model_copy(
            update={"content_digest": idx.leaves["line-1"].content_digest}
        )
    if fault == "needs_review":
        es[2].requires_review = True
    if fault == "reorder":
        es[2], es[3] = es[3], es[2]
    if fault == "wrong_kind":
        es[2].element_type.value = "table"
    if fault == "wrong_document":
        idx.leaves[x.leaf_id] = x.model_copy(update={"document_id": "book2"})
    if fault == "other_generation":
        idx.leaves[x.leaf_id] = x.model_copy(update={"generation_id": "new"})
    if fault == "unavailable":
        del idx.leaves[x.leaf_id]
    if fault == "ambiguous":
        idx.leaves["other"] = x.model_copy(update={"leaf_id": "other"})
    if fault == "oversize":
        es[2].text = "a" * 4000
        idx.leaves[x.leaf_id] = atom(2, es[2].text, modality="formula")
    if fault == "split":
        idx.split_prose_companions = lambda leaf: (
            (idx.leaves["line-1"],) if leaf.leaf_id == "line-3" else ()
        )
    assert not groups(idx, es, sec)


@pytest.mark.parametrize(
    "limit,available,prior,added",
    [(4, 1000, False, False), (5, 2, False, False), (5, 1000, True, False), (5, 1000, False, True)],
)
def test_completion_is_optional_ordered_and_fully_charged(
    monkeypatch, limit, available, prior, added
):
    idx, es, sec, p = fixture()
    blocks = groups(idx, es, sec)
    monkeypatch.setattr(display, "verified", lambda index, doc: blocks)

    def key(leaf):
        return "source-leaf:" + _source_key(replace(p, leaf=leaf))

    previous = {key(idx.leaves["line-4"])} if prior else set()
    anchor = key(p.leaf)
    chosen = {anchor: p}
    actual, used = display.attach(idx, chosen, limit, available, previous, set())
    assert next(iter(chosen)) == anchor and chosen[anchor] == p
    if added:
        assert len(chosen) == 5 and actual == [list(chosen)]
        assert used == sum(len(g.text.encode()) for g in blocks[0][1:])
        assert idx.issued["end"] == blocks[0][-1] and "line-2" not in idx.issued
    else:
        assert actual == [] and used == 0 and len(chosen) == 1 and list(idx.issued) == ["intro"]


@pytest.mark.parametrize("where", [0, 2, 3, 4, 6])
def test_linked_calculation_never_ends_before_the_correction(where):
    index, es, sec, _ = fixture()
    es[where].requires_review = True
    assert not groups(index, es, sec)
    for j in (7, 8, 9):
        line = atom(j, str(j), modality="formula" if j == 8 else "paragraph")
        index.leaves[line.leaf_id] = line
        es.append(
            SimpleNamespace(
                element_id=line.element_ids[0],
                text=line.text,
                element_type=SimpleNamespace(value=line.modality),
                page_index=line.page_index,
                requires_review=False,
            )
        )
        sec[line.element_ids[0]] = ()
    (valid,) = groups(index, es, sec)
    assert [s.text for s in valid] == ["7", "8", "9"]


def test_multiline_link_between_two_displays_cannot_isolate_a_partial_chain():
    index, es, sec, _ = fixture()
    for n, (words, kind) in enumerate(
        [
            ("less", "paragraph"),
            ("a correction of", "paragraph"),
            ("w", "formula"),
            ("in summer.", "paragraph"),
        ],
        start=4,
    ):
        line = atom(n, words, modality=kind)
        index.leaves[line.leaf_id] = line
        new = SimpleNamespace(
            element_id=line.element_ids[0],
            text=line.text,
            element_type=SimpleNamespace(value=kind),
            page_index=line.page_index,
            requires_review=False,
        )
        sec[new.element_id] = ()
        es[n : n + 1] = [new]
    link = [index.leaves[f"line-{j}"] for j in (3, 4, 5)]
    owner = mapped(link, "with a correction of less a correction of", "bridge")
    index.read_together = {k: v for k, v in index.read_together.items() if v.leaf_id == "intro"}
    index.read_together.update(blocks(link, (owner, link)))
    assert len(groups(index, es, sec)) == 1
    es[6].requires_review = True
    assert not groups(index, es, sec)


def test_first_ranked_member_sets_the_position_for_all_companions(monkeypatch):
    idx, es, sec, passage = fixture()
    only = groups(idx, es, sec)
    monkeypatch.setattr(display, "verified", lambda index, doc: only)

    def source(leaf):
        return "source-leaf:" + _source_key(replace(passage, leaf=leaf))

    filler = atom(9, "other source")
    chosen = {source(x): replace(passage, leaf=x) for x in [filler, only[0][3], passage.leaf]}
    actual, used = display.attach(idx, chosen, 6, 1000, set(), set())
    assert list(chosen) == [source(filler), *map(source, only[0])]
    assert actual == [list(map(source, only[0]))] and used > 0


def test_only_the_offered_passages_change_for_displays():
    from super_rag.retrieval.direct_scientific_answers import review, writer

    for text in (writer.WRITE, review.EDIT):
        assert writer.instructions("displays", text) == writer.instructions("paragraphs", text)
    assert review.directions("displays") == review.directions("paragraphs")
    assert writer.contract_digest("displays", ()) != writer.contract_digest("paragraphs", ())
