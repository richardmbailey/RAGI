"""A reader can only substitute an intact and authenticated paragraph for a line."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from super_rag.ragi import direct_paragraphs as context
from super_rag.ragi.saved_project_search import _Passage, _source_key
from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.local_index import IndexedLeaf
from super_rag.runtime.profiles import ChatStudyOptions


def atom(i, text, **options):
    params = dict(
        leaf_id=f"line-{i}",
        generation_id="edition",
        document_id="book",
        text=text,
        content_digest=text_digest(text),
        page_index=1,
        source_order=i,
        modality="paragraph",
        element_ids=(f"block-{i}",),
    )
    return IndexedLeaf(**(params | options))


def mapped(lines, text, key="paragraph", **extra):
    return atom(
        lines[0].source_order,
        text,
        leaf_id=key,
        element_ids=tuple(e for line in lines for e in line.element_ids),
        **extra,
    )


def blocks(lines, *readings):
    return context.partition(
        {x.leaf_id: x for x in lines},
        tuple(p for p, _ in readings),
        {p.leaf_id: tuple(x.leaf_id for x in group) for p, group in readings},
    )


def test_opt_in_and_no_mixing_with_capture_or_another_search_policy():
    assert ChatStudyOptions().direct_answer == "off"
    selected = ChatStudyOptions(answer_verification=True, direct_answer="paragraphs")
    assert (
        selected.isolated_study
        and selected.study_digest()
        != ChatStudyOptions(answer_verification=True, direct_answer="edit").study_digest()
    )
    for extra in (
        {"evidence_context": True},
        {"direct_order": ("sha256:" + "a" * 64,)},
        {"surrounding_prose": True},
    ):
        with pytest.raises(ValueError):
            ChatStudyOptions(answer_verification=True, direct_answer="paragraphs", **extra)
    with pytest.raises(ValueError):
        ChatStudyOptions(direct_answer="paragraphs")


@pytest.mark.parametrize("form", ["midday", "mid-day", "mid- day"])
def test_reopens_complete_printed_words_with_a_line_break(form):
    lines = [atom(1, "The   mid-"), atom(2, "day\tchange was \u22121.5 °C.")]
    p = mapped(lines, f"The {form} change was \u22121.5 °C.")
    assert blocks(lines, (p, lines)) == {x.leaf_id: p for x in lines}


@pytest.mark.parametrize(
    ("left", "right", "changed"),
    [
        ("The effect", "was not measured.", "The effect was measured."),
        ("The effect", "was not measured.", "The effect was not"),
        ("The effect", "was not measured.", "1 The effect was not measured."),
        ("The value was -", "19 units.", "The value was 19 units."),
        ("Between 5-", "9 hours.", "Between 59 hours."),
        ("In X-4", "systems", "In X4 systems"),
        ("The mid- day", "count", "The midday count"),
        ("low", "light", "lowlight"),
    ],
)
def test_never_infer_a_join_that_loses_meaning_or_an_indexed_word(left, right, changed):
    lines = [atom(1, left), atom(2, right)]
    assert blocks(lines, (mapped(lines, changed), lines)) == {}


@pytest.mark.parametrize(
    "other",
    [
        dict(page_index=2),
        dict(heading_path=("Results",)),
        dict(generation_id="later"),
        dict(document_id="another"),
        dict(modality="table"),
        dict(source_order=4),
        dict(source_order=1),
    ],
)
def test_no_cross_page_cross_version_or_structured_replacement(other):
    lines = [atom(1, "The sign was"), atom(2, "reversed.", **other)]
    assert not blocks(lines, (mapped(lines, "The sign was reversed."), lines))


def test_choose_a_single_complete_enclosing_paragraph_and_refuse_crossing_competitors():
    lines = [atom(i, str(i)) for i in range(4)]
    previous = mapped(lines[:3], "0 1 2", "previous")
    competing = mapped(lines[1:], "1 2 3", "next")
    full = mapped(lines, "0 1 2 3", "whole")
    assert blocks(lines, (previous, lines[:3]), (competing, lines[1:])) == {}
    assert blocks(lines, (previous, lines[:3]), (full, lines)) == {x.leaf_id: full for x in lines}
    assert blocks(lines, (full, lines), (previous, lines[:3])) == {x.leaf_id: full for x in lines}
    assert blocks(lines, (previous, lines[:3]), (full, lines[::-1])) == {
        x.leaf_id: previous for x in lines[:3]
    }


def test_detect_corrupt_id_digest_element_or_missing_original():
    lines = [atom(1, "not"), atom(2, "known")]
    p = mapped(lines, "not known")
    for damaged in (
        p.model_copy(update={"content_digest": text_digest("X")}),
        p.model_copy(update={"leaf_id": lines[0].leaf_id}),
    ):
        with pytest.raises(ValueError):
            blocks(lines, (damaged, lines))
    with pytest.raises(ValueError):
        blocks(lines[:1], (p, lines))
    assert not blocks(lines, (p.model_copy(update={"element_ids": ("another",)}), lines))
    bad = lines[0].model_copy(update={"content_digest": text_digest("known")})
    with pytest.raises(ValueError):
        blocks([bad, lines[1]], (p, lines))


def scenario():
    lines = [atom(i, str(i)) for i in range(6)]
    lead = mapped(lines[:3], "0 1 2", "first")
    end = mapped(lines[3:], "3 4 5", "last")
    project = SimpleNamespace(project_id="p", version_id="v")
    document = SimpleNamespace(document_id="book")
    passages = [_Passage(project, document, x) for x in lines]

    def key(p):
        return "source-leaf:" + _source_key(p)

    reading = blocks(lines, (lead, lines[:3]), (end, lines[3:]))
    index = SimpleNamespace(
        project=project,
        documents={"book": document},
        leaves={p.leaf.leaf_id: p.leaf for p in passages},
        read_together=reading,
        issued={},
        prose_navigation=lambda doc: {
            line.leaf_id: (
                lines[n - 1].leaf_id if n else None,
                lines[n + 1].leaf_id if n + 1 < len(lines) else None,
            )
            for n, line in enumerate(lines)
        },
        split_prose_companions=lambda line: (),
    )
    chosen = {key(p): p for p in [passages[2], passages[3], passages[1]]}
    a, b, _ = chosen
    return index, chosen, key(replace(chosen[a], leaf=lead)), key(replace(chosen[b], leaf=end))


def test_lineage_order_repeated_use_and_budget():
    index, chosen, first, last = scenario()
    original = list(chosen)
    selected, mapping, used = context.reopen(index, chosen, 10, set())
    assert (
        list(selected) == [first, last]
        and used == 10
        and list(mapping.values()) == [first, last, first]
    )
    assert list(chosen) == original and len(index.leaves) == 6
    assert set(index.issued) == {"first", "last"}
    again, checks, spent = context.reopen(index, chosen, 0, set())
    assert again == selected and mapping == checks and not spent
    assert context.requirements(
        {original[0]: (original[2], original[1]), original[1]: (original[0],)}, mapping
    ) == {first: (last,), last: (first,)}


def test_preserve_a_table_dependency_and_every_ranked_piece_when_capacity_is_short():
    index, chosen, _, last = scenario()
    a, _, c = chosen
    selected, mapping, used = context.reopen(index, chosen, 4, set())
    assert selected == chosen and not used
    selected, mapping, used = context.reopen(index, chosen, 5, {c})
    assert list(selected) == [a, last, c] and list(mapping.values()) == [a, last, c] and used == 5
    assert "first" not in index.issued
    assert set(index.leaves).isdisjoint(index.issued)


def test_never_reassign_an_unverified_original_or_a_previous_edition():
    index, chosen, _, _ = scenario()
    key = next(iter(chosen))
    for wrong in (
        replace(chosen[key], project=SimpleNamespace(project_id="p", version_id="new")),
        replace(chosen[key], leaf=atom(2, "2!")),
        replace(chosen[key], document=SimpleNamespace(document_id="renamed")),
    ):
        with pytest.raises(ValueError):
            context.reopen(index, chosen | {key: wrong}, 10, set())


def test_only_the_authenticated_creation_generation_may_differ_from_the_snapshot():
    lines = [atom(3, "Late"), atom(4, "afternoon")]
    original = mapped(lines, "Late afternoon", generation_id="first")
    allowed = {"book": "first"}
    selected = context.pinned(original, "edition", allowed)
    assert selected.generation_id == "edition"
    assert original.generation_id == "first"
    assert selected.model_copy(update={"generation_id": "first"}) == original
    assert blocks(lines, (selected, lines)) == {x.leaf_id: selected for x in lines}
    for other in ({}, {"other": "first"}, {"book": "edition"}):
        with pytest.raises(ValueError):
            context.pinned(original, "edition", other)


def test_no_paragraph_spanning_an_external_continuation_or_nonreciprocal_edge():
    for kind in ["continuation", "asymmetric", "unknown"]:
        index, chosen, _, _ = scenario()
        links = index.prose_navigation("book")
        if kind == "continuation":
            index.split_prose_companions = lambda line, index=index: (
                (index.leaves["line-3"],)
                if line.leaf_id == "line-2"
                else (index.leaves["line-2"],)
                if line.leaf_id == "line-3"
                else ()
            )
        elif kind == "asymmetric":
            links["line-2"] = ("line-0", "line-3")
        else:
            del links["line-1"]
        index.prose_navigation = lambda doc, links=links: links
        selected, mapping, _ = context.reopen(index, chosen, 10, set())
        assert "first" not in index.issued
        if kind == "continuation":
            assert not index.issued and selected == chosen
        assert next(iter(mapping.values())) == next(iter(chosen))


def test_already_seen_lines_do_not_consume_new_search_slots_and_navigation_stays_reciprocal():
    index, chosen, _, _ = scenario()
    raw = index.prose_navigation("book")
    line = index.leaves["line-0"]
    assert not context.already_read(index, line)
    context.reopen(index, chosen, 5, set())
    assert context.already_read(index, line)
    assert not context.already_read(index, index.leaves["line-5"])
    links = context.reading_links(index, raw)
    assert links["first"] == (None, "line-3")
    assert links["line-3"] == ("first", "line-4")
    assert raw["line-3"] == ("line-2", "line-4")
    context.reopen(index, chosen, 5, set())
    assert context.reading_links(index, raw) == {"first": (None, "last"), "last": ("first", None)}


def test_large_source_anchor_cannot_overflow_the_citation_schema():
    lines = [atom(i, "s") for i in range(501)]
    assert blocks(lines, (mapped(lines, " ".join(["s"] * len(lines))), lines)) == {}


def test_collapse_closes_both_ends_of_a_sentence_after_merging_a_middle_paragraph():
    groups = context.requirements(
        {"a": ("b",), "b": ("a",), "c": ("d",), "d": ("c",)},
        {"a": "a", "b": "center", "c": "center", "d": "d"},
    )
    assert set(groups) == {"center", "a", "d"}
    assert all(set(peers) == set(groups) - {k} for k, peers in groups.items())


@pytest.mark.parametrize(
    "scope,modes,restricted",
    [
        ("focused", ("multi_scope",), False),
        ("focused", ("section_complete", "multi_scope"), False),
        ("focused", ("document_complete", "focused_passages"), True),
        ("document_complete", ("focused_passages",), True),
        ("document_complete", ("section_complete", "multi_scope"), True),
    ],
)
def test_document_inventory_obligations_are_distinct_from_the_reading_limit(
    scope, modes, restricted
):
    from super_rag.retrieval.answer_detail import AdaptiveContextMode
    from super_rag.retrieval.contracts.requirements import DocumentRetrievalScope

    plan = SimpleNamespace(
        retrieval_scope=DocumentRetrievalScope(scope),
        adaptive_context_modes=tuple(AdaptiveContextMode(m) for m in modes),
    )
    assert context.preserve_inventory(plan) is restricted
    assert context.preserve_inventory(None)
