"""A request for context across a page break must not splice two excerpts."""

from types import SimpleNamespace as Obj

import pytest

from super_rag.ragi import direct_search
from super_rag.ragi.direct_paragraphs import reopen
from super_rag.ragi.saved_project_search import _scoped_document_id, _scoped_leaf_key
from tests.unit.test_super_rag_direct_paragraphs import atom, blocks, mapped


def sample():
    project = Obj(project_id="topic", version_id="v", corpus_generation_id="edition")
    docs = {k: Obj(document_id=k) for k in ("book", "other")}
    doc = _scoped_document_id(project, "book")

    def key(k):
        return "source-leaf:" + _scoped_leaf_key(project, k)

    def make(n, page, title, first, last, doc="book"):
        args = dict(page_index=page, heading_path=(title,), document_id=doc)
        lines = [atom(n, first, **args), atom(n + 1, last, **args)]
        return mapped(lines, first + " " + last, key=f"p{n}", **args), lines

    sections = [
        make(3, 0, "Background", "The bay and the river", "have different tidal ranges."),
        make(31, 2, "Method", "We discarded two", "unreadable labels."),
        make(38, 2, "Results", "The estimated change", "was positive,"),
        make(40, 2, "Results", "This result belongs", "to a different article.", "other"),
        make(44, 3, "Discussion", "but only in the plots", "that were fenced."),
        make(49, 3, "Interpretation", "There was no increase", "in the other plots."),
        make(53, 5, "Discussion", "This paragraph is", "several pages away."),
        make(99, 3, "Discussion", "This paragraph is", "too far away."),
    ]
    lines = [x for _, pair in sections for x in pair]
    nav = {
        x.leaf_id: (None, pair[1].leaf_id) if i == 0 else (pair[0].leaf_id, None)
        for _, pair in sections
        for i, x in enumerate(pair)
    }
    leaves = {x.leaf_id: x for x in lines}
    leaves["folio"] = atom(
        42, "3", heading_path=("Running header",), page_index=3, leaf_id="folio", modality="heading"
    )
    index = Obj(
        project=project,
        snapshot=Obj(
            leaves=tuple(leaves.values()),
            documents=tuple(docs.values()),
            generation=Obj(generation_id="edition"),
        ),
        leaves=leaves,
        documents=docs,
        read_together=blocks(lines, *sections),
        issued={},
        prose_navigation=lambda d: nav,
        split_prose_companions=lambda x: (),
    )
    from super_rag.ragi.saved_project_search import _ProjectIndex

    index.pinned_reading = None
    _ProjectIndex.bind_reading(index, index.read_together)
    search = Obj(
        _projects=(project,),
        _indexes={project.project_id: index},
        _check=lambda: None,
        _candidate_evidence_ids=set(),
        _publication_owners={},
        _passage_identity=lambda p: p.leaf.leaf_id,
        citations={},
        _top_k=15,
        _paragraph_bytes=0,
    )

    def cite(which, raw=False):
        block, pair = sections[which]
        if not raw:
            index.issued[block.leaf_id] = block
        source = pair[-1] if raw else block
        name = key(source.leaf_id)
        search._candidate_evidence_ids.add(name)
        search.citations[name] = Obj(
            saved_project=project,
            current=True,
            evidence_id=name,
            source_leaf_id=source.leaf_id,
            document_id=source.document_id,
            content_digest=source.content_digest,
        )
        return name

    def ask(anchor, mode="scrutiny", location=True, hits=(), free=63):
        revisit = Obj(
            require=lambda s: None,
            proposal=Obj(document_ids=(doc,), query="change in fenced plots"),
            anchor=anchor,
            adjacent=location,
        )
        session = Obj(
            revisit=revisit,
            direct_answer=mode,
            guard=lambda: None,
            resolve=lambda k: Obj(document=doc),
            corrections=Obj(reading_priority=(anchor,), reading_limit=1 + free),
        )
        search._direct_session = session
        return direct_search.prepare(
            search, session, hits, project, frozenset({doc}), (revisit.proposal.query,)
        )

    return index, search, sections, key, cite, ask


def orders(found):
    return [p.leaf.source_order for p in found]


@pytest.mark.parametrize("mode", ["inquiry", "scrutiny", "papers"])
def test_reviewer_requests_a_specific_boundary_even_with_no_ranked_hit(mode):
    index, _search, sections, key, cite, ask = sample()
    anchor = cite(2)
    actual = ask(anchor, mode)
    assert orders(actual) == [44, 32]
    assert list(index.issued) == ["p38"]
    chosen = {key(p.leaf.leaf_id): p for p in actual}
    selected, mapping, cost = reopen(index, chosen, 4000, set())
    assert list(selected) == [key("p44"), key("p31")]
    assert [p.leaf.page_index for p in selected.values()] == [3, 2]
    assert [p.leaf.text for p in selected.values()] == [sections[4][0].text, sections[1][0].text]
    assert cost == sum(len(p.leaf.text.encode()) for p in selected.values())
    assert set(mapping) == set(chosen)
    assert index.issued["p38"] == sections[2][0]


def test_go_back_one_page_from_a_native_line_without_citing_its_group_as_a_neighbour():
    _index, _search, _sections, _key, cite, ask = sample()
    # Line 44 is still the original reciprocal neighbour of 45.
    assert orders(ask(cite(4, True))) == [44, 49, 39]


def test_earlier_readings_and_nonlocal_requests_do_not_expand():
    _index, _search, _sections, _key, cite, ask = sample()
    anchor = cite(2)
    assert not ask(anchor, "stepwise")
    assert not ask(anchor, location=False)
    cite(1)
    cite(4)
    assert orders(ask(anchor)) == [49]
    cite(5)
    assert not ask(anchor)


def test_an_unclosed_group_is_skipped_and_not_used_as_a_standalone_fragment():
    index, _search, sections, _key, cite, ask = sample()
    index.split_prose_companions = lambda x: (sections[5][1][0],) if x.source_order == 45 else ()
    assert orders(ask(cite(2))) == [49, 32]


@pytest.mark.parametrize(
    "fault", ["version", "card", "contents", "group", "link", "generation", "cancel"]
)
def test_changed_context_is_never_read(fault):
    index, search, sections, _key, cite, ask = sample()
    anchor = cite(2)
    card = search.citations[anchor]
    if fault == "version":
        card.saved_project = Obj(version_id="older")
        assert not ask(anchor)
        return
    if fault == "card":
        card.current = False
    if fault == "contents":
        index.leaves["line-44"] = index.leaves["line-44"].model_copy(
            update=dict(text="a different result")
        )
    if fault == "group":
        index.read_together = dict(index.read_together)
        index.read_together["line-44"] = sections[4][0].model_copy(
            update=dict(text="a different result")
        )
    if fault == "generation":
        index.leaves["line-44"] = index.leaves["line-44"].model_copy(
            update=dict(generation_id="other")
        )
    if fault == "link":
        index.prose_navigation("book")["line-45"] = (None, None)
        assert orders(ask(anchor)) == [49, 32]
        return
    if fault == "cancel":

        def stop():
            raise RuntimeError("cancel")

        search._check = stop
    with pytest.raises(RuntimeError if fault == "cancel" else ValueError):
        ask(anchor)
    assert list(index.issued) == ["p38"]


def test_no_room_for_an_intact_passage_does_not_offer_a_fragment_instead():
    from super_rag.ragi.direct_paragraphs import MAX_BYTES

    _, search, sections, _, cite, ask = sample()
    anchor = cite(2)
    search._paragraph_bytes = MAX_BYTES - 1
    assert not ask(anchor)
    search._paragraph_bytes = MAX_BYTES - len(sections[4][0].text.encode())
    assert orders(ask(anchor)) == [44]


def test_do_not_reoffer_a_block_containing_a_previous_standalone_line():
    _, search, _, key, cite, ask = sample()
    anchor = cite(2)
    search._candidate_evidence_ids.add(key("line-45"))
    assert orders(ask(anchor)) == [49, 32]


@pytest.mark.parametrize("spare", [0, 1, 2])
def test_nearby_reading_preserves_every_existing_selected_source(spare):
    from super_rag.ragi.saved_project_search import _Passage

    index, search, _, key, cite, ask = sample()
    anchor = cite(2)
    project = index.project
    ordinary = _Passage(project, index.documents["book"], index.leaves["line-99"])
    search._top_k = 1
    assert ask(anchor, hits=(ordinary,)) == (ordinary,)
    chosen = {key(ordinary.leaf.leaf_id): ordinary}
    budget = search._direct_session.corrections
    budget.reading_priority = (anchor,)
    budget.reading_limit = 2 + spare
    log, cost = direct_search.append_nearby(search, index, chosen)
    additions = [key("p44"), key("p31")][:spare]
    assert list(chosen) == [key("line-99"), *additions]
    assert chosen[key("line-99")] is ordinary
    assert cost == sum(len(chosen[k].leaf.text.encode()) for k in additions)
    assert [x["passage"] for x in log] == additions
    assert budget.reading_priority == (anchor, *additions)


def test_nearby_reading_does_not_replace_an_already_reopened_location():
    from super_rag.ragi.saved_project_search import _Passage

    index, search, sections, key, cite, ask = sample()
    anchor = cite(2)
    entry = _Passage(index.project, index.documents["book"], index.leaves["line-45"])
    assert ask(anchor, hits=(entry,)) == (entry,)
    chosen, _, cost = reopen(index, {key("line-45"): entry}, 3000, set())
    search._paragraph_bytes = cost
    budget = search._direct_session.corrections
    budget.reading_limit = 64
    budget.reading_priority = (anchor,)
    before = chosen[key("p44")]
    _, added = direct_search.append_nearby(search, index, chosen)
    assert list(chosen) == [key("p44"), key("p31")]
    assert chosen[key("p44")] is before
    assert added == len(sections[1][0].text.encode())


@pytest.mark.parametrize("fault", ["text", "place", "catalogue", "doc"])
def test_index_must_still_agree_with_its_original_snapshot_and_frozen_catalogue(fault):
    from super_rag.retrieval.contracts import text_digest

    index, _, sections, _, cite, ask = sample()
    anchor = cite(2)
    group, rows = sections[4]
    if fault == "doc":
        index.documents["book"] = Obj(document_id="book", extra=True)
    else:
        changes = {}
        if fault == "catalogue":
            changes = dict(leaf_id="invented")
        if fault == "place":
            changes = dict(page_index=2)
            for x in rows:
                index.leaves[x.leaf_id] = x.model_copy(update=changes)
        if fault == "text":
            new = "and only in plantations"
            index.leaves["line-44"] = rows[0].model_copy(
                update=dict(text=new, content_digest=text_digest(new))
            )
            body = new + " " + rows[1].text
            changes = dict(text=body, content_digest=text_digest(body))
        replacement = group.model_copy(update=changes)
        index.read_together = {**index.read_together, **{x.leaf_id: replacement for x in rows}}
    with pytest.raises(ValueError):
        ask(anchor)


def test_an_empty_ranking_cannot_push_neighbours_past_the_reader_limit():
    _, _, _, _, cite, ask = sample()
    anchor = cite(2)
    assert not ask(anchor, free=0)
    assert orders(ask(anchor, free=1)) == [44]


def test_multiple_topics_leave_the_existing_reciprocal_window_in_force():
    index, search, _, _, cite, ask = sample()
    anchor = cite(4, True)
    index.pinned_reading = None
    index.read_together = {}
    search._projects = (index.project, Obj(project_id="other"))
    assert orders(ask(anchor)) == [44]
