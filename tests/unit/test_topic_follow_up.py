"""A scientific gap can lead to more original text, within the existing permission."""

from collections import Counter
from types import SimpleNamespace

import pytest

from super_rag.ragi import topic_retrieval
from super_rag.retrieval.direct_scientific_answers import reading, science
from tests.unit.test_topic_retrieval import fixture, leaf


def request(article="A", question="Which lakes did the monitoring programme exclude?"):
    return science.Need(
        article=article, question=question, importance="The denominator determines the rate.",
    )


def library():
    return fixture([
        leaf("lake", 2, "The mean decline was 20 percent."),
        leaf("lake", 71, "The sample excludes the three lakes", page=8),
        leaf("lake", 72, "surveyed only during the dry season.", page=8),
        leaf("lake", 319, "The comparison covers 1992 to 2009.", page=27),
        leaf("estuary", 0, "Runoff was measured monthly."),
        leaf("private", 46, "Restricted results."),
    ])


def choice(index, requests, *, chars=180_000, size=240_000, included=("lake-line-2",),
           papers=("lake", "estuary"), check=lambda: None):
    from super_rag.ragi import topic_follow_up

    return topic_follow_up.additions(
        index, frozenset(included), frozenset(papers), requests,
        characters=chars, byte_limit=size, check=check,
    )[0]


def test_a_discontinuous_method_is_recovered_without_replacing_the_result():
    index = library()
    index.paragraphs["lake-line-71"].source_leaf_ids = ("lake-line-71", "lake-line-72")
    hits = (("lake-line-2", "lake-line-71"), ("lake-line-71",))
    extra, = choice(index, [("lake", hits)])
    assert {"lake-line-71", "lake-line-72"} <= extra
    assert "lake-line-2" not in extra
    assert all(index.leaves[key].document_id == "lake" for key in extra)
    assert choice(index, [("lake", hits)], chars=61) == (frozenset(),)
    assert choice(index, [("lake", hits)], size=110) == (frozenset(),)


def test_each_enquiry_gets_a_turn_before_extra_context():
    index = library()
    first = ("lake", (("lake-line-319", "lake-line-71"), ("lake-line-319",)))
    second = (None, (("estuary-line-0",), ("estuary-line-0",)))
    exact = sum(len(index.leaves[k].text) + len(index.documents[index.leaves[k].document_id].original_name)
                for k in ("lake-line-2", "lake-line-319", "estuary-line-0"))
    results = choice(index, [first, second], chars=exact)
    assert results == ({"lake-line-319"}, {"estuary-line-0"})
    assert choice(index, [first, second], chars=exact - 1)[1] == frozenset()
    assert not set.intersection(*map(set, results))


def test_an_unseen_opening_match_can_complement_the_direct_result_in_a_tight_reading():
    # Several near-identical results rank above the study definition. The
    # opening also has a short metadata fragment that should not win the place.
    description = "All comparisons excluded estuaries affected by the flood." * 5
    same = "The dry-season observations were summarised by site." * 6
    index = fixture([
        leaf("lake", 0, "4"),
        leaf("lake", 8, description),
        leaf("lake", 200, "Dissolved oxygen was monitored for ten winters.", page=8),
        leaf("lake", 400, "The dry-season mean was 7 mg/l.", page=15),
        leaf("lake", 481, same, page=18),
    ])
    hits = (("lake-line-400", "lake-line-481", "lake-line-0", "lake-line-8"),
            ("lake-line-400", "lake-line-481"))
    ids = ["lake-line-200", "lake-line-400", "lake-line-8"]
    size = sum(len(index.leaves[k].text) + len("lake.pdf") for k in ids)
    new, = choice(index, [("lake", hits)], chars=size + len(same) - len(description),
                  included=("lake-line-200",))
    assert {"lake-line-400", "lake-line-8"} <= new
    assert "lake-line-481" not in new
    # Do not fetch a summary unrelated to the particular follow-up.
    limited, = choice(index, [("lake", (hits[1], hits[1]))], included=("lake-line-200",))
    assert limited == {"lake-line-400", "lake-line-481"}


@pytest.mark.parametrize("reverse", [True, False])
def test_saved_title_space_keeps_the_other_leading_match_from_the_same_paper(reverse):
    title = "Field studies of alpine lakes under ice cover in the last two decades.pdf"
    original = [
        leaf("lake", 10, "Monitoring started here.", page=1),
        leaf("lake", 25, "Winter survey conditions.", page=3),
        leaf("lake", 40, "The species studied.", page=4),
    ]
    first = leaf("lake", 75, "The trial included 32 samples.", page=5)
    other = leaf("lake", 92, "Ice prevented sampling in 5 lakes.", page=6)
    index = fixture([*original, first, other], names={"lake": title})
    left, right = (other, first) if reverse else (first, other)
    limit = topic_retrieval._size([*original, left], index)[0]
    common = ("lake", ((left.leaf_id,), (right.leaf_id,)))
    def select(second):
        return choice(
            index, [common, second], chars=limit,
            included=tuple(x.leaf_id for x in original), papers=("lake",),
        )
    # A second occurrence in the other ranking of a single request is insufficient.
    before, without = select(("lake", ((left.leaf_id,), ())))
    assert before | without == {left.leaf_id}
    added, extra = select(("lake", ((left.leaf_id, right.leaf_id), ())))
    assert added == {left.leaf_id, right.leaf_id}
    assert not extra
    # Both searches must be for the same named paper. A result elsewhere
    # in the collection is not independent support for this priority.
    first_result, wider = select((None, ((left.leaf_id, right.leaf_id), ())))
    assert first_result | wider == {left.leaf_id}


def _section_match(
    *, named=True, both=True, same_page=True, heading="Winter sampling",
    metadata=True, other=False, substantive=False, byte_limit=240_000, stale=False,
    include_summary=False,
):
    title = "Measurements in alpine lake ecosystems during winter in the southern ranges.pdf"
    original = [
        leaf("lake", n * 10, "Monitoring continued until spring.", page=n + 1)
        for n in range(1, 12)
    ]
    top = leaf("lake", 200, "Lakes were visited monthly." * (10 if substantive else 1), page=12)
    label = leaf("lake", 299, heading, page=13 if same_page else 12).model_copy(
        update={
            "heading_path": (heading,) if metadata else ("The lake survey",),
            "generation_id": "stale" if stale else "current",
        },
    )
    paper = "other" if other else "lake"
    detail = leaf(paper, 300, "Only the lakes accessible by road were sampled. " * 5, page=13)
    summary = [leaf("lake", 0, "Water samples came from alpine lakes. " * 7)] if include_summary else []
    index = fixture([*summary, *original, top, label, detail], names={"lake": title, "other": "other.pdf"})
    ids = [x.leaf_id for x in original]
    limit = topic_retrieval._size([*summary, *original, top], index)[0]
    compact = topic_retrieval._size([*summary, *original, top, label, detail], index, named=frozenset())[0]
    assert compact <= limit
    first = (top.leaf_id, *(s.leaf_id for s in summary), detail.leaf_id)
    hits = (first, first if both else first[:1])
    added, = choice(
        index, [("lake" if named else None, hits)], included=tuple(ids), papers=("lake",),
        chars=limit, size=byte_limit,
    )
    return added


def test_both_searches_can_restore_the_first_paragraph_under_a_heading():
    assert _section_match() == {"lake-line-200", "lake-line-299", "lake-line-300"}
    assert _section_match(include_summary=True) == {
        "lake-line-0", "lake-line-200", "lake-line-299", "lake-line-300",
    }


@pytest.mark.parametrize("change", [
    {"both": False}, {"named": False}, {"same_page": False}, {"metadata": False},
    {"heading": "https://papers.example/author"}, {"heading": "x4y"},
    {"substantive": True},
])
def test_section_recovery_requires_a_heading_and_a_matching_paper_search(change):
    assert _section_match(**change) == {"lake-line-200"}


def test_section_recovery_obeys_permissions_and_existing_budgets():
    with pytest.raises(ValueError):
        _section_match(other=True)
    with pytest.raises(ValueError, match="heading"):
        _section_match(stale=True)
    assert not _section_match(byte_limit=2)


def test_two_related_searches_can_agree_on_a_passage_below_the_first_match():
    index = fixture([
        leaf("lake", 11, "Initial observation.", page=2),
        leaf("lake", 24, "Sampling dates were restricted.", page=3),
        leaf("lake", 39, "The dates were selected before sampling.", page=4),
        leaf("lake", 90, "Winter sampling ran from 1970 to 1990.", page=6),
    ])
    searches = [
        ("lake", (("lake-line-24", "lake-line-90"), ())),
        ("lake", (("lake-line-39", "lake-line-90"), ())),
    ]
    extra = choice(index, searches, included=("lake-line-11",), chars=75)
    assert extra == ({"lake-line-90"}, set())
    # A result of the second query alone is not credited to the first.
    second = ("lake", (("lake-line-39",), ("lake-line-39",)))
    extra = choice(index, [searches[0], second], included=("lake-line-11",), chars=79)
    assert extra == (set(), {"lake-line-39"})


def test_an_earlier_page_may_qualify_a_familiar_result_on_the_following_page():
    # A brief window around the first match used to disclose only the end
    # of the qualification. The complete preceding paragraph also matched.
    index = fixture([
        leaf("lake", 6, "Values are fitted.", page=1),
        leaf("lake", 7, "Wind measurements", page=1),
        leaf("lake", 8, "were missing.", page=1),
        leaf("lake", 9, "The estimated speed was 2 m/s.", page=2),
        leaf("lake", 75, "A second chapter also reports estimated speeds.", page=5),
    ])
    index.paragraphs["lake-line-6"].source_leaf_ids = tuple(f"lake-line-{i}" for i in range(6, 9))
    matches = (("lake-line-9", "lake-line-75", "lake-line-6"), ("lake-line-9",))
    limit = sum(len(index.leaves[f"lake-line-{n}"].text) for n in [7, 8, 9, 75]) + 3 * len("lake.pdf")
    extra, = choice(index, [("lake", matches)], included=("lake-line-9",), chars=limit)
    assert extra == {"lake-line-6", "lake-line-7", "lake-line-8"}


@pytest.mark.parametrize("forward", [False, True])
def test_both_assumption_and_caveat_survive_across_a_page_break(forward):
    texts = [
        "We could estimate consumption only from surveys.",
        "Seasonal use",
        "could therefore bias the estimate.",
        "The reported annual mean was 12 litres per day.",
    ]
    index = fixture([leaf("lake", n, t, page=1 + n // 2) for n, t in enumerate(texts)])
    index.paragraphs["lake-line-1"].source_leaf_ids = ("lake-line-1", "lake-line-2")
    kept = "lake-line-0" if forward else "lake-line-3"
    matches = ((kept, "lake-line-1", "lake-line-3" if forward else "lake-line-0"), (kept,))
    new, = choice(index, [("lake", matches)], included=(kept,))
    assert new | {kept} == set(index.leaves)
    space = len(index.leaves[kept].text) + len(texts[1]) + len(texts[2]) + 3 * len("lake.pdf")
    limited, = choice(index, [("lake", matches)], included=(kept,), chars=space)
    assert limited == {"lake-line-1", "lake-line-2"}


def test_a_short_page_remainder_can_contain_the_displaced_study_summary():
    # A two-column extraction can place the summary after the last body
    # paragraph. The summary lines have no matching index entry themselves.
    index = fixture([
        leaf("lake", 0, "Introductory background. " * 80),
        leaf("lake", 10, "A comparison of the lakes before and after the flood. " * 12),
        leaf("lake", 11, "The flood covered the outlet."),
        leaf("lake", 12, "Page footer"),
        leaf("lake", 13, "Three lakes were excluded from the study."),
        leaf("lake", 14, "There were twelve comparable lakes remaining."),
        leaf("lake", 15, "Other experiments", page=2),
        leaf("lake", 50, "Lake depths vary.", page=3),
        leaf("lake", 96, "The direct observation was a mean of 10 m.", page=4),
    ])
    matches = (("lake-line-96", "lake-line-10"), ("lake-line-96",))
    extra, = choice(index, [("lake", matches)], included=("lake-line-50",))
    assert {"lake-line-96", "lake-line-10", "lake-line-13", "lake-line-14"} <= extra
    assert not {"lake-line-0", "lake-line-15"} & extra
    short, = choice(index, [("lake", matches)], included=("lake-line-50",), chars=787)
    assert {"lake-line-96", "lake-line-10"} <= short
    assert not {"lake-line-13", "lake-line-14"} & short


@pytest.mark.parametrize("target,key", [("lake", "estuary-line-0"), (None, "private-line-46")])
def test_both_rankings_and_all_context_must_stay_in_the_exact_scope(target, key):
    with pytest.raises(ValueError):
        choice(library(), [(target, (("lake-line-2",), (key,)))])


def test_version_drift_and_cancellation_are_never_reported_as_an_empty_result():
    index = library()
    index.paragraphs["lake-line-71"].generation_id = "previous"
    with pytest.raises(ValueError):
        choice(index, [("lake", (("lake-line-71",), ()))])
    def cancel():
        raise InterruptedError("cancelled")
    with pytest.raises(InterruptedError):
        choice(library(), [("lake", (("lake-line-71",), ()))], check=cancel)


def test_a_full_reading_never_evicts_an_earlier_document_or_clips_text():
    index = fixture([leaf(str(i), 0, "Line " + str(i)) for i in range(27)])
    old = tuple(str(i) + "-line-0" for i in range(26))
    assert choice(
        index, [(None, (("26-line-0",), ()))], included=old, papers=tuple(index.documents),
    ) == (frozenset(),)
    small = fixture([leaf("lake", 2, "X"), leaf("lake", 7, "水" * 40, page=3)])
    assert choice(small, [("lake", (("lake-line-7",), ()))], size=128) == (frozenset(),)


def test_no_new_match_cannot_silently_become_an_arbitrary_page():
    assert choice(library(), [("lake", (("lake-line-2",), ()))]) == (frozenset(),)


def test_an_indexed_hit_can_be_familiar_but_its_next_line_can_be_new():
    index = library()
    del index.paragraphs["lake-line-72"]
    changes = choice(index, [("lake", (("lake-line-71",), ()))], included=("lake-line-71",))
    assert changes == ({"lake-line-72"},)


def test_later_search_can_spend_repeated_titles_on_new_evidence_without_losing_page_breaks():
    import json
    from threading import Event

    from super_rag.retrieval.direct_scientific_answers import transport

    sources = [
        leaf("river", 0, "Only the downstream site was monitored."),
        leaf("river", 5, "Flow was estimated daily."),
        leaf("river", 19, "The interval was ten years.", page=8),
        leaf("stream", 100, "Two sites showed an increase.", page=2),
        leaf("stream", 106, "Only one site had continuous observations.", page=3),
    ]
    names = {"river": 'Rivière "X" \\ Survey.pdf', "stream": '溪流.pdf'}
    index = fixture(sources, names)
    originals = tuple(
        reading.Line(x.document_id, names[x.document_id], x.page_index + 1, x.source_order,
                     x.leaf_id, x.content_digest, x.text, x.leaf_id, "v") for x in sources
    )
    before = reading.reading(originals, selected=True)
    book = reading.reading(originals, selected=True, compact_titles=True)
    book.validate()
    assert book.index == before.index and len(book.titles) == 2
    assert [x.source for x in book.titles] == ["river-line-0", "stream-line-100"]
    assert book.text.count(" · Page ") == 5
    assert '\nA · Page 1\nA5 ' in book.text and '\nA · Page 8\nA19 ' in book.text
    assert '\nB · Page 3\nB106 ' in book.text
    chars, size = topic_retrieval._size(sources, index, named=frozenset())
    assert chars == sum(len(x.text) for x in sources) + sum(map(len, names.values()))
    assert size + len(reading.SEARCH_NOTE.encode()) == len(book.text.encode())
    assert len(before.text) > len(book.text)
    assert before.fingerprint != book.fingerprint
    with pytest.raises(ValueError):
        book.lookup("A0-5")
    subset = science.subset(book, {"B100", "B106"})
    subset.validate()
    assert len(subset.titles) == 1 and names["stream"] in subset.text
    assert 'B · Page 3\nB106 ' in subset.text
    assert set(subset.index) == {"B100", "B106"}
    task = science.write("How were the sites compared?", book, (), full_text_chat=True, search=True)
    scoped = {"river": "document-one", "stream": "document-two"}
    actual = transport.invocation(task, scoped, "request", "generation", Event(), 1)
    assert sum(x.source_characters for x in actual.source_disclosures) == chars
    assert len(actual.source_disclosures) == len(originals) + len(names)
    for disclosure in actual.source_disclosures:
        fragment = actual.prompt[disclosure.prompt_start:disclosure.prompt_end]
        assert json.loads(fragment) == disclosure.source_text
    assert [d.source_text for d in actual.source_disclosures if d.source_kind == "evidence_text"] == [
        x.text for x in originals
    ]


def test_reviewer_recovers_an_intact_paragraph_only_if_it_fits_both_limits():
    from super_rag.ragi.topic_follow_up import additions

    sources = [
        leaf("lake", n, text, page=n + 1)
        for n, text in [(0, "Before."), (9, "After."), (18, "Only the dry season.")]
    ]
    title = "Monitoring survey in the Alpine lake district.pdf"
    index = fixture(sources, {"lake": title})
    chars = len(title) + sum(len(x.text) for x in sources)
    size = topic_retrieval._size(sources, index, named=frozenset())[1] + len(reading.SEARCH_NOTE.encode())
    included = frozenset(x.leaf_id for x in sources[:2])
    def run(compact, n, b):
        return additions(
            index, included, frozenset({"lake"}), [("lake", (("lake-line-18",), ()))],
            check=lambda: None, characters=n, byte_limit=b, compact_titles=compact,
        )[0]

    assert run(False, chars, size) == (set(),)
    assert run(True, chars, size) == ({"lake-line-18"},)
    assert run(True, chars - 1, size) == (set(),)
    assert run(True, chars, size - 1) == (set(),)


@pytest.mark.parametrize("by", ["reader", "writer", "reviewer"])
def test_a_reading_at_the_character_limit_can_recover_room_without_dropping_a_line(monkeypatch, by):
    from super_rag.ragi import topic_follow_up

    sources = [leaf("lake", n, f"Observation {n}.", page=n + 1) for n in (1, 8, 20, 31)]
    title = "Observations of the effects of seasonality on the lake surface.pdf"
    index = fixture(sources, {"lake": title})
    book = reading.reading(tuple(
        reading.Line("lake", title, x.page_index + 1, x.source_order, x.leaf_id,
                     x.content_digest, x.text, x.leaf_id, "v") for x in sources[:-1]
    ), selected=True)
    limit, _ = topic_retrieval._size(sources[:-1], index)
    assert limit == 3 * len(title) + sum(len(x.text) for x in sources[:-1])
    monkeypatch.setattr(topic_retrieval, "permitted", lambda *a: frozenset({"lake"}))
    monkeypatch.setattr(topic_retrieval, "rank", lambda *a: ((("lake-line-31",), ()), 4))
    initial = topic_retrieval.Selection(frozenset(x.leaf_id for x in sources[:-1]), 1, 1, 4, 1)
    search = SimpleNamespace(_check=lambda: None, _progress=None)
    query = SimpleNamespace(user_query="How much did the lake change?")
    result = topic_follow_up.expand(search, index, query, initial, book, (request(),), by, limit)
    assert result.compact_titles and result.ids == set(index.leaves)
    assert result.follow_ups[0].added_lines == 1


@pytest.mark.parametrize(
    ("both", "enough_room", "complete"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_first_search_can_finish_a_match_it_started_as_context(monkeypatch, both, enough_room, complete):
    from super_rag.ragi import topic_follow_up

    title = "Observations and field surveys in the Alpine lake district over the last thirty years.pdf"
    records = [
        (0, "An inland lake."), (20, "Visits to the region."), (40, "The rate rose."),
        (61, "Sites were counted."), (62, "During the winter"), (63, "we visited"),
        (64, "only sites accessible by road." if enough_room else "Too long. " * 40),
        (90, "Only summer surveys included the northern bay."),
    ]
    leaves = [leaf("lake", n, text, page=1 + n // 10) for n, text in records]
    index = fixture(leaves, {"lake": title})
    originals = tuple(
        reading.Line("lake", title, x.page_index + 1, x.source_order, x.leaf_id,
                     x.content_digest, x.text, x.leaf_id, "v") for x in leaves
    )
    index.paragraphs["lake-line-62"].source_leaf_ids = tuple(x.leaf_id for x in leaves[4:7])
    book = reading.reading(originals[:3], selected=True)
    # A normal selection has room for the leading match and two adjacent lines.
    direct = topic_retrieval._size(leaves[3:6], index)[0]
    limit = topic_retrieval._size(leaves[:3], index)[0] + direct * 4 // 3 + 2
    original = topic_retrieval.Selection(frozenset(x.leaf_id for x in leaves[:3]), 1, 1, 4, 1)
    monkeypatch.setattr(topic_retrieval, "permitted", lambda *a: frozenset({"lake"}))
    hits = ("lake-line-61", "lake-line-62")
    monkeypatch.setattr(topic_retrieval, "rank", lambda *a: ((hits, hits if both else hits[:1]), 4))
    search = SimpleNamespace(_check=lambda: None, _progress=None)
    query = SimpleNamespace(user_query="How representative were the measurements?")
    first = topic_follow_up.expand(search, index, query, original, book, (request(),), "reader", limit)
    assert first.ids == {x.leaf_id for x in leaves[:6 + int(complete)]}
    assert first.compact_titles == complete
    assert first.follow_ups[0].added_lines == 3 + int(complete)
    if complete:
        more = reading.reading(originals[:7], selected=True, compact_titles=True)
        assert all(more.index[k] == v for k, v in book.index.items())
        monkeypatch.setattr(topic_retrieval, "rank", lambda *a: ((("lake-line-90",), ()), 4))
        second = topic_follow_up.expand(
            search, index, query, first, more, (request(question="Were the surveys seasonal?"),),
            "reviewer", limit,
        )
        assert second.ids == set(index.leaves) and second.follow_ups[-1].added_lines == 1


def test_finishing_a_qualified_result_respects_the_actual_utf8_allowance():
    from super_rag.ragi.topic_follow_up import additions

    first = [leaf("lake", n, "Site.", page=n + 1) for n in (0, 2, 5)]
    next_lines = [leaf("lake", n, "Ice.", page=9) for n in (10, 11, 12)]
    last = leaf("lake", 13, "水" * 29, page=9)
    index = fixture(first + next_lines + [last], {"lake": "Winter sampling 1.pdf"})
    index.paragraphs["lake-line-11"].source_leaf_ids = ("lake-line-11", "lake-line-12", last.leaf_id)
    lane = ("lake-line-10", "lake-line-11")
    n, b = topic_retrieval._size(first + next_lines, index)
    _, size = topic_retrieval._size(first + next_lines + [last], index, named=frozenset())
    assert size > b
    for amount, fits in [(size - 1, False), (size, True)]:
        (found,), short = additions(
            index, frozenset(x.leaf_id for x in first), frozenset({"lake"}), [("lake", (lane, lane))],
            characters=n, byte_limit=amount + len(reading.SEARCH_NOTE.encode()), check=lambda: None,
        )
        assert short == fits and (last.leaf_id in found) == fits
        assert found.issuperset(x.leaf_id for x in next_lines)


def _late_matches(index, hits, *, finish=True, chars=180_000, size=240_000, check=lambda: None):
    from super_rag.ragi.topic_follow_up import additions

    (found,), compact = additions(
        index, frozenset({"lake-line-0"}), frozenset({"lake"}), [("lake", (hits, ()))],
        characters=chars, byte_limit=size, check=check, compact_titles=True, finish_context=finish,
    )
    assert compact and "lake-line-0" not in found
    return found


def _two_pages():
    sources = [
        leaf("lake", 0, "A regional survey."),
        leaf("lake", 40, "Rates were estimated for all sites", page=4),
        leaf("lake", 41, "4", page=4),
        leaf("lake", 42, "Article", page=5),
        leaf("lake", 43, "Table 1. Sampling frequency.", page=5),
        leaf("lake", 44, "with continuous observations,", page=5),
        leaf("lake", 45, "excluding the lakes sampled in summer only.", page=5),
        leaf("lake", 46, "Δ" * 1_500, page=5),
        leaf("lake", 47, "A different experiment.", page=5),
        leaf("private", 44, "Unrelated data.", page=5),
    ]
    index = fixture(sources)
    for n in (41, 42, 45, 47):
        del index.paragraphs[f"lake-line-{n}"]
    for n in (44, 46):
        index.paragraphs[f"lake-line-{n}"].source_leaf_ids = (f"lake-line-{n}", f"lake-line-{n + 1}")
    return index


def test_a_late_match_can_continue_after_a_running_title_and_caption():
    index = _two_pages()
    hits = ("lake-line-40",)
    original = _late_matches(index, hits, finish=False)
    assert original == {f"lake-line-{i}" for i in range(40, 43)}
    found = _late_matches(index, hits)
    assert found == {f"lake-line-{i}" for i in range(40, 46)}
    assert original < found


def test_the_next_page_does_not_replace_a_requested_match_or_exceed_a_limit():
    index = _two_pages()
    hits = ("lake-line-40",)
    text = [index.leaves[f"lake-line-{i}"] for i in [0, *range(40, 46)]]
    n, b = topic_retrieval._size(text, index, named=frozenset())
    b += len(reading.SEARCH_NOTE.encode())
    for chars, size in ((n - 1, b), (n, b - 1)):
        found = _late_matches(index, hits, chars=chars, size=size)
        assert "lake-line-40" in found
        assert {"lake-line-44", "lake-line-45"}.isdisjoint(found)
    assert "lake-line-45" in _late_matches(index, hits, chars=n, size=b)
    later = leaf("lake", 70, "Independent measurements.", page=8)
    other = fixture([later])
    index.leaves[later.leaf_id] = later
    index.paragraphs.update(other.paragraphs)
    index.snapshot.leaves += (later,)
    found = _late_matches(index, (*hits, later.leaf_id), chars=n)
    assert {later.leaf_id, "lake-line-40"} <= found
    assert "lake-line-45" not in found


def test_a_late_search_can_finish_an_intersected_result_below_the_first_eight_matches():
    sources = [leaf("lake", 0, "First observation.")]
    sources.extend(leaf("lake", i, "Survey data.") for i in range(10, 90, 10))
    sources.extend(leaf("lake", i, "Study period and uncertainty.") for i in range(81, 87))
    index = fixture(sources)
    for i in range(82, 87):
        del index.paragraphs[f"lake-line-{i}"]
    index.paragraphs["lake-line-81"].source_leaf_ids = tuple(f"lake-line-{i}" for i in range(81, 87))
    hits = tuple(f"lake-line-{i}" for i in [*range(10, 90, 10), 81])
    initial = _late_matches(index, hits, finish=False)
    assert "lake-line-81" in initial and "lake-line-86" not in initial
    assert _late_matches(index, hits) == initial | {f"lake-line-{i}" for i in range(83, 87)}


def test_page_context_rejects_an_unverified_paragraph_version():
    index = _two_pages()
    index.paragraphs["lake-line-44"].generation_id = "retired"
    with pytest.raises(ValueError, match="authorised document or version"):
        _late_matches(index, ("lake-line-40",))


def test_page_context_stops_at_a_missing_line():
    index = _two_pages()
    index.snapshot.leaves = tuple(
        row for row in index.snapshot.leaves if row.leaf_id != "lake-line-43"
    )
    del index.leaves["lake-line-43"]
    del index.paragraphs["lake-line-43"]
    found = _late_matches(index, ("lake-line-40",))
    assert found == {f"lake-line-{i}" for i in range(40, 43)}


def test_cancellation_during_boundary_lookup():
    from super_rag.ragi.topic_follow_up import _page_context

    index = _two_pages()
    neighbours = {(x.document_id, x.source_order): x for x in index.snapshot.leaves}
    added = {f"lake-line-{n}" for n in (40, 41, 42)}

    def cancel():
        raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError, match="cancelled"):
        _page_context(index, neighbours, added, added, cancel)


@pytest.mark.parametrize("by", ["reader", "writer", "reviewer"])
def test_only_later_enquiries_use_the_extra_page_context(monkeypatch, by):
    from super_rag.ragi import topic_follow_up

    index = _two_pages()
    one = index.leaves["lake-line-0"]
    book = reading.reading((reading.Line(
        one.document_id, "lake.pdf", 1, 0, one.leaf_id, one.content_digest, one.text, one.leaf_id, "v",
    ),), selected=True)
    original = topic_retrieval.Selection(frozenset({one.leaf_id}), 1, 1, 4, 1)
    monkeypatch.setattr(topic_retrieval, "permitted", lambda *a: frozenset({"lake"}))
    monkeypatch.setattr(topic_retrieval, "rank", lambda *a: ((("lake-line-40",), ()), 1))
    search = SimpleNamespace(_check=lambda: None, _progress=None)
    query = SimpleNamespace(user_query="Which sites changed?")
    result = topic_follow_up.expand(search, index, query, original, book, (request(),), by, 180_000)
    assert ("lake-line-45" in result.ids) == (by != "reader")
    assert result.follow_ups[-1].added_lines == len(result.ids) - 1
    assert result.follow_ups[-1].by == by
    assert original.ids < result.ids
    assert all(index.leaves[k].document_id == "lake" for k in result.ids)


def test_directed_search_uses_the_named_paper_and_checks_authority(monkeypatch):
    from super_rag.ragi import topic_follow_up
    from super_rag.ragi.saved_project_search import _scoped_document_id

    index = library()
    index.project = SimpleNamespace(project_id="t", version_id="v")
    for name, doc in index.documents.items():
        doc.source_authority = 0 if name == "private" else 2
    query = SimpleNamespace(
        minimum_source_authority=2, user_query="What changed?",
        allowed_document_ids={_scoped_document_id(index.project, d) for d in index.documents},
    )
    initial = topic_retrieval.Selection(frozenset({"lake-line-2"}), 2, 2, 5, 1)
    source = index.leaves["lake-line-2"]
    book = reading.reading((reading.Line(
        "lake", "lake.pdf", 1, 2, "e", source.content_digest, source.text, source.leaf_id, "v",
    ),), selected=True)
    search = SimpleNamespace(_check=lambda: None, _progress=None, search_calls=Counter())
    calls = []
    def rank(search, index, queries, documents):
        calls.append((queries, documents))
        return (("lake-line-71",), ("lake-line-72",)), 4

    monkeypatch.setattr(topic_retrieval, "rank", rank)
    result = topic_follow_up.expand(
        search, index, query, initial, book, (request(), request("all", "Who was included?")),
        "reader", 180_000,
    )
    assert calls == [
        ((request().question,), {"lake"}),
        (("Who was included?",), {"lake", "estuary"}),
    ]
    assert initial.ids < result.ids
    assert result.queries == 3
    assert sum(x.added_lines for x in result.follow_ups) == len(result.ids - initial.ids)
    assert result.follow_ups[0].document_id == "lake"
    assert result.follow_ups[1].document_id is None
    assert len(result.follow_ups) == 2
    with pytest.raises(ValueError):
        topic_follow_up.expand(
            search, index, query, initial, book, (request("Z"),), "reviewer", 180_000,
        )
    assert len(calls) == 2


def _repeated_page(monkeypatch, index, *, previous="writer", keys=("lake-line-0", "lake-line-40"),
                   article="A", chars=180_000, size=240_000, check=lambda: None):
    from super_rag.ragi import topic_follow_up
    from super_rag.ragi.contracts import FocusedSearch

    prior = [index.leaves[f"lake-line-{n}"] for n in (40, 41, 42)]
    book = reading.reading(tuple(reading.Line(
        x.document_id, "lake.pdf", x.page_index + 1, x.source_order, x.leaf_id,
        x.content_digest, x.text, x.leaf_id, "v",
    ) for x in prior), selected=True, compact_titles=True)
    history = (FocusedSearch(by=previous, document_id="lake", added_lines=3),)
    original = topic_retrieval.Selection(
        frozenset(x.leaf_id for x in prior), 1, 1, 4, 1, follow_ups=history, compact_titles=True,
    )
    monkeypatch.setattr(topic_retrieval, "permitted", lambda *args: frozenset({"lake"}))
    monkeypatch.setattr(topic_retrieval, "rank", lambda *args: ((keys, ()), len(keys)))
    monkeypatch.setattr(topic_retrieval, "available_bytes", lambda *args: size)
    result = topic_follow_up.expand(
        SimpleNamespace(_check=check, _progress=None), index,
        SimpleNamespace(user_query="Which sites changed?"), original, book,
        (request(article),), "reviewer", chars,
    )
    assert result.ids >= original.ids and result.follow_ups[:-1] == history
    assert result.follow_ups[-1].added_lines == len(result.ids - original.ids)
    return result.ids - original.ids


def test_last_focused_search_finishes_an_earlier_page_turn(monkeypatch):
    index = _two_pages()
    assert _repeated_page(monkeypatch, index) == {
        "lake-line-0", "lake-line-43", "lake-line-44", "lake-line-45",
    }


@pytest.mark.parametrize("params", [
    {"previous": "reader"}, {"article": "all"}, {"keys": ("lake-line-0",)},
])
def test_only_a_late_repeat_in_the_named_paper_can_use_the_earlier_turn(monkeypatch, params):
    assert _repeated_page(monkeypatch, _two_pages(), **params) == {"lake-line-0"}


def test_an_unproductive_retry_cannot_fill_an_arbitrary_page(monkeypatch):
    assert not _repeated_page(monkeypatch, _two_pages(), keys=("lake-line-40",))


def test_earlier_turn_preserves_a_new_match_and_respects_both_limits(monkeypatch):
    index = _two_pages()
    lines = [index.leaves[f"lake-line-{n}"] for n in (0, 40, 41, 42, 43, 44, 45)]
    chars, size = topic_retrieval._size(lines, index, named=frozenset())
    size += len(reading.SEARCH_NOTE.encode())
    assert _repeated_page(monkeypatch, index, chars=chars - 1) == {"lake-line-0"}
    assert _repeated_page(monkeypatch, index, size=size - 1) == {"lake-line-0"}
    assert "lake-line-45" in _repeated_page(monkeypatch, index, chars=chars, size=size)


def test_repeated_page_turn_does_not_cross_a_gap(monkeypatch):
    index = _two_pages()
    index.snapshot.leaves = tuple(t for t in index.snapshot.leaves if t.source_order != 43)
    del index.leaves["lake-line-43"]
    del index.paragraphs["lake-line-43"]
    assert _repeated_page(monkeypatch, index) == {"lake-line-0"}


def test_repeated_page_turn_checks_the_index_generation(monkeypatch):
    index = _two_pages()
    index.paragraphs["lake-line-44"].generation_id = "old"
    with pytest.raises(ValueError, match="authorised document or version"):
        _repeated_page(monkeypatch, index)



def test_repeated_page_turn_preserves_cancellation(monkeypatch):
    from super_rag.ragi import topic_follow_up

    reached = False
    original = topic_follow_up._page_context

    def tracked(index, neighbours, added, seen, check):
        nonlocal reached
        if "lake-line-42" in added:
            reached = True
        return original(index, neighbours, added, seen, check)

    def cancel():
        if reached:
            raise InterruptedError("cancelled")

    monkeypatch.setattr(topic_follow_up, "_page_context", tracked)
    with pytest.raises(InterruptedError, match="cancelled"):
        _repeated_page(monkeypatch, _two_pages(), check=cancel)
