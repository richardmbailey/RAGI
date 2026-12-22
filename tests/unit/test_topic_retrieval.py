"""A Topic may be much larger than the original passages sent for one question."""

from types import SimpleNamespace

import pytest

from super_rag.ragi import topic_retrieval as retrieval
from super_rag.retrieval.contracts import text_digest
from super_rag.retrieval.direct_scientific_answers import reading
from super_rag.retrieval.local_index import IndexedLeaf


def leaf(paper, number, text, page=1):
    return IndexedLeaf(
        document_id=paper, leaf_id=f"{paper}-line-{number}", generation_id="current",
        text=text, content_digest=text_digest(text), element_ids=("element",),
        source_order=number, page_index=page - 1, modality="paragraph",
    )


def fixture(leaves, names=None):
    if names is None:
        names = {line.document_id: line.document_id + ".pdf" for line in leaves}
    return SimpleNamespace(
        documents={key: SimpleNamespace(original_name=name) for key, name in names.items()},
        leaves={line.leaf_id: line for line in leaves},
        snapshot=SimpleNamespace(
            leaves=tuple(leaves), generation=SimpleNamespace(generation_id="current"),
            paragraph_artifacts=tuple(
                SimpleNamespace(document_id=k, source_generation_id="current") for k in names
            ),
        ),
        paragraphs={line.leaf_id: SimpleNamespace(
            source_leaf_ids=(line.leaf_id,), document_id=line.document_id, generation_id="current",
        ) for line in leaves},
    )


def choose(index, rankings, chars=180_000, size=240_000):
    return retrieval.select(
        index, frozenset(index.documents), rankings, characters=chars, byte_limit=size,
        check=lambda: None,
    )


def test_saved_source_lookup_checks_only_the_matching_directory():
    from super_rag.ragi.saved_project_search import _directory_members

    inspected = []

    class Name(str):
        def startswith(self, prefix, *args):
            inspected.append(self)
            return super().startswith(prefix, *args)

    names = tuple(Name(s) for s in sorted(
        [f"papers/{n:05d}/record" for n in range(10_000)]
        + ["papers/08401-a/near", "papers/08401/a/line", "papers/084010/other"]
    ))
    assert _directory_members(names, "papers/08401/") == (
        "papers/08401/a/line", "papers/08401/record",
    )
    assert len(inspected) <= 3
    assert _directory_members(names, "papers/09999") == ("papers/09999/record",)
    assert _directory_members(names, "papers/unavailable") == ()
    assert _directory_members((), "papers/00000") == ()


def test_one_thousand_documents_and_two_independent_rankings():
    items = [leaf(str(i), 1, "A distinctive observation " + str(i)) for i in range(1_000)]
    index = fixture(items)
    words = [item.leaf_id for item in items[:100]]
    meanings = [item.leaf_id for item in reversed(items[-100:])]
    result = choose(index, (tuple(words), tuple(meanings)))
    assert len(result) <= 26
    assert set(words[:3] + meanings[:3]) <= result
    assert result == choose(index, (tuple(words), tuple(meanings)))


def test_whole_studies_before_extra_hits_and_no_clipping():
    items = [leaf(paper, i, "Text " + str(i) + "x" * 50, page=i + 1)
             for paper in ("outcome", "correction", "control") for i in range(8)]
    index = fixture(items)
    result = choose(index, (("outcome-line-4",), ("correction-line-5",)), chars=1_300)
    assert result == {line.leaf_id for line in items if line.document_id != "control"}


def test_short_cover_can_precede_the_study_scope_but_never_displaces_a_result():
    index = fixture([
        leaf("study", 1, "Journal cover", page=1),
        leaf("study", 2, "Only coastal sites were sampled. " * 10, page=2),
        leaf("study", 3, "Background " * 1000, page=3),
        leaf("study", 4, "Treatment details " * 5, page=4),
        leaf("study", 5, "A result from coastal sites.", page=5),
        leaf("study", 6, "An important qualification " * 6, page=6),
    ])
    ranks = (("study-line-5",),)
    limited = choose(index, ranks, chars=400)
    assert limited == {f"study-line-{i}" for i in (1, 4, 5, 6)}
    assert choose(index, ranks, chars=800) == limited | {"study-line-2"}


def test_distant_evidence_and_title_costs_do_not_break_the_disclosure_limit():
    items = [leaf("long", i, "μ" * 180, page=i // 5 + 1) for i in range(150)]
    name = 'Observed "µ" in Δ'
    result = choose(fixture(items, {"long": name}), (
        ("long-line-4", "long-line-9"), ("long-line-135", "long-line-83"),
    ), chars=8_000, size=8_000)
    assert {"long-line-4", "long-line-135", "long-line-83"} <= result
    lines = tuple(reading.Line(
        "long", name, x.page_index + 1, x.source_order, x.leaf_id, x.content_digest, x.text,
    ) for x in items if x.leaf_id in result)
    book = reading.reading(lines, selected=True)
    assert len(book.text.encode()) <= 8_000
    assert sum(len(line.text) for line in lines) + len(book.titles) * len(name) <= 8_000
    assert len(lines) < 150
    assert all(line.text == "μ" * 180 for line in lines)
    assert "selected" in book.text.split('A "')[0].lower()
    with pytest.raises(ValueError):
        book.lookup("A4-135")


def test_source_limits_control_routing_including_headings_and_multibyte_text():
    items = [leaf("one", 1, "a" * 80_000), leaf("one", 2, "b" * 99_993)]
    index = fixture(items)
    allowed = frozenset(index.documents)
    assert not retrieval.too_large(index, allowed, 180_000, 250_000)
    assert retrieval.too_large(index, allowed, 179_999, 250_000)
    assert retrieval.too_large(fixture([leaf("one", 1, "山" * 90_000)]), allowed, 180_000, 250_000)
    many = fixture([leaf(str(i), i, "evidence") for i in range(27)])
    assert retrieval.too_large(many, frozenset(many.documents), 180_000, 250_000)
    assert not retrieval.too_large(many, frozenset({"1", "2"}), 180_000, 250_000)


def test_an_out_of_scope_or_mismatched_hit_cannot_expand_to_a_paper():
    items = [leaf("allowed", 1, "Public"), leaf("other", 1, "Not available")]
    index = fixture(items)
    with pytest.raises(ValueError):
        retrieval.select(index, frozenset({"allowed"}), (("other-line-1",),),
                         characters=180_000, byte_limit=240_000, check=lambda: None)
    index.paragraphs["allowed-line-1"].source_leaf_ids = ("other-line-1",)
    with pytest.raises(ValueError):
        choose(index, (("allowed-line-1",),))


def test_no_hits_or_no_whole_passage_cannot_trigger_an_arbitrary_prefix():
    item = leaf("only", 0, "A single intact source.")
    index = fixture([item])
    for rankings in [((),), ((item.leaf_id,),)]:
        with pytest.raises(reading.ReadingCapacityError):
            choose(index, rankings, chars=10)


def test_earlier_paragraph_must_be_registered_in_this_exact_snapshot():
    item = leaf("paper", 0, "The original sentence.")
    index = fixture([item])
    index.paragraphs[item.leaf_id].generation_id = "before-append"
    routes = ((item.leaf_id,),)
    with pytest.raises(ValueError):
        choose(index, routes)
    index.snapshot.paragraph_artifacts[0].source_generation_id = "before-append"
    assert choose(index, routes) == {item.leaf_id}
    index.snapshot.generation.generation_id = "another-snapshot"
    with pytest.raises(ValueError):
        choose(index, routes)


def test_repeated_hits_in_one_study_leave_room_for_two_further_studies():
    repeated = [leaf("trial", i, "A repeated method") for i in range(12)]
    others = [leaf(k, 1, "A separate measurement") for k in ("survey", "check", "third")]
    keys = tuple(line.leaf_id for line in repeated + others)
    assert choose(fixture(repeated + others), (keys, keys[:12])) == set(keys[:-1])


def test_secondary_matches_in_both_rankings_can_recover_a_missing_study():
    main = [leaf(str(i), 1, "A finding") for i in range(12)]
    more = [leaf("0", i, "Another observation") for i in range(2, 10)]
    others = [leaf(k, 1, "A result") for k in ("shared", "single", "distant")]
    first = tuple(line.leaf_id for line in main)
    copies = tuple(line.leaf_id for line in more)
    shared, single, distant = (line.leaf_id for line in others)
    result = choose(fixture(main + more + others), (
        (*first, single, shared, *copies, distant),
        (*first[::-1], *copies, distant, shared),
    ))
    assert set(first) | {shared} <= result
    assert not result.intersection({single, distant})


def test_compound_question_keeps_both_matches_then_the_main_study_scope():
    index = fixture([
        leaf("a", 1, "Cover"),
        leaf("a", 2, "Sample. " * 200, page=2),
        leaf("a", 3, "The main result.", page=4),
        leaf("a", 4, "x" * 8000, page=8),
        leaf("b", 1, "y" * 1700),
        leaf("b", 2, "A comparator.", page=4),
        leaf("b", 3, "z" * 8000, page=8),
    ])
    ranks = (("a-line-3",), ("a-line-3",), ("b-line-2",))
    assert choose(index, ranks, chars=2050) == {"a-line-1", "a-line-2", "a-line-3", "b-line-2"}


def test_specific_parts_of_a_question_have_independent_protected_matches():
    first = "Which years were included?"
    second = "Was the control group observed before the intervention?"
    query = f"{first} {second}"
    assert retrieval.questions(query) == (query, first, second)
    assert retrieval.questions(first) == (first,)
    assert len(retrieval.questions(" ".join(f"What is treatment {i}?" for i in range(30)))) == 4
    index = fixture([leaf(str(n), 1, f"Paper {n}") for n in range(300)])
    lanes = tuple(tuple(f"{lane * 32 + i}-line-1" for i in range(32)) for lane in range(8))
    matches = choose(index, lanes)
    assert all({lane[0], lane[1]} <= matches for lane in lanes)
    assert len(matches) <= 26


def test_cancellation_stops_selection_without_returning_partial_evidence():
    index = fixture([leaf("one", n, "A line of text.") for n in range(5000)])
    checks = 0

    def stop():
        nonlocal checks
        checks += 1
        if checks == 2:
            raise TimeoutError("cancelled")

    with pytest.raises(TimeoutError, match="cancelled"):
        retrieval.select(index, frozenset({"one"}), (("one-line-4000",),),
                         characters=180000, byte_limit=240000, check=stop)


@pytest.mark.parametrize("changed", [True, False])
def test_permissions_apply_before_both_searches_and_index_identity_is_pinned(tmp_path, changed):
    from collections import Counter

    from super_rag.ragi.saved_project_search import _SavedFiles, _scoped_document_id

    index = fixture([leaf(str(n), 0, "Some source text") for n in range(29)])
    for k, record in index.documents.items():
        record.source_authority = 1 if k == "0" else 2
    index.project = SimpleNamespace(project_id="project-a")
    index.dense_fallback = False
    path = tmp_path / "index"
    path.write_bytes(b"original")
    index.identity = _SavedFiles._identity(path)
    allowed = frozenset(str(n) for n in range(1, 28))
    seen = []

    def dense_search(*, queries, allowed_document_ids, **kwargs):
        assert allowed_document_ids == allowed
        seen.append("semantic")
        if changed:
            replacement = tmp_path / "new"
            replacement.write_bytes(b"modified")
            replacement.replace(path)
        hit = SimpleNamespace(index_document_id="19-line-0", document_id="19",
                              source_leaf_ids=("19-line-0",))
        return (SimpleNamespace(lane_id=queries[0].lane_id, eligible_row_count=27, hits=[hit]),)

    def words(query, *, allowed_document_ids, **kwargs):
        assert allowed_document_ids == allowed
        seen.append("words")
        return (SimpleNamespace(index_document_id="21-line-0"),)

    index.index = SimpleNamespace(index_path=path, search=words)
    index.hybrid_provider = SimpleNamespace(learned_dense_runtime=SimpleNamespace(
        index=SimpleNamespace(search_many=dense_search), required_access_scope={"public"},
        provider=None, cancellation=None,
    ))
    search = SimpleNamespace(_check=lambda: None, _should_stop=lambda: False, _progress=None,
                             _counts={}, search_calls=Counter())
    request = SimpleNamespace(
        minimum_source_authority=2, user_query="How much rainfall?",
        allowed_document_ids={_scoped_document_id(index.project, str(i)) for i in range(28)},
    )
    if changed:
        with pytest.raises(ValueError, match="changed"):
            retrieval.find(search, index, request, 180_000)
        assert seen == ["semantic"]
    else:
        selected = retrieval.find(search, index, request, 180_000)
        assert selected and selected.ids == {"19-line-0", "21-line-0"}
        assert (selected.permitted, selected.searched) == (27, 27)
        assert seen == ["semantic", "words"]
