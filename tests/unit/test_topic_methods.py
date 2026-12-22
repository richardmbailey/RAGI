"""The section heading identifies a location. The original text supplies the evidence."""


import pytest

from super_rag.ragi import topic_follow_up, topic_retrieval
from super_rag.retrieval.direct_scientific_answers import reading
from tests.unit.test_topic_retrieval import fixture, leaf


def design():
    lines = [
        leaf("study", 1, "Lower concentrations in the treatment arm."),
        leaf("study", 12, "The investigation included both lakes", page=3),
        leaf("study", 13, "and streams.", page=3),
        leaf("study", 14, "Treatment assignment", page=3).model_copy(
            update={"heading_path": ("Treatment assignment",)},
        ),
        leaf("study", 15, "For each treated site we selected", page=3),
        leaf("study", 16, "one untreated site of similar depth.", page=3),
        leaf("study", 17, "We excluded all very deep lakes.", page=3),
        leaf("study", 18, "Allocation was not random.", page=3),
        leaf("study", 19, "Differences in flow could persist.", page=3),
        leaf("study", 20, "A separate survey in another basin.", page=4),
        leaf("other", 15, "Different population.", page=3),
    ]
    return fixture(lines)


def focus(index, *, target="study", chars=180_000, size=240_000, check=lambda: None):
    return topic_follow_up.additions(
        index, frozenset({"study-line-1"}), frozenset({"study"}),
        [(target, (("study-line-13", "study-line-15"), ("study-line-15",)))],
        characters=chars, byte_limit=size, check=check,
    )[0][0]


def test_named_search_recovers_the_design_beyond_an_isolated_match():
    index = design()
    added = focus(index)
    assert added == {f"study-line-{n}" for n in range(12, 20)}
    assert "study-line-19" not in focus(index, target=None)


def test_a_heading_cannot_authorise_another_version_or_paper():
    index = design()
    stale = index.leaves["study-line-19"].model_copy(update={"generation_id": "previous"})
    index.snapshot.leaves = (*index.snapshot.leaves[:8], stale, *index.snapshot.leaves[9:])
    with pytest.raises(ValueError, match=r"snapshot|version"):
        focus(index)


def test_local_passage_must_fit_both_budgets_and_keep_the_direct_matches():
    index = design()
    lines = sorted(
        (v for v in index.snapshot.leaves if v.document_id == "study" and v.page_index <= 2),
        key=lambda x: x.source_order,
    )
    chars, size = topic_retrieval._size(lines, index, named=frozenset())
    for result in (
        focus(index, chars=chars - 1),
        focus(index, size=size + len(reading.SEARCH_NOTE.encode()) - 1),
    ):
        assert {"study-line-13", "study-line-15"} <= result
        assert "study-line-19" not in result


def test_focused_search_can_restore_the_start_of_the_summary_and_a_page_turn():
    summary = [leaf("lake", i, "Only coastal sites were eligible. " * 8) for i in range(9)]
    lines = [
        *summary,
        leaf("lake", 30, "The estimated effect was applied", page=5),
        leaf("lake", 31, "Study of alpine lakes", page=6),
        leaf("lake", 32, "Table 2. Eligible sites.", page=6),
        leaf("lake", 33, "Sites sampled in winter.", page=6),
        leaf("lake", 34, "to the lakes covered by the monitoring scheme.", page=6),
        leaf("lake", 35, "A new region.", page=7),
    ]
    index = fixture(lines)
    hits = (("lake-line-30", "lake-line-7"), ("lake-line-7", "lake-line-30"))
    result, _ = topic_follow_up.additions(
        index, frozenset({"lake-line-30"}), frozenset({"lake"}),
        [("lake", hits)], characters=180_000, byte_limit=240_000, check=lambda: None,
    )
    assert "lake-line-0" in result[0]
    assert "lake-line-34" in result[0]
    assert "lake-line-35" not in result[0]


def publication(year):
    return f"Survey report in the journal of geoscience ({year})."


def first_reading(*, ranked=False, marker="References", full=False):
    items = [leaf("design", 1, "Report " * 12)]
    items.extend([
        leaf("design", 2, marker, page=2),
        *(leaf("design", n, publication(1990 + n), page=3) for n in range(3, 12)),
        leaf("design", 12, "Appendix. Site eligibility", page=4),
        leaf("design", 13, "Evidence of selection " * 5, page=5),
        leaf("controls", 1, "How the comparison was made."),
        leaf("controls", 2, "Example population " * 70, page=4),
    ])
    ranks = (("design-line-1", "controls-line-1"), ("design-line-5",) if ranked else ())
    index = fixture(items)
    limit = 3_000 if full else 950
    selected = topic_retrieval.select(
        index, frozenset(index.documents), ranks, characters=limit, byte_limit=25_000,
        check=lambda: None,
    )
    return topic_retrieval.reserve_context(index, selected, ranks, limit, lambda: None)[0]


def test_in_a_tight_reading_unmatched_reference_pages_can_wait():
    result = first_reading()
    assert "design-line-5" not in result
    assert {"design-line-1", "design-line-2", "design-line-12", "design-line-13", "controls-line-1"} <= result
    assert "design-line-5" in first_reading(full=True)
    assert "design-line-5" in first_reading(marker="Annual growth")
    assert "design-line-5" in first_reading(ranked=True)


def divided_page(*, previous=True, adjacent=True, complete=True):
    # The first eight direct results concern other parts of this article.
    # A match at the page foot has no room in that initial queue.
    lines = [
        *(leaf("survey", 10 * n, f"Survey {n} sites.", page=n) for n in range(1, 10)),
        leaf("survey", 91, "We extrapolated the rate", page=9),
        leaf("survey", 92, "9", page=9),
        leaf("survey", 93, "Monitoring sites", page=10),
        leaf("survey", 94, "Map of the sample", page=10),
        leaf("survey", 95, "only to lakes with continuous records.", page=10),
        leaf("survey", 96, "Subsequent surveys.", page=10),
        leaf("survey", 97, "Selection in an earlier year.", page=11),
    ]
    index = fixture([x for x in lines if complete or x.source_order != 94])
    selected = {"survey-line-90"}
    if previous:
        selected.update({"survey-line-91", "survey-line-92"})
    keys = (*(f"survey-line-{10 * n}" for n in range(1, 9)), "survey-line-91")
    other = ("survey-line-96",) if adjacent else ()
    return index, frozenset(selected), (keys + other, keys)


@pytest.mark.parametrize("previous", [True, False])
def test_follow_the_match_over_a_short_footer_when_the_next_page_also_matched(previous):
    index, selected, ranks = divided_page(previous=previous)
    added, compact = topic_follow_up.additions(
        index, selected, frozenset({"survey"}), [("survey", ranks)],
        characters=180_000, byte_limit=240_000, check=lambda: None,
    )
    assert {f"survey-line-{n}" for n in range(90, 96)} <= selected | added[0]
    assert "survey-line-97" not in added[0]
    assert compact


@pytest.mark.parametrize("missing", ["order", "next", "second", "scope"])
def test_do_not_bridge_a_missing_original_or_generalise_from_one_hit(missing):
    index, selected, (left, right) = divided_page(adjacent=missing != "next", complete=missing != "order")
    if missing == "second":
        right = right[:-1]
    target = None if missing == "scope" else "survey"
    added, _ = topic_follow_up.additions(
        index, selected, frozenset({"survey"}), [(target, (left, right))],
        characters=180_000, byte_limit=240_000, check=lambda: None,
    )
    assert "survey-line-95" not in added[0]


def test_a_repeated_direct_match_can_still_recover_unranked_design_details():
    index = design()
    already = frozenset({"study-line-1", *(f"study-line-{n}" for n in range(12, 18))})
    result, compact = topic_follow_up.additions(
        index, already, frozenset({"study"}),
        [("study", (("study-line-13", "study-line-15"), ("study-line-15",)))],
        characters=180_000, byte_limit=240_000, check=lambda: None,
    )
    assert result == (frozenset({"study-line-18", "study-line-19"}),)
    assert compact


def test_reference_page_screening_stops_at_a_change_of_section_or_a_sparse_list_of_dates():
    header = leaf("survey", 1, "References")
    first = [leaf("survey", n, publication(1990 + n), page=2) for n in range(2, 11)]
    for part in ("sparse", "heading"):
        later = [leaf("survey", n, publication(1990 + n), page=3) for n in range(11, 17)]
        if part == "sparse":
            later += [leaf("survey", n, f"Survey site {n}", page=3) for n in range(17, 48)]
        else:
            title = "Classification of transects"
            later.append(leaf("survey", 17, title, page=3).model_copy(update={"heading_path": (title,)}))
        sections = {"survey": {0: [header], 1: first, 2: later}}
        index = fixture([header, *first, *later])
        assert topic_retrieval._reference_pages(index, sections, (), lambda: None) == {
            line.leaf_id for line in first
        }


def test_any_hit_late_in_a_continuous_bibliography_keeps_the_whole_list():
    header = leaf("survey", 1, "Bibliography")
    first = [leaf("survey", n, publication(1990 + n), page=2) for n in range(2, 9)]
    later = [leaf("survey", n, publication(1990 + n), page=3) for n in range(9, 16)]
    sections = {"survey": {0: [header], 1: first, 2: later}}
    index = fixture([header, *first, *later])
    assert not topic_retrieval._reference_pages(index, sections, ((), ("survey-line-12",)), lambda: None)


def test_deferring_publication_lists_does_not_ignore_cancellation():
    index = design()

    def stop():
        raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError):
        topic_retrieval.reserve_context(index, frozenset({"study-line-1"}), (), 15, stop)

def screening_criteria(*, early_match=True, length=1, omit=None, target="lake"):
    # The sampling criteria precede a matched section. Other hits used
    # the direct reading allowance. The previous page was never selected.
    lines = [
        *(leaf("lake", 10 * n, f"Year {n}.", page=n) for n in range(1, 9)),
        leaf("lake", 90, "Survey region.", page=9),
        leaf("lake", 94, "An unrelated paragraph on the preceding page.", page=10),
        leaf("lake", 96, "Sampling procedure.", page=11),
        leaf("lake", 97, "Only snow-fed catchments" * length, page=11),
        leaf("lake", 98, "were eligible for the study.", page=11),
        leaf("lake", 99, "Matching", page=11).model_copy(update={"heading_path": ("Matching",)}),
        leaf("lake", 100, "We selected one control per lake.", page=11),
        leaf("lake", 101, "Depth was comparable between sites.", page=11),
        leaf("lake", 102, "We estimated a difference.", page=11),
        leaf("lake", 103, "Another study.", page=12),
    ]
    index = fixture([line for line in lines if line.source_order != omit])
    keys = tuple(f"lake-line-{n * 10}" for n in range(1, 9))
    left = (*keys, "lake-line-100", "lake-line-101")
    right = (*keys, "lake-line-100", "lake-line-97" if early_match else "lake-line-101")
    result, _ = topic_follow_up.additions(
        index, frozenset({"lake-line-90", "lake-line-99", "lake-line-100"}), frozenset({"lake"}),
        [(target, (left, right))], characters=180_000, byte_limit=240_000, check=lambda: None,
    )
    return result[0]


def test_named_matching_search_also_finds_matched_sampling_criteria_before_the_heading():
    supplied = screening_criteria()
    assert {f"lake-line-{i}" for i in [96, 97, 98, 101, 102]} <= supplied
    assert not {"lake-line-94", "lake-line-99", "lake-line-100", "lake-line-103"} & supplied


def test_preceding_context_must_be_short_intact_and_relevant_to_the_named_search():
    assert "lake-line-97" not in screening_criteria(early_match=False)
    assert "lake-line-97" not in screening_criteria(length=110)
    assert "lake-line-97" not in screening_criteria(omit=98)
    assert "lake-line-97" not in screening_criteria(target=None)


def test_competing_design_passages_follow_search_rank_across_pages():
    # Both sections and their results are already present. Only one short
    # preceding passage will fit after the eight direct search results.
    front = [leaf("lake", i * 10, "Survey.", page=i) for i in range(1, 9)]
    sections = []
    for n in (9, 10):
        sections.extend([
            leaf("lake", n * 10, "Spring measurements of all untreated lakes. " * 20, page=n),
            leaf("lake", n * 10 + 1, "Methods", page=n).model_copy(
                update={"heading_path": ("Methods",)},
            ),
            leaf("lake", n * 10 + 2, "Sampling procedures.", page=n),
        ])
    index = fixture([*front, *sections])
    selected = frozenset(x.leaf_id for x in sections if x.source_order % 10)
    hits = (
        *(x.leaf_id for x in front),
        "lake-line-100", "lake-line-90", "lake-line-92", "lake-line-102",
    )
    result, _ = topic_follow_up.additions(
        index, selected, frozenset({"lake"}), [("lake", (hits, hits))],
        characters=1_700, byte_limit=240_000, context_allowance=1_100, check=lambda: None,
    )
    assert "lake-line-100" in result[0] and "lake-line-90" not in result[0]
    assert all(x.leaf_id in result[0] for x in front)


def test_a_matched_acknowledgement_does_not_spend_method_space_on_a_bibliography():
    # A keyword in a funding acknowledgement matched the search in both
    # indexes. Keep the match and let an earlier design passage fit first.
    front = [leaf("lake", i * 10, "Survey.", page=i) for i in range(1, 9)]
    surrounding = [
        leaf("lake", 90, "Only control lakes of similar depth were eligible. " * 13, page=9),
        leaf("lake", 91, "Matching", page=9).model_copy(update={"heading_path": ("Matching",)}),
        leaf("lake", 92, "We used the same sampling interval.", page=9),
        leaf("lake", 100, "Acknowledgements", page=10).model_copy(
            update={"heading_path": ("Acknowledgements",)},
        ),
        leaf("lake", 101, "We thank the lake survey team.", page=10),
        leaf("lake", 102, "References", page=10),
        leaf("lake", 103, "Journal of alpine lakes. " * 31, page=10),
    ]
    index = fixture([*front, *surrounding])
    hits = (
        *(x.leaf_id for x in front),
        "lake-line-101", "lake-line-102", "lake-line-90", "lake-line-92",
    )
    keep = frozenset({"lake-line-91", "lake-line-92", "lake-line-101"})

    def read(chars):
        changes, _ = topic_follow_up.additions(
            index, keep, frozenset({"lake"}), [("lake", (hits, hits))],
            characters=chars, byte_limit=240_000, context_allowance=1_100, check=lambda: None,
        )
        return keep | changes[0]

    tight = read(1_800)
    assert {"lake-line-90", "lake-line-101"} <= tight
    assert "lake-line-103" not in tight
    assert "lake-line-103" in read(20_000)
