import pytest

from super_rag.ragi.citation_windows import citation_windows, render_citation_windows


def test_distant_quotes_keep_nearby_attributions_in_source_order():
    early = 'Morgan said, "The first audit found three errors."'
    late = 'Lee said, "The second audit found one error."'
    unrelated = "An unrelated passage about planting trees. "
    source = unrelated * 150 + early + unrelated * 250 + late + unrelated * 150

    ranges = citation_windows(
        source,
        ("The second audit found one error.", "The first audit found three errors."),
        limit=220,
    )

    assert len(ranges) == 2
    first, second = (source[start:end] for start, end in ranges)
    assert early in first
    assert late in second
    assert 0 < ranges[0][0] < ranges[0][1] < ranges[1][0] < ranges[1][1] < len(source)
    rendered = render_citation_windows(source, ranges)
    assert rendered == f"{first}\n\n[…]\n\n{second}"
    assert len(rendered) <= 220


def test_whitespace_matching_preserves_original_characters_and_offsets():
    original_quote = "café\t\r\nopened\u00a0in  May"
    prefix = "📚 Earlier records. "
    source = prefix + original_quote + ". Later records."

    ranges = citation_windows(source, (" café opened in May ",), limit=len(original_quote))

    assert ranges == ((len(prefix), len(prefix) + len(original_quote)),)
    assert render_citation_windows(source, ranges) == original_quote


def test_default_display_budget_reaches_a_quote_beyond_the_first_4000_characters():
    quote = "The unreported score was 17."
    source = "Opening statement. " + "Earlier discussion. " * 400 + "Morgan said, " + quote

    ranges = citation_windows(source, (quote,))

    excerpt = render_citation_windows(source, ranges)
    assert len(excerpt) == 4000
    assert excerpt.endswith("Morgan said, " + quote)
    assert "Opening statement." not in excerpt


@pytest.mark.parametrize(
    ("source", "quotes"),
    [
        ("The result is Preliminary.", ("the result is preliminary", "the result")),
        ("There is a different result.", ("There was a different result.", " \n ")),
        ("The result is 37!", ("The result is 37.",)),
        ("One\nresult. One result.", ("One result.",)),
        ("aaaaa", ("aaa",)),
        ("Some source text.", ()),
    ],
)
def test_missing_or_ambiguous_quotes_do_not_fall_back_to_the_source(source, quotes):
    assert citation_windows(source, quotes) == ()
    assert render_citation_windows(source, ()) == ""


def test_valid_quotes_survive_alongside_unmatched_and_ambiguous_quotes():
    source = "Repeated phrase. " + "x" * 100 + "The final result." + "x" * 100 + "Repeated phrase."

    ranges = citation_windows(
        source, ("Repeated phrase.", "Not present here.", "The final result."), limit=35
    )

    assert len(ranges) == 1
    excerpt = render_citation_windows(source, ranges)
    assert "The final result." in excerpt
    assert "Repeated phrase." not in excerpt


def test_overlapping_quotes_use_one_range_without_duplicated_text():
    source = "Much earlier. The first audit found three errors. Much later."
    shared_text = "The first audit found three errors."

    ranges = citation_windows(
        source, ("The first audit found", "audit found three errors."), limit=len(shared_text)
    )

    assert render_citation_windows(source, ranges) == shared_text
    assert len(ranges) == 1


def test_separator_uses_part_of_the_display_budget_without_splitting_either_quote():
    first, second = "The first result.", "The second result."
    source = first + "x" * 500 + second
    minimum = len(first) + len(second) + len("\n\n[…]\n\n")

    ranges = citation_windows(source, (first, second), limit=minimum)

    assert ranges == ((0, len(first)), (len(source) - len(second), len(source)))
    assert len(render_citation_windows(source, ranges)) == minimum
    assert citation_windows(source, (first, second), limit=minimum - 1) == ()
    assert citation_windows(source, (first,), limit=len(first) - 1) == ()


def test_short_gap_can_fit_as_original_text_instead_of_a_separator():
    source = "Before | alpha / beta | After"
    expected = "alpha / beta"

    ranges = citation_windows(source, ("alpha", "beta"), limit=len(expected))

    assert render_citation_windows(source, ranges) == expected


def test_released_claim_shows_both_laboratory_entries_only_when_no_bound_source_displays_it():
    from super_rag.retrieval.citation_windows import project_reviewed_quotes

    quote = "The violet dye remained stable."
    filler = "The technician recorded the humidity. " * 120
    ledger = f"{filler}Planning note: {quote}{filler}Signed by the analyst: {quote}{filler}"
    sources = {"log": ledger, "copy": quote}
    result = project_reviewed_quotes(sources, [(quote, ("log",))])
    ranges, visible = result["log"]
    excerpt = render_citation_windows(ledger, ranges)
    assert visible == {quote}
    assert excerpt.count(quote) == 2
    assert "Planning note: " + quote in excerpt and "Signed by the analyst: " + quote in excerpt
    assert len(excerpt) <= 4000
    covered = project_reviewed_quotes(sources, [(quote, ("log", "copy"))])
    assert "log" not in covered
    assert covered["copy"] == (((0, len(quote)),), {quote})


def test_recovery_preserves_existing_windows_and_declines_over_budget_contexts():
    from super_rag.retrieval.citation_windows import project_reviewed_quotes

    quote = "The brass latch slipped."
    source = ("Another observation. " * 35 + quote) * 25
    assert not project_reviewed_quotes({"log": source}, [(quote, ("log",))])
    source += "Inspection complete."
    projected = project_reviewed_quotes(
        {"log": source}, [(quote, ("log",)), ("Inspection complete.", ("log",))]
    )
    assert projected["log"] == (citation_windows(source, ("Inspection complete.",)), {"Inspection complete."})


def test_two_repeated_observations_can_share_one_recovered_display():
    from super_rag.retrieval.citation_windows import project_reviewed_quotes

    source = "Intake: low. Outlet: high. Recheck. Intake: low. Outlet: high."
    quotes = ("Intake: low.", "Outlet: high.")
    assert project_reviewed_quotes({"log": source}, [(q, ("log",)) for q in quotes]) == {
        "log": (((0, len(source)),), set(quotes))
    }
