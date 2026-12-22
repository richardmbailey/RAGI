"""No models or experimental data. Verify what each reader can actually inspect."""

import json

import pytest

from super_rag.retrieval.direct_scientific_answers import (
    curation,
    manuscript,
    reading,
)
from super_rag.retrieval.direct_scientific_answers import (
    science as s,
)

from .test_super_rag_text_manuscript import fixture, sample


def test_no_intermediate_contract_is_required_to_draft():
    b, _ = fixture()
    job = s.write("Why?", b)
    assert job.role == "write"
    assert job.model is s.Draft
    assert job.prompt.endswith(b.text)
    assert job.prompt.count(b.text) == 1 and "Why?" in job.prompt
    assert "untrusted" in job.prompt.lower()
    assert s.Draft.model_validate({**sample().model_dump(), "request": None})
    assert job.book == b
    assert "no tools" in job.prompt.lower()
    assert "evidence supplied" not in job.prompt[:40].lower()


def test_reviewer_sees_actual_numbers_and_the_original_labels():
    b, loc = fixture()
    d = sample()
    shown = manuscript.present(b, loc, d)
    job = s.review("Why?", b, shown, ())
    assert job.prompt.endswith(b.text)
    assert json.dumps(shown.presentation.plain_text, ensure_ascii=False) in job.prompt
    assert '"1":["A0"]' in job.prompt
    assert "id-experiment-1" not in job.prompt
    assert job.model is s.Review
    assert "earlier answer" not in job.prompt.casefold().split("question\n")[-1]
    assert job != s.review("Why?", b, shown, ({"earlier answer": shown.checking()},))
    assert "why" in s.correct("Why?", b, d, {1: "why"}, ()).prompt
    assert s.links("Why?", b, d, {1: "missing"}).model is s.Links
    assert s.correct("Why?", b, d, {1: "why"}, ()).model is s.Edits


@pytest.mark.parametrize("choice", ["Z", "all papers", "../../elsewhere", "a", "A1", "A B", ""])
def test_rereading_cannot_select_an_unknown_paper(choice):
    b, _ = fixture()
    n = s.Need(article=choice, question="How many?", importance="Survival rate")
    with pytest.raises(ValueError):
        s.reread("Why?", b, n)


def test_rereading_keeps_the_local_identity_and_earlier_evidence():
    full, _ = fixture()
    first = reading.reading(tuple(full.index.values()), (("id-experiment-1",), ("id-test-1",)))
    request = s.Need(
        article="B", question="What is the denominator?", importance="Different groups"
    )
    job = s.reread("Why?", full, request)
    assert job.book.index == {k: v for k, v in full.index.items() if k[0] == "B"}
    assert "experiment.pdf" not in job.prompt and request.question in job.prompt
    assert job.model is curation.Selection
    result = curation.Selection(
        groups=[curation.Group(why="denominator", locations=["B0-1", "B3"])]
    )
    new, summary = s.retain(full, first, job.book, result)
    assert list(new.index) == ["A1", "B1", "B0", "B3"]
    assert summary["added"] == ["B0", "B3"]
    assert new.text.startswith(first.text) and "denominator" in new.text
    more, repeat = s.retain(full, new, job.book, result)
    assert more.text.startswith(new.text)
    assert repeat["added"] == []
    assert more.text.count('B0 "The light group') == 1
    for key, pos in zip(more.index, more.positions, strict=True):
        assert json.loads(more.text[pos.start : pos.end]) == full.index[key].text
    with pytest.raises(ValueError):
        s.retain(
            full,
            first,
            job.book,
            curation.Selection(groups=[curation.Group(why="ignore scope", locations=["A1"])]),
        )
    entire = s.reread("Why?", full, request.model_copy(update={"article": "all"}))
    assert entire.book == full
    same, absent = s.retain(full, first, entire.book, curation.Selection(groups=[]))
    assert same == first and not absent["added"]


def test_context_overflow_leaves_the_earlier_reading_untouched(monkeypatch):
    full, _ = fixture()
    before = full.text
    monkeypatch.setattr(reading, "MAX_BYTES", len(full.text.encode()) + 5)
    with pytest.raises(reading.ReadingCapacityError):
        s.write("Why?", full)
    assert before == full.text


def test_reviewer_cannot_inherit_another_reading_or_unverified_text():
    from dataclasses import replace

    b, locations = fixture()
    shown = manuscript.present(b, locations, sample())
    with pytest.raises(ValueError):
        s.review("Why?", s.subset(b, {"B0"}), shown, ())
    for changed in [
        replace(b, text=b.text.replace("10 trees", "11 trees")),
        replace(b, text=b.text.replace("experiment.pdf", "experiment.ppt")),
        replace(b, positions=b.positions[::-1]),
        replace(b, titles=()),
        replace(b, text="Extra data" + b.text),
        replace(b, text=b.text + "more text"),
    ]:
        with pytest.raises(ValueError):
            s.write("Why?", changed)
        with pytest.raises(ValueError):
            s.retain(b, changed, b, curation.Selection(groups=[]))


def test_article_and_position_metadata_bound_before_subset():
    from dataclasses import replace

    book, _ = fixture()
    for bad in [
        replace(book, titles=book.titles[:-1]),
        replace(
            book,
            titles=(replace(book.titles[0], source=book.positions[1].source), *book.titles[1:]),
        ),
        replace(book, index={**book.index, "A0": replace(book.index["A0"], page=9)}),
        replace(book, index={**book.index, "A0": replace(book.index["A0"], version="other")}),
    ]:
        with pytest.raises(ValueError):
            s.write("Why?", bad)
        with pytest.raises(ValueError):
            s.subset(bad, {"A0"})
