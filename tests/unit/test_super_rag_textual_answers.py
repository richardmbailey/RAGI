"""Coherent additions must leave every earlier passage intact, with the same location."""

from dataclasses import replace
from types import SimpleNamespace as Obj

import pytest

from super_rag.ragi import direct_reading as reading
from super_rag.ragi.saved_project_search import _Passage, _source_key
from super_rag.retrieval.direct_scientific_answers import modes, writer
from super_rag.runtime.profiles import ChatStudyOptions
from tests.unit.test_super_rag_direct_paragraphs import atom, blocks, mapped


def key(p):
    return "source-leaf:" + _source_key(p)


def example():
    topic = Obj(project_id="topic", version_id="v", corpus_generation_id="edition")
    docs = {d: Obj(document_id=d, original_name=d + ".pdf") for d in ("river", "bay", "other")}

    def paragraph(n, doc, first, last):
        lines = [
            atom(n + i, t, document_id=doc, page_index=n // 4) for i, t in enumerate((first, last))
        ]
        p = mapped(
            lines, " ".join((first, last)), key=f"para-{n}", document_id=doc, page_index=n // 4
        )
        return p, lines

    groups = [
        paragraph(0, "river", "A tracer estimate of residence time", "was 8 hours in the river."),
        paragraph(2, "bay", "The bay tracer residence time", "was measured in spring."),
        paragraph(4, "other", "An unrelated tracer sample", "contained nine marked floats."),
        paragraph(
            6, "river", "The winter tracer deployments", "used ten marked floats per release."
        ),
        paragraph(8, "river", "A tracer estimate of residence time", "was 8 hours in the river."),
        paragraph(10, "bay", "Salt tracer measurements", "were made at ebb tide."),
        paragraph(
            50,
            "river",
            "The reported residence time is conditional",
            "on recovering the released floats.",
        ),
    ]
    lines = [line for _, members in groups for line in members]
    originals = {line.leaf_id: line for line in lines}
    link = {
        line.leaf_id: ((pair[0].leaf_id, None) if i else (None, pair[1].leaf_id))
        for _, pair in groups
        for i, line in enumerate(pair)
    }
    index = Obj(
        project=topic,
        documents=docs,
        leaves=originals,
        read_together=blocks(lines, *groups),
        issued={},
        prose_navigation=lambda doc: link,
        split_prose_companions=lambda line: (),
    )
    ranked = tuple(
        (i, _Passage(topic, docs[p.document_id], members[0]))
        for i, (p, members) in enumerate(groups, 1)
        if p.document_id != "other" and i < 7
    )
    chosen = {}
    for p, _ in groups[:2]:
        passage = _Passage(topic, docs[p.document_id], p)
        index.issued[p.leaf_id] = p
        chosen[key(passage)] = passage
    return index, ranked, chosen


def test_reading_is_an_option_and_retains_the_stepwise_prompt():
    assert ChatStudyOptions().direct_answer == "off"
    choices = [
        ChatStudyOptions(answer_verification=True, direct_answer=m)
        for m in ("stepwise", "coherent")
    ]
    assert choices[0].study_digest() != choices[1].study_digest()
    assert "coherent" in modes.STEPWISE
    assert writer.instructions("coherent", writer.WRITE) == writer.instructions(
        "stepwise", writer.WRITE
    )
    with pytest.raises(ValueError):
        ChatStudyOptions(direct_answer="coherent")


def test_supporting_paragraphs_add_verbatim_without_displacing_or_repeating():
    index, ranked, chosen = example()
    prior = dict(chosen)
    extras = reading.add(
        index,
        ranked,
        chosen,
        "How comparable are the tracer residence times?",
        previous=set(),
        slots=3,
        remaining=2000,
        guard=lambda: None,
    )
    assert list(chosen.items())[:2] == list(prior.items())
    assert len(extras) == 3
    assert [r["source"] for r in extras] == list(chosen)[2:]
    assert {p.leaf.leaf_id for p in chosen.values()} == {
        "para-0",
        "para-2",
        "para-6",
        "para-10",
        "para-50",
    }
    assert all(k == key(p) and index.issued[p.leaf.leaf_id] == p.leaf for k, p in chosen.items())
    assert "para-4" not in index.issued and "para-8" not in index.issued
    assert {r["origin"] for r in extras} == {"ranked", "same document"}


def test_specific_question_can_reach_a_distant_unranked_definition():
    index, ranked, chosen = example()
    extras = reading.add(
        index,
        ranked,
        chosen,
        "Is residence time conditional on recovering released floats?",
        previous=set(),
        slots=1,
        remaining=900,
        guard=lambda: None,
    )
    assert len(extras) == 1
    result = chosen[extras[0]["source"]]
    assert result.leaf.leaf_id == "para-50" and result.leaf.page_index == 12
    assert extras[0]["origin"] == "same document"


def test_only_current_document_hits_can_authorise_reading_even_if_another_scores_better():
    index, ranked, chosen = example()
    allowed = tuple((k, p) for k, p in ranked if p.document.document_id == "river")
    extras = reading.add(
        index,
        allowed,
        chosen,
        "Compare salt tracer measurements in the bay",
        previous=set(),
        slots=2,
        remaining=900,
        guard=lambda: None,
    )
    assert all(chosen[row["source"]].document.document_id == "river" for row in extras)
    assert "para-10" not in index.issued


def test_earlier_line_ownership_incomplete_text_and_limits_prevent_additions():
    index, ranked, chosen = example()
    first = ranked[2][1]
    index.split_prose_companions = lambda line: (first.leaf,) if line.source_order >= 10 else ()
    before = dict(index.issued)
    rows = reading.add(
        index,
        ranked,
        chosen,
        "tracer residence time",
        previous={key(first)},
        slots=3,
        remaining=1000,
        guard=lambda: None,
    )
    assert not rows and index.issued == before and len(chosen) == 2
    index, ranked, chosen = example()
    for slots, size in ((0, 1000), (3, 10)):
        assert not reading.add(
            index,
            ranked,
            chosen,
            "tracer",
            previous=set(),
            slots=slots,
            remaining=size,
            guard=lambda: None,
        )
        assert len(index.issued) == len(chosen) == 2


def test_reject_foreign_versions_changed_ranked_text_and_cancellation_before_issue():
    index, ranked, chosen = example()
    p = ranked[0][1]

    def stop():
        raise TimeoutError("cancelled")

    with pytest.raises(TimeoutError):
        reading.add(
            index, ranked, chosen, "tracer", previous=set(), slots=1, remaining=900, guard=stop
        )
    for bad in (
        replace(p, project=Obj(project_id="topic", version_id="wrong")),
        replace(p, leaf=atom(0, "altered", document_id="river")),
    ):
        with pytest.raises(ValueError):
            reading.add(
                index,
                ((1, bad),),
                chosen,
                "tracer",
                previous=set(),
                slots=1,
                remaining=900,
                guard=lambda: None,
            )
    assert len(index.issued) == len(chosen) == 2


def ungrouped():
    index, ranked, chosen = example()
    raw = [
        atom(70 + i, text, document_id="river", page_index=16)
        for i, text in enumerate(
            (
                "The tracer concentration was reconstructed from a separate calibration.",
                "Retention was estimated from the ratio",
                "of tagged to recovered floats. It is",
                "an indicator of transport timing, and cannot",
                "be interpreted as the total number originally released.",
            )
        )
    ]
    original = index.prose_navigation
    links = dict(original("river"))
    for i, line in enumerate(raw):
        index.leaves[line.leaf_id] = line
        links[line.leaf_id] = (
            raw[i - 1].leaf_id if i else None,
            raw[i + 1].leaf_id if i + 1 < len(raw) else None,
        )
    index.prose_navigation = lambda doc: links
    return index, ranked, chosen, raw


def test_ungrouped_originals_can_supply_a_complete_limiting_statement():
    index, ranked, chosen, raw = ungrouped()
    more = reading.window(
        index,
        ranked,
        chosen,
        "What does the retention indicator measure about transport timing?",
        previous=set(),
        slots=7,
        remaining=1250,
        guard=lambda: None,
    )
    assert more
    assert [chosen[k].leaf for k in more["lines"]][-4:] == raw[-4:]
    assert more["bytes"] == sum(len(chosen[k].leaf.text.encode()) for k in more["lines"])
    assert all(
        chosen[k].leaf == index.leaves[chosen[k].leaf.leaf_id] and k == key(chosen[k])
        for k in more["lines"]
    )
    assert all(chosen[k].leaf.leaf_id not in index.issued for k in more["lines"])


@pytest.mark.parametrize(
    "fault",
    [
        "neighbour",
        "earlier",
        "page",
        "omission",
        "heading",
        "unranked",
        "size",
        "slots",
        "generation",
        "table",
    ],
)
def test_ungrouped_reading_cannot_silently_bridge_a_gap(fault):
    index, ranked, chosen, raw = ungrouped()
    middle = raw[2]
    if fault == "neighbour":
        index.prose_navigation("river")[middle.leaf_id] = (None, None)
    if fault == "omission":
        del index.leaves[middle.leaf_id]
    if fault == "unranked":
        ranked = tuple((n, p) for n, p in ranked if p.leaf.document_id == "bay")
    changes = {
        "page": dict(page_index=17),
        "heading": dict(heading_path=("Supplement",)),
        "generation": dict(generation_id="different"),
        "table": dict(modality="table_cell"),
    }
    if fault in changes:
        index.leaves[middle.leaf_id] = middle.model_copy(update=changes[fault])
    old = {key(replace(ranked[0][1], leaf=middle))} if fault == "earlier" else set()
    result = reading.window(
        index,
        ranked,
        chosen,
        "retention indicator transport",
        previous=old,
        slots=2 if fault == "slots" else 7,
        remaining=20 if fault == "size" else 1250,
        guard=lambda: None,
    )
    assert not result and len(chosen) == 2


def test_a_short_window_must_not_lose_a_negation_or_the_other_end_of_a_sentence():
    index, ranked, chosen, _raw = ungrouped()
    texts = (
        "We found no evidence that",
        "tracer retention increased",
        "during winter",
        "in either river.",
        "In contrast, transport elsewhere changed.",
    )
    new = [atom(70 + i, t, document_id="river", page_index=16) for i, t in enumerate(texts)]
    index.leaves.update({p.leaf_id: p for p in new})
    index.split_prose_companions = lambda row: tuple(
        p for p in new[:4] if row in new[:4] and abs(p.source_order - row.source_order) == 1
    )
    for slots in (3,):
        assert not reading.window(
            index,
            ranked,
            chosen,
            "tracer retention winter",
            previous=set(),
            slots=slots,
            remaining=1000,
            guard=lambda: None,
        )
    result = reading.window(
        index,
        ranked,
        chosen,
        "tracer retention winter",
        previous=set(),
        slots=4,
        remaining=1000,
        guard=lambda: None,
    )
    assert [chosen[k].leaf.text for k in result["lines"]] == list(texts[:4])


def test_running_out_of_assessment_space_removes_the_optional_group_before_trimming():
    from super_rag.retrieval.semantic_capabilities import _fit_assessment_sources

    base = {"long": "a" * 1300, "conclusion": "the outcome"}
    additions = {"e": "The extra", "f": "data add", "g": "context."}

    def render(sources, reduced):
        return "".join(sources.values()) + (
            "Only size-bounded excerpts were inspected." if reduced else ""
        )

    limit = len(render(base, False))
    stats = {}
    prompt, items = _fit_assessment_sources(
        render=render,
        sources=base | additions,
        query="outcome",
        limit=limit,
        protected=set(additions),
        representatives={"long"},
        statistics=stats,
        supplements=(tuple(additions),),
    )
    assert items == base and prompt == render(base, False)
    assert not stats["excerpts"] and set(stats["omitted_ids"]) == set(additions)


def test_item_budget_first_keeps_the_earlier_witness_and_removes_a_whole_extra():
    from super_rag.runtime.executor import _bounded_semantic_source_text

    leaves = tuple(
        Obj(source_leaf=Obj(evidence_id=k, document_id="one"), source_text="original " + k)
        for k in "ABXYCD"
    )
    for limit in (4, 5):
        retained, omitted = _bounded_semantic_source_text(
            leaves,
            maximum_evidence_items=limit,
            preferred_evidence_ids=("C", "X"),
            required_evidence_ids={"X": ("Y",), "Y": ("X",)},
            supplements=(("X", "Y"),),
        )
        assert set(retained) == set("ABCD") and omitted == 2


def test_writer_handoff_keeps_the_prior_text_when_an_optional_group_would_exclude_it():
    from super_rag.retrieval import semantic_answer_slice as semantic
    from super_rag.retrieval.contracts import text_digest

    def example(i, n):
        t = str(i) * n
        return semantic.SemanticAnswerSliceEvidence(
            evidence_alias=f"E{i}",
            document_id="doc",
            source_text=t,
            source_digest=text_digest(t),
            source_artifact_id=f"source-{i}",
            citation_label=f"[p. {i}]",
            retrieval_rank=4 - i,
        )

    base = (example(1, 1024),)
    additional = (example(2, 160), example(3, 240))

    def render(rows):
        text = "".join(p.source_text for p in rows)
        if len(text) > 1024:
            raise semantic.EvidenceInputSizeError(
                "answer_evidence_pack", len(text), 1024, len(rows)
            )
        return Obj(rendered_text=text, model_copy=lambda update: Obj(**update))

    p, retained = semantic._fit_answer_evidence(
        base + additional,
        render,
        limit=1024,
        question="What changed?",
        coverage=(),
        companions={"E2": ("E3",), "E3": ("E2",)},
        require_complete=False,
        supplements=(("source-2", "source-3"),),
    )
    assert retained == base and set(p.size_adjustment.omitted_aliases) == {"E2", "E3"}
    assert not p.size_adjustment.excerpts


def test_a_specific_phrase_outweighs_unrelated_matches_in_a_short_note():
    index, ranked, chosen, raw = ungrouped()
    more = []
    for i, text in enumerate(
        (
            "Access to the indicator series is free.",
            "Retention of the data",
            "is a condition of access.",
        )
    ):
        p = atom(80 + i, text, document_id="river", page_index=18)
        more.append(p)
        index.leaves[p.leaf_id] = p
    nav = index.prose_navigation("river")
    nav.update(
        {
            p.leaf_id: (more[i - 1].leaf_id if i else None, more[i + 1].leaf_id if i < 2 else None)
            for i, p in enumerate(more)
        }
    )
    result = reading.window(
        index,
        ranked,
        chosen,
        "What is the transport timing indicator in the data?",
        previous=set(),
        slots=8,
        remaining=2000,
        guard=lambda: None,
    )
    assert raw[-1] in [chosen[k].leaf for k in result["lines"]]


@pytest.mark.parametrize("mode", ["coherent", "inquiry"])
def test_later_inquiry_requires_a_draft_has_a_separate_reserve_and_cannot_repeat(mode):
    from tests.unit.test_super_rag_stepwise_revision import request

    s = request(mode)
    b = s.corrections
    assert b.take(s, "initial coverage", coverage=True)
    assert not b.take(s, "initial coverage", coverage=True)
    assert not b.take(s, "missing evidence", coverage=True)
    b.start(3)
    assert b.can_inquire(s) == (mode == "inquiry")
    assert b.take(s, "missing evidence", coverage=True) == (mode == "inquiry")
    assert not b.take(s, "missing evidence", coverage=True)
    assert not b.can_inquire(s)
    assert b.edits_left == 2
    assert not b.take(s, "initial coverage", coverage=True)


def test_inquiry_cannot_restart_when_an_edit_and_review_would_exceed_the_allowance():
    from tests.unit.test_super_rag_stepwise_revision import request

    for rounds in (1, 2):
        s = request("inquiry", admitted=rounds == 1)
        b = s.corrections
        b.start(rounds)
        assert not b.take(s, "missing evidence", coverage=True)
        assert not b.lookup


def test_focused_passages_can_complete_a_ranked_line_without_repeating_it():
    index, ranked, chosen, raw = ungrouped()
    anchor = replace(ranked[0][1], leaf=raw[2])
    chosen[key(anchor)] = anchor
    before = dict(chosen)
    result = reading.window(
        index,
        ((1, anchor),),
        chosen,
        "indicator of transport timing",
        previous=set(),
        slots=8,
        remaining=1800,
        guard=lambda: None,
        focused=True,
    )
    assert result and [chosen[k].leaf for k in result["lines"]] == raw
    assert len(chosen) == len(before) + 4 and all(chosen[k] is v for k, v in before.items())
    assert key(anchor) in result["lines"]


@pytest.mark.parametrize("promoted", [False, True])
def test_only_promoted_readings_stop_being_supplementary(promoted):
    from super_rag.runtime.executor import _bounded_semantic_source_text

    leaves = tuple(
        Obj(source_leaf=Obj(evidence_id=k, document_id="one"), source_text=k) for k in "ABXYCDEF"
    )
    retained, omitted = _bounded_semantic_source_text(
        leaves,
        maximum_evidence_items=5,
        required_evidence_ids={"X": ("Y",), "Y": ("X",)},
        supplements=(("D", "E"),) if promoted else (("X", "Y"), ("D", "E")),
        recovery_priority_ids=("A", "B", "X", "Y"),
        fresh_evidence_groups=(("C", "D", "E", "F"),),
    )
    assert set(retained) == set("ABXYC" if promoted else "ABCF")
    assert omitted == len(leaves) - len(retained)


def test_an_empty_focus_cannot_authorise_an_additional_unranked_paper():
    index, _ranked, chosen, _ = ungrouped()
    assert not reading.window(
        index,
        (),
        chosen,
        "transport timing indicator",
        previous=set(),
        slots=8,
        remaining=1800,
        guard=lambda: None,
        focused=True,
    )


@pytest.mark.parametrize(
    "limit,previous_count,extend_again", [(64, 63, False), (8, 5, False), (8, 4, True)]
)
def test_a_focused_run_never_displaces_its_earlier_anchor_or_other_reading(
    limit, previous_count, extend_again
):
    index, ranked, chosen, raw = ungrouped()
    anchor = replace(ranked[0][1], leaf=raw[2])
    chosen[key(anchor)] = anchor
    priority = (key(anchor), *(f"earlier-{i}" for i in range(previous_count - 1)))
    budget = Obj(
        reading_priority=priority, reading_limit=limit, focus_hits={key(anchor)}, supplements=()
    )
    revisit = Obj(
        first=Obj(seal="approved"),
        proposal=Obj(query="indicator of transport timing"),
        supplied=tuple((k, "text") for k in priority),
        require=lambda s: None,
    )
    state = Obj(
        question="broad question", direct_answer="inquiry", corrections=budget, revisit=revisit
    )
    links = {}
    result = reading.extend(
        index, ((1, anchor),), chosen, set(priority), state, links, lambda: None
    )
    assert bool(result["native"]) == extend_again
    assert (key(anchor) in links) == extend_again
    assert set(priority) <= set(budget.reading_priority)
    assert len(budget.reading_priority) <= limit
    assert sum(v.leaf in raw for v in chosen.values()) == (5 if extend_again else 1)
