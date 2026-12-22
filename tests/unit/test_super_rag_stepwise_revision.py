"""Correction budgets are owned by the application, including parallel evidence reads."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from super_rag.retrieval.direct_scientific_answers import modes, writer
from super_rag.retrieval.direct_scientific_answers.revision import Corrections
from super_rag.retrieval.semantic_answer_slice import SemanticAnswerRejectedError
from super_rag.runtime.profiles import ChatStudyOptions
from super_rag.semantic.contracts import SemanticTaskKind as Task


def request(method="stepwise", *, admitted=True):
    scope = ("request", "scope", method)
    state = Corrections(scope, per_step=True)
    runtime = SimpleNamespace(
        optional_work_decision=lambda *_a, **_kw: SimpleNamespace(
            admitted=admitted, reason="too little time for another review"
        )
    )
    return SimpleNamespace(
        scope=lambda: scope,
        runtime=runtime,
        guard=lambda: None,
        corrections=state,
        direct_answer=method,
    )


def test_only_explicitly_registered_study_versions_get_the_new_policy():
    assert ChatStudyOptions().model_dump() == {}
    assert modes.STEPWISE.isdisjoint({"off", "revise", "revise_claims"})
    for old, new in (("revise", "stepwise"), ("revise_claims", "stepwise_claims")):
        with pytest.raises(ValueError):
            ChatStudyOptions(direct_answer=new)
        opt = ChatStudyOptions(answer_verification=True, direct_answer=new)
        assert opt.study_digest() != writer.contract_digest(old, ())
        assert writer.instructions(new, writer.WRITE) == writer.instructions(old, writer.WRITE)
        assert (new in modes.MAPPED) == (old in modes.MAPPED)


@pytest.mark.parametrize("method", ["stepwise", "stepwise_claims"])
def test_previous_steps_never_spend_an_edit_or_display_repair(method):
    s = request(method)
    b = s.corrections
    assert b.take(s, "question interpretation", task=Task.question_plan)
    assert b.take(s, "question anchor", task=Task.question_plan)
    assert not b.take(s, "question interpretation", task=Task.question_plan)
    assert b.take(s, "initial coverage", coverage=True)
    assert not b.take(s, "missing evidence", coverage=True)
    if method == "stepwise_claims":
        for _ in range(2):
            assert b.take(s, "claim closure", task=Task.claim_extraction)
            assert b.take(s, "draft closure")
        assert not b.take(s, "draft closure")
    b.start(3)
    assert b.edits_left == 2
    assert b.take(s, "edit") and b.take(s, "edit")
    assert b.edits_left == 0 and not b.take(s, "edit")
    assert b.take(s, "restore display")
    assert not b.take(s, "edit")
    assert not b.take(s, "restore display")
    assert b.spent == (10 if method == "stepwise_claims" else 6)
    with pytest.raises(SemanticAnswerRejectedError):
        b.start(3)


@pytest.mark.parametrize("rounds", [1, 2, 3])
def test_tighter_stage_limit_still_applies(rounds):
    s = request()
    b = s.corrections
    assert b.take(s, "question interpretation", task=Task.question_plan)
    b.start(rounds)
    for _ in range(rounds - 1):
        assert b.take(s, "edit")
    assert not b.take(s, "edit")
    assert b.edits_left == 0
    assert b.take(s, "restore display")


def test_independent_assessments_do_not_steal_or_refill_each_others_allowance(monkeypatch):
    from super_rag.retrieval.associative_evidence import session

    events = []
    monkeypatch.setattr(session, "observe", lambda event, row: events.append((event, row)))
    s = request()
    b = s.corrections
    first, later = object(), object()

    def attempt(token):
        return b.take(s, "evidence assessment", task=Task.evidence_assessment, visit=token)

    with ThreadPoolExecutor(max_workers=4) as pool:
        answers = list(pool.map(attempt, [first, later] * 8))
    assert sum(answers[::2]) == sum(answers[1::2]) == 2
    assert not attempt(first) and not attempt(later)
    assert b.spent == 4
    charged = [row for event, row in events if event == "revision_attempt"]
    assert sorted((r["visit"], r["attempt"]) for r in charged) == [(1, 1), (1, 2), (2, 1), (2, 2)]
    assert [r["total"] for r in charged] == [1, 2, 3, 4]
    assert all(row["reason"] == "step limit" for event, row in events if event == "revision_stop")


def test_a_new_label_or_an_arbitrary_token_cannot_reopen_an_edit():
    s = request()
    b = s.corrections
    b.start(3)
    assert b.take(s, "edit")
    assert b.take(s, "edit")
    with pytest.raises(ValueError):
        b.take(s, "another edit")
    with pytest.raises(ValueError):
        b.take(s, "edit", visit=object())
    with pytest.raises(ValueError):
        b.take(s, "edit", task=Task.evidence_assessment)
    assert not b.take(s, "edit")
    assert b.spent == 2


def test_reserve_refusal_does_not_charge_the_loop_and_reports_its_cause(monkeypatch):
    from super_rag.retrieval.associative_evidence import session

    events = []
    monkeypatch.setattr(session, "observe", lambda event, row: events.append((event, row)))
    s = request(admitted=False)
    b = s.corrections
    b.start(3)
    assert not b.take(s, "edit")
    assert b.edits_left == 2 and b.spent == 0
    event, row = events[-1]
    assert event == "revision_stop" and row["reason"] == "too little time for another review"
    assert row["loop"] == "editing" and row["spent"] == 0
    s.scope = lambda: ("other question",)
    with pytest.raises(ValueError, match="different question"):
        b.take(s, "edit")


@pytest.mark.parametrize(
    "fresh,slots,new_visit,available",
    [(True, 1, 2, 1), (True, 2, 2, 2), (False, 2, 1, 1), (False, 1, 1, 1)],
)
def test_only_fresh_evidence_resets_a_visit_and_never_the_profile(
    monkeypatch, fresh, slots, new_visit, available
):
    from super_rag.retrieval.associative_evidence import session

    rows = []
    monkeypatch.setattr(session, "observe", lambda event, row: rows.append((event, row)))
    s = request()
    b = s.corrections
    # An invented capacity, independent of the current live profile.
    b.start(1 + 1 + slots)
    assert b.take(s, "edit")
    assert b.take(s, "missing evidence", coverage=True)
    b.outstanding = "prior"
    with pytest.raises(ValueError):
        b.finish_lookup("wrong", fresh=True, rounds=slots)
    assert not b.take(s, "edit")
    b.finish_lookup("prior", fresh=fresh, rounds=slots)
    assert b.edits_left == available
    for _ in range(available):
        assert b.take(s, "edit")
    assert not b.take(s, "edit")
    last = rows[-1][1]
    assert last["visit"] == new_visit and last["spent"] == (available if fresh else 2)
    assert last["reason"] == ("composition limit" if fresh and slots == 1 else "step limit")
    assert not b.take(s, "missing evidence", coverage=True)
    with pytest.raises(ValueError):
        b.finish_lookup("prior", fresh=True, rounds=slots)


def test_a_larger_returned_budget_cannot_give_back_spent_compositions():
    s = request()
    b = s.corrections
    b.start(3)
    assert b.take(s, "edit")
    assert b.take(s, "missing evidence", coverage=True)
    b.outstanding = "review"
    b.finish_lookup("review", fresh=True, rounds=3)
    assert b.edits_left == 1 and b.take(s, "edit") and not b.take(s, "edit")


def test_reordering_or_shortening_a_source_does_not_buy_more_edits():
    from super_rag.retrieval.direct_scientific_answers.exploration import newly_read

    def row(key, text, alias):
        return SimpleNamespace(source_artifact_id=key, source_text=text, evidence_alias=alias)

    seen = (("A", "Rain began in June."), ("B", "The site was warm."))
    moved = (row("B", "site was warm", "E1"), row("A", "Rain began in June.", "E2"))
    assert newly_read(seen, moved) == []
    extended = (
        row("A", "Rain began in June. It lasted until July.", "E3"),
        row("C", "Extra.", "E4"),
    )
    assert newly_read(seen, moved + extended) == ["E3", "E4"]
