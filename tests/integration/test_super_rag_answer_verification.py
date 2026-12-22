"""Exercise the experimental reviewer through existing Chat, with invented text only."""

import json

import pytest

from super_rag.ragi.contracts import JobKind
from super_rag.runtime.profiles import ChatStudyOptions
from super_rag.semantic.providers import SemanticProviderResponse, SemanticProviderUsage
from tests.integration.test_super_rag_associative_evidence_history import (
    ENTRY,
    no_memory,
    submit,
)
from tests.integration.test_super_rag_associative_evidence_history import (
    chat as chat,
)
from tests.integration.test_super_rag_associative_evidence_history import (
    playback as playback,
)
from tests.integration.test_super_rag_associative_evidence_history import (
    tmp_path as tmp_path,
)


def decision():
    return dict(
        units=[
            dict(
                index=0,
                claims=["C1"],
                support="supported",
                reason="The one entry is cited.",
                correction=None,
                credits=[],
                arithmetic="none",
            )
        ],
        notes=[],
        resolutions=[],
        outcome="complete",
        explanation="The answer names the requested entry.",
        improvement=None,
        gap_units=[],
        leads=[],
        omission_note=None,
        preferred=None,
    )


@pytest.fixture
def verify(chat, playback):
    received = []
    state = dict(received=received, reply=decision)

    def review(provider, binding, prompt, **kw):
        assert binding.task_kind.value == "factual-review"
        assert kw["output_schema"]["title"] == "EvidenceReview"
        received.append(prompt)
        return SemanticProviderResponse(
            output_json=json.dumps(state["reply"]()),
            usage=SemanticProviderUsage(input_tokens=450, output_tokens=80),
        )

    playback["verify"] = review
    chat.runtime.chat_study_options = ChatStudyOptions(answer_verification=True)
    return state


def run(chat, label="verification", *, working=False):
    if working:
        from tests.integration.test_super_rag_single_chat import PRODUCTION, QUESTION

        session = chat.client.post("/api/v1/chat/sessions").json()["session_id"]
        response = chat.client.post(
            f"/api/v1/chat/sessions/{session}/messages",
            json=dict(
                question=QUESTION,
                effort="standard",
                working_topic_id=chat.project.project_id,
                evidence_lane_profile_id=PRODUCTION.profile_id,
            ),
            headers={"Idempotency-Key": label},
        )
    else:
        response = submit(chat, label)
    assert response.status_code == 202, response.text
    mid = response.json()["message_id"]
    chat.runtime.process_one(JobKind.chat)
    return chat.client.get(f"/api/v1/chat/messages/{mid}").json()


@pytest.mark.parametrize("where", ["W", "S"])
@pytest.mark.parametrize("mode", ["off", "search"])
def test_review_is_independent_approved_and_never_reused(chat, playback, verify, where, mode):
    chat.runtime.chat_study_options = ChatStudyOptions(
        associative_mode=mode, answer_verification=True
    )
    message = chat(where)["message"]
    assert message["answer_text"].startswith(ENTRY)
    assert ("read" in dict(playback["calls"])) == (mode == "search")
    assert len(verify["received"]) == 2
    assert verify["received"][0] != verify["received"][1]
    for prompt in verify["received"]:
        assert "What is the synthetic source entry?" in prompt and ENTRY in prompt
        assert "Invented hypothesis" not in prompt and "The one entry is cited." not in prompt
        assert "C1" in prompt and "Reference:" in prompt
    assert chat.runtime.database.associative_evidence_messages((message["message_id"],)) == {
        message["message_id"]
    }
    no_memory(chat, message)
    chat.runtime.chat_study_options = ChatStudyOptions()
    later = submit(chat, "later", session=message["session_id"])
    assert later.status_code == 202
    context = chat.runtime.database.get_conversation_context_binding(later.json()["message_id"])
    assert message["message_id"] not in context.predecessor_message_ids


@pytest.mark.parametrize("error", ["unsupported", "malformed", "changed", "challenge"])
def test_failure_is_never_a_release(chat, verify, error):
    def result():
        value = decision()
        if error == "malformed":
            value["units"][0]["claims"] = ["C9"]
        elif error == "changed":
            chat.runtime.chat_study_options = ChatStudyOptions()
        elif error == "unsupported" or len(verify["received"]) > 1:
            value["units"][0].update(support="unsupported", correction="Remove the claim.")
            value.update(outcome="unsafe", explanation="The entry is about a different subject.")
        return value

    verify["reply"] = result
    message = run(chat)
    assert verify["received"]
    assert len(verify["received"]) >= (2 if error == "challenge" else 1)
    assert not message["answer_text"] and not message["answer_presentation"]
    assert "Remove the claim." not in str(message.get("user_message"))
    no_memory(chat, message)


@pytest.mark.parametrize(
    "change", ["words", "limitation", "receipt", "reading", "material", "expired"]
)
def test_changing_a_reviewed_candidate_cannot_generate_a_release(chat, verify, monkeypatch, change):
    from super_rag.retrieval.answer_verification.process import Verification

    issue = Verification.release
    seen = []

    def altered(self, draft, checked):
        seen.append(change)
        if change == "words":
            draft = draft.model_copy(
                update={
                    "units": (draft.units[0].model_copy(update={"text": "A different answer."}),)
                }
            )
        if change == "limitation":
            draft = draft.model_copy(update={"limitations": ("All affected records were lost.",)})
        if change == "receipt":
            self.invocations[-1] = self.invocations[-2]
        if change == "reading":
            from dataclasses import replace

            checked = replace(checked, readings=(checked.readings[0],) * 2)
        if change == "material":
            alias, current = next(iter(self.evidence.items()))
            self.evidence[alias] = current.model_copy(update={"source_text": "Other."})
        if change == "expired":
            self.session.runtime._started -= 5000
        return issue(self, draft, checked)

    monkeypatch.setattr(Verification, "release", altered)
    message = run(chat)
    assert seen == [change]
    assert not message["answer_text"] and not message["answer_presentation"]
    no_memory(chat, message)


def test_projection_must_match_the_approved_utterance(chat, verify, monkeypatch):
    from super_rag.ragi import saved_project_search as search
    from super_rag.retrieval.contracts import text_digest

    original = search.run_citation_bindings
    projected = []

    def changed(result):
        (unit,) = original(result)
        different = "Substituted words."
        projected.append(unit)
        return (
            unit.model_copy(update={"unit_text": different, "unit_digest": text_digest(different)}),
        )

    monkeypatch.setattr(search, "run_citation_bindings", changed)
    message = run(chat)
    assert len(projected) == 1
    assert not message["answer_text"] and not message["answer_presentation"]
    no_memory(chat, message)


def test_substituted_response_cannot_keep_a_different_reviews_receipt(chat, verify, monkeypatch):
    from super_rag.semantic.runtime import SemanticRuntime

    invoke = SemanticRuntime.invoke
    reviews = []

    def reject_second():
        proposal = decision()
        if reviews:
            proposal.update(outcome="unsafe", explanation="The evidence contradicts it.")
        return proposal

    def mix_up(runtime, invocation):
        result = invoke(runtime, invocation)
        if not invocation.verification_review:
            return result
        reviews.append(result)
        if len(reviews) == 1:
            return result
        return result.model_copy(
            update={
                key: getattr(reviews[0], key)
                for key in ("output_digest", "raw_output_json", "proposal")
            }
        )

    verify["reply"] = reject_second
    monkeypatch.setattr(SemanticRuntime, "invoke", mix_up)
    message = run(chat)
    assert len(reviews) == 2 and reviews[-1].proposal.outcome == "unsafe"
    assert not message["answer_text"] and not message["answer_presentation"]
    no_memory(chat, message)


def reading(verify, *, rejected=(), status="removed", partial=False, improve=None):
    data = json.loads(
        verify["received"][-1].split("UNTRUSTED DATA\n")[1].split("\nOriginal passages")[0]
    )
    value = decision()
    units = []
    for u in data["units"]:
        i = u["index"]
        row = dict(value["units"][0], index=i, claims=u["claims"])
        if i in rejected:
            row.update(
                support="unsupported",
                reason="The time is not given.",
                correction="Do not assert the date of registration.",
            )
        units.append(row)
    value.update(
        units=units,
        notes=[
            dict(
                index=int(n),
                status="gap" if partial else "scope",
                reason="The date is not established.",
            )
            for n in data["notes"]
        ],
        outcome="unsafe"
        if rejected or status == "open"
        else ("partial" if partial else "complete"),
        resolutions=[
            dict(
                index=int(n),
                status=status,
                units=[] if status == "removed" else [0],
                notes=[],
                reason="Checked the date.",
            )
            for n in data["concerns"]
        ],
        improvement=improve,
        preferred="current" if data.get("alternative") else None,
    )
    return value, data


@pytest.mark.parametrize("mode", ["off", "search"])
def test_writer_can_rephrase_a_condition_and_both_readers_reconsider_it(
    chat, playback, verify, mode
):
    chat.runtime.chat_study_options = ChatStudyOptions(
        answer_verification=True, associative_mode=mode
    )
    prompts = []

    def write(value, prompt):
        prompts.append(prompt)
        value["units"][0]["text"] = ENTRY + (
            " was entered yesterday." if len(prompts) == 1 else " is named, with no time specified."
        )
        return value

    def read():
        first = len(prompts) == 1
        value, data = reading(verify, rejected=(0,) if first else (), status="addressed")
        if not first:
            assert "yesterday" in str(data["concerns"])
            assert "Do not assert" in str(data["concerns"])
        return value

    playback["revise"] = write
    verify["reply"] = read
    message = run(chat)
    assert len(prompts) == 2 and "Do not assert" in prompts[1] and "yesterday" in prompts[1]
    assert len(verify["received"]) == 4
    assert "with no time specified" in message["answer_text"]
    assert "Do not assert" not in message["answer_text"]
    no_memory(chat, message)


@pytest.mark.parametrize("working", [False, True])
@pytest.mark.parametrize("dependent", [False, True])
def test_nine_surviving_units_are_rechecked_together_before_any_recovery(
    chat, playback, verify, dependent, working
):
    prompts = []

    def write(value, prompt):
        prompts.append(prompt)
        value["units"] = [
            dict(value["units"][0], text=ENTRY + " " + tag + ".")
            for tag in (
                "Alpha",
                "Beta",
                "Gamma",
                "Delta",
                "Epsilon",
                "Zeta",
                "Eta",
                "Theta",
                "Iota",
                "yesterday",
            )
        ]
        if dependent:
            value["units"][0]["text"] = (
                ENTRY + " is eligible only with the registration date below."
            )
        return value

    def read():
        n = len(verify["received"])
        value, data = reading(verify, rejected=(9,) if n <= 2 else (), partial=n > 2)
        if n <= 2:
            value.update(omission_note="The registration date remains unverified.")
        if n > 2:
            assert (
                len(data["units"]) == 9
                and data["concerns"]
                and data["notes"] == {"0": "The registration date remains unverified."}
            )
            assert ("eligible only" in data["units"][0]["text"]) == dependent
            if dependent and n == 4:
                value.update(
                    outcome="unsafe",
                    explanation="The first assertion depends on the removed condition.",
                )
        return value

    playback["revise"] = write
    verify["reply"] = read
    message = run(chat, working=working)
    assert len(prompts) == 2 and len(verify["received"]) == 4
    if dependent:
        assert not message["answer_text"] and not message["answer_presentation"]
    else:
        assert (
            message["answer_text"].count(ENTRY) == 9 and "yesterday" not in message["answer_text"]
        )
        assert message["job"]["chat_outcome"] == "partial_answer"
    no_memory(chat, message)


@pytest.mark.parametrize(
    "condition",
    [
        "worse",
        "objection",
        "permission",
        "expired",
        "cancelled",
        "malformed",
        "unseen_amount",
        "transport",
        "old_schema",
    ],
)
def test_later_deterioration_requires_fresh_review_of_the_original(
    chat, playback, verify, condition, monkeypatch
):
    from super_rag.retrieval.answer_verification.process import Verification

    seen = []
    old = Verification.check

    def check(self, draft, serial, concerns=()):
        seen.append(serial)
        if len(seen) > 1:
            if condition == "expired":
                self.session.runtime._started -= 5000
            if condition == "cancelled":
                self.session.cancellation.set()
        return old(self, draft, serial, concerns)

    monkeypatch.setattr(Verification, "check", check)
    prompts = []

    def write(value, prompt):
        prompts.append(prompt)
        if len(prompts) == 1:
            value["limitations"] = ["The entry gives no date."]
        else:
            if condition == "permission":
                chat.runtime.chat_study_options = ChatStudyOptions()
            value["units"][0]["text"] = ENTRY + (
                " was registered in 1873."
                if condition == "unseen_amount"
                else " was registered yesterday."
            )
        return value

    outcomes = []

    def read():
        n = len(verify["received"])
        drafts = len(prompts)
        rejected = (
            ()
            if drafts == 1
            or "was registered"
            not in verify["received"][-1].split("UNTRUSTED DATA\n")[1].split('"notes"')[0]
            else (0,)
        )
        value, data = reading(
            verify,
            rejected=rejected,
            partial=not rejected,
            improve="Check whether the supplied record also gives the date."
            if drafts == 1
            else None,
            status="open"
            if condition == "objection" and drafts > 1 and not rejected
            else "removed",
        )
        outcomes.append((n, drafts, data))
        if condition == "transport" and drafts > 1:
            raise TimeoutError("No confirmed response.")
        if condition == "old_schema" and drafts > 1:
            del value["gap_units"]
        if condition == "malformed" and drafts > 1:
            value["units"][0]["claims"] = ["C99"]
        return value

    playback["revise"] = write
    verify["reply"] = read
    message = run(chat)
    assert 2 <= len(prompts) <= 3
    if condition in {"worse", "unseen_amount"}:
        assert (
            message["answer_text"].startswith(ENTRY) and "yesterday" not in message["answer_text"]
        )
        assert message["job"]["chat_outcome"] == "partial_answer"
        assert outcomes[-1][2]["notes"] and len(outcomes) >= 4
        if condition == "worse":
            assert outcomes[-1][2]["concerns"]
    else:
        assert not message["answer_text"] and not message["answer_presentation"]
    no_memory(chat, message)


@pytest.mark.parametrize("exists", [True, False])
def test_reviewer_can_point_to_original_text_but_cannot_write_a_new_fact(
    chat, playback, verify, exists
):
    prompts = []

    def write(value, prompt):
        prompts.append(prompt)
        unit = value["units"][0]
        if len(prompts) == 1:
            unit["text"] = ENTRY + " was registered yesterday."
        elif exists:
            unit.update(text="The label is Reference.", claim_aliases=["C2"])
        return value

    def read():
        first = len(prompts) == 1
        value, data = reading(verify, rejected=(0,) if first else ())
        if first:
            value.update(
                leads=[
                    dict(
                        unit=0,
                        evidence=data["bindings"]["C1"]["sources"][0],
                        quote="Reference:" if exists else "Fake label:",
                    )
                ]
            )
        return value

    playback["revise"] = write
    verify["reply"] = read
    message = run(chat)
    assert len(prompts) == 2
    assert ('"claim_alias":"C2"' in prompts[1]) == exists
    assert "Fake label" not in prompts[1]
    assert message["answer_text"].startswith("The label" if exists else ENTRY)
    assert len(verify["received"]) == 4
    no_memory(chat, message)


@pytest.mark.parametrize("change", ["claims", "proposal", "receipt", "input"])
def test_substituted_writer_response_cannot_reach_review(
    chat, verify, playback, monkeypatch, change
):
    from super_rag.semantic.runtime import SemanticRuntime

    old = SemanticRuntime.invoke
    turns = []

    def invoke(self, task):
        result = old(self, task)
        if task.task_kind.value == "claim-extraction" and change == "claims":
            turns.append("claims")
            return result.model_copy(update={"invocation_digest": "sha256:" + "0" * 64})
        if task.task_kind.value != "answer-draft":
            return result
        turns.append("draft")
        if len(turns) != 2:
            return result
        if change == "proposal":
            result = result.model_copy(
                update={
                    "proposal": result.proposal.model_copy(
                        update={"limitations": ("The red record is missing.",)}
                    )
                }
            )
        elif change == "receipt":
            result = result.model_copy(update={"invocation_digest": "sha256:" + "0" * 64})
        elif change == "input":
            result = result.model_copy(update={"input_digest": "sha256:" + "0" * 64})
        return result

    monkeypatch.setattr(SemanticRuntime, "invoke", invoke)

    def write(value, prompt):
        if len(turns) == 0:
            value["units"][0]["text"] = ENTRY + " registered yesterday."
        return value

    playback["revise"] = write
    verify["reply"] = lambda: reading(verify, rejected=(0,) if len(turns) == 1 else ())[0]
    message = run(chat)
    assert turns == (["claims"] if change == "claims" else ["draft", "draft"])
    assert len(verify["received"]) == (0 if change == "claims" else 2)
    assert not message["answer_text"] and not message["answer_presentation"]
    no_memory(chat, message)


def test_removing_an_unasked_for_detail_does_not_imply_a_gap(chat, verify, playback):
    def write(value, prompt):
        value["units"].append(dict(value["units"][0], text="It was entered yesterday."))
        return value

    playback["revise"] = write
    verify["reply"] = lambda: reading(
        verify, rejected=(1,) if len(verify["received"]) <= 2 else ()
    )[0]
    message = run(chat)
    assert len(verify["received"]) == 4
    assert message["job"]["chat_outcome"] == "completed"
    assert message["answer_text"].startswith(ENTRY) and not message["evidence_limitations"]
    no_memory(chat, message)


@pytest.mark.parametrize("better", ["alternative", "current"])
def test_a_supported_but_poorer_revision_does_not_win_by_recency(chat, playback, verify, better):
    prompts = []

    def write(value, prompt):
        prompts.append(prompt)
        value["limitations"] = ["The date is not established."]
        if len(prompts) == 1:
            value["units"][0]["text"] = ENTRY + " is the reference."
        elif better == "alternative":
            value["units"][0]["text"] = "There is a source."
        else:
            value["units"][0]["text"] = "The original reference names " + ENTRY + "."
        return value

    def read():
        n = len(verify["received"])
        value, data = reading(
            verify, partial=True, improve="Check the original record." if n <= 2 else None
        )
        if n in (3, 4):
            assert data["alternative"] and ENTRY in str(data["alternative"])
            value.update(preferred=better)
        else:
            assert data.get("alternative") is None
        return value

    playback["revise"] = write
    verify["reply"] = read
    message = run(chat)
    assert len(prompts) == 2 and len(verify["received"]) == (6 if better == "alternative" else 4)
    assert message["answer_text"].startswith(
        ENTRY if better == "alternative" else "The original reference"
    )
    no_memory(chat, message)


def test_identical_source_closure_failure_stops_early(chat, playback, verify):
    prompts = []

    def write(value, prompt):
        prompts.append(prompt)
        value["units"][0].update(claim_aliases=["C27"])
        return value

    playback["revise"] = write
    message = run(chat)
    assert len(prompts) == 2 and not verify["received"]
    assert not message["answer_text"]
    no_memory(chat, message)
