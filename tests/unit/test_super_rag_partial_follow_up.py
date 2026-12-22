"""Prepare from released information, without running an extra model or search."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from super_rag.ragi.chat_sources import ChatSourceBinding
from super_rag.ragi.contracts import (
    AnswerShortfallView,
    ChatMessageView,
    ChatProjectScope,
    ChatSubmission,
    CitationView,
    SavedProjectVersion,
)
from super_rag.ragi.partial_follow_up import offer_for

HASH = "sha256:" + "1" * 64
TARGET = "Which gauges recorded both tides?"
LIMIT = "The observation window is unknown."
NOTICE = "This answer leaves the following request unresolved: " + TARGET
QUESTION = "How do the two estimates of daily tidal range compare?"
PROJECT = SavedProjectVersion(
    project_id="knowledge-body:" + "3" * 32,
    title="Estuary",
    version_id="knowledge-body-version:" + "5" * 32,
    manifest_digest=HASH,
    corpus_generation_id="gen-1",
)
SCOPE = ChatProjectScope(projects=(PROJECT,), explicit_selection=True)
BINDING = ChatSourceBinding(message_id="parent", request_identity=HASH, scope=SCOPE)
CITATION = CitationView(
    evidence_id="ref1",
    document_id="doc-1",
    document_name="Study",
    page_index=0,
    source_leaf_id="leaf-1",
    content_digest=HASH,
    excerpt="An inspected span.",
)
ISSUE = AnswerShortfallView(
    shortfall_id="shortfall:" + HASH,
    message=NOTICE,
    category="missing_evidence",
    origin_task="usefulness_review",
    validated_action="publish_partial",
    visibility="evidence",
    requirement_aliases=("R2",),
    recoverable=True,
    evidence_pack_digest=HASH,
    answer_contract_digest=HASH,
)


def partial(**updates):
    attributes = dict(
        message_id="parent",
        request_id="first",
        session_id="same",
        job=SimpleNamespace(state="completed", chat_outcome="partial_answer"),
        project_scope=SCOPE,
        question=QUESTION,
        evidence_ids=("ref1",),
        answer_text="The first estimate used a single tide [1].",
        citations=(CITATION,),
        processing_notes=("Internal processing detail",),
        evidence_limitations=(LIMIT, NOTICE),
        answer_shortfalls=(ISSUE,),
        answer_contract_digest=HASH,
    )
    return ChatMessageView.model_construct(**(attributes | updates))


def test_the_offer_is_an_editable_question_bound_to_the_exact_public_answer():
    item = partial()
    offer = offer_for(item, BINDING)
    assert offer is not None
    assert LIMIT in offer.purpose and "?" not in offer.purpose
    assert TARGET in offer.question and QUESTION in offer.question
    assert "Internal processing" not in offer.model_dump_json()
    assert offer.reference.message_id == item.message_id
    assert offer == offer_for(item, BINDING)
    for other in (
        partial(answer_text="A different result."),
        partial(question="Why?"),
        partial(guidance_fingerprint=HASH),
        partial(request_id="other"),
        partial(citations=(CITATION.model_copy(update={"page_index": 7}),)),
        partial(session_id="other"),
    ):
        assert offer_for(other, BINDING).reference != offer.reference
    assert (
        offer_for(
            item, BINDING.model_copy(update={"request_identity": "sha256:" + "2" * 64})
        ).reference
        != offer.reference
    )


@pytest.mark.parametrize(
    "change",
    [
        {"recoverable": False},
        {"visibility": "processing"},
        {"validated_action": "omit_unit"},
        {"category": "review_incomplete"},
        {"message": "A hidden suggestion."},
        {"answer_contract_digest": "sha256:" + "4" * 64},
    ],
)
def test_the_offer_uses_a_current_recoverable_published_gap_only(change):
    issue = ISSUE.model_copy(update=change)
    assert offer_for(partial(answer_shortfalls=(issue,)), BINDING) is None


@pytest.mark.parametrize(
    "change",
    [
        {"answer_text": None},
        {"active_body_context": False},
        {"request_id": None},
        {"citations": ()},
        {"evidence_limitations": ()},
        {"answer_shortfalls": ()},
        {
            "project_scope": SCOPE.model_copy(
                update={"projects": (PROJECT.model_copy(update={"title": "Changed"}),)}
            )
        },
        {"citations": (SimpleNamespace(current=False),)},
        {"job": SimpleNamespace(state="completed", chat_outcome="completed")},
        {"job": SimpleNamespace(state="failed", chat_outcome="partial_answer")},
        {"question": "a" * 20_000},
    ],
)
def test_only_eligible_partials_can_start_a_focused_question(change):
    assert offer_for(partial(**change), BINDING) is None


def test_no_mixing_with_research_or_expansion():
    assert offer_for(partial(), None) is None
    for update in ({"message_id": "someone else"}, {"direct_policy_digest": HASH}):
        assert offer_for(partial(), BINDING.model_copy(update=update)) is None
    ref = offer_for(partial(), BINDING).reference
    with pytest.raises(ValidationError):
        ChatSubmission(question=TARGET, follow_up_to=ref, expand_from_message_id="parent")
    assert ChatSubmission(question=TARGET, follow_up_to=ref).follow_up_to == ref
    assert "follow_up_to" not in ChatSubmission(question=QUESTION).model_dump()


def test_limitations_can_provide_a_focus_when_they_are_the_reviewed_gap():
    literal = "It is unclear what <em>monitoring</em> covered."
    issue = ISSUE.model_copy(update={"message": literal})
    answer = partial(answer_shortfalls=(issue,), evidence_limitations=(literal,))
    offer = offer_for(answer, BINDING)
    assert literal in offer.purpose and literal in offer.question
    assert "?" not in offer.purpose


def test_no_repeated_suggestions_on_the_follow_up_itself():
    ref = offer_for(partial(), BINDING).reference
    assert offer_for(partial(follow_up_to=ref), BINDING) is None


def test_reviewed_context_remains_current_when_a_shorter_excerpt_is_unavailable():
    context = SimpleNamespace(
        **(
            CITATION.model_dump()
            | {"passage_unavailable": True, "reviewed_context": "An inspected span."}
        )
    )
    assert offer_for(partial(citations=(context,)), BINDING) is not None
    context.current = False
    assert offer_for(partial(citations=(context,)), BINDING) is None
    context.current = True
    context.reviewed_context = None
    assert offer_for(partial(citations=(context,)), BINDING) is None


def test_conversational_question_uses_the_standalone_resolution_but_binds_both():
    message = partial(question="And on the second day?", resolved_question=QUESTION)
    offer = offer_for(message, BINDING)
    assert offer.question.startswith(QUESTION)
    assert (
        offer_for(partial(question="When?", resolved_question=QUESTION), BINDING).reference
        != offer.reference
    )


def test_the_explanation_must_not_be_about_a_different_gap():
    other = ISSUE.model_copy(update={"message": LIMIT, "requirement_aliases": ("R1",)})
    offer = offer_for(partial(answer_shortfalls=(other, ISSUE)), BINDING)
    assert TARGET in offer.question and LIMIT not in offer.purpose


def test_purpose_explains_a_public_timing_gap_without_repeating_a_heading():
    notice = "This answer leaves the following request unresolved: When did the second tide turn?"
    item = partial(
        evidence_limitations=(notice,),
        answer_shortfalls=(ISSUE.model_copy(update={"message": notice}),),
    )
    offer = offer_for(item, BINDING)
    assert "timing" in offer.purpose and "?" not in offer.purpose
    assert "When did the second tide turn?" in offer.question
