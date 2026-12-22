"""Prepare one optional question from an already published evidence limitation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from super_rag.ragi.contracts import FollowUpOffer, FollowUpReference, JobState
from super_rag.retrieval.contracts import TerminalOutcomeKind, canonical_digest

if TYPE_CHECKING:
    from super_rag.ragi.chat_sources import ChatSourceBinding
    from super_rag.ragi.contracts import ChatMessageView

# These are the two literal public wrappers added by the checkpoint writer.
# The evidence review, not a text classifier, decides whether the gap is recoverable.
_WRAPPERS = (
    "This answer leaves the following request unresolved: ",
    "The available sources did not establish enough to answer: ",
)
_PURPOSE = {
    "missing_evidence": "A closer look could reveal a passage that settles the remaining point or puts a clearer limit on what we can conclude.",
    "retrieval_gap": "A focused search could locate evidence that was missing from the first answer.",
    "conflicting_evidence": "Comparing the sources directly could clarify why their conclusions differ.",
    "supported_but_omitted": "A further check could fill in a part of the question that the answer left open.",
    "supported_but_underexplained": "Revisiting the original passages could explain a point the answer only touched on.",
}


def _focus(message: ChatMessageView) -> tuple[str, str, str] | None:
    published = tuple(" ".join(x.split()) for x in message.evidence_limitations)
    candidates = [
        s
        for s in message.answer_shortfalls
        if s.visibility == "evidence"
        and s.validated_action == "publish_partial"
        and s.recoverable
        and s.category in _PURPOSE
        and s.message in published
        and (
            not message.answer_contract_digest
            or s.answer_contract_digest == message.answer_contract_digest
        )
    ]
    if not candidates:
        return None
    # Prefer a specific unanswered requirement over a general limitation.
    issue = next((s for s in candidates if s.message.startswith(_WRAPPERS)), candidates[0])
    focus = issue.message
    prose = focus
    for wrapper in _WRAPPERS:
        if focus.startswith(wrapper):
            focus = focus.removeprefix(wrapper).strip().replace("?; ", "?\n")
            # The checkpoint appends the unresolved request to the public
            # limitations. Keep its question in the editor, not as a heading.
            i = published.index(issue.message)
            prose = published[i - 1] if i else ""
            break
    if (
        not focus
        or focus
        == "The admitted sources did not fully establish every requested part of the answer."
    ):
        return None
    purpose = _PURPOSE[issue.category]
    if issue.category == "missing_evidence" and focus.casefold().startswith("when "):
        purpose = "A follow-up could check how precisely the sources establish the timing and whether they agree."
    if (
        prose
        and len(prose) <= 500
        and "?" not in prose
        and prose not in {message.question, message.resolved_question}
        and not prose.startswith(_WRAPPERS)
        and prose not in message.processing_notes
        and not any(
            s.message == prose
            and (
                s not in candidates
                or (
                    s != issue
                    and not set(s.requirement_aliases).intersection(issue.requirement_aliases)
                )
            )
            for s in message.answer_shortfalls
        )
    ):
        purpose = (
            f"{prose.rstrip('.')}. A follow-up could check whether another passage resolves this."
        )
    return issue.shortfall_id, purpose, focus


def offer_for(message: ChatMessageView, binding: ChatSourceBinding | None) -> FollowUpOffer | None:
    """No search, generation, private assessment or working-checkpoint access."""
    if (
        not message.active_body_context
        or message.job.state != JobState.completed
        or message.job.chat_outcome != TerminalOutcomeKind.partial_answer
        or not message.request_id
        or not message.answer_text
        or message.follow_up_to is not None
        or not binding
        or binding.message_id != message.message_id
        or binding.direct_policy_digest is not None
        or (message.project_scope is not None and binding.scope != message.project_scope)
        or not message.citations
        or any(
            not c.current or (c.passage_unavailable and not c.reviewed_context)
            for c in message.citations
        )
        or {c.evidence_id for c in message.citations} != set(message.evidence_ids)
    ):
        return None
    selected = _focus(message)
    if selected is None:
        return None
    key, purpose, focus = selected
    question = (
        f"{message.resolved_question or message.question}\n\nPlease focus on this remaining point.\n{focus}\n\n"
        "Check the original sources and cite the relevant passages. "
        "Explain what the evidence establishes and what remains uncertain."
    )
    if len(question) > 20_000:
        return None
    identity = canonical_digest(
        {
            "message": message.message_id,
            "request": message.request_id,
            "session": message.session_id,
            "question": question,
            "answer": message.answer_text,
            "original": message.question,
            "notice": message.user_message,
            "presentation": message.answer_presentation.model_dump(mode="json")
            if message.answer_presentation
            else None,
            "evidence": message.evidence_ids,
            "gap": key,
            "purpose": purpose,
            "citations": [
                (c.evidence_id, c.document_id, c.source_leaf_id, c.page_index, c.content_digest)
                for c in message.citations
            ],
            "limitations": message.evidence_limitations,
            "sources": binding.model_dump(mode="json"),
            "guidance": message.guidance_fingerprint,
            "guidance_binding": message.guidance_binding_digest,
            "skipped": message.guidance_skipped,
            "applied": message.guidance_applied,
        }
    )
    return FollowUpOffer(
        reference=FollowUpReference(message_id=message.message_id, digest=identity),
        purpose=purpose,
        question=question,
        scope=binding.scope,
        working_topic_id=binding.working.project_id if binding.working else None,
    )
