"""Send one exact original-text reading through the authenticated question runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

from super_rag.retrieval.associative_evidence.policy import digest, exact_digest
from super_rag.semantic.contracts import SemanticTaskKind as Task
from super_rag.semantic.runtime import (
    SemanticInvocation,
    SemanticSourceDisclosure,
    SemanticTaskRegistration,
)

from . import (
    curation,
    decisions,
    modes,
    reading,
    review_questions,
    science,
    sentence_edits,
    tabular,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from threading import Event

    from super_rag.retrieval.associative_evidence.session import Session
    from super_rag.semantic.contracts import SemanticTaskBinding

VERSION = "answer-verification-primary.v3"
SENTENCE_MODELS: dict[str, type[BaseModel]] = {
    "review": science.ScopedReview,
    "correct": sentence_edits.Proposal,
}
_STUDY_ROLES: dict[str, tuple[Task, type[BaseModel]]] = {
    "write": (Task.answer_draft, science.Draft),
    "read": (Task.evidence_assessment, curation.Selection),
    "review": (Task.factual_review, science.Review),
    "correct": (Task.answer_draft, science.Edits),
    "links": (Task.answer_draft, science.Links),
}
# Only the main application can request this additional check. Preserve the
# registered prompts and schema digest used to replay unguided experiments.
ROLES = {
    **_STUDY_ROLES,
    "coverage": (Task.usefulness_review, science.Coverage),
    "gaps": (Task.evidence_assessment, science.Gaps),
}


def contract() -> str:
    return digest(
        VERSION,
        reading.MAX_BYTES,
        decisions.MAX_CALLS,
        decisions.MAX_REREADINGS,
        modes.MAX_REVISIONS,
        reading.GUIDANCE,
        science.BOUNDARY,
        science.POINTERS,
        science.REQUEST,
        science.REVIEW,
        science.WRITE,
        science.EDIT,
        science.LINK,
        tabular.NOTE,
        curation.BOUNDARY,
        curation.SELECT,
        curation.FOCUS,
        [(role, kind.value, schema.model_json_schema()) for role, (kind, schema) in _STUDY_ROLES.items()],
    )


def binding(
    ordinary: SemanticTaskBinding, role: str, *, scoped: bool = False,
) -> SemanticTaskBinding:
    if role == "plan":
        if ordinary.task_kind != Task.question_plan:
            raise ValueError("review questions require the question planner")
    elif role not in ROLES or ROLES[role][0] != ordinary.task_kind:
        raise ValueError("unregistered reading task")
    if scoped and role not in SENTENCE_MODELS:
        raise ValueError("unregistered sentence task")
    name = ("answer-verification-primary.v4" if scoped else VERSION) + "-" + role
    return ordinary.model_copy(
        update=dict(
            task_contract_version=name,
            output_schema_version=name,
            prompt_version=name,
            maximum_input_chars=min(ordinary.maximum_input_chars, reading.MAX_BYTES),
            maximum_output_chars=min(ordinary.maximum_output_chars, 24000),
            maximum_retries=0,
            allow_format_fallback=False,
        )
    )


def invocation(
    call: science.Call,
    scope: Mapping[str, str],
    request: str,
    generation: str,
    cancellation: Event,
    number: int,
    *,
    chat_limit: int | None = None,
) -> SemanticInvocation:
    call.validate()
    book = call.book
    if (
        not 1 <= number <= (decisions.MAX_CALLS if chat_limit is None else chat_limit)
        or not generation
        or call.role not in ROLES
        or (call.model is not ROLES[call.role][1] and (
            chat_limit is None or call.role not in SENTENCE_MODELS
            or SENTENCE_MODELS[call.role] is not call.model
        ))
        or not scope
        or not all(scope.values())
        or len(set(scope.values())) != len(scope)
    ):
        raise ValueError("changed scope, task or prompt")
    parts = []
    originals = {x.source: x for x in book.index.values()}
    offset = len(call.prompt) - len(book.text)
    headings = set(book.titles)
    for pos in sorted((*book.titles, *book.positions), key=lambda p: p.start):
        row = originals[pos.source]
        if row.paper not in scope:
            raise ValueError("article outside selection")
        document = scope[row.paper]
        is_title = pos in headings
        literal = row.title if is_title else row.text
        fragment = book.text[pos.start : pos.end]
        parts.append(
            SemanticSourceDisclosure(
                document_id=document,
                source_artifact_id="corpus-document-name:" + document if is_title else row.source,
                source_kind="document_name" if is_title else "evidence_text",
                source_text=literal,
                source_digest=exact_digest(literal),
                source_characters=len(literal),
                transformation="json_string_encoded",
                prompt_start=offset + pos.start,
                prompt_end=offset + pos.end,
                prompt_fragment_digest=exact_digest(fragment),
                prompt_fragment_characters=len(fragment),
            )
        )
    inputs: tuple[str, ...] = (digest(generation, book.fingerprint, dict(scope)),)
    if call.guidance:
        inputs += (call.guidance.fingerprint,)
    return SemanticInvocation(
        request_id=request,
        task_id=f"{request}:primary:{call.role}:{number}",
        task_kind=ROLES[call.role][0],
        prompt=call.prompt,
        input_artifact_digests=inputs,
        source_disclosures=tuple(parts),
        cancellation=cancellation,
    )


def record(session: Session) -> str:
    calls = {
        k: (request.input_digest(), receipt) for k, (request, receipt) in session.writers.items()
    }
    reviews = {k: sorted(sources) for k, sources in session.reviews.items()}
    if set(calls) != set(session.raw_responses) or set(reviews) != {
        receipt
        for request, receipt in session.writers.values()
        if request.task_kind == Task.factual_review
    }:
        raise ValueError("the task or reviewer receipts changed")
    return digest(session.raw_responses, calls, reviews)


def plan(session: Session) -> tuple[review_questions.Plan, str]:
    """Send only the user's question after drafting, before any scientific review."""
    session.guard()
    number = len(session.raw_responses) + 1
    if (
        not session.full_text_chat or not session.additional_scientific_review
        or session.direct_answer != "primary" or not session.question.strip()
        or not session.verification_source or session.reviews
        or not any(k.startswith(f"{session.request}:primary:write:") for k in session.writers)
        or any(t.task_kind == Task.question_plan for t, _ in session.writers.values())
        or number >= decisions.CHAT_CALLS + session.granted_chat_calls
    ):
        raise ValueError("review questions require a draft and room for the first review")
    task = SemanticInvocation(
        request_id=session.request, task_id=f"{session.request}:primary:plan:{number}",
        task_kind=Task.question_plan, prompt=review_questions.prompt(session.question),
        input_artifact_digests=(digest(session.generation, session.question),),
        cancellation=session.cancellation,
    )
    result = _dispatch(session, task, "plan", review_questions.Plan, number)
    if not isinstance(result, review_questions.Plan):
        raise ValueError("unexpected question planner")
    return result, record(session)


def send(
    session: Session,
    full: reading.Reading,
    scope: Mapping[str, str],
    call: science.Call,
    number: int,
) -> BaseModel:
    """Never permit optional tools, task changes or unchecked re-use of a prior result."""
    session.guard()
    full.validate()
    if call.guidance and not session.full_text_chat:
        raise ValueError("Topic preferences require full-text Chat")
    if call.role == "gaps" and (
        not session.full_text_chat or number != 1 or not full.text.startswith(reading.SEARCH_NOTE)
    ):
        raise ValueError("a gap check requires the first selected Chat reading")
    if session.direct_answer != "primary" or any(
        full.index.get(k) != v for k, v in call.book.index.items()
    ):
        raise ValueError("not the approved original reading")
    if session.verification_source != full.fingerprint or (
        call.role != "read"
        and (
            tuple(call.book.index) != tuple(full.index)
            or not call.book.text.startswith(full.text)
            or call.book.titles != full.titles
            or call.book.positions != full.positions
            or call.book.tables != full.tables
            or call.book.unbound_cells != full.unbound_cells
        )
    ):
        raise ValueError("the complete admitted material must reach this reader")
    if call.role == "read" and call.book != full:
        letters = {k[0] for k in call.book.index}
        expected = {k for k in full.index if k[0] in letters}
        if len(letters) != 1 or call.book != science.subset(full, expected):
            raise ValueError("focused reading changed the admitted material")
    if call.question != session.question or set(scope) != {x.paper for x in full.index.values()}:
        raise ValueError("question or document list changed")
    for line in full.index.values():
        source = session.resolve(line.source)
        if source.document != scope[line.paper] or source.text != line.text:
            raise ValueError("article or location changed")
    task = invocation(
        call, scope, session.request, session.generation, session.cancellation, number,
        chat_limit=decisions.CHAT_CALLS + session.granted_chat_calls if session.full_text_chat else None,
    )
    return _dispatch(session, task, call.role, call.model, number, call.book)


def _dispatch(
    session: Session, task: SemanticInvocation, role: str,
    model: type[BaseModel], number: int, book: reading.Reading | None = None,
) -> BaseModel:
    runtime = session.runtime
    kind = task.task_kind
    task_id = task.task_id
    earlier = dict(session.raw_responses)
    before = record(session)
    original = runtime.registrations[kind]
    registered = binding(original.binding, role, scoped=SENTENCE_MODELS.get(role) is model)
    if (
        runtime.question_instructions
        or runtime.question_capture
        or task_id in earlier
        or len(earlier) != number - 1
        or len(task.prompt) > registered.maximum_input_chars
        or registered.reasoning_effort != runtime.provider.identity.reasoning_effort
    ):
        raise ValueError("another task, reader or allowance was requested")

    # A malformed optional response still counts towards runtime budgets. It
    # must not leave a half-recorded receipt for an earlier verified answer.
    captured: str | None = None

    def capture(sent: SemanticInvocation, raw: str) -> None:
        nonlocal captured
        if captured is not None or sent != task or record(session) != before:
            raise ValueError("the dispatched reading departed from the original task")
        captured = raw

    runtime.registrations[kind] = SemanticTaskRegistration(
        binding=registered, output_model=model,
        settle_before_validation=role == "plan",
    )
    runtime.question_capture = capture
    try:
        result = runtime.invoke(task)
        session.guard()
        if (
            not result.raw_output_json
            or captured != result.raw_output_json
            or session.raw_responses != earlier
            or (kind == Task.question_plan and record(session) != before)
            or result.attempt_count != 1
            or type(result.proposal) is not model
        ):
            raise ValueError("no matching one-call response")
        if kind == Task.factual_review and (
            book is None or session.reviews.get(result.invocation_digest) != {
                p.source for p in book.positions
            }
        ):
            raise ValueError("independent reviewer did not receive this exact evidence")
        if kind != Task.answer_draft:
            session.composed(task, result.invocation_digest)
        session.require_writer(task_id, kind, result)
        session.raw_responses[task_id] = result.raw_output_json
        return result.proposal
    finally:
        runtime.question_capture = None
        runtime.registrations[kind] = original
        session.guard()
