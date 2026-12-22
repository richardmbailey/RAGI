"""Read authorised originals for one question, selecting evidence locally for large Topics."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from super_rag.ragi import original_table_text, topic_follow_up, topic_retrieval
from super_rag.ragi.associative_evidence import _location
from super_rag.ragi.chat_sources import SelectionChangedError
from super_rag.ragi.citation_excerpts import render_citation
from super_rag.ragi.contracts import ProjectSearchOutcome
from super_rag.ragi.full_text_progress import (
    reference_activity,
    report_page_split,
    report_step,
    report_unverified_references,
)
from super_rag.ragi.guided_question import full_text_notes
from super_rag.ragi.paper_reading import _unchanged, key
from super_rag.ragi.saved_project_search import SavedProjectAnswer, _Passage, _scoped_document_id
from super_rag.retrieval.admission import (
    AccessClass,
    RequestAdmissionPolicy,
    admit_retrieval_candidates,
)
from super_rag.retrieval.answer_detail import AdaptiveContextMode, decide_remote_context_disclosure
from super_rag.retrieval.associative_evidence import session as study
from super_rag.retrieval.associative_evidence.policy import exact_digest
from super_rag.retrieval.citation_windows import CITATION_EXCERPT_LIMIT
from super_rag.retrieval.contracts import (
    CanonicalTerminalStatus,
    ProvenanceDecision,
    RetrievalCandidate,
    RetrievalLane,
    TerminalOutcome,
    TerminalOutcomeKind,
    text_digest,
)
from super_rag.retrieval.direct_scientific_answers import (
    decisions,
    manuscript,
    modes,
    reading,
    review_questions,
    science,
    tabular,
    transport,
)
from super_rag.semantic.contracts import SemanticTaskKind
from super_rag.semantic.providers import SemanticProviderUnavailableError
from super_rag.semantic.runtime import SemanticBudgetExceededError, SemanticInvalidOutputError

if TYPE_CHECKING:
    from pydantic import BaseModel

    from super_rag.library.citation_presentation import (
        CitationPresentationSource,
        QuestionAnswerPresentation,
    )
    from super_rag.ragi.contracts import ChatMessageView, CitationView, TopicSearchReading
    from super_rag.ragi.saved_project_search import SavedProjectSearch, _ProjectIndex
    from super_rag.retrieval.answer_detail import AnswerDetailPolicyBundle
    from super_rag.runtime.executor import RunnerRequest


# Use one share of the existing continuation allowance as advance
# warning. The runtime still settles the actual provider usage.
_INPUT_PER_CALL = 100_000
_OUTPUT_PER_CALL = 6_000


@dataclass(frozen=True, slots=True)
class Collection:
    book: reading.Reading
    scope: Mapping[str, str]
    anchors: Mapping[str, CitationPresentationSource]
    selection: topic_retrieval.Selection | None
    check_topic: Callable[[], None]


def originals(
    search: SavedProjectSearch,
    request: RunnerRequest,
    session: study.Session,
    bundle: AnswerDetailPolicyBundle | None,
) -> Collection:
    """Admit original locations on identity and permissions. Keep every admitted line in order."""
    session.guard()
    if (
        not search._single_chat
        or not search._isolated_study
        or len(search._projects) != 1
        or session.direct_answer != "primary"
        or not session.verification
        or session.mode != "off"
        or session.request != request.request_id
        or session.question != request.user_query
        or search.generation != request.generation
        or session.generation != request.generation.generation_id
        or request.cancellation.event is not session.cancellation
        or request.tenant_scope != "public"
        or request.allowed_access_scope != {"public"}
        or AccessClass.public not in request.allowed_access_classes
        or not bundle
    ):
        raise ValueError("not a single, authorised public text question")
    (project,) = search._projects
    search._check()
    opening = session.full_text_chat and search._profile.learned_index_profile_id is not None
    with report_step(search._progress if opening else None, "opening"):
        index = search._index(project)
        if (
            not index
            or index.project != project
            or index.dense_fallback
            or not project.corpus_generation_id
        ):
            raise ValueError("no authenticated original collection")
        _unchanged(index)
    disclosure = bundle.remote_context_disclosure
    selection = None
    if session.full_text_chat and index.hybrid_provider is not None:
        selection = topic_retrieval.find(
            search, index, request, disclosure.maximum_remote_context_characters,
        )
        session.guard()
        _unchanged(index)
    with report_step(search._progress if session.full_text_chat else None, "sources"):
        return _admit_originals(search, request, session, bundle, index, selection)


def _admit_originals(
    search: SavedProjectSearch,
    request: RunnerRequest,
    session: study.Session,
    bundle: AnswerDetailPolicyBundle,
    index: _ProjectIndex,
    selection: topic_retrieval.Selection | None,
    *,
    retained: Collection | None = None,
) -> Collection:
    session.guard()
    staged: dict[str, CitationView] = {}
    if retained and (
        not retained.selection or not selection or not retained.selection.ids <= selection.ids
        or session.verification_source != retained.book.fingerprint
    ):
        raise SelectionChangedError("primary_selection_shrank")
    project = index.project
    snapshot = index.snapshot
    disclosure = bundle.remote_context_disclosure
    documents = dict(index.documents)
    leaves = dict(index.leaves)
    lines = []
    candidates: list[RetrievalCandidate] = []
    sources = []
    records = []
    scope = {}
    anchors = {}
    incomplete: dict[str, list[int]] = {}
    excluded: dict[str, str] = {}
    originals = (leaf for leaf in snapshot.leaves if not selection or leaf.leaf_id in selection.ids)
    # Preserve every earlier letter when an additional paper sorts before it.
    order = {paper: n for n, paper in enumerate(retained.scope)} if retained else {}
    for leaf in sorted(originals, key=lambda x: (
        order.get(x.document_id, len(order)), x.source_order, x.leaf_id,
    )):
        search._check()
        doc = index.documents[leaf.document_id]
        scoped = _scoped_document_id(project, leaf.document_id)
        eid = key(index, leaf.leaf_id)
        if request.allowed_document_ids and scoped not in request.allowed_document_ids:
            excluded[eid] = "outside document permissions"
            continue
        if doc.source_authority < request.minimum_source_authority:
            excluded[eid] = "below required source authority"
            continue
        if leaf.generation_id != project.corpus_generation_id or leaf.content_digest != text_digest(
            leaf.text
        ):
            raise SelectionChangedError("primary_text_changed")
        if len(leaf.text) > 100_000:
            study.observe(
                "primary_unavailable",
                dict(
                    source=eid,
                    reason="source exceeds reviewed context capacity",
                    characters=len(leaf.text),
                ),
            )
            raise reading.ReadingCapacityError("the complete line exceeds the citation context allowance")
        src, record = search._original_source(_Passage(project, doc, leaf), incomplete, staged=staged)
        if src.evidence_id != eid or src.document_id != scoped:
            raise SelectionChangedError("primary_address_changed")
        sources.append(src)
        records.append(record)
        candidates.append(
            RetrievalCandidate(
                candidate_id=eid,
                generation_id=session.generation,
                lane=RetrievalLane.reasoning,
                representation_id=eid,
                source_leaf_ids=[eid],
                rank=len(candidates) + 1,
                diagnostics={"returned_text_digest": leaf.content_digest},
            )
        )
        lines.append(
            reading.Line(
                leaf.document_id,
                doc.original_name,
                leaf.page_index + 1,
                leaf.source_order % 1_000_000,
                eid,
                leaf.content_digest,
                leaf.text,
                leaf.leaf_id,
                project.version_id,
            )
        )
        scope[leaf.document_id] = scoped
        anchors[eid] = _location(staged[eid])
    report = admit_retrieval_candidates(
        query=request.user_query,
        policy=RequestAdmissionPolicy(
            request_id=session.request,
            generation_id=session.generation,
            allowed_access_classes=frozenset({AccessClass.public}),
            allowed_document_ids=request.allowed_document_ids,
            minimum_authority=request.minimum_source_authority,
            minimum_query_term_overlap=0.0,
        ),
        candidates=candidates,
        source_leaves=sources,
        source_policy_records=records,
        returned_text_by_candidate_id={x.source: x.text for x in lines},
    )
    if (
        not lines
        or report.rejected_candidate_ids
        or any(d.provenance != ProvenanceDecision.verified for d in report.decisions)
        or {x.evidence_id for x in report.admitted_items} != set(anchors)
    ):
        study.observe(
            "primary_unavailable",
            dict(
                excluded=excluded,
                rejected=[
                    d.model_dump(mode="json")
                    for d in report.decisions
                    if d.provenance != ProvenanceDecision.verified
                ],
            ),
        )
        raise ValueError("incomplete admission for the proposed reading")
    book = reading.reading(
        tuple(lines), selected=True, compact_titles=selection.compact_titles,
    ) if selection else reading.reading(tuple(lines))
    headings = {t.source for t in book.titles}
    total = sum(len(x.text) + (len(x.title) if x.source in headings else 0) for x in lines)
    modes_used: tuple[AdaptiveContextMode, ...] = (AdaptiveContextMode.document_complete,)
    if selection:
        modes_used += (AdaptiveContextMode.focused_passages,)
    if (
        total > disclosure.maximum_remote_context_characters
        or decide_remote_context_disclosure(
            request_id=request.request_id,
            modes=modes_used,
            access_scopes=request.allowed_access_scope,
            requested_characters=total,
            policy=disclosure,
        ).admitted_characters
        != total
    ):
        study.observe(
            "primary_unavailable", dict(reason="remote disclosure allowance", characters=total)
        )
        raise reading.ReadingCapacityError("the complete reading exceeds this question's permission")
    session.guard()
    corpus = index.corpus
    if corpus is None or not project.corpus_generation_id:
        raise ValueError("missing authorised text store")
    pages = original_table_text.locate(
        book, index.corpus, documents, leaves, project.corpus_generation_id
    )
    book = tabular.annotate(book, pages)
    report_reading = selection.report(index, book, total) if selection else None
    # Keep the old guard in force until the entire new reading has passed
    # admission. A later lookup can only extend the same authenticated sources.
    session.guard()
    if retained and (
        any(book.index.get(k) != x for k, x in retained.book.index.items())
        or any(scope.get(k) != doc for k, doc in retained.scope.items())
        or any(staged.get(k) != search.citations.get(k) for k in retained.anchors)
    ):
        raise SelectionChangedError("primary_previous_location_changed")
    search.citations.update(staged)
    search.reading_report = report_reading
    # Recheck every source against what was admitted even if both a citation
    # and its in-memory document have been replaced by a consistent new pair.
    session.verification_source = book.fingerprint
    previous = retained.check_topic if retained else session.active
    citations = dict(search.citations)
    keywords = index.index
    provider = index.hybrid_provider
    paragraphs = dict(index.paragraphs) if selection else None

    def unchanged() -> None:
        previous()
        if (
            session.verification_source != book.fingerprint
            or search.reading_report != report_reading
            or tuple(search._projects) != (project,)
            or search._indexes.get(project.project_id) is not index
            or index.project != project
            or index.snapshot is not snapshot
            or index.corpus is not corpus
            or index.dense_fallback
            or index.index is not keywords
            or index.hybrid_provider is not provider
            or (paragraphs is not None and paragraphs != index.paragraphs)
            or documents != index.documents
            or leaves != index.leaves
            or citations != search.citations
        ):
            raise SelectionChangedError("primary_inventory_changed")
        _unchanged(index)

    search._check()
    session.active = unchanged
    session.guard()
    for line in lines:
        checked = session.resolve(line.source)
        if checked.document != scope[line.paper] or checked.text != line.text:
            raise SelectionChangedError("primary_original_changed")
    search._status[project.project_id] = ProjectSearchOutcome.searched
    search._counts[project.project_id] = selection.queries if selection else 1
    study.observe(
        "primary_reading",
        dict(
            fingerprint=book.fingerprint,
            lines=len(lines),
            table_labels=[list(t.labels()) for t in book.tables],
            characters=total,
            excluded=excluded,
            incomplete=incomplete,
        ),
    )
    return Collection(book, MappingProxyType(scope), MappingProxyType(anchors), selection, previous)


@dataclass(slots=True)
class Display:
    """Bind the decision to the public wording, the card contents and the displayed numbers."""

    session: study.Session
    shown: manuscript.Shown
    citations: tuple[CitationView, ...]
    outcome: TerminalOutcome
    receipt: str
    repairs: int = 0
    guidance_fingerprint: str | None = None
    guidance_notes: tuple[str, ...] = ()
    reading_report: TopicSearchReading | None = None

    def guard(self) -> None:
        self.session.guard()
        if self.receipt != transport.record(self.session):
            raise SelectionChangedError("primary_receipt_changed")
        for citation in self.citations:
            row = self.session.resolve(citation.evidence_id)
            if (
                row.text != citation.reviewed_context
                or not row.passage
                or citation.page_index is None
                or row.passage.page != citation.page_index + 1
            ):
                raise SelectionChangedError("primary_source_changed")

    def restore(self, proposed: QuestionAnswerPresentation | None) -> QuestionAnswerPresentation:
        self.guard()
        if proposed == self.shown.presentation:
            return proposed
        if self.repairs >= modes.MAX_REVISIONS:
            raise SelectionChangedError("primary_display_repairs_exhausted")
        self.repairs += 1
        study.observe("primary_display_restored", dict(attempt=self.repairs))
        return self.shown.presentation.model_copy(deep=True)

    def check(
        self, message: ChatMessageView, gaps: tuple[str, ...], notes: tuple[str, ...]
    ) -> None:
        self.guard()
        if (
            self.session.request != message.request_id
            or (message.resolved_question or message.question) != self.session.question
            or self.session.generation != message.corpus_generation_id
            or self.shown.text != message.answer_text
            or self.shown.presentation != message.answer_presentation
            or self.shown.sources != message.evidence_ids
            or (self.reading_report is not None and (
                len(message.project_searches) != 1 or message.project_searches[0].reading != self.reading_report
            ))
            or message.citations != self.citations
            or message.job.chat_outcome != self.outcome.kind
            or message.user_message != self.outcome.user_message
            or message.limitations
            or message.evidence_limitations
            or message.answer_shortfalls
            or gaps
            or message.final_review_action
            or message.release_checkpoint_digest
            or message.checkpoint_recovery_decision
            or message.processing_notes != notes
            or message.answer_detail_resolution_reason
            or message.guidance_notes != self.guidance_notes
            or message.guidance_fingerprint != self.guidance_fingerprint
        ):
            raise SelectionChangedError("primary_display_changed")
        self.session.terminal = True
        study.observe(
            "display",
            dict(
                plain_text=exact_digest(self.shown.presentation.plain_text),
                numbers=[
                    (u.unit_index, u.reference_numbers, u.evidence_ids)
                    for u in self.shown.presentation.units
                ],
            ),
        )


def answer(
    search: SavedProjectSearch,
    request: RunnerRequest,
    session: study.Session,
    bundle: AnswerDetailPolicyBundle | None,
) -> SavedProjectAnswer:
    def too_large() -> SavedProjectAnswer:
        session.guard()
        return SavedProjectAnswer(
            TerminalOutcome(
                request_id=session.request,
                generation_id=session.generation,
                status=CanonicalTerminalStatus.unavailable,
                kind=TerminalOutcomeKind.processing_limited,
                user_message="The selected text and the checks needed for this answer did not fit.",
            ),
            (),
            search.statuses(set(search.citations) if search.reading_report else set(), set()),
            search_calls=tuple(search.search_calls.items()),
        )

    progress = search._progress if session.full_text_chat else None
    try:
        collection = originals(search, request, session, bundle)
    except reading.ReadingCapacityError:
        if not session.full_text_chat:
            raise
        return too_large()
    book = collection.book
    guidance = search.full_text_guidance
    if guidance and (not session.full_text_chat or guidance.topic != search._projects[0].project_id):
        raise SelectionChangedError("guidance_scope_changed")
    calls = 0
    readings = 0
    history = transport.record(session)
    repair_message: str | None = None
    final: tuple[manuscript.Shown, science.Review] | None = None
    covered: list[tuple[manuscript.Shown, science.Review, tuple[science.Attention, ...]]] = []

    def invoke(call: science.Call) -> BaseModel:
        nonlocal calls, readings, final, history, repair_message
        expected = guidance if call.role in science.GUIDED_ROLES else None
        if history != transport.record(session) or call.guidance != expected:
            raise SelectionChangedError("primary_history_changed")
        if call.role == "coverage" and (
            not guidance or not final or final[0] != call.reviewed
            or not decisions.approved(final[1], {}) or len(covered) >= 2
        ):
            raise SelectionChangedError("primary_approval_changed")
        if call.role == "read":
            readings += 1
        try:
            active, repair_message = repair_message, None
            with report_step(progress, call.role, active=active):
                # Number complete receipts. The decision and runtime budgets
                # separately count every attempt, including malformed responses.
                response = transport.send(session, book, collection.scope, call, calls + 1)
                calls += 1
        except (SemanticInvalidOutputError, SemanticBudgetExceededError, SemanticProviderUnavailableError, TimeoutError) as exc:
            invalid_suggestion = call.role == "gaps" and isinstance(exc, SemanticInvalidOutputError)
            if not invalid_suggestion and call.role != "coverage" and not covered:
                raise
            # A failed optional call may never bypass an expired deadline,
            # cancellation, change of source or incomplete transport receipt.
            session.guard()
            if history != transport.record(session):
                raise SelectionChangedError("primary_history_changed") from exc
            raise decisions.OptionalReadingError from exc
        history = transport.record(session)
        if call.role == "coverage" and final and isinstance(response, science.Coverage):
            covered.append((*final, tuple(response.checks)))
        elif call.role == "review" and call.reviewed and isinstance(response, science.Review):
            final = (call.reviewed, response.model_copy(deep=True))
        else:
            final = None
        return response

    def observe(name: str, row: dict[str, object]) -> None:
        nonlocal repair_message
        study.observe("primary_" + name, row)
        if not progress:
            return
        if name == "advice_supplied":
            repair_message = "Checking the answer and its citations, including the additional scientific questions."
        elif name == "advice_omitted":
            repair_message = "Checking the answer and its citations without extra questions to preserve the review allowance."
        elif name == "reference_split":
            report_page_split(progress)
        elif name == "reference_edit":
            repair_message = "Revising the affected paragraphs because changing references alone did not resolve the problem."
        elif name == "link_problem":
            if row.get("attempt") == modes.MAX_REVISIONS:
                report_unverified_references(progress, row)
            else:
                repair_message = reference_activity(row)

    def token_room(count: int = 1) -> bool:
        runtime = session.runtime
        return (
            runtime.budget.maximum_input_tokens - runtime.input_token_count >= count * _INPUT_PER_CALL
            and runtime.budget.maximum_output_tokens - runtime.output_token_count >= count * _OUTPUT_PER_CALL
        )

    def review_plan() -> review_questions.Prepared | None:
        nonlocal calls, history
        if history != transport.record(session) or final or covered:
            raise SelectionChangedError("primary_history_changed")
        if not token_room(2) or not session.runtime.optional_work_decision(
            SemanticTaskKind.question_plan, protected_task_kinds=(SemanticTaskKind.factual_review,),
        ).admitted:
            return None
        completed = session.runtime.completed_call_count
        expected = history
        try:
            with report_step(progress, "plan"):
                response, expected = transport.plan(session)
                prepared = review_questions.prepare(response, session.question)
        except (SemanticInvalidOutputError, review_questions.InvalidPlanError):
            prepared = review_questions.Prepared(session.question, ())
            study.observe("primary_plan_rejected", dict(reason="invalid proposal"))
        session.guard()
        # Invalid JSON is charged as an attempt even when it generated no receipt.
        # A lost or changed receipt is never treated as an empty suggestion.
        if session.runtime.completed_call_count != completed + 1 or transport.record(session) != expected:
            raise SelectionChangedError("primary_history_changed")
        history = expected
        calls = len(session.raw_responses)
        return prepared

    def request_calls() -> int:
        from super_rag.runtime.time_extension import CALL_INCREMENT

        session.guard()
        extension = search._cancellation.time_extension
        if not session.full_text_chat or not extension or covered:
            return 0
        # The user can extend this answer only. Keep the provider's hard
        # attempt and completed-call ceilings, deadline and per-call limits.
        budget = session.runtime.budget
        proposed = decisions.CHAT_CALLS + session.granted_chat_calls + CALL_INCREMENT
        if proposed > min(budget.maximum_attempts, budget.maximum_completed_calls):
            return 0
        grant = extension.wait_for_calls()
        session.guard()
        if not grant:
            return 0
        if grant != CALL_INCREMENT or history != transport.record(session):
            raise SelectionChangedError("primary_history_changed")
        # A grant must also cover the repeated full reading. Keep each
        # additional block bounded without resetting any usage counters.
        session.runtime.budget = budget.model_copy(update={
            "maximum_input_tokens": budget.maximum_input_tokens + grant * _INPUT_PER_CALL,
            "maximum_output_tokens": budget.maximum_output_tokens + grant * _OUTPUT_PER_CALL,
        })
        session.granted_chat_calls += grant
        return grant

    def remaining() -> tuple[dict[str, int], int]:
        report = search.reading_report
        if not report or not bundle:
            return {}, 0
        if len(book.titles) == len(report.papers) and (
            report.source_characters >= bundle.remote_context_disclosure.maximum_remote_context_characters
            or len(book.text.encode()) >= topic_retrieval.available_bytes(request)
        ):
            return {}, 0
        labels = {x.paper: key[0] for key, x in book.index.items()}
        unselected = report.indexed_documents - len(labels)
        return (
            {labels[p.document_id]: p.available - p.included for p in report.papers},
            unselected if len(labels) < topic_retrieval.MAX_PAPERS else 0,
        )

    def expand(
        needs: tuple[science.Need, ...], by: decisions.Reader,
    ) -> tuple[reading.Reading, Mapping[str, CitationPresentationSource]]:
        nonlocal collection, book, final, readings
        session.guard()
        if (not session.full_text_chat or not collection.selection or not bundle or covered
                or history != transport.record(session)):
            raise SelectionChangedError("primary_follow_up_scope_changed")
        (project,) = search._projects
        index = search._indexes[project.project_id]
        selected = topic_follow_up.expand(
            search, index, request, collection.selection, book, needs, by,
            bundle.remote_context_disclosure.maximum_remote_context_characters,
        )
        # Count rounds, not query strings. When a later search adds nothing,
        # its focused rereading is counted once in invoke above.
        if by == "reader" or selected.ids != collection.selection.ids:
            readings += 1
        session.guard()
        with report_step(progress, "sources"):
            collection = _admit_originals(
                search, request, session, bundle, index, selected, retained=collection,
            )
        book = collection.book
        final = None  # an earlier assessment cannot authorise an expanded reading
        return book, collection.anchors

    interactive = session.full_text_chat and search._cancellation.time_extension is not None
    result = decisions.decide(
        session.question,
        book,
        book,
        collection.anchors,
        invoke,
        observe,
        guidance=guidance,
        full_text_chat=session.full_text_chat,
        local=decisions.LocalSearch(remaining, expand) if collection.selection else None,
        request_calls=request_calls if interactive else None,
        token_room=token_room if interactive else None,
        review_plan=review_plan if session.additional_scientific_review else None,
    )
    session.guard()
    shown = result.shown
    if session.full_text_chat and result.capacity_exceeded:
        return too_large()
    if not shown:
        return SavedProjectAnswer(
            TerminalOutcome(
                request_id=session.request,
                generation_id=session.generation,
                status=CanonicalTerminalStatus.insufficient,
                kind=TerminalOutcomeKind.insufficient_evidence,
                user_message="No supported answer could be verified.",
            ),
            (),
            search.statuses(set(collection.anchors), set()),
            corrective_searches=readings,
            search_calls=tuple(search.search_calls.items()),
        )
    if (
        history != transport.record(session)
        or (
            (shown, result.review, result.coverage) not in covered
            if result.coverage else final != (shown, result.review)
        )
        or not result.review
        or result.review.decision != result.decision
        or not decisions.approved(result.review, {})
    ):
        raise SelectionChangedError("primary_approval_changed")
    partial = result.decision == "partial"
    outcome = TerminalOutcome(
        request_id=session.request,
        generation_id=session.generation,
        status=CanonicalTerminalStatus.partial if partial else CanonicalTerminalStatus.complete,
        kind=TerminalOutcomeKind.partial_answer if partial else TerminalOutcomeKind.completed,
        answer_text=shown.text,
        evidence_ids=list(shown.sources),
        user_message="This answer covers part of the question. You can ask a separate question about the remaining uncertainty."
        if partial
        else None,
    )
    cards = []
    approved = {x.source: x for x in book.index.values()}
    for eid in shown.sources:
        citation = search.citations[eid]
        if collection.anchors[eid] != _location(citation):
            raise SelectionChangedError("primary_location_changed")
        row = session.resolve(eid)
        line = approved[eid]
        if (
            row.document != collection.scope[line.paper]
            or citation.content_digest != line.digest
            or row.text != line.text
        ):
            raise SelectionChangedError("primary_passage_changed")
        text = row.text
        span = (0, len(text))
        preview = (0, min(len(text), CITATION_EXCERPT_LIMIT))
        cards.append(render_citation(citation, text, (preview,), reviewed_range=span))
    citations = tuple(cards)
    notes = full_text_notes(result.coverage) if guidance else ()
    display = Display(
        session,
        shown,
        tuple(c.model_copy(deep=True) for c in citations),
        outcome.model_copy(deep=True),
        history,
        guidance_fingerprint=guidance.fingerprint if guidance else None,
        guidance_notes=notes,
        reading_report=search.reading_report,
    )
    display.guard()
    return SavedProjectAnswer(
        outcome,
        citations,
        search.statuses(set(collection.anchors), set(shown.sources)),
        corrective_searches=readings,
        search_calls=tuple(search.search_calls.items()),
        citation_bindings=shown.bindings,
        check_display=display.check,
        restore_display=display.restore,
        guidance_notes=notes,
    )
