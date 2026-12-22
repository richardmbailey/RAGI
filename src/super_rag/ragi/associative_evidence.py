"""Authenticate local Chat sources and the citation cards of one experimental answer."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from super_rag.library.citation_presentation import (
    CitationPresentationSource,
    QuestionAnswerPresentation,
    build_question_answer_presentation,
    released_reviewed_claims,
    reviewed_passage_projections,
    reviewed_source_context_ranges,
)
from super_rag.library.contracts import QuestionCitationBinding
from super_rag.ragi.chat_sources import SelectionChangedError
from super_rag.ragi.citation_excerpts import render_citation, saved_source_text
from super_rag.ragi.contracts import AnswerShortfallView, ChatMessageView, CitationView
from super_rag.retrieval.associative_evidence import session as study
from super_rag.retrieval.associative_evidence.graph import Passage
from super_rag.retrieval.associative_evidence.policy import exact_digest, withheld_notice
from super_rag.retrieval.direct_scientific_answers import modes as direct_modes

if TYPE_CHECKING:
    from typing import TypedDict

    from super_rag.ragi.saved_project_search import SavedProjectSearch
    from super_rag.retrieval.evidence_context.lines import Catalogue
    from super_rag.retrieval.semantic_answer_slice import AnswerSemanticAssuranceBinding
    from super_rag.runtime.executor import DeterministicRunResult, RunnerRequest
    from super_rag.semantic.profiles import SemanticPipelineSession

    class _ReadingOptions(TypedDict, total=False):
        context: Catalogue
        scientific_synthesis: bool
        direct_answer: str
        direct_order: tuple[str, ...]
        full_text_chat: bool
        additional_scientific_review: bool


def search_notes(receipt: dict[str, Any] | None, released: bool) -> tuple[str, ...]:
    from super_rag.runtime import passage_review

    return passage_review.processing_notes(receipt) if released else ()


def check_withheld(message: ChatMessageView, *, full_text_chat: bool = False) -> None:
    """Inspection cards remain available. Review explanations never become an uncited answer."""
    try:
        expected = withheld_notice(message.job.chat_outcome, full_text_chat=full_text_chat)
    except ValueError as exc:
        raise SelectionChangedError("graph_missing_answer") from exc
    if (
        message.answer_text is not None
        or message.answer_presentation is not None
        or message.user_message != expected
        or message.limitations
        or message.evidence_limitations
        or message.processing_notes
        or message.answer_shortfalls
        or message.answer_detail_resolution_reason
        or message.guidance_notes
    ):
        raise SelectionChangedError("graph_withdrawal_changed")


def _location(c: CitationView) -> CitationPresentationSource:
    return CitationPresentationSource(
        evidence_id=c.evidence_id,
        document_id=c.document_id,
        document_name=c.document_name,
        page_index=c.page_index,
        source_leaf_id=c.source_leaf_id,
        saved_project_version_id=c.saved_project.version_id if c.saved_project else None,
    )


def connect(
    search: SavedProjectSearch,
    request: RunnerRequest,
    session: SemanticPipelineSession,
    current: Callable[[], None],
    mode: str,
    *, verification: bool = False, context: Catalogue | None = None,
    scientific_synthesis: bool = False,
    direct_answer: str = "off", direct_order: tuple[str, ...] = (),
    full_text_chat: bool = False, additional_scientific_review: bool = False,
) -> study.Session:
    from super_rag.ragi.saved_project_search import (
        _saved_citation_label,
        _scoped_document_id,
        _scoped_leaf_key,
    )
    from super_rag.retrieval.associative_evidence.dispatch import pin_reader

    if scientific_synthesis:
        from super_rag.retrieval.scientific_synthesis.policy import WRITER_POLICY

        if session.writer_input_policy != WRITER_POLICY:
            raise ValueError("scientific synthesis requires the registered writer")
    if full_text_chat:
        from super_rag.retrieval.associative_evidence.transport import check_chat_transport

        check_chat_transport()
        model = pin_reader(session.runtime, full_text_chat=True)
    else:
        model = pin_reader(session.runtime)

    def active() -> None:
        current()
        if context is not None and search._statement_context is not context:
            raise SelectionChangedError("evidence_context_changed")
        if request.generation != search.generation:
            raise SelectionChangedError("graph_scope_changed")
        for key, index in tuple(search._indexes.items()):
            if index.project not in search._projects or index.project.project_id != key:
                raise SelectionChangedError("graph_topic_changed")
            if index.files is not None:
                index.files.require_read_files_unchanged()

    def resolve(eid: str) -> study.Original:
        citation = search.citations.get(eid)
        project = citation.saved_project if citation else None
        index = search._indexes.get(project.project_id) if project else None
        if (
            citation is None
            or project is None
            or project not in search._projects
            or not index
            or index.project != project
            or not citation.current
            or citation.evidence_id != eid
            or eid != "source-leaf:" + _scoped_leaf_key(project, citation.source_leaf_id)
        ):
            raise SelectionChangedError("graph_source_outside_selection")
        document = index.documents.get(citation.document_id)
        leaf = index.leaves.get(citation.source_leaf_id)
        if leaf is None and direct_answer in direct_modes.MAPPED:
            leaf = index.issued.get(citation.source_leaf_id)
        text = saved_source_text(citation, document, leaf)
        if not text or document is None:
            raise SelectionChangedError("graph_source_changed")
        scoped = _scoped_document_id(project, document.document_id)
        passage = (
            Passage(
                eid,
                project.project_id,
                project.version_id,
                scoped,
                document.raw_digest,
                document.original_name,
                leaf.page_index + 1,
                leaf.source_order,
                text,
                0,
                len(text),
                " / ".join(leaf.heading_path),
            )
            if leaf
            else None
        )
        return study.Original(
            scoped,
            text,
            _saved_citation_label(document.original_name, citation.page_index),
            passage,
            _location(citation) if direct_answer in direct_modes.BOUNDED else None,
        )

    # Use the opened index only. A multi-leaf or ambiguous vector is optional.
    rows: dict[str, dict[str, int | None]] = {}

    def vector(p: Passage) -> Sequence[float] | None:
        index = search._indexes[p.topic]
        provider = index.hybrid_provider
        dense = provider.learned_dense_runtime if provider else None
        if not dense:
            return None
        matrix = dense.index
        if matrix.row_map.generation_id != index.project.corpus_generation_id:
            raise SelectionChangedError("associative_evidence_index_changed")
        if p.topic not in rows:
            mapping: dict[str, int | None] = {}
            for entry in matrix.row_map.rows:
                if len(entry.source_leaf_ids) == 1:
                    key = entry.source_leaf_ids[0]
                    mapping[key] = entry.row_index if key not in mapping else None
            rows[p.topic] = mapping
        row = rows[p.topic].get(search.citations[p.key].source_leaf_id)
        return matrix.matrix[row].tolist() if row is not None else None

    options: _ReadingOptions = {}
    if context is not None:
        options["context"] = context
    if scientific_synthesis:
        options["scientific_synthesis"] = True
    if direct_answer != "off":
        options["direct_answer"] = direct_answer
        options["direct_order"] = direct_order
    if full_text_chat:
        options["full_text_chat"] = True
        options["additional_scientific_review"] = additional_scientific_review
    return study.Session(
        request.request_id,
        request.user_query,
        request.generation.generation_id,
        mode,
        model,
        session.runtime,
        request.cancellation.event,
        resolve,
        vector,
        active,
        verification=verification,
        **options,
    )


@dataclass(frozen=True, slots=True)
class Display:
    """This capability exists only in RAM between a checked release and atomic publication."""

    session: study.Session
    citations: tuple[CitationView, ...]
    bindings: tuple[QuestionCitationBinding, ...]

    def restore(
        self, presented: QuestionAnswerPresentation | None,
    ) -> QuestionAnswerPresentation:
        """A broken intermediate copy can be rebuilt only as the exact approved presentation."""
        from super_rag.retrieval.contracts import canonical_digest

        self.session.guard()
        approved = self.session.approved_display
        corrections = self.session.corrections
        if not approved or not corrections or not self.session.answer:
            raise SelectionChangedError("missing_approved_display")
        if presented and canonical_digest(presented.model_dump(mode="json")) == approved:
            return presented
        if not corrections.take(self.session, "restore display", detail=approved):
            raise SelectionChangedError("study_display_repair_exhausted")
        for c in self.citations:
            if self.session.resolve(c.evidence_id).location != _location(c):
                raise SelectionChangedError("study_display_source_changed")
        rebuilt = build_question_answer_presentation(
            bindings=self.bindings, sources=tuple(_location(c) for c in self.citations),
        )
        if canonical_digest(rebuilt.model_dump(mode="json")) != approved:
            raise SelectionChangedError("study_display_not_recoverable")
        self.session.guard()
        study.observe("revision_display_restored", dict(display=approved))
        return rebuilt

    def review(
        self, message: ChatMessageView, gaps: tuple[str, ...], search_notes: tuple[str, ...]
    ) -> None:
        self.session.guard()
        from super_rag.ragi.publication_qualification import reconcile_publication_qualifications
        from super_rag.retrieval.evidence_limitations import merge_evidence_limitations

        answer = self.session.answer
        if answer is None:
            raise SelectionChangedError("graph_review_missing")
        projected = reconcile_publication_qualifications(
            merge_evidence_limitations((), answer.evidence_limitations, maximum_items=500),
            self.citations,
            answer_text=answer.answer_text,
            bindings=self.bindings,
        )
        if (
            self.session.request != message.request_id
            or (message.resolved_question or message.question) != self.session.question
            or answer.answer_text != message.answer_text
            or message.answer_detail_resolution_reason
            or message.guidance_notes
            or message.citations != self.citations
            or message.evidence_ids != tuple(c.evidence_id for c in self.citations)
            or message.evidence_limitations != projected
            or message.limitations != tuple(dict.fromkeys((*gaps, *projected)))
            or message.user_message
            != (
                " ".join(filter(None, (answer.user_message, *gaps)))
                if gaps
                else answer.user_message
            )
            or message.processing_notes != (*answer.processing_notes, *search_notes)
            # The API adds its schema version. Compare both as typed views so
            # every shortfall field, order and the version are still checked.
            or message.answer_shortfalls
            != tuple(
                AnswerShortfallView.model_validate(s.model_dump(mode="json"))
                for s in answer.shortfalls
            )
            or message.final_review_action != answer.usefulness_review.action
            or message.job.chat_outcome != ("partial_answer" if gaps else answer.terminal_outcome)
            or message.checkpoint_recovery_decision != answer.checkpoint_recovery_decision
            or not message.answer_presentation
            or message.release_checkpoint_digest != answer.release_checkpoint_digest
        ):
            raise SelectionChangedError("graph_answer_changed")
        expected = build_question_answer_presentation(
            bindings=self.bindings,
            sources=tuple(_location(c) for c in self.citations),
        )
        if expected != message.answer_presentation:
            raise SelectionChangedError("graph_numbering_changed")
        if self.session.direct_answer in direct_modes.BOUNDED:
            from super_rag.retrieval.contracts import canonical_digest

            if canonical_digest(expected.model_dump(mode="json")) != self.session.approved_display:
                raise SelectionChangedError("study_display_differs_from_approval")
        self.session.terminal = True
        study.observe(
            "display",
            dict(
                plain_text=exact_digest(expected.plain_text),
                numbers=[
                    (unit.unit_index, unit.reference_numbers, unit.evidence_ids)
                    for unit in expected.units
                ],
            ),
        )


def _check_units(
    approved: tuple[AnswerSemanticAssuranceBinding, ...],
    projected: tuple[QuestionCitationBinding, ...],
    fitted: dict[str, str],
) -> None:
    """Use the fitted source map and original approvals independently of the projection."""
    if not approved or len(approved) != len(projected):
        raise SelectionChangedError("study_answer_unit_count_changed")
    for index, (row, shown) in enumerate(zip(approved, projected, strict=True)):
        ids = tuple(dict.fromkeys(fitted.get(alias) for alias in row.evidence_aliases))
        if (
            row.unit_index != index or shown.unit_index != index
            or shown.unit_text != row.answer_text or shown.unit_digest != row.answer_text_digest
            or not ids or None in ids or shown.evidence_ids != ids
        ):
            raise SelectionChangedError("study_answer_unit_changed")


def check_result(
    session: study.Session,
    result: DeterministicRunResult,
    search: SavedProjectSearch,
    citations: tuple[CitationView, ...],
    bindings: tuple[QuestionCitationBinding, ...],
) -> Display:
    session.guard()
    if (
        not result.semantic_answer
        or session.answer != result.semantic_answer
        or result.terminal_outcome.request_id != session.request
        or not released_reviewed_claims(result)
    ):
        raise SelectionChangedError("graph_review_missing")
    session.verify(result.semantic_answer, result.semantic_evidence_id_by_alias)
    _check_units(
        result.semantic_answer.assurance_bindings, bindings,
        session.packs[result.semantic_answer.evidence_pack.pack_digest],
    )
    expected = {eid for unit in bindings for eid in unit.evidence_ids}
    if len(citations) != len(expected) or {c.evidence_id for c in citations} != expected:
        raise SelectionChangedError("graph_citation_set_changed")
    sources = {eid: session.resolve(eid).text for eid in expected}
    contexts = reviewed_source_context_ranges(result, sources)
    projections = reviewed_passage_projections(result, sources)
    # Captions and supporting context can accompany a primary quotation without
    # a separate highlight. Authenticate the inspected source in both cases.
    # A new context review can rely on any part of the admitted passage.
    # Check that even a card without a highlighted quotation shows those exact words.
    inspected = ({eid: h for _, eid, h in session.context_reading.sources}
                 if session.context is not None else None)
    for card in citations:
        eid = card.evidence_id
        projection = projections.get(eid)
        ranges = projection.ranges if projection else ()
        bounds = contexts.get(eid)
        if (
            not bounds
            or not card.current
            or (inspected is not None and (
                not card.reviewed_context or exact_digest(card.reviewed_context) != inspected.get(eid)
            ))
            or any(not bounds[0] <= lo < hi <= bounds[1] for lo, hi in ranges)
            or render_citation(search.citations[eid], sources[eid], ranges, reviewed_range=bounds)
            != card
        ):
            raise SelectionChangedError("graph_citation_changed")
    if any(not set(unit.evidence_ids).intersection(projections) for unit in bindings):
        raise SelectionChangedError("graph_missing_reviewed_quote")
    return Display(session, citations, bindings)


def study_reader(
    application: Any, root: Path, message: ChatMessageView, *, direct: bool = False,
) -> str:
    from super_rag.retrieval.associative_evidence.policy import check_study_scope, reader_digest
    from super_rag.retrieval.contracts import canonical_digest
    from super_rag.semantic.contracts import SemanticProviderKind

    profile = getattr(application, "semantic_pipeline_profile", None)
    authority = getattr(application, "semantic_disclosure_authority", None)
    if profile is None or message.project_scope is None:
        raise ValueError("missing reader or study scope")
    if profile.execution_identity.provider == SemanticProviderKind.codex_cli:
        if (message.guidance_fingerprint and not direct) or message.expansion_predecessor_message_id:
            raise ValueError("service study cannot include guidance or prior messages")
        identity = canonical_digest(
            dict(
                projects=[
                    p.model_dump(mode="json")
                    for p in sorted(message.project_scope.projects, key=lambda p: p.project_id)
                ],
                # A permit for the documents alone cannot authorise even one guidance revision.
                **({"guidance": message.guidance_fingerprint} if message.guidance_fingerprint else {}),
            )
        )
        check_study_scope(profile, authority, root, message.question, identity)
    return reader_digest(profile, authority)
