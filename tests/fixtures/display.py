"""Build a comparison packet from the text and evidence displayed in a test."""


def evaluation_response_fields(row):
    """Give every reader the same outcome signal and only its visible notes."""
    if row["status"] not in {"answered", "refused"}:
        raise ValueError("An operational failure or clarification is not an answer/refusal grade")
    message = row.get("message") or {}
    evidence = message.get("evidence_limitations") or message.get("limitations") or []
    notes = message.get("processing_notes") or []
    if not isinstance(row["answer"], str) or not all(
        isinstance(value, str) for value in evidence + notes
    ):
        raise ValueError("Invalid visible response text")
    partial = message.get("job", {}).get("chat_outcome") == "partial_answer"
    if partial:
        notes = [note for note in notes if note not in evidence]
    return dict(
        outcome=row["status"],
        emitted_answer=row["answer"],
        user_visible_qualifications={"evidence_limitations": evidence, "processing_notes": notes},
        user_visible_message=None if partial and evidence else message.get("user_message"),
    )


def evaluation_citation_fields(row: dict) -> list[dict[str, str | list[str]]]:
    """Export displayed evidence from a native result or a one-pass reader result."""
    message = row.get("message") or {}
    if "citations" in message:
        from super_rag.library.citation_presentation import QuestionAnswerPresentation
        from super_rag.library.publication import render_source_details
        from super_rag.ragi.contracts import CitationView
        from super_rag.retrieval.citation_windows import CITATION_EXCERPT_SEPARATOR

        native = [CitationView.model_validate(saved) for saved in message["citations"]]
        if message.get("answer_presentation") is None:
            ordered = [(citation, None) for citation in native]
        else:
            presentation = QuestionAnswerPresentation.model_validate(message["answer_presentation"])
            by_evidence = {citation.evidence_id: citation for citation in native}
            if len(by_evidence) != len(native):
                raise ValueError("Displayed citations repeat an evidence identifier")
            ordered = []
            for reference in presentation.references:
                for evidence_id in reference.evidence_ids:
                    citation = by_evidence.get(evidence_id)
                    if (citation is None or citation.source_leaf_id not in reference.source_leaf_ids
                            or citation.document_id != reference.document_id
                            or citation.page_index != reference.page_index):
                        raise ValueError("Displayed reference does not bind to its source citation")
                    ordered.append((citation, reference.named_locator))

        result = []
        for citation, locator in ordered:
            passage: str | list[str] = "" if citation.passage_unavailable else citation.excerpt
            if len(citation.excerpt_ranges) > 1:
                # The displayed ellipsis joins disjoint source slices. It is not quotable.
                parts = []
                cursor = 0
                for start, end in citation.excerpt_ranges:
                    parts.append(citation.excerpt[cursor:cursor + end - start])
                    cursor += end - start + len(CITATION_EXCERPT_SEPARATOR)
                passage = parts
            displayed: dict[str, str | list[str]] = {
                "title": citation.document_name,
                "passage": passage,
            }
            if citation.reviewed_context and citation.reviewed_context != citation.excerpt:
                displayed["reviewed_context"] = citation.reviewed_context
            if citation.publication is not None:
                displayed["source_details"] = render_source_details(
                    citation.document_name, citation.publication
                )
            location = []
            if locator is not None:
                location.append(locator)
            if citation.page_index is not None:
                location.append(f"Page {citation.page_index + 1}")
            if location:
                displayed["source_location"] = ", ".join(location)
            result.append(displayed)
        return result

    result = []
    for citation in row["citations"]:
        displayed = {key: citation[key] for key in ("title", "passage")}
        for key in ("source_details", "source_location"):
            value = citation.get(key, "")
            if not isinstance(value, str):
                raise ValueError(f"Invalid displayed citation field: {key}")
            if value:
                displayed[key] = value
        if any(not isinstance(value, str) for value in displayed.values()):
            raise ValueError("Invalid displayed citation title or passage")
        result.append(displayed)
    return result


def evaluation_packet(row: dict, *, item: str, reference: dict) -> dict:
    """Construct an anonymous packet from the answer actually visible to the reader."""
    if not item.strip() or not isinstance(row["question"], str) or not row["question"].strip():
        raise ValueError("A review packet requires an item identifier and a question")
    return {
        "item": item,
        "question": row["question"],
        **evaluation_response_fields(row),
        "citations": evaluation_citation_fields(row),
        "published_answers": reference["published_answers"],
        "published_evidence": reference["published_evidence"],
        **({"published_question_rubric": reference["published_question_rubric"]}
           if "published_question_rubric" in reference else {}),
    }
