"""Project reviewed paragraphs into the existing Chat release and citation format."""

from __future__ import annotations

from typing import TYPE_CHECKING

from super_rag.retrieval import semantic_answer_slice as answers
from super_rag.retrieval.associative_evidence import session as study
from super_rag.retrieval.associative_evidence.policy import digest
from super_rag.retrieval.citation_windows import CITATION_EXCERPT_LIMIT
from super_rag.retrieval.contracts import canonical_digest
from super_rag.retrieval.direct_scientific_answers import modes as direct_modes

from .checks import source_groups
from .writer import ordered

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .review import Reading
    from .writer import Draft, Evidence


def references(
    candidate: Draft,
    sources: Mapping[str, Evidence],
) -> tuple[answers.SemanticClaimExtractionProposal, tuple[tuple[str, ...], ...]]:
    """A location is a pointer to inspected originals. Never join text to manufacture a quote."""
    for compact in (False, True):
        local = tuple(
            source_groups(p.sources, sources, compact=compact) for p in candidate.paragraphs
        )
        groups = tuple(dict.fromkeys(group for part in local for group in part))
        if len(groups) <= answers.MAXIMUM_SEMANTIC_CLAIMS:
            break
    else:
        raise ValueError("too many distinct citation groups for Chat")

    def highlight(group: tuple[str, ...]) -> str:
        # Keep all original contexts and their order. A supporting passage can
        # exceed the excerpt limit without preventing a readable primary quote.
        texts = tuple(sources[a].source_text for a in group)
        for limit in (CITATION_EXCERPT_LIMIT, 8000):
            for text in texts:
                if text.strip() and len(text) <= limit:
                    return text
        raise ValueError("no complete original fits the quotation record")

    links = {
        group: answers.SemanticClaimProposal(
            claim_alias=f"C{i}",
            text=sources[group[0]].citation_label,
            exact_quote=highlight(group),
            evidence_aliases=group,
        )
        for i, group in enumerate(groups, 1)
    }
    return answers.SemanticClaimExtractionProposal(claims=tuple(links.values())), tuple(
        tuple(links[group].claim_alias for group in part) for part in local
    )


def release(
    current: study.Session,
    pack: answers.SemanticEvidencePack,
    sources: Mapping[str, Evidence],
    checked: Reading,
    invocations: tuple[str, ...],
    inherited: tuple[str, ...],
    limit: int,
) -> answers.SemanticVerticalAnswer:
    current.guard()
    rows = ordered(current, pack, sources)
    if current.direct_answer in direct_modes.BOUNDED:
        from .preview import prepare

        shown = prepare(current, checked.draft, sources, limit)
        if not shown.identity or checked.display != shown.identity:
            raise answers.SemanticAnswerRejectedError("the approved presentation changed")
    elif checked.display is not None:
        raise answers.SemanticAnswerRejectedError("unexpected presentation")
    paragraphs = checked.draft.paragraphs
    review = checked.review
    if (
        current.direct_answer not in direct_modes.PUBLISH
        or current.authorised
        or not checked.sound
        or not invocations
        or checked.receipt != invocations[-1]
        or current.reviews.get(checked.receipt) != {e.source_artifact_id for e in rows}
        or checked.seal
        != digest(
            current.verification_source,
            checked.draft.model_dump(mode="json"),
            review.model_dump(mode="json"),
            checked.receipt,
            checked.defects,
            checked.earlier,
            invocations,
            inherited,
            limit,
            *((checked.display,) if checked.display is not None else ()),
        )
    ):
        raise answers.SemanticAnswerRejectedError("no matching scientific approval")
    try:
        claims, parts = references(checked.draft, sources)
    except ValueError as exc:
        raise answers.SemanticAnswerRejectedError(
            "the citation record cannot represent the originals"
        ) from exc
    # The legacy unit type requires a nonempty scope. These are routing tags only.
    # No per-requirement success is inferred from their presence.
    draft = answers.SemanticAnswerDraftProposal(
        units=tuple(
            answers.SemanticAnswerDraftUnit(
                text=p.text,
                claim_aliases=aliases,
                requirement_aliases=tuple(
                    c.requirement_alias
                    for c in pack.requirement_coverage
                    if set(c.evidence_aliases).intersection(p.sources)
                )
                or pack.requirement_aliases,
                unit_kind="explanation",
            )
            for p, aliases in zip(paragraphs, parts, strict=True)
        )
    )
    factual = answers.SemanticFactualReviewProposal(
        accepted=True,
        reasons=(review.explanation,),
        unit_reviews=tuple(
            answers.SemanticUnitFactualReview(
                unit_index=i,
                decision="supported",
                claim_aliases=u.claim_aliases,
                reasons=(finding.reason,),
            )
            for i, (u, finding) in enumerate(zip(draft.units, review.paragraphs, strict=True))
        ),
    )
    partial = review.decision == "partial" or bool(inherited or pack.unresolved_requirement_aliases)
    action = "publish_partial" if partial else "accept"
    usefulness = answers.SemanticUsefulnessReviewProposal(
        action=action, reasons=(review.explanation,)
    )
    shortfalls = tuple(
        answers._shortfall(
            category="missing_evidence",
            message=note,
            visibility="evidence",
            origin_task="factual_review",
            validated_action=action,
            evidence_pack_digest=pack.pack_digest,
            answer_contract_digest=pack.answer_contract_digest,
        )
        for note in inherited
    )
    checkpoint = answers._release_checkpoint(
        pack=pack,
        claims=claims,
        draft=draft,
        review=factual,
        claim_by_alias={c.claim_alias: c for c in claims.claims},
        evidence_by_alias=dict(sources),
        invocation_digests=invocations,
        review_invocation_digest=checked.receipt,
        semantic_profile_id=current.runtime.semantic_profile_id,
        material_requirement_aliases=set(),
        evidence_limitations=inherited,
        shortfalls=shortfalls,
        maximum_output_characters=limit,
    )
    expected = "\n\n".join(
        " ".join((p.text, *dict.fromkeys(sources[a].citation_label for a in p.sources)))
        for p in paragraphs
    )
    if checkpoint.answer_text != expected or any(
        b.unit_index != i
        or b.answer_text != p.text
        or b.evidence_aliases != p.sources
        or b.factual_review_invocation_digest != checked.receipt
        for i, (p, b) in enumerate(zip(paragraphs, checkpoint.assurance_bindings, strict=True))
    ):
        raise ValueError("reviewed paragraphs or references changed during projection")
    answer = answers.SemanticVerticalAnswer(
        answer_text=checkpoint.answer_text,
        evidence_pack=pack,
        claims=claims,
        draft=draft,
        factual_review=factual,
        usefulness_review=usefulness,
        assurance_bindings=checkpoint.assurance_bindings,
        audit_passed=True,
        invocation_digests=invocations,
        terminal_outcome="partial_answer" if partial else "completed",
        user_message="The answer covers the supported parts of the question." if partial else None,
        release_checkpoint_digest=checkpoint.checkpoint_digest,
        evidence_limitations=inherited,
        shortfalls=shortfalls,
    )
    current.guard()
    current.approved_display = checked.display
    current.authorised = canonical_digest(answer.model_dump(mode="json"))
    study.observe(
        "verified",
        dict(
            digest=current.authorised,
            action=action,
            checkpoint=checkpoint.checkpoint_digest,
            seal=checked.seal,
        ),
    )
    return answer
