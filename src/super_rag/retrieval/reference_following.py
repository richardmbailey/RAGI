"""Bounded document-internal reference following walking skeleton."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.contracts.base import SHA256_PATTERN
from super_rag.retrieval.internal_reference_contracts import (
    DocumentInternalReferenceObservation,
    ReferenceAttachmentRecord,
    ReferenceCandidateMethod,
    ReferenceDirection,
    ReferenceLimitation,
    ReferenceMentionSpan,
    ReferenceResolutionDecision,
    ReferenceResolutionStatus,
    ReferenceTargetAnchor,
    ReferenceTargetCandidate,
    ReferenceTargetKind,
    ReferenceTraversalPolicy,
    ReferenceTraversalRecord,
    ReferenceTraversalStep,
    ReferenceUnresolvedReason,
    RelatedContextEnvelope,
    SemanticReferenceProposal,
)


class ReferenceTargetPassage(BaseModel):
    """One authenticated, access-scoped passage inside a referenced target."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    anchor_id: str = Field(min_length=1, max_length=500)
    representation_id: str = Field(min_length=1, max_length=500)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    text: str = Field(min_length=1, max_length=1_000_000)
    text_digest: str = Field(pattern=SHA256_PATTERN)
    access_scope: tuple[str, ...] = Field(min_length=1, max_length=100)
    source_order: int = Field(ge=0)

    @model_validator(mode="after")
    def _passage_is_closed(self) -> ReferenceTargetPassage:
        if text_digest(self.text) != self.text_digest:
            raise ValueError("reference target passage text digest differs")
        if len(self.source_leaf_ids) != len(set(self.source_leaf_ids)):
            raise ValueError("reference target passage repeats a source leaf")
        if len(self.access_scope) != len(set(self.access_scope)):
            raise ValueError("reference target passage repeats an access-scope value")
        return self


@dataclass(frozen=True, slots=True)
class ReferenceFollowResult:
    traversal: ReferenceTraversalRecord
    selected_passages: tuple[ReferenceTargetPassage, ...]
    attachments: tuple[ReferenceAttachmentRecord, ...]
    limitations: tuple[ReferenceLimitation, ...]
    target_kinds: tuple[ReferenceTargetKind, ...] = ()
    resolution_methods: tuple[str, ...] = ()


class RecordedReferenceSemanticProvider:
    """Deterministic semantic boundary with runner-owned candidate aliases."""

    def __init__(
        self,
        *,
        proposals_by_mention: Mapping[str, SemanticReferenceProposal],
        selected_anchor_ids_by_mention: Mapping[str, str] | None = None,
        decisions_by_mention: Mapping[str, ReferenceResolutionDecision] | None = None,
        candidates_by_mention: Mapping[str, tuple[ReferenceTargetCandidate, ...]] | None = None,
    ) -> None:
        self.proposals_by_mention = MappingProxyType(dict(proposals_by_mention))
        self.selected_anchor_ids_by_mention = MappingProxyType(
            dict(selected_anchor_ids_by_mention or {})
        )
        self.decisions_by_mention = MappingProxyType(dict(decisions_by_mention or {}))
        self.candidates_by_mention = MappingProxyType(dict(candidates_by_mention or {}))

    def propose(self, mention: ReferenceMentionSpan) -> SemanticReferenceProposal | None:
        return self.proposals_by_mention.get(mention.mention_id)

    def resolve(
        self,
        *,
        mention: ReferenceMentionSpan,
        candidates: tuple[ReferenceTargetCandidate, ...],
        candidate_set_digest: str,
    ) -> ReferenceResolutionDecision:
        recorded = self.decisions_by_mention.get(mention.mention_id)
        if recorded is not None:
            return recorded
        selected_anchor_id = self.selected_anchor_ids_by_mention.get(mention.mention_id)
        selected = next(
            (item for item in candidates if item.anchor_id == selected_anchor_id),
            None,
        )
        if selected is None:
            return ReferenceResolutionDecision(
                decision_id=f"reference-decision:{mention.mention_id}:unresolved",
                mention_id=mention.mention_id,
                candidate_set_digest=candidate_set_digest,
                status=ReferenceResolutionStatus.unresolved,
                candidate_aliases=tuple(item.candidate_alias for item in candidates),
                selected_candidate_alias=None,
                unresolved_reason=ReferenceUnresolvedReason.no_candidate,
                explanation="No runner-supplied candidate was selected.",
                resolver_profile_id="recorded-reference-semantic.v1",
            )
        return ReferenceResolutionDecision(
            decision_id=f"reference-decision:{mention.mention_id}:resolved",
            mention_id=mention.mention_id,
            candidate_set_digest=candidate_set_digest,
            status=ReferenceResolutionStatus.resolved,
            candidate_aliases=tuple(item.candidate_alias for item in candidates),
            selected_candidate_alias=selected.candidate_alias,
            unresolved_reason=None,
            explanation="The recorded semantic boundary selected one runner-owned alias.",
            resolver_profile_id="recorded-reference-semantic.v1",
        )


class RecordedTargetPassageSelector:
    """Deterministic stand-in for bounded retrieval within one resolved target."""

    def __init__(self, *, evidence_ids_by_anchor: Mapping[str, tuple[str, ...]]) -> None:
        self.evidence_ids_by_anchor = MappingProxyType(dict(evidence_ids_by_anchor))

    def select(
        self,
        *,
        anchor: ReferenceTargetAnchor,
        passages: tuple[ReferenceTargetPassage, ...],
        maximum_hits: int,
    ) -> tuple[ReferenceTargetPassage, ...]:
        requested = self.evidence_ids_by_anchor.get(anchor.anchor_id, ())
        if len(requested) != len(set(requested)):
            raise ValueError("reference passage selection repeats an evidence identity")
        if len(requested) > maximum_hits:
            raise ValueError("reference passage selection exceeds its scoped hit bound")
        by_id = {item.evidence_id: item for item in passages}
        if len(by_id) != len(passages) or any(item not in by_id for item in requested):
            raise ValueError("reference passage selector named an unknown or duplicate passage")
        return tuple(by_id[item] for item in requested)


class InMemoryReferenceFollower:
    """Follow one bounded wave of native and semantically proposed references."""

    def __init__(
        self,
        *,
        anchors: tuple[ReferenceTargetAnchor, ...],
        native_observations: tuple[DocumentInternalReferenceObservation, ...],
        target_passages: tuple[ReferenceTargetPassage, ...],
        semantic_provider: RecordedReferenceSemanticProvider,
        passage_selector: RecordedTargetPassageSelector,
    ) -> None:
        self.anchors = _unique_map(anchors, key=lambda item: item.anchor_id, label="anchor")
        self.native_observations = _unique_map(
            native_observations,
            key=lambda item: item.mention.mention_id,
            label="native reference mention",
        )
        self.target_passages = tuple(target_passages)
        self.semantic_provider = semantic_provider
        self.passage_selector = passage_selector

    def follow(
        self,
        *,
        request_id: str,
        requirement_id: str,
        origin_evidence_id: str,
        origin_anchor_id: str,
        source_text: str,
        mentions: tuple[ReferenceMentionSpan, ...],
        allowed_access_scope: frozenset[str],
        policy: ReferenceTraversalPolicy,
        wave: int = 1,
    ) -> ReferenceFollowResult:
        if policy.mode.value != "outgoing_only":
            raise ValueError("this reference follower is the outgoing-only ordinary path")
        if len(mentions) > policy.maximum_mentions:
            raise ValueError("reference traversal exceeds its mention bound")
        if len({item.mention_id for item in mentions}) != len(mentions):
            raise ValueError("reference traversal repeats a mention")
        if wave < 1 or wave > policy.maximum_waves:
            raise ValueError("reference traversal wave exceeds its policy")
        source_digest = text_digest(source_text)
        for mention in mentions:
            if mention.source_text_digest != source_digest:
                raise ValueError("reference mention source text digest differs")
            if source_text[mention.start_char : mention.end_char] != mention.mention_text:
                raise ValueError("reference mention offsets do not match the source text")

        steps: list[ReferenceTraversalStep] = []
        selected_passages: list[ReferenceTargetPassage] = []
        attachments: list[ReferenceAttachmentRecord] = []
        limitations: list[ReferenceLimitation] = []
        selected_targets: set[str] = set()
        context_characters = 0

        for mention in mentions:
            native = self.native_observations.get(mention.mention_id)
            proposal = self.semantic_provider.propose(mention)
            if native is not None:
                if native.mention != mention:
                    raise ValueError("native reference mention differs from the request span")
                anchor = self.anchors.get(native.selected_anchor_id)
                if anchor is None:
                    raise ValueError("native reference names an unknown anchor")
                if native.target_kind != anchor.target_kind:
                    raise ValueError("native reference target kind differs from its anchor")
                direction = native.direction
            else:
                if proposal is None or not proposal.material:
                    limitations.append(
                        ReferenceLimitation(
                            mention_id=mention.mention_id,
                            reason=ReferenceUnresolvedReason.not_material,
                            public_message="The reference was not selected as material context.",
                            candidate_count=0,
                        )
                    )
                    continue
                _validate_proposal(
                    proposal,
                    mention=mention,
                    requirement_id=requirement_id,
                    origin_evidence_id=origin_evidence_id,
                )
                candidates = self.semantic_provider.candidates_by_mention.get(
                    mention.mention_id,
                    self._candidates(mention, proposal),
                )
                candidate_set_digest = canonical_digest(
                    [item.model_dump(mode="json") for item in candidates]
                )
                decision = self.semantic_provider.resolve(
                    mention=mention,
                    candidates=candidates,
                    candidate_set_digest=candidate_set_digest,
                )
                if decision.candidate_set_digest != candidate_set_digest:
                    raise ValueError("reference decision candidate set digest differs")
                if decision.mention_id != mention.mention_id:
                    raise ValueError("reference decision belongs to another mention")
                aliases = tuple(item.candidate_alias for item in candidates)
                if decision.candidate_aliases != aliases:
                    raise ValueError("reference decision candidate set aliases differ")
                if decision.status != ReferenceResolutionStatus.resolved:
                    limitations.append(
                        ReferenceLimitation(
                            mention_id=mention.mention_id,
                            reason=decision.unresolved_reason
                            or ReferenceUnresolvedReason.no_candidate,
                            public_message="The referenced target could not be resolved safely.",
                            candidate_count=len(candidates),
                        )
                    )
                    continue
                selected_candidate = next(
                    item
                    for item in candidates
                    if item.candidate_alias == decision.selected_candidate_alias
                )
                anchor = self.anchors[selected_candidate.anchor_id]
                direction = selected_candidate.direction
                if (
                    proposal.expected_direction != ReferenceDirection.unknown
                    and proposal.expected_direction != direction
                ):
                    raise ValueError(
                        "semantic reference direction differs from authenticated source order"
                    )

            _validate_anchor_scope(anchor, mention=mention, policy=policy)
            if anchor.anchor_id == origin_anchor_id:
                raise ValueError("reference traversal detected a self-link or cycle")
            if anchor.anchor_id in selected_targets:
                raise ValueError("reference traversal detected a repeated target cycle")
            if len(selected_targets) >= policy.maximum_targets:
                raise ValueError("reference traversal exceeds its target bound")

            expected_direction = _direction(mention.source_order, anchor.source_order_start)
            if direction != expected_direction:
                raise ValueError("reference direction differs from authenticated source order")
            available = tuple(
                item
                for item in self.target_passages
                if item.anchor_id == anchor.anchor_id
                and item.generation_id == anchor.generation_id
                and item.document_id == anchor.document_id
            )
            scoped = tuple(
                item for item in available if frozenset(item.access_scope) == allowed_access_scope
            )
            if available and not scoped:
                limitations.append(
                    ReferenceLimitation(
                        mention_id=mention.mention_id,
                        reason=ReferenceUnresolvedReason.inaccessible,
                        public_message=(
                            "The referenced target is outside the admitted access scope."
                        ),
                        candidate_count=len(available),
                    )
                )
                continue
            selected_target_passages = self.passage_selector.select(
                anchor=anchor,
                passages=scoped,
                maximum_hits=policy.maximum_scoped_target_hits,
            )
            selected_character_count = sum(len(item.text) for item in selected_target_passages)
            if not selected_target_passages:
                limitations.append(
                    ReferenceLimitation(
                        mention_id=mention.mention_id,
                        reason=ReferenceUnresolvedReason.scoped_retrieval_empty,
                        public_message="No bounded passage was selected inside the referenced target.",
                        candidate_count=len(scoped),
                    )
                )
                continue
            if context_characters + selected_character_count > policy.maximum_context_characters:
                raise ValueError("reference traversal exceeds its context character bound")

            step_seed = {
                "request_id": request_id,
                "mention_id": mention.mention_id,
                "origin_anchor_id": origin_anchor_id,
                "target_anchor_id": anchor.anchor_id,
            }
            step = ReferenceTraversalStep(
                step_id="reference-step:" + canonical_digest(step_seed).removeprefix("sha256:"),
                mention_id=mention.mention_id,
                source_anchor_id=origin_anchor_id,
                target_anchor_id=anchor.anchor_id,
                edge_id="reference-edge:"
                + canonical_digest({**step_seed, "direction": direction.value}).removeprefix(
                    "sha256:"
                ),
                direction=direction,
                wave=wave,
                disposition="selected",
                source_order_from=mention.source_order,
                source_order_to=anchor.source_order_start,
            )
            envelope = RelatedContextEnvelope(
                envelope_id="related-context:"
                + canonical_digest(
                    {
                        **step_seed,
                        "evidence_ids": [item.evidence_id for item in selected_target_passages],
                    }
                ).removeprefix("sha256:"),
                generation_id=anchor.generation_id,
                document_id=anchor.document_id,
                requirement_id=requirement_id,
                origin_evidence_id=origin_evidence_id,
                mention_id=mention.mention_id,
                target_anchor_id=anchor.anchor_id,
                relation_label=f"refers to {anchor.canonical_label}",
                origin_source_leaf_ids=mention.source_leaf_ids,
                target_source_leaf_ids=_ordered_unique(
                    leaf for item in selected_target_passages for leaf in item.source_leaf_ids
                ),
                target_representation_ids=_ordered_unique(
                    item.representation_id for item in selected_target_passages
                ),
                target_context_character_count=selected_character_count,
                access_scope=tuple(sorted(allowed_access_scope)),
            )
            attachments.append(
                ReferenceAttachmentRecord(
                    attachment_id="reference-attachment:"
                    + canonical_digest(
                        {"envelope_id": envelope.envelope_id, "step_id": step.step_id}
                    ).removeprefix("sha256:"),
                    request_id=request_id,
                    envelope=envelope,
                    traversal_step_ids=(step.step_id,),
                    selected_evidence_ids=tuple(
                        item.evidence_id for item in selected_target_passages
                    ),
                    omitted_target_count=len(scoped) - len(selected_target_passages),
                    context_character_count=selected_character_count,
                    policy_digest=policy.digest,
                )
            )
            steps.append(step)
            selected_targets.add(anchor.anchor_id)
            selected_passages.extend(selected_target_passages)
            context_characters += selected_character_count

        generation_ids = {item.generation_id for item in mentions}
        generation_id = next(iter(generation_ids)) if len(generation_ids) == 1 else ""
        if not generation_id:
            raise ValueError("reference mentions must belong to one corpus generation")
        traversal = ReferenceTraversalRecord(
            record_id="reference-traversal:"
            + canonical_digest(
                {
                    "request_id": request_id,
                    "policy_digest": policy.digest,
                    "step_ids": [item.step_id for item in steps],
                }
            ).removeprefix("sha256:"),
            request_id=request_id,
            generation_id=generation_id,
            policy=policy,
            policy_digest=policy.digest,
            steps=tuple(steps),
            context_character_count=context_characters,
        )
        return ReferenceFollowResult(
            traversal=traversal,
            selected_passages=tuple(selected_passages),
            attachments=tuple(attachments),
            limitations=tuple(limitations),
        )

    def _candidates(
        self,
        mention: ReferenceMentionSpan,
        proposal: SemanticReferenceProposal,
    ) -> tuple[ReferenceTargetCandidate, ...]:
        anchors = [
            item
            for item in self.anchors.values()
            if item.generation_id == mention.generation_id
            and item.document_id == mention.document_id
            and (
                proposal.expected_target_kind is None
                or item.target_kind == proposal.expected_target_kind
            )
            and (
                proposal.target_description.casefold()
                in {alias.casefold() for alias in item.exact_aliases}
                or mention.mention_text.casefold()
                in {alias.casefold() for alias in item.exact_aliases}
            )
        ]
        anchors.sort(key=lambda item: (item.source_order_start, item.anchor_id))
        return tuple(
            ReferenceTargetCandidate(
                candidate_alias=f"target-{rank}",
                mention_id=mention.mention_id,
                anchor_id=anchor.anchor_id,
                document_id=anchor.document_id,
                target_kind=anchor.target_kind,
                label=anchor.canonical_label,
                method=ReferenceCandidateMethod.exact_alias,
                native_rank=rank,
                native_score=1.0,
                direction=_direction(mention.source_order, anchor.source_order_start),
                source_order_start=anchor.source_order_start,
            )
            for rank, anchor in enumerate(anchors, start=1)
        )


def _validate_proposal(
    proposal: SemanticReferenceProposal,
    *,
    mention: ReferenceMentionSpan,
    requirement_id: str,
    origin_evidence_id: str,
) -> None:
    if proposal.requirement_id != requirement_id or proposal.evidence_id != origin_evidence_id:
        raise ValueError("semantic reference proposal belongs to another request scope")
    if proposal.mention_id != mention.mention_id:
        raise ValueError("semantic reference proposal belongs to another mention")
    if (
        proposal.quoted_mention != mention.mention_text
        or proposal.quoted_mention_digest != mention.mention_text_digest
    ):
        raise ValueError("semantic reference proposal changed the authenticated mention span")


def _validate_anchor_scope(
    anchor: ReferenceTargetAnchor,
    *,
    mention: ReferenceMentionSpan,
    policy: ReferenceTraversalPolicy,
) -> None:
    if anchor.generation_id != mention.generation_id:
        raise ValueError("reference target belongs to another corpus generation")
    if policy.require_same_document and anchor.document_id != mention.document_id:
        raise ValueError("reference target belongs to another document")


def _direction(source_order: int, target_order: int) -> ReferenceDirection:
    if target_order > source_order:
        return ReferenceDirection.forward
    if target_order < source_order:
        return ReferenceDirection.backward
    return ReferenceDirection.same_position


def _ordered_unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


_RecordT = TypeVar("_RecordT")


def _unique_map(
    items: tuple[_RecordT, ...],
    *,
    key: Callable[[_RecordT], str],
    label: str,
) -> dict[str, _RecordT]:
    result = {key(item): item for item in items}
    if len(result) != len(items):
        raise ValueError(f"reference follower repeats a {label}")
    return result


__all__ = [
    "InMemoryReferenceFollower",
    "RecordedReferenceSemanticProvider",
    "RecordedTargetPassageSelector",
    "ReferenceFollowResult",
    "ReferenceTargetPassage",
]
