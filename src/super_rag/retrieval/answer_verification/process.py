"""Independent decisions on the submitted answer. No policy or storage authority in the model."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from super_rag.retrieval import semantic_answer_slice as answers
from super_rag.retrieval.associative_evidence import session as study
from super_rag.retrieval.associative_evidence.policy import digest, exact_digest
from super_rag.retrieval.contracts import canonical_digest
from super_rag.retrieval.publication_credit import close_publication_credits
from super_rag.semantic.runtime import SemanticInvalidOutputError, invocation_receipt

from .material import prepare
from .review import Submission, review_contract
from .validation import InvalidReviewError, Judgement, assess


@dataclass(frozen=True)
class Checked:
    readings: tuple[Judgement, ...]
    problems: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return all(row.outcome == "complete" for row in self.readings)


@dataclass
class Verification:
    session: study.Session
    prefix: str
    pack: answers.SemanticEvidencePack
    evidence: dict[str, answers.SemanticAnswerSliceEvidence]
    claims: answers.SemanticClaimExtractionProposal
    invocations: list[str]
    inherited: tuple[str, ...]
    layout: bool
    limit: int
    alternative: answers.SemanticAnswerDraftProposal | None = field(init=False, default=None)
    _last: Checked | None = field(init=False, default=None)
    _approved: str | None = field(init=False, default=None)

    def _scope_digest(self) -> str:
        return digest(
            self.session.scope(),
            self.pack.model_dump(mode="json"),
            {key: p.model_dump(mode="json") for key, p in self.evidence.items()},
        )

    def _binding(self, draft: answers.SemanticAnswerDraftProposal) -> str:
        return digest(
            self._scope_digest(),
            draft.model_dump(mode="json"),
            self.alternative.model_dump(mode="json") if self.alternative else None,
            self.claims.model_dump(mode="json"),
            self.inherited,
            self.layout,
            self.limit,
            self.invocations,
        )

    @property
    def inventory(self) -> dict[str, answers.SemanticClaimProposal]:
        return {claim.claim_alias: claim for claim in self.claims.claims}

    def _read(
        self,
        packet: Submission,
        draft: answers.SemanticAnswerDraftProposal,
        *,
        challenge: bool,
        serial: int,
    ) -> Judgement:
        current = self.session
        phase = "challenge" if challenge else "support"
        context = current.context is not None
        version, schema = review_contract(context)
        instructions = ""
        if context:
            from super_rag.retrieval.evidence_context import grounding
            from super_rag.retrieval.evidence_context.binding import guide

            instructions = grounding.RULES + guide(current.context_reading, set(self.evidence))
        task = packet.invocation(
            current.request,
            f"{self.prefix}:verify:{phase}:{serial}",
            current.cancellation,
            challenge=challenge,
            repair=instructions,
        )
        runtime = current.runtime
        current.guard()
        result = runtime.invoke(task)
        current.guard()
        if (
            task.input_digest() != result.input_digest
            or result.request_id != current.request
            or result.task_id != task.task_id
            or type(result.proposal) is not schema
            or not result.raw_output_json
            or exact_digest(result.raw_output_json) != result.output_digest
            or result.proposal != schema.model_validate_json(result.raw_output_json)
            or result.attempt_count != 1
            or result.invocation_digest
            != invocation_receipt(
                current.request,
                task.task_id,
                task.input_digest(),
                result.output_digest,
                result.provenance,
                result.attempt_count,
            )
            or result.invocation_digest in self.invocations
            or result.provenance.execution_identity != runtime.provider.identity
            or result.provenance.task_contract_version != version
            or result.provenance.prompt_version != version
            or result.provenance.output_schema_version != version
            or current.reviews.get(result.invocation_digest)
            != {x.source_artifact_id for x in packet.evidence}
        ):
            raise ValueError("independent review receipt changed")
        self.invocations.append(result.invocation_digest)
        proposal = result.proposal
        if context:
            if not isinstance(proposal, grounding.ContextReview):
                raise InvalidReviewError("Missing local source checks.")
            proposal = grounding.ground(proposal, current.context_reading, self.inventory, self.evidence)
        checked = assess(
            draft, proposal, packet.concerns, comparing=packet.alternative is not None
        )
        closed = close_publication_credits(checked.factual, draft, self.inventory, self.evidence)
        if closed != checked.factual:
            checked = replace(checked, factual=closed, issues=checked.issues + closed.reasons)
        study.observe(
            "judgement",
            dict(
                phase=phase,
                serial=serial,
                input=task.input_digest(),
                output=result.output_digest,
                receipt=result.invocation_digest,
                eligible=checked.acceptable,
                rejected=closed.unsupported_unit_indexes,
                issues=checked.issues,
                outcome=checked.outcome,
                preferred=checked.preferred,
            ),
        )
        return checked

    def check(
        self,
        draft: answers.SemanticAnswerDraftProposal,
        serial: int,
        concerns: tuple[str, ...] = (),
    ) -> Checked:
        self._last = None
        self._approved = None
        current = self.session
        current.guard()
        if (
            not current.verification
            or current.verification_source != self._scope_digest()
            or current.packs.get(self.pack.pack_digest)
            != {k: p.source_artifact_id for k, p in self.evidence.items()}
            or self.pack.question_digest != exact_digest(current.question)
        ):
            raise ValueError("verification scope changed")
        # Preserve the evidence order that the writer and the original factual check received.
        ordered = {key: self.evidence[key] for key in self.pack.evidence_aliases}
        if len(ordered) != len(self.pack.evidence_aliases) or ordered != self.evidence:
            raise ValueError("fitted passage order is not a permutation of the evidence")
        packet = prepare(current.question, draft, self.inventory, ordered, concerns, self.layout)
        if self.alternative:
            other = prepare(
                current.question, self.alternative, self.inventory, ordered, (), self.layout
            )
            packet = replace(packet, alternative=dict(units=other.units, notes=other.notes))
        study.observe(
            "candidate",
            dict(
                serial=serial,
                draft=draft.model_dump(mode="json"),
                pack=self.pack.pack_digest,
                units=packet.units,
                notes=packet.notes,
                alternative=packet.alternative,
                claims=packet.claims,
                concerns=concerns,
            ),
        )
        try:
            readings = tuple(
                self._read(packet, draft, challenge=critical, serial=serial)
                for critical in (False, True)
            )
        except (InvalidReviewError, SemanticInvalidOutputError) as exc:
            study.observe("unverified", dict(serial=serial, error=type(exc).__name__))
            raise answers._incomplete_review("factual") from exc
        issues = tuple(issue for row in readings for issue in row.issues)
        self._last = Checked(readings, issues)
        if not issues:
            self._approved = self._binding(draft)
        return self._last

    def release(
        self,
        draft: answers.SemanticAnswerDraftProposal,
        checked: Checked,
    ) -> answers.SemanticVerticalAnswer:
        if (
            self._last is not checked
            or self._approved != self._binding(draft)
            or self.session.verification_source != self._scope_digest()
            or len(checked.readings) != 2
            or not all(r.acceptable for r in checked.readings)
        ):
            raise answers.SemanticAnswerRejectedError("The proposed answer lacks verified support.")
        current = self.session
        current.guard()
        factual = checked.readings[-1].factual
        partial = not checked.complete or bool(self.inherited)
        action = "publish_partial" if partial else "accept"
        limitations = tuple(dict.fromkeys(self.inherited + draft.limitations))
        usefulness = answers.SemanticUsefulnessReviewProposal(
            action=action,
            reasons=tuple(r.factual.reasons[0] for r in checked.readings),
        )
        shortfalls = tuple(
            answers._shortfall(
                category="missing_evidence",
                message=note,
                visibility="evidence",
                origin_task="usefulness_review",
                validated_action=action,
                evidence_pack_digest=self.pack.pack_digest,
                answer_contract_digest=self.pack.answer_contract_digest,
            )
            for note in limitations
            if partial
        )
        checkpoint = answers._release_checkpoint(
            pack=self.pack,
            claims=self.claims,
            draft=draft,
            review=factual,
            claim_by_alias=self.inventory,
            evidence_by_alias=self.evidence,
            invocation_digests=tuple(self.invocations),
            review_invocation_digest=self.invocations[-1],
            semantic_profile_id=current.runtime.semantic_profile_id,
            material_requirement_aliases=set(self.pack.requirement_aliases),
            evidence_limitations=limitations,
            shortfalls=shortfalls,
            preserve_answer_layout=self.layout,
            maximum_output_characters=self.limit,
        )
        answer = answers.SemanticVerticalAnswer(
            answer_text=checkpoint.answer_text,
            evidence_pack=self.pack,
            claims=self.claims,
            draft=draft,
            factual_review=factual,
            usefulness_review=usefulness,
            assurance_bindings=checkpoint.assurance_bindings,
            audit_passed=True,
            invocation_digests=tuple(self.invocations),
            terminal_outcome="partial_answer" if partial else "completed",
            user_message="The answer covers the supported parts of the question."
            if partial
            else None,
            release_checkpoint_digest=checkpoint.checkpoint_digest,
            evidence_limitations=limitations,
            shortfalls=shortfalls,
        )
        current.guard()
        if self._binding(draft) != self._approved:
            raise ValueError("reviewed material changed")
        self._approved = None
        current.authorised = canonical_digest(answer.model_dump(mode="json"))
        study.observe(
            "verified",
            dict(digest=current.authorised, action=action, checkpoint=checkpoint.checkpoint_digest),
        )
        return answer
