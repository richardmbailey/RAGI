"""A single, optional view over the ordinary evidence. Nothing here can approve a claim."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from pydantic import BaseModel

from super_rag.retrieval.direct_scientific_answers import modes as direct_modes
from super_rag.retrieval.evidence_context.lines import Catalogue
from super_rag.retrieval.evidence_context.lines import Reading as ContextReading
from super_rag.retrieval.passage_search import PassageDecision
from super_rag.retrieval.semantic_answer_slice import (
    SemanticAnswerRequirement,
    SemanticAnswerSliceEvidence,
    SemanticEvidencePack,
    SemanticVerticalAnswer,
)
from super_rag.retrieval.sufficiency import FollowUpProposal
from super_rag.runtime.budget import BudgetLedger, RunnerStage
from super_rag.semantic.contracts import SemanticTaskKind
from super_rag.semantic.runtime import (
    SemanticCancellationError,
    SemanticInvocation,
    SemanticInvocationResult,
    SemanticRuntime,
    invocation_receipt,
)

from .activation import lead_order, note_order, propagate
from .dispatch import Controller, register, require_reader
from .graph import Graph, Passage
from .policy import digest, exact_digest
from .prompts import ADVICE, invocation, notes
from .search import account_search, choose
from .transport import current_transport

if TYPE_CHECKING:
    from super_rag.library.citation_presentation import CitationPresentationSource
    from super_rag.retrieval.direct_scientific_answers.exploration import Revisit
    from super_rag.retrieval.direct_scientific_answers.revision import Corrections


def observe(stage: str, data: dict[str, object]) -> None:
    """An isolated experiment can listen here. The application keeps no association history."""


@dataclass(frozen=True, slots=True)
class Original:
    document: str
    text: str
    label: str
    passage: Passage | None
    location: CitationPresentationSource | None = None


@dataclass(slots=True)
class Session:
    request: str
    question: str
    generation: str
    mode: str
    reader_id: str
    runtime: SemanticRuntime
    cancellation: threading.Event
    resolve: Callable[[str], Original]
    vector: Callable[[Passage], Sequence[float] | None]
    active: Callable[[], None]
    verification: bool = False
    context: Catalogue | None = None
    scientific_synthesis: bool = False
    direct_answer: str = "off"
    direct_order: tuple[str, ...] = ()
    corrections: Corrections | None = field(init=False, default=None, repr=False)
    approved_display: str | None = field(init=False, default=None)
    revisit: Revisit | None = field(init=False, default=None, repr=False)
    revisited: bool = field(init=False, default=False)
    direct_queries: set[str] = field(init=False, default_factory=set, repr=False)
    revisit_digest: str | None = field(init=False, default=None, repr=False)
    raw_responses: dict[str, str] = field(init=False, default_factory=dict, repr=False)
    _catalogue: Catalogue | None = field(init=False, default=None)
    _reading: ContextReading | None = field(init=False, default=None)
    _reading_digest: str | None = field(init=False, default=None)
    authorised: str | None = field(init=False, default=None)
    verification_source: str | None = field(init=False, default=None)
    _scope: tuple[str | bool, ...] = field(init=False)
    full_text_chat: bool = False
    additional_scientific_review: bool = False
    granted_chat_calls: int = field(default=0, init=False, repr=False)
    transport: Callable[[], None] = field(init=False)
    terminal: bool = field(init=False, default=False)
    control: Controller | None = field(init=False, default=None)
    graph: Graph | None = field(init=False, default=None)
    needs: dict[str, str] = field(init=False, default_factory=dict)
    aliases: dict[str, str] = field(init=False, default_factory=dict)
    packs: dict[str, dict[str, str]] = field(init=False, default_factory=dict)
    writers: dict[str, tuple[SemanticInvocation, str]] = field(init=False, default_factory=dict)
    reviews: dict[str, set[str]] = field(init=False, default_factory=dict)
    answer: SemanticVerticalAnswer | None = field(init=False, default=None)
    readings: set[tuple[str, ...]] = field(init=False, default_factory=set)

    attention: dict[str, float] = field(init=False, default_factory=dict)
    passes: list[int] = field(init=False, default_factory=list)
    waves: int = field(init=False, default=0)
    assessed: dict[str, str] = field(init=False, default_factory=dict)
    previous: tuple[str, ...] = field(init=False, default=())
    stopped: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        if self.additional_scientific_review and not self.full_text_chat:
            raise ValueError("additional scientific review requires full-text Chat")
        if self.full_text_chat:
            from .transport import check_chat_transport

            if self.direct_answer != "primary" or self.mode != "off" or self.direct_order:
                raise ValueError("application reading requires the full selected text")
            self.transport = check_chat_transport
        else:
            self.transport = current_transport()
        if (
            self.runtime.question_generation_guard
            or self.runtime.question_advice
            or self.runtime.question_reviewed
            or self.runtime.question_composed
            or self.runtime.question_capture
            or self.runtime.question_correction
        ):
            raise ValueError("another question owns this runtime")
        if self.mode not in {"fixed", "search", "activation"} and not (
            self.verification and self.mode == "off"
        ):
            raise ValueError("unrecognised evidence study")
        if self.direct_answer != "off" and (
            self.direct_answer not in direct_modes.REGISTERED
            or not self.verification or self.mode != "off" or self.scientific_synthesis
            or (self.direct_answer == "explore") != (self.context is not None)
        ):
            raise ValueError("unregistered direct study")
        if self.scientific_synthesis and (self.mode == "fixed" or self.context is None):
            raise ValueError("unregistered scientific evidence method")
        if self.context is not None and (
            not self.verification or (self.mode != "off" and not self.scientific_synthesis)
        ):
            raise ValueError("evidence context needs verified ordinary retrieval")
        self._catalogue = self.context
        self._scope = self.scope()
        if self.direct_answer in direct_modes.BOUNDED:
            from super_rag.retrieval.direct_scientific_answers.revision import Corrections

            self.corrections = Corrections(self._scope, per_step=self.direct_answer in direct_modes.STEPWISE)
            self.runtime.question_correction = self.reserve_correction
        self.guard()
        if self.mode != "off":
            register(self.runtime, self.reader_id)
        if self.verification:
            if self.direct_answer == "off":
                from super_rag.retrieval.answer_verification.review import register_review

                register_review(self.runtime, context=self.context is not None)
            self.runtime.question_composed = self.composed
        self.runtime.question_generation_guard = self.guard
        self.runtime.question_advice = self.advise
        self.runtime.question_reviewed = self.reviewed

    def reserve_correction(
        self, task: SemanticTaskKind, reason: str, detail: object, visit: object | None = None,
    ) -> bool:
        if self.corrections is None:
            raise ValueError("no registered revision allowance")
        return self.corrections.take(self, reason, task=task, detail=detail, visit=visit)

    def scope(self) -> tuple[str | bool, ...]:
        return (
            self.request,
            self.question,
            self.generation,
            self.mode,
            self.reader_id,
            self.verification,
        ) + (("review_questions",) if self.additional_scientific_review else ()) + (
            ("scientific_synthesis",) if self.scientific_synthesis else ()
        ) + (
            (self.direct_answer, *self.direct_order) if self.direct_answer != "off" else ()
        )

    @property
    def context_reading(self) -> ContextReading:
        from dataclasses import asdict

        if self.context is None or self._reading is None or self._reading_digest != digest(asdict(self._reading)):
            raise ValueError("missing or changed evidence context")
        return self._reading

    def guard(self) -> None:
        try:
            if self.direct_answer in direct_modes.BOUNDED and (
                not self.corrections or self.runtime.question_correction != self.reserve_correction
                or self.corrections.per_step != (self.direct_answer in direct_modes.STEPWISE)
            ):
                raise ValueError("changed correction authority")
            if self.context is not self._catalogue:
                raise ValueError("changed evidence context")
            if self.revisit_digest != (self.revisit.binding(self) if self.revisit else None) or (
                self.revisited and not self.revisit
            ):
                raise ValueError("the recorded search or earlier candidate changed")
            if self._reading_digest is not None:
                _ = self.context_reading
            if self._scope != self.scope() or (self.verification and self.runtime.deadline_expired):
                raise ValueError("the study request changed or expired")
            if self.terminal:
                raise ValueError("question has ended")
            if self.scientific_synthesis:
                from super_rag.retrieval.scientific_synthesis.policy import require_writer

                require_writer(self.runtime)
            if self.cancellation.is_set():
                raise SemanticCancellationError("question cancelled")
            self.transport()
            self.active()
            if self.full_text_chat:
                require_reader(self.runtime, self.reader_id, full_text_chat=True)
            else:
                require_reader(self.runtime, self.reader_id)
            if self.cancellation.is_set():
                raise SemanticCancellationError("question cancelled")
        except BaseException:
            self.terminal = True
            raise

    def bind(self, ledger: BudgetLedger, needs: Mapping[str, str]) -> None:
        self.guard()
        aliases = dict(needs) or {"question": "R1"}
        if self.control:
            if ledger is not self.control.ledger or aliases != self.needs:
                raise ValueError("another selection or allowance cannot extend this reading")
            return
        self.needs = aliases
        self.control = Controller(self.request, self.runtime, ledger, self.guard, observe)

    def _include(self, requirements: dict[str, str], passages: list[Passage]) -> tuple[str, ...]:
        if self.graph is None:
            self.graph = Graph(self.question, requirements, capacity=256)
        g = self.graph
        if set(g.requirements) != set(requirements):
            observe("skip", dict(reason="requirements changed"))
            return ()
        unseen = set(passages) - set(g.passages.values())
        if len(g.passages) + len(unseen) > g.capacity:
            observe("skip", dict(reason="graph full", count=len(unseen)))
            return ()
        added = g.extend(passages)
        rows = {k: row for k in added if (row := self.vector(g.passages[k])) is not None}
        if rows:
            try:
                g.vectors(rows)
            except ValueError:
                observe("skip", dict(reason="incompatible local vectors"))
        keys = {p: k for k, p in g.passages.items()}
        return tuple(dict.fromkeys(keys[p] for p in passages))

    def read(
        self, visible: tuple[str, ...], *, search: bool = False, previous: tuple[str, ...] = ()
    ) -> None:
        self.guard()
        if not self.control or not self.graph or not visible:
            return
        g = self.graph
        fingerprint = tuple(sorted(visible))
        if fingerprint not in self.readings:
            self.readings.add(fingerprint)
            task = invocation(
                self.request, g, visible, self.cancellation, previous,
                scientific_synthesis=self.scientific_synthesis,
            )
            result = self.control.read(task, search=search, two_readers=self.scientific_synthesis)
            if result:
                before = len(g.leads)
                g.read(result, visible=set(visible))
                if not search:
                    for i, unused in enumerate(g.leads[before:], before + 1):
                        self.log(
                            lead=i,
                            query=unused.query,
                            challenge=unused.challenge,
                            status="declined",
                            reason="writing only"
                            if self.mode == "fixed"
                            else "search finished before final reading",
                        )
                self.passes.extend([len(self.readings)] * (len(g.associations) - len(self.passes)))
        else:
            observe("skip", dict(reason="same passages", visible=visible))
        self.guard()
        snapshot = dict(**g.view(), visible=visible, for_search=search, passes=list(self.passes))
        self.attention = {}
        if self.mode == "activation":
            try:
                steps = propagate(g)
            except (ArithmeticError, ValueError):
                observe("skip", dict(reason="activation unavailable"))
            else:
                self.attention = steps[-1]
                snapshot["activation"] = steps
            self.guard()
        observe("reading", snapshot)

    def stop(self, reason: str) -> None:
        if not self.stopped:
            observe("stop", dict(wave=self.waves, reason=reason))
            self.stopped = True

    def log(self, **values: object) -> None:
        observe("search", dict(wave=self.waves, **values))

    def decision(
        self, proposal: FollowUpProposal, status: str, reason: str = "", **data: object
    ) -> None:
        self.log(
            proposal=proposal.proposal_id,
            query=proposal.query,
            status=status,
            reason=reason,
            documents=proposal.document_ids,
            **data,
        )

    def time_search(self, ledger: BudgetLedger):
        self.guard()
        return account_search(ledger, observe)

    def plan_discovery(
        self,
        *,
        ledger: BudgetLedger,
        requests: tuple[tuple[str, str, bool], ...],
        originals: Mapping[str, tuple[str, str]],
        inspected: Mapping[str, str],
        intervals: Mapping[str, tuple[int, int] | None] | None,
        prior_queries: tuple[str, ...],
        restrictions: Mapping[str, tuple[str, ...]],
        rounds: int,
        covered: bool = False,
    ) -> PassageDecision:
        """Only the exact material already assessed for this question may seed a wave."""
        self.guard()
        if self.mode == "fixed" or self.stopped or self.waves >= 2 or rounds < 1:
            self.stop("round limit")
            return PassageDecision("round_limit")
        if not inspected or not requests or ledger.available_for(RunnerStage.retrieval) <= 0:
            self.stop("no eligible reading or search time")
            return PassageDecision("unavailable")
        try:
            self.bind(ledger, {rid: f"R{i}" for i, (rid, _, _) in enumerate(requests, 1)})
            if set(originals) != set(inspected) or (
                intervals is not None and set(intervals) != set(inspected)
            ):
                raise ValueError("assessment set changed")
            rows = []
            for eid, text in inspected.items():
                source = self.resolve(eid)
                lo, hi = (intervals or {}).get(eid) or (0, len(source.text))
                if (
                    originals[eid] != (source.document, source.text)
                    or not 0 <= lo < hi <= len(source.text)
                    or source.text[lo:hi] != text
                ):
                    raise ValueError("inspected text changed")
                p = source.passage
                if p:
                    if p.key != eid or p.document != source.document or p.context != source.text:
                        raise ValueError("unmatched source occurrence")
                    rows.append(replace(p, start=lo, end=hi))
            self.waves += 1
            self.previous = prior_queries
            self.assessed = dict(inspected)
            shown = self._include({self.needs[rid]: label for rid, label, _ in requests}, rows)
            if not self.graph or not shown:
                self.stop("no source intervals to connect")
                return PassageDecision("no_sources")
            first = len(self.graph.leads)
            self.read(shown, search=True, previous=prior_queries)
            result = choose(
                self.graph,
                shown,
                self.needs,
                first,
                restrictions,
                self.log,
                covered=covered,
                order=lead_order(self.graph, first, self.attention) if self.attention else (),
            )
            self.guard()
            if not result.links:
                self.stop("no useful new lead")
            elif ledger.available_for(RunnerStage.retrieval) <= 0:
                for link in result.links:
                    self.decision(link.follow_up, "declined", "writing reserve")
                self.stop("writing reserve")
                return PassageDecision("reserved")
            return result
        except BaseException:
            self.terminal = True
            raise

    def reassessed(
        self,
        inspected: Mapping[str, str],
        referenced: Sequence[str],
        *,
        remaining: int,
        limited: bool,
        prior_queries: tuple[str, ...],
    ) -> bool:
        """Try again only when the assessor found something worth following."""
        self.guard()
        self.previous = prior_queries
        added = [k for k, v in inspected.items() if self.assessed.get(k) != v]
        useful = [k for k in added if k in referenced]
        observe(
            "reassessed",
            dict(
                wave=self.waves,
                added=added,
                referenced=useful,
                dropped=sorted(self.assessed.keys() - inspected.keys()),
                inspected=list(inspected),
            ),
        )
        if limited:
            self.stop("processing limit or writing reserve")
        elif not useful:
            self.stop("no newly referenced evidence")
        elif remaining <= 0 or self.waves >= 2:
            self.stop("round limit")
        return not self.stopped

    def fit(
        self,
        requirements: tuple[SemanticAnswerRequirement, ...],
        originals: Mapping[str, SemanticAnswerSliceEvidence],
        selected: tuple[SemanticAnswerSliceEvidence, ...],
        pack: SemanticEvidencePack,
    ) -> None:
        self.guard()
        aliases = {i.evidence_alias: i.source_artifact_id for i in selected}
        labels = {r.requirement_alias: r.description for r in requirements}
        if (
            not self.control
            or pack.question_digest != exact_digest(self.question)
            or pack.pack_digest != exact_digest(pack.rendered_text)
            or tuple(labels) != pack.requirement_aliases
            or tuple(self.needs.values()) != tuple(labels)
            or len(aliases) != len(selected)
            or len(pack.evidence_aliases) != len(aliases)
            or set(aliases) != set(pack.evidence_aliases)
            or (pack.pack_digest in self.packs and self.packs[pack.pack_digest] != aliases)
        ):
            raise ValueError("writer input changed")
        excerpts = pack.size_adjustment.excerpts if pack.size_adjustment else ()
        limits = {e.evidence_alias: e for e in excerpts}
        if len(limits) != len(excerpts) or not limits.keys() <= aliases.keys():
            raise ValueError("incorrect excerpt mapping")
        passages = []
        shortened: set[str] = set()
        by_alias = {item.evidence_alias: item for item in selected}
        aliases = {k: aliases[k] for k in pack.evidence_aliases}
        for alias in pack.evidence_aliases:
            item = by_alias[alias]
            eid = item.source_artifact_id
            prior = originals[alias]
            source = self.resolve(eid)
            if (
                prior.source_text != source.text
                or prior.source_digest != exact_digest(source.text)
                or item.document_id != source.document
                or item.generation_id != self.generation
                or item.citation_label != source.label
                or item.figure_interpretation
                or item.referenced_figure_observation
                or prior
                != item.model_copy(
                    update={"source_text": prior.source_text, "source_digest": prior.source_digest}
                )
            ):
                raise ValueError("source text, document or occurrence changed")
            lo, hi = 0, len(source.text)
            if alias in limits:
                interval = limits[alias]
                lo, hi = interval.start, interval.end
                if (
                    interval.source_digest != prior.source_digest
                    or interval.retained_digest != item.source_digest
                ):
                    raise ValueError("wrong source interval")
            if not (
                0 <= lo < hi <= len(source.text)
                and source.text[lo:hi] == item.source_text
                and item.source_digest == exact_digest(item.source_text)
            ):
                raise ValueError("selected text does not match its original")
            if self.context is not None and item.source_modality == "paragraph" and (
                lo != 0 or hi != len(source.text)
            ):
                shortened.add(alias)
            if source.passage:
                passages.append(replace(source.passage, start=lo, end=hi))
        if self.context is not None:
            from dataclasses import asdict

            from super_rag.retrieval.evidence_context.binding import writer_sources

            reading = self.context.fit(
                {a: (key, by_alias[a].source_text) for a, key in aliases.items()},
                shortened=frozenset(shortened),
            )
            self._reading = replace(reading, writer=writer_sources(by_alias))
            self._reading_digest = digest(asdict(self._reading))
            observe("context_fit", dict(
                pack=pack.pack_digest, clipped=self.context_reading.clipped,
                groups=[dict(parts=[(p.key, p.start, p.end) for p in g.parts],
                             before=g.before, after=g.after) for g in self.context_reading.groups],
            ))
        self.packs[pack.pack_digest] = aliases
        if self.verification:
            self.authorised = None
            self.verification_source = digest(
                self.scope(),
                pack.model_dump(mode="json"),
                {alias: p.model_dump(mode="json") for alias, p in by_alias.items()},
            )
        if self.mode == "off":
            observe(
                "fitted",
                dict(
                    ordered=list(aliases.items()),
                    pack=pack.pack_digest,
                    passages={},
                    excerpts=[x.model_dump(mode="json") for x in excerpts],
                ),
            )
            return
        visible = self._include(labels, passages)
        by_eid = {e: a for a, e in aliases.items() if list(aliases.values()).count(e) == 1}
        self.aliases = {
            k: by_eid[self.graph.passages[k].key]
            for k in visible
            if self.graph and self.graph.passages[k].key in by_eid
        }
        observe(
            "fitted",
            dict(
                ordered=list(aliases.items()),
                pack=pack.pack_digest,
                passages=self.aliases,
                excerpts=[x.model_dump(mode="json") for x in excerpts],
            ),
        )
        self.read(visible, previous=self.previous)

    def advise(self, task: SemanticInvocation) -> SemanticInvocation:
        self.guard()
        if task.request_id != self.request:
            raise ValueError("cross-question writer input")
        if self.direct_answer != "off":
            return task  # direct readers already received any checked line-order guide
        if self.context is not None:
            from super_rag.retrieval.evidence_context.binding import WRITER, disclosed, guide

            reading = self.context_reading
            visible = disclosed(reading, task)
            prompt = task.prompt + WRITER + guide(reading, visible)
            if self.scientific_synthesis:
                from super_rag.retrieval.scientific_synthesis.policy import WRITE

                prompt += WRITE
            binding = self.runtime.registrations[task.task_kind].for_invocation(task).binding
            if len(prompt) > binding.maximum_input_chars or len(prompt.encode()) > 100000:
                raise ValueError("context instructions exceed the writer budget")
            observe("context_advice", dict(task=task.task_id, visible=sorted(visible),
                    base=exact_digest(task.prompt), characters=len(prompt)-len(task.prompt)))
            task = task.model_copy(update={"prompt": prompt})
        if not self.graph or not self.aliases:
            return task
        shown = {
            d.source_artifact_id
            for d in task.source_disclosures
            if d.source_kind == "evidence_text"
        }
        aliases = {p: k for p, k in self.aliases.items() if self.graph.passages[p].key in shown}
        binding = self.runtime.registrations[task.task_kind].for_invocation(task).binding
        spare = min(
            6000, binding.maximum_input_chars - len(task.prompt), 100000 - len(task.prompt.encode())
        )
        order = (
            note_order(self.graph, aliases, self.passes, self.attention) if self.attention else ()
        )
        appendix, selected = notes(
            self.graph, aliases, spare, passes=tuple(self.passes), order=order
        )
        if len((task.prompt + appendix).encode()) > 100000:
            appendix, selected = "", ()
        observe(
            "advice",
            dict(
                task=task.task_id,
                visible=aliases,
                notes=selected,
                characters=len(appendix),
                base=exact_digest(task.prompt),
                base_length=len(task.prompt),
            ),
        )
        return task.model_copy(update={"prompt": task.prompt + appendix}) if appendix else task

    def composed(self, task: SemanticInvocation, receipt: str) -> None:
        """Keep the owner's input after any evidence advice, before returning to the writer."""
        if task.request_id != self.request or task.task_id in self.writers:
            raise ValueError("unexpected or duplicate composition")
        self.writers[task.task_id] = task, receipt

    def require_writer(
        self, task_id: str, kind: SemanticTaskKind, result: SemanticInvocationResult[BaseModel]
    ) -> None:
        self.guard()
        if task_id not in self.writers:
            raise ValueError("unrecorded composition")
        task, receipt = self.writers[task_id]
        registration = self.runtime.registrations[kind].for_invocation(task)
        proof = result.provenance
        if (
            task.task_kind != kind
            or proof.task_kind != kind
            or result.task_id != task_id
            or result.request_id != self.request
            or result.input_digest != task.input_digest()
            or proof.execution_identity != self.runtime.provider_for_task(kind).identity
            or proof.task_contract_version != registration.binding.task_contract_version
            or proof.prompt_version != registration.binding.prompt_version
            or proof.output_schema_version != registration.binding.output_schema_version
            or not result.raw_output_json
            or exact_digest(result.raw_output_json) != result.output_digest
            or result.proposal
            != registration.output_model.model_validate_json(result.raw_output_json)
            or result.invocation_digest != receipt
            or receipt
            != invocation_receipt(
                self.request,
                task_id,
                task.input_digest(),
                result.output_digest,
                proof,
                result.attempt_count,
            )
        ):
            raise ValueError("composition receipt changed")

    def reviewed(self, task: SemanticInvocation, receipt: str) -> None:
        if task.request_id != self.request or ADVICE in task.prompt:
            raise ValueError("review must use fresh source evidence")
        self.reviews[receipt] = {
            d.source_artifact_id
            for d in task.source_disclosures
            if d.source_kind == "evidence_text"
        }
        observe(
            "review",
            dict(receipt=receipt, sources=sorted(self.reviews[receipt]), task=task.task_id),
        )

    def verify(self, answer: SemanticVerticalAnswer, aliases: Mapping[str, str]) -> None:
        """Require ordinary release on the same sources. No graph interpretation is required."""
        self.guard()
        if self.verification:
            from super_rag.retrieval.contracts import canonical_digest

            if self.authorised != canonical_digest(answer.model_dump(mode="json")):
                raise ValueError("the final answer lacks matching independent verification")
        supplied = self.packs.get(answer.evidence_pack.pack_digest)
        if (
            not supplied
            or not answer.audit_passed
            or not answer.factual_review.accepted
            or not answer.assurance_bindings
        ):
            raise ValueError("ordinary verified answer missing")
        for binding in answer.assurance_bindings:
            checked = self.reviews.get(binding.factual_review_invocation_digest)
            if (
                not binding.factual_review_accepted
                or not checked
                or binding.evidence_pack_digest != answer.evidence_pack.pack_digest
                or any(
                    aliases.get(a) != supplied.get(a) or supplied.get(a) not in checked
                    for a in binding.evidence_aliases
                )
            ):
                raise ValueError("ordinary review did not cover released evidence")
        self.answer = answer.model_copy(deep=True)
