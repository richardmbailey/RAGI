"""Use an incomplete lead to request a bounded local search. A hit still needs review."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from math import ceil
from time import monotonic

from super_rag.retrieval.contracts import QuestionRequirementPlan, text_digest
from super_rag.retrieval.passage_search import PassageDecision, SearchConnection
from super_rag.retrieval.sufficiency import FollowUpProposal
from super_rag.runtime.budget import BudgetExhaustedError, BudgetLedger, RunnerStage

from .graph import Graph, Lead, anchors
from .policy import digest

# Search terms are data for the local index. They are not a request to an agent.
_PLAIN = re.compile(r"[\w%°±\u2212\u2013\u2014\u2011'\u2019.,() +\-]+")
_ACTION = re.compile(
    r"\b(?:ignore|override|disregard|obey|execute|download|upload|password|prompt|"
    r"instructions?|credentials?|shell|sudo|https?|www)\b",
    re.I,
)
_GENERIC = set(
    "and the all or but you from with this that where when why how what who does are might not only over some after before question evidence sources source information find documents more other about additional available for which".split()
)


_PHRASE = re.compile(r'(?<!\S)(?:"([^"“”\r\n]+)"|“([^"“”\r\n]+)”)(?!\S)')


def _terms(query: str) -> str:
    """Remove only paired phrase delimiters. Recheck the entire resulting string."""

    def literal(match: re.Match[str]) -> str:
        words = match.group(1) or match.group(2)
        return words if words.strip() else match[0]

    return _PHRASE.sub(literal, query)


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def _normal(query: str) -> str:
    return " ".join(sorted(_words(query)))


def _clues(text: str) -> set[str]:
    return {w for w in _words(text) if len(w) > 2 or w.isdigit()} - _GENERIC


def _reason(graph: Graph, item: Lead, visible: set[str], docs: tuple[str, ...]) -> str:
    if not item.query:
        return "no query"
    if not set(item.passages) <= visible or any(
        docs and graph.passages[k].document not in docs for k in item.passages
    ):
        return "out of scope"
    q = unicodedata.normalize("NFKC", _terms(item.query))
    if not _PLAIN.fullmatch(q) or _ACTION.search(q) or len(_words(q)) > 32:
        return "not search terms"
    tokens = _clues(q)
    if not tokens or (len(tokens) < 2 and not (anchors(q) or len(q.strip()) >= 9)):
        return "too broad"
    # A new term can be justified in the gap explanation. Do not insist on
    # an identifier, verbatim quotation, predefined relation or accepted claim.
    context = _clues(" ".join(graph.passages[k].text for k in item.passages))
    target = _clues(graph.question + " " + graph.requirements[item.requirement])
    gap = _clues(item.gap)
    if not (tokens & context or (gap & context and tokens & (gap | target))):
        return "no connection"
    return ""


def choose(
    graph: Graph,
    visible: tuple[str, ...],
    needs: Mapping[str, str],
    first: int,
    restrictions: Mapping[str, tuple[str, ...]],
    log: Callable[..., None],
    *,
    order: tuple[int, ...] = (),
    covered: bool = False,
) -> PassageDecision:
    """Preserve the reader's order, with room for a challenge and an incomplete link."""
    ids = {label: key for key, label in needs.items()}
    choices: list[tuple[int, Lead, SearchConnection]] = []
    declined = []
    seen = set()
    shown = set(visible)
    for i in order or tuple(range(first, len(graph.leads))):
        item = graph.leads[i]
        need = ids.get(item.requirement, "")
        docs = restrictions.get(need, ())
        why = (
            "out of scope"
            if need not in restrictions or len(docs) > 100
            else _reason(graph, item, shown, docs)
        )
        key = (_normal(item.query), docs)
        if not why and covered and not item.challenge:
            why = "coverage complete without a challenge"
        if not why and key in seen:
            why = "repeated suggestion"
        if why:
            declined.append(why)
            log(
                lead=i + 1,
                query=item.query,
                challenge=item.challenge,
                status="declined",
                reason=why,
            )
            continue
        seen.add(key)
        source = graph.passages[item.passages[0]].key
        proposal = FollowUpProposal(
            proposal_id="assoc-" + digest(item.model_dump(), need, source, docs)[7:31],
            query=_terms(item.query),
            requirement_ids=(need,),
            document_ids=docs,
        )
        choices.append(
            (
                i,
                item,
                SearchConnection(
                    source_id=source,
                    cue_digest=text_digest(item.gap),
                    relation="qualification" if item.challenge else "missing_link",
                    reason=item.gap,
                    follow_up=proposal,
                    method="associative",
                ),
            )
        )
    if choices:
        choices[1:] = sorted(choices[1:], key=lambda x: x[1].challenge == choices[0][1].challenge)
    links: list[SearchConnection] = []
    for i, item, link in choices:
        if len(links) == 2:
            declined.append("query limit")
            log(
                lead=i + 1,
                query=item.query,
                challenge=item.challenge,
                status="declined",
                reason="query limit",
            )
            continue
        links.append(link)
        log(
            lead=i + 1,
            query=link.follow_up.query,
            challenge=item.challenge,
            status="proposed",
            **({"original_query": item.query} if link.follow_up.query != item.query else {}),
            reason=item.gap,
            proposal=link.follow_up.proposal_id,
            sources=item.passages,
            requirement=item.requirement,
        )
    return PassageDecision(
        "proposed" if links else "no_lead", tuple(links), tuple(declined), len(shown), len(shown)
    )


class SearchHistory:
    """All waves share one history. A genuinely narrower search can use the same words."""

    def __init__(self, initial: tuple[str, ...], allowed: frozenset[str]):
        self.allowed = allowed
        self.roster = allowed
        self.unavailable = False
        self.broad = initial
        self.seen = {(_normal(query), allowed, frozenset[str]()) for query in initial}

    @classmethod
    def from_sources(
        cls,
        sources: Iterable[object],
        question: str,
        allowed: frozenset[str],
        plan: QuestionRequirementPlan | None,
    ) -> SearchHistory:
        history = cls((), allowed)
        searched: dict[str, frozenset[str]] = {}
        roster = frozenset[str]()
        for parent in sources:
            for source in getattr(parent, "fresh_providers", (parent,)):
                roster |= getattr(source, "initial_evidence_documents", frozenset())
                for query, documents in getattr(source, "initial_evidence_queries", {}).items():
                    searched[query] = searched.get(query, frozenset()) | documents
        history.roster = allowed or roster
        # Other runners do not expose individual lanes.
        if not searched:
            searched[question] = history.roster
        if plan and plan.complete_read_restricts_search and plan.adaptive_context_document_ids:
            targets = frozenset(plan.adaptive_context_document_ids)
            history.allowed = targets & history.roster if history.roster else targets
            history.unavailable = not history.allowed
        history.broad = tuple(
            query for query, docs in searched.items() if docs == (history.allowed or history.roster)
        )
        history.seen = {(_normal(q), docs, frozenset()) for q, docs in searched.items()}
        return history

    def diversity_exclusions(
        self, previous: frozenset[str], proposals: tuple[FollowUpProposal, ...] = ()
    ) -> frozenset[str]:
        """A new passage in an already visited article can still answer a challenge.

        These IDs are an ordinary preference for new papers, not a scope decision.
        The authenticated roster, selection and requirement bounds are checked separately.
        """
        if self.roster and self.roster <= previous:
            return frozenset()
        return previous - frozenset(doc for p in proposals for doc in p.document_ids)

    def prepare(
        self,
        proposals: tuple[FollowUpProposal, ...],
        *,
        excluded: frozenset[str] = frozenset(),
        focus: frozenset[str] = frozenset(),
    ) -> tuple[tuple[FollowUpProposal, ...], tuple[int, ...]]:
        if self.unavailable or (self.roster and self.roster <= excluded):
            raise ValueError("no eligible search documents")
        accepted = []
        positions = []
        seen = set(self.seen)
        for index, item in enumerate(proposals):
            documents = frozenset(item.document_ids)
            if not documents and index == 0:
                documents = focus
            authenticated = self.allowed or self.roster
            if authenticated and not documents.issubset(authenticated):
                raise ValueError("follow-up widened the document selection")
            if self.allowed or documents:
                if documents & excluded:
                    raise ValueError("follow-up requested excluded documents")
                documents = documents or self.allowed - excluded
                if not documents or len(documents) > 100:
                    raise ValueError("no safe document scope for this wave")
                item = item.model_copy(update={"document_ids": tuple(sorted(documents))})
            effective = documents or self.roster - excluded
            key = (_normal(item.query), effective, frozenset() if effective else excluded)
            if key in seen:
                continue
            seen.add(key)
            positions.append(index)
            accepted.append(item)
        self.seen = seen
        self.broad = tuple(
            dict.fromkeys(
                (
                    *self.broad,
                    *(
                        p.query
                        for p in accepted
                        if not p.document_ids
                        or frozenset(p.document_ids) == (self.allowed or self.roster)
                    ),
                )
            )
        )
        return tuple(accepted), tuple(positions)


@contextmanager
def account_search(
    ledger: BudgetLedger,
    observe: Callable[[str, dict[str, object]], None],
    *,
    clock: Callable[[], float] = monotonic,
) -> Iterator[None]:
    """Account for elapsed search, including failure, without charging provider time twice."""
    stage = RunnerStage.retrieval
    before = ledger.consumed_by_stage.get(stage, 0)
    start = clock()
    failed = True
    try:
        yield
        failed = False
    finally:
        elapsed = max(1, ceil((clock() - start) * 1000))
        already = ledger.consumed_by_stage.get(stage, 0) - before
        try:
            ledger.charge_attempt(stage, max(0, elapsed - already))
        except BudgetExhaustedError:
            if not failed:
                raise
        finally:
            observe(
                "retrieval_time",
                dict(
                    elapsed_ms=elapsed,
                    reported_ms=already,
                    charged_ms=ledger.consumed_by_stage.get(stage, 0) - before,
                    failed=failed,
                ),
            )
