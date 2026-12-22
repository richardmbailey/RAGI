"""Authenticated loopback reranking and protected fused-pool ordering."""

from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from time import perf_counter_ns
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.learned_retrieval_contracts import (
    FusedRetrievalHit,
    LocalRerankerCallReceipt,
    LocalSourceDisclosure,
    RerankerInput,
    RerankerObservation,
    RerankerProfile,
    RerankerScore,
)

_MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LocalRerankerModelProfile(_FrozenModel):
    profile_id: str = Field(min_length=1, max_length=300)
    provider_id: str = Field(min_length=1, max_length=300)
    endpoint: str = Field(min_length=1, max_length=2_000)
    model_id: str = Field(min_length=1, max_length=500)
    model_revision: str = Field(min_length=7, max_length=200)
    model_manifest_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    scoring_contract_id: str = Field(min_length=1, max_length=300)
    maximum_batch_size: int = Field(ge=1, le=1_000)
    maximum_total_characters: int = Field(ge=1, le=10_000_000)
    timeout_seconds: int = Field(ge=1, le=3_600)

    @model_validator(mode="after")
    def _endpoint_is_loopback(self) -> LocalRerankerModelProfile:
        parsed = urlparse(self.endpoint)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("reranker endpoint must be a plain loopback HTTP origin")
        _ = parsed.port
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class LocalRerankerCandidate(_FrozenModel):
    alias: str = Field(min_length=1, max_length=100)
    candidate_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    passage: str = Field(min_length=1, max_length=1_000_000)
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)

    @model_validator(mode="after")
    def _sources_are_unique(self) -> LocalRerankerCandidate:
        if len(self.source_leaf_ids) != len(set(self.source_leaf_ids)):
            raise ValueError("reranker candidate repeats a source leaf")
        return self


class LocalRerankerRequest(_FrozenModel):
    request_id: str = Field(min_length=1, max_length=500)
    query: str = Field(min_length=1, max_length=1_000_000)
    profile_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    candidates: tuple[LocalRerankerCandidate, ...] = Field(min_length=1, max_length=1_000)

    @model_validator(mode="after")
    def _aliases_and_candidates_are_unique(self) -> LocalRerankerRequest:
        aliases = tuple(item.alias for item in self.candidates)
        identities = tuple(item.candidate_id for item in self.candidates)
        if len(aliases) != len(set(aliases)):
            raise ValueError("reranker request repeats an alias")
        if len(identities) != len(set(identities)):
            raise ValueError("reranker request repeats a candidate")
        return self


class LocalRerankerResult(_FrozenModel):
    request_id: str = Field(min_length=1, max_length=500)
    scores: tuple[RerankerScore, ...] = Field(min_length=1, max_length=1_000)


class LocalRerankerProvider(Protocol):
    profile: LocalRerankerModelProfile

    @property
    def call_receipts(self) -> tuple[LocalRerankerCallReceipt, ...]: ...

    def readiness(self, *, timeout_seconds: float = 5.0) -> bool: ...

    def rerank(
        self, request: LocalRerankerRequest, *, cancellation: threading.Event
    ) -> LocalRerankerResult: ...


JsonTransport = Callable[[str, Mapping[str, object] | None, float], dict[str, object]]


class LocalRerankerError(RuntimeError):
    pass


class LoopbackRerankerProvider:
    def __init__(
        self,
        profile: LocalRerankerModelProfile,
        *,
        transport: JsonTransport | None = None,
    ) -> None:
        self.profile = profile
        self._transport = transport or _request_json
        self._call_receipts: list[LocalRerankerCallReceipt] = []

    @property
    def call_receipts(self) -> tuple[LocalRerankerCallReceipt, ...]:
        return tuple(self._call_receipts)

    def readiness(self, *, timeout_seconds: float = 5.0) -> bool:
        raw = self._transport(self.profile.endpoint + "/health", None, timeout_seconds)
        expected = {
            "provider_id": self.profile.provider_id,
            "model_id": self.profile.model_id,
            "model_revision": self.profile.model_revision,
            "model_manifest_digest": self.profile.model_manifest_digest,
            "scoring_contract_id": self.profile.scoring_contract_id,
        }
        if any(raw.get(key) != value for key, value in expected.items()):
            raise LocalRerankerError("reranker health identity does not match its profile")
        return raw.get("ready") is True

    def rerank(
        self, request: LocalRerankerRequest, *, cancellation: threading.Event
    ) -> LocalRerankerResult:
        if request.profile_digest != self.profile.digest:
            raise LocalRerankerError("reranker request profile differs")
        if cancellation.is_set():
            raise LocalRerankerError("reranker request cancelled before dispatch")
        if len(request.candidates) > self.profile.maximum_batch_size:
            raise LocalRerankerError("reranker request exceeds the batch bound")
        characters = len(request.query) + sum(len(item.passage) for item in request.candidates)
        if characters > self.profile.maximum_total_characters:
            raise LocalRerankerError("reranker request exceeds the character bound")
        self.readiness()
        started_at = datetime.now(UTC)
        try:
            raw = self._transport(
                self.profile.endpoint + "/rerank",
                {
                    "request_id": request.request_id,
                    "query": request.query,
                    "candidates": [
                        {"alias": item.alias, "passage": item.passage}
                        for item in request.candidates
                    ],
                },
                self.profile.timeout_seconds,
            )
            if cancellation.is_set():
                raise LocalRerankerError("reranker request cancelled after dispatch")
            raw_scores = raw.get("scores")
            if raw.get("request_id") != request.request_id or not isinstance(raw_scores, list):
                raise LocalRerankerError("reranker returned malformed output")
            result = LocalRerankerResult(
                request_id=request.request_id,
                scores=tuple(RerankerScore.model_validate(item) for item in raw_scores),
            )
            aliases = tuple(item.alias for item in request.candidates)
            scored = tuple(item.candidate_alias for item in result.scores)
            if len(scored) != len(set(scored)) or set(scored) != set(aliases):
                raise LocalRerankerError("reranker score aliases do not close over the request")
            if any(not math.isfinite(item.score) for item in result.scores):
                raise LocalRerankerError("reranker returned a non-finite score")
        except Exception as exc:
            state: Literal["failed", "cancelled"] = (
                "cancelled" if cancellation.is_set() else "failed"
            )
            self._call_receipts.append(
                _call_receipt(
                    request=request,
                    profile=self.profile,
                    state=state,
                    started_at=started_at,
                    completed_at=datetime.now(UTC),
                )
            )
            if isinstance(exc, LocalRerankerError):
                raise
            raise LocalRerankerError("reranker returned malformed scores") from exc
        self._call_receipts.append(
            _call_receipt(
                request=request,
                profile=self.profile,
                state="completed",
                started_at=started_at,
                completed_at=datetime.now(UTC),
                result=result,
            )
        )
        return result


def rerank_fused_pool(
    *,
    query: str,
    fused_hits: tuple[FusedRetrievalHit, ...],
    passages_by_candidate_id: Mapping[str, str],
    profile: RerankerProfile,
    model_profile: LocalRerankerModelProfile,
    provider: LocalRerankerProvider,
    cancellation: threading.Event,
    protected_candidate_ids: frozenset[str] = frozenset(),
) -> tuple[tuple[FusedRetrievalHit, ...], RerankerObservation]:
    if profile.provider_id != model_profile.provider_id:
        raise ValueError("reranker provider identity differs")
    if profile.model_manifest_digest != model_profile.model_manifest_digest:
        raise ValueError("reranker model manifest differs")
    if profile.maximum_input_characters != model_profile.maximum_total_characters:
        raise ValueError("reranker execution and provider character bounds differ")
    if profile.input_depth > len(fused_hits):
        input_hits = fused_hits
    else:
        input_hits = fused_hits[: profile.input_depth]
    input_ids = {item.candidate_id for item in input_hits}
    if not protected_candidate_ids <= input_ids:
        raise ValueError("protected reranker candidate is outside the bounded input pool")
    input_by_id = {item.candidate_id: item for item in input_hits}
    required_lane_ids = {
        contribution.lane_id
        for candidate_id in protected_candidate_ids
        for contribution in input_by_id[candidate_id].contributions
    }
    candidates = tuple(
        LocalRerankerCandidate(
            alias=f"candidate-{index + 1}",
            candidate_id=hit.candidate_id,
            document_id=hit.document_id,
            passage=passages_by_candidate_id[hit.candidate_id],
            source_leaf_ids=hit.source_leaf_ids,
        )
        for index, hit in enumerate(input_hits)
    )
    request = LocalRerankerRequest(
        request_id="reranker-request:"
        + canonical_digest(
            {
                "query_digest": text_digest(query),
                "profile_digest": profile.digest,
                "candidate_ids": [item.candidate_id for item in candidates],
            }
        ).removeprefix("sha256:"),
        query=query,
        profile_digest=model_profile.digest,
        candidates=candidates,
    )
    started = perf_counter_ns()
    result = provider.rerank(request, cancellation=cancellation)
    receipt = next(
        (
            item
            for item in reversed(provider.call_receipts)
            if item.request_id == request.request_id and item.provider_dispatch_state == "completed"
        ),
        None,
    )
    if receipt is None:
        raise LocalRerankerError("reranker completed without an authenticated call receipt")
    scores = {item.candidate_alias: item.score for item in result.scores}
    alias_by_id = {item.candidate_id: item.alias for item in candidates}
    ordered = sorted(
        input_hits,
        key=lambda item: (-scores[alias_by_id[item.candidate_id]], item.fused_rank),
    )
    qwen_rank_by_candidate_id = {
        item.candidate_id: rank for rank, item in enumerate(ordered)
    }
    selected = list(ordered[: profile.output_depth])
    selected_ids = {item.candidate_id for item in selected}
    for protected in (item for item in ordered if item.protected_lexical):
        if protected.candidate_id in selected_ids:
            continue
        replace_at = next(
            (
                index
                for index in range(len(selected) - 1, -1, -1)
                if not selected[index].protected_lexical
            ),
            None,
        )
        if replace_at is None:
            raise LocalRerankerError("reranker output cannot preserve lexical candidates")
        selected_ids.remove(selected[replace_at].candidate_id)
        selected[replace_at] = protected
        selected_ids.add(protected.candidate_id)

    def covered_lanes(items: list[FusedRetrievalHit]) -> set[str]:
        return {
            contribution.lane_id
            for item in items
            for contribution in item.contributions
        }

    for lane_id in sorted(required_lane_ids):
        if lane_id in covered_lanes(selected):
            continue
        if not any(
            any(contribution.lane_id == lane_id for contribution in item.contributions)
            for item in ordered
        ):
            raise LocalRerankerError(
                "reranker input has no representative for a protected query lane"
            )
        previously_covered_required_lanes = required_lane_ids & covered_lanes(selected)
        replacement_pair = None
        replacement_indices = sorted(
            range(len(selected)),
            key=lambda index: qwen_rank_by_candidate_id[selected[index].candidate_id],
            reverse=True,
        )
        for representative in ordered:
            if not any(
                contribution.lane_id == lane_id
                for contribution in representative.contributions
            ) or representative.candidate_id in selected_ids:
                continue
            for index in replacement_indices:
                if selected[index].protected_lexical:
                    continue
                remaining = [*selected[:index], *selected[index + 1 :], representative]
                remaining_required_lanes = required_lane_ids & covered_lanes(remaining)
                if previously_covered_required_lanes <= remaining_required_lanes:
                    replacement_pair = (index, representative)
                    break
            if replacement_pair is not None:
                break
        if replacement_pair is None:
            raise LocalRerankerError("reranker output cannot preserve required lane coverage")
        replace_at, representative = replacement_pair
        selected_ids.remove(selected[replace_at].candidate_id)
        selected[replace_at] = representative
        selected_ids.add(representative.candidate_id)
    selected.sort(key=lambda item: (-scores[alias_by_id[item.candidate_id]], item.fused_rank))
    reranked = tuple(
        item.model_copy(update={"fused_rank": rank}) for rank, item in enumerate(selected, 1)
    )
    observation = RerankerObservation(
        observation_id="reranker-observation:"
        + canonical_digest({"request_id": request.request_id, "scores": result.model_dump(mode="json")}).removeprefix("sha256:"),
        profile_digest=profile.digest,
        model_profile_digest=model_profile.digest,
        provider_id=model_profile.provider_id,
        model_manifest_digest=model_profile.model_manifest_digest,
        inputs=tuple(
            RerankerInput(
                candidate_alias=item.alias,
                candidate_id=item.candidate_id,
                query_digest=text_digest(query),
                passage_digest=text_digest(item.passage),
                source_leaf_ids=item.source_leaf_ids,
            )
            for item in candidates
        ),
        ranked_candidate_aliases=tuple(alias_by_id[item.candidate_id] for item in ordered),
        scores=result.scores,
        call_receipt=receipt,
        duration_ms=(perf_counter_ns() - started) / 1_000_000,
    )
    return reranked, observation


def _call_receipt(
    *,
    request: LocalRerankerRequest,
    profile: LocalRerankerModelProfile,
    state: Literal["completed", "failed", "cancelled"],
    started_at: datetime,
    completed_at: datetime,
    result: LocalRerankerResult | None = None,
) -> LocalRerankerCallReceipt:
    disclosures = tuple(
        LocalSourceDisclosure(
            input_id=item.candidate_id,
            document_ids=(item.document_id,),
            source_artifact_ids=item.source_leaf_ids,
            source_character_count=len(item.passage),
            transmitted_character_count=len(item.passage),
            source_text_digest=text_digest(item.passage),
            transmitted_text_digest=text_digest(item.passage),
        )
        for item in request.candidates
    )
    return LocalRerankerCallReceipt(
        call_id="local-reranker-call:"
        + canonical_digest(
            {
                "request_id": request.request_id,
                "model_profile_digest": profile.digest,
                "state": state,
                "output_digest": (
                    canonical_digest(result.model_dump(mode="json")) if result is not None else None
                ),
            }
        ).removeprefix("sha256:"),
        request_id=request.request_id,
        provider_id=profile.provider_id,
        model_profile_digest=profile.digest,
        provider_dispatch_state=state,
        input_ids=tuple(item.candidate_id for item in request.candidates),
        input_digest=canonical_digest(request.model_dump(mode="json")),
        output_digest=(
            canonical_digest(result.model_dump(mode="json")) if result is not None else None
        ),
        disclosures=disclosures,
        started_at=started_at,
        completed_at=completed_at,
    )


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise urllib.error.URLError("reranker_redirect_rejected")


def _request_json(
    url: str, payload: Mapping[str, object] | None, timeout: float
) -> dict[str, object]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method="GET" if data is None else "POST",
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _RejectRedirects())
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(_MAX_RESPONSE_BYTES + 1)
    except (OSError, TimeoutError, urllib.error.URLError) as exc:
        raise LocalRerankerError("local reranker request failed") from exc
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise LocalRerankerError("local reranker response exceeds its byte bound")
    try:
        decoded = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LocalRerankerError("local reranker returned invalid JSON") from exc
    if not isinstance(decoded, dict):
        raise LocalRerankerError("local reranker response must be a JSON object")
    return decoded


__all__ = [
    "LocalRerankerCandidate",
    "LocalRerankerError",
    "LocalRerankerModelProfile",
    "LocalRerankerProvider",
    "LocalRerankerRequest",
    "LocalRerankerResult",
    "LoopbackRerankerProvider",
    "rerank_fused_pool",
]
