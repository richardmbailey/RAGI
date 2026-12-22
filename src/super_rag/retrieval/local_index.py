"""No-fee deterministic lexical and dense reference indexes."""

from __future__ import annotations

import hashlib
import heapq
import math
import re
from collections import Counter
from collections.abc import Iterable
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import canonical_digest, text_digest
from super_rag.retrieval.representations import RepresentationArtifact

_TOKEN = re.compile(r"[\w'-]+", flags=re.UNICODE)


class LocalIndexKind(StrEnum):
    lexical_bm25 = "lexical_bm25"
    dense_feature_hash = "dense_feature_hash"
    dense_semantic = "dense_semantic"


class IndexDocumentKind(StrEnum):
    source_leaf = "source_leaf"
    derived_representation = "derived_representation"


class LocalIndexDocument(BaseModel):
    """Search-only text that preserves whether it is evidence or a representation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index_document_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    kind: IndexDocumentKind
    text: str = Field(min_length=1, max_length=5_000_000)
    content_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    source_leaf_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    representation_id: str | None = Field(default=None, max_length=500)
    parent_representation_id: str | None = Field(default=None, max_length=500)
    child_representation_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=10_000)
    heading_path: tuple[str, ...] = ()
    routing_context: tuple[str, ...] = ()
    source_order: int = Field(ge=0)

    @model_validator(mode="after")
    def _identity_matches_kind(self) -> LocalIndexDocument:
        if text_digest(self.text) != self.content_digest:
            raise ValueError("local index document digest differs from its text")
        if len(self.source_leaf_ids) != len(set(self.source_leaf_ids)):
            raise ValueError("local index document source leaves must be unique")
        if self.kind == IndexDocumentKind.derived_representation:
            if self.representation_id is None:
                raise ValueError("derived index documents require a representation identity")
        elif self.representation_id is not None or self.parent_representation_id is not None:
            raise ValueError("source-leaf index documents cannot claim representation identity")
        return self


class LocalIndexDocumentSearchHit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    index_document_id: str = Field(min_length=1, max_length=500)
    score: float = Field(allow_inf_nan=False)
    rank: int = Field(ge=1)
    index_kind: LocalIndexKind


class LocalIndexDocumentReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    receipt_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    implementation_id: str = Field(min_length=1, max_length=300)
    licence_id: str = Field(min_length=1, max_length=100)
    document_count: int = Field(ge=1)
    ordered_index_document_ids: tuple[str, ...]
    index_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


def representation_index_document(
    artifact: RepresentationArtifact,
    *,
    source_leaves: dict[str, IndexedLeaf],
) -> LocalIndexDocument:
    """Adapt a canonical representation without turning it into source evidence."""

    text = artifact.retrieval_text
    if text is None:
        raise ValueError("indexable representation has no retrieval text")
    closure = tuple(artifact.reference.source_leaf_ids)
    missing = sorted(leaf_id for leaf_id in closure if leaf_id not in source_leaves)
    if missing:
        raise ValueError(f"indexable representation has unknown leaves: {missing}")
    leaves = [source_leaves[leaf_id] for leaf_id in closure]
    identity = f"index-document:{artifact.reference.representation_id}"
    return LocalIndexDocument(
        index_document_id=identity,
        generation_id=artifact.reference.generation_id,
        document_id=leaves[0].document_id,
        kind=IndexDocumentKind.derived_representation,
        text=text,
        content_digest=artifact.reference.content_digest,
        source_leaf_ids=closure,
        representation_id=artifact.reference.representation_id,
        parent_representation_id=artifact.parent_representation_id,
        child_representation_ids=artifact.child_representation_ids,
        heading_path=artifact.section_path,
        routing_context=tuple(
            dict.fromkeys(value for leaf in leaves for value in leaf.routing_context)
        ),
        source_order=min(leaf.source_order for leaf in leaves),
    )


class LexicalTokenization(StrEnum):
    surface = "surface"
    surface_and_parts = "surface_and_parts"
    surface_parts_and_english_morphology = "surface_parts_and_english_morphology"


class LexicalIndexConfiguration(BaseModel):
    """Versioned BM25 field and tokenization settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    configuration_id: str = Field(min_length=1, max_length=200)
    tokenization: LexicalTokenization = LexicalTokenization.surface
    k1: float = Field(default=1.2, gt=0.0, le=5.0, allow_inf_nan=False)
    b: float = Field(default=0.75, ge=0.0, le=1.0, allow_inf_nan=False)
    text_weight: float = Field(default=1.0, gt=0.0, le=10.0, allow_inf_nan=False)
    heading_weight: float = Field(default=0.0, ge=0.0, le=10.0, allow_inf_nan=False)
    routing_weight: float = Field(default=0.0, ge=0.0, le=10.0, allow_inf_nan=False)


REFERENCE_BM25_CONFIGURATION = LexicalIndexConfiguration(
    configuration_id="super-rag-bm25-reference.v1",
)

RAGI_BM25_CONFIGURATION = LexicalIndexConfiguration(
    configuration_id="ragi-bm25-heading-parts.v1",
    tokenization=LexicalTokenization.surface_and_parts,
    k1=1.2,
    b=0.75,
    text_weight=1.0,
    heading_weight=0.35,
)

RAGI_PARAGRAPH_BM25_CONFIGURATION = LexicalIndexConfiguration(
    configuration_id="ragi-bm25-paragraph-heading-parts.v2",
    tokenization=LexicalTokenization.surface_and_parts,
    k1=1.2,
    # Paragraph children intentionally vary from one short paragraph to a
    # roughly 2,000-character forced split. A lower length penalty prevents
    # headings and fragments from outranking complete explanatory passages.
    b=0.4,
    text_weight=1.0,
    heading_weight=0.35,
)

RAGI_PARAGRAPH_ENGLISH_MORPHOLOGY_CONFIGURATION = LexicalIndexConfiguration(
    configuration_id="ragi-bm25-paragraph-english-morphology.v1",
    tokenization=LexicalTokenization.surface_parts_and_english_morphology,
    k1=1.2,
    b=0.4,
    text_weight=1.0,
    heading_weight=0.35,
)

RAGI_TABLE_ROUTING_CONFIGURATION = LexicalIndexConfiguration(
    configuration_id="ragi-bm25-table-routing.v1",
    tokenization=LexicalTokenization.surface,
    k1=1.2,
    b=0.75,
    text_weight=1.0,
    routing_weight=1.0,
)


class IndexedLeaf(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    leaf_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    document_id: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=5_000_000)
    content_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    heading_path: tuple[str, ...] = ()
    routing_context: tuple[str, ...] = ()
    page_index: int = Field(ge=0)
    element_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    region_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100_000)
    previous_leaf_id: str | None = Field(default=None, max_length=500)
    next_leaf_id: str | None = Field(default=None, max_length=500)
    source_order: int = Field(ge=0)
    modality: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _content_identity_matches(self) -> IndexedLeaf:
        if text_digest(self.text) != self.content_digest:
            raise ValueError("indexed leaf content digest does not match its text")
        if self.leaf_id in {self.previous_leaf_id, self.next_leaf_id}:
            raise ValueError("indexed leaf cannot be its own neighbor")
        return self


class LocalSearchHit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    leaf_id: str = Field(min_length=1, max_length=500)
    score: float = Field(allow_inf_nan=False)
    rank: int = Field(ge=1)
    index_kind: LocalIndexKind


class LocalIndexReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    receipt_id: str = Field(min_length=1, max_length=500)
    generation_id: str = Field(min_length=1, max_length=500)
    index_kind: LocalIndexKind
    implementation_id: str = Field(min_length=1, max_length=300)
    licence_id: str = Field(min_length=1, max_length=100)
    leaf_count: int = Field(ge=1)
    ordered_leaf_ids: tuple[str, ...]
    index_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class LocalLexicalIndex:
    implementation_id = "super-rag-local-bm25.v2"
    licence_id = "Apache-2.0"

    def __init__(
        self,
        leaves: tuple[IndexedLeaf, ...] | list[IndexedLeaf],
        *,
        configuration: LexicalIndexConfiguration = REFERENCE_BM25_CONFIGURATION,
    ) -> None:
        self.leaves = _validate_leaves(leaves)
        self.configuration = configuration
        # Bind the same complete token stream to the receipt, then retain just
        # the postings. The inspection properties can recreate the stream.
        text, headings, routing = self.tokens, self.heading_tokens, self.routing_tokens
        self.receipt = _receipt(
            self.leaves,
            LocalIndexKind.lexical_bm25,
            self.implementation_id,
            self.licence_id,
            payload={
                "configuration": configuration.model_dump(mode="json"),
                "text_tokens": text,
                "heading_tokens": headings,
                "routing_tokens": routing,
            },
        )
        self._text_postings, self._text_lengths = _token_postings(text.values())
        self._heading_postings, self._heading_lengths = _token_postings(headings.values())
        self._routing_postings, self._routing_lengths = _token_postings(routing.values())
        self.average_length = sum(self._text_lengths) / len(self._text_lengths)
        self.average_heading_length = _nonempty_average(self._heading_lengths)
        self.average_routing_length = _nonempty_average(self._routing_lengths)

    @property
    def tokens(self) -> dict[str, list[str]]:
        return {
            leaf.leaf_id: _tokens(leaf.text, mode=self.configuration.tokenization)
            for leaf in self.leaves
        }

    @property
    def heading_tokens(self) -> dict[str, list[str]]:
        return {
            leaf.leaf_id: _tokens(" ".join(leaf.heading_path), mode=self.configuration.tokenization)
            for leaf in self.leaves
        }

    @property
    def routing_tokens(self) -> dict[str, list[str]]:
        return {
            leaf.leaf_id: _tokens(
                " ".join(leaf.routing_context), mode=self.configuration.tokenization
            )
            for leaf in self.leaves
        }

    @property
    def document_frequency(self) -> Counter[str]:
        return Counter({k: len(v) for k, v in self._text_postings.items()})

    @property
    def heading_document_frequency(self) -> Counter[str]:
        return Counter({k: len(v) for k, v in self._heading_postings.items()})

    @property
    def routing_document_frequency(self) -> Counter[str]:
        return Counter({k: len(v) for k, v in self._routing_postings.items()})

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        allowed_document_ids: frozenset[str] | None = None,
        allowed_leaf_ids: frozenset[str] | None = None,
    ) -> tuple[LocalSearchHit, ...]:
        if allowed_document_ids is not None:
            unknown_document_ids = sorted(
                allowed_document_ids - {leaf.document_id for leaf in self.leaves}
            )
            if unknown_document_ids:
                raise ValueError(
                    f"local lexical scope names unknown documents: {unknown_document_ids}"
                )
        if allowed_leaf_ids is not None:
            unknown_leaf_ids = sorted(allowed_leaf_ids.difference(self.receipt.ordered_leaf_ids))
            if unknown_leaf_ids:
                raise ValueError(f"local lexical scope names unknown leaves: {unknown_leaf_ids}")
        allowed = None
        if allowed_document_ids is not None or allowed_leaf_ids is not None:
            allowed = {
                i
                for i, leaf in enumerate(self.leaves)
                if (allowed_document_ids is None or leaf.document_id in allowed_document_ids)
                and (allowed_leaf_ids is None or leaf.leaf_id in allowed_leaf_ids)
            }
        scores = _field_scores(
            query,
            self.configuration,
            allowed,
            (self._text_postings, self._text_lengths, self.average_length),
            (self._heading_postings, self._heading_lengths, self.average_heading_length),
            (self._routing_postings, self._routing_lengths, self.average_routing_length),
        )
        ranked = _top_hits(
            ((score, self.leaves[i].leaf_id) for i, score in scores.items() if score > 0), top_k
        )
        return tuple(
            LocalSearchHit(
                leaf_id=leaf_id,
                score=round(score, 12),
                rank=rank,
                index_kind=LocalIndexKind.lexical_bm25,
            )
            for rank, (score, leaf_id) in enumerate(ranked, start=1)
        )


class LocalIndexDocumentLexicalIndex:
    """The local BM25 scorer over explicitly non-evidential index documents."""

    implementation_id = "super-rag-local-index-document-bm25.v2"
    licence_id = "Apache-2.0"

    def __init__(
        self,
        documents: tuple[LocalIndexDocument, ...] | list[LocalIndexDocument],
        *,
        configuration: LexicalIndexConfiguration = REFERENCE_BM25_CONFIGURATION,
    ) -> None:
        if not documents:
            raise ValueError("a local index requires at least one index document")
        generation_ids = {item.generation_id for item in documents}
        document_ids = [item.index_document_id for item in documents]
        if len(generation_ids) != 1:
            raise ValueError("a local index cannot mix corpus generations")
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("a local index cannot contain duplicate index documents")
        self.documents = tuple(documents)
        self.configuration = configuration
        self._document_ordinals_by_id: dict[str, set[int]] = {}
        for ordinal, item in enumerate(self.documents):
            self._document_ordinals_by_id.setdefault(item.document_id, set()).add(ordinal)
        self._text_postings, self._text_lengths = _build_postings(
            (item.text for item in self.documents),
            mode=configuration.tokenization,
        )
        self._heading_postings, self._heading_lengths = _build_postings(
            (" ".join(item.heading_path) for item in self.documents),
            mode=configuration.tokenization,
        )
        self._routing_postings, self._routing_lengths = _build_postings(
            (" ".join(item.routing_context) for item in self.documents),
            mode=configuration.tokenization,
        )
        self.average_length = sum(self._text_lengths) / len(self._text_lengths)
        self.average_heading_length = _nonempty_average(self._heading_lengths)
        self.average_routing_length = _nonempty_average(self._routing_lengths)
        receipt_payload = {
            "generation_id": next(iter(generation_ids)),
            "implementation_id": self.implementation_id,
            "licence_id": self.licence_id,
            "configuration": configuration.model_dump(mode="json"),
            # The authenticated content digest binds the text. The remaining
            # searchable and scoping fields are included directly. The v2
            # implementation identity binds the deterministic tokenization and
            # posting construction, so serialising every derived token again is
            # unnecessary and prohibitively expensive for large corpora.
            "documents": [
                {
                    "index_document_id": item.index_document_id,
                    "document_id": item.document_id,
                    "content_digest": item.content_digest,
                    "heading_path": item.heading_path,
                    "routing_context": item.routing_context,
                }
                for item in self.documents
            ],
        }
        index_digest = canonical_digest(receipt_payload)
        self.receipt = LocalIndexDocumentReceipt(
            receipt_id=f"local-index-document-receipt:{index_digest.removeprefix('sha256:')[:32]}",
            generation_id=next(iter(generation_ids)),
            implementation_id=self.implementation_id,
            licence_id=self.licence_id,
            document_count=len(self.documents),
            ordered_index_document_ids=tuple(document_ids),
            index_digest=index_digest,
        )

    def has_same_search_state(self, other: LocalIndexDocumentLexicalIndex) -> bool:
        """Compare current scoring and scope state with an independently rebuilt index.

        Keep derived-state checks beside the representation they authenticate.
        Receipt equality alone does not detect changes to in-memory postings.
        """
        return (
            self.receipt == other.receipt
            and self.documents == other.documents
            and self.configuration == other.configuration
            and self._document_ordinals_by_id == other._document_ordinals_by_id
            and self._text_postings == other._text_postings
            and self._heading_postings == other._heading_postings
            and self._routing_postings == other._routing_postings
            and self._text_lengths == other._text_lengths
            and self._heading_lengths == other._heading_lengths
            and self._routing_lengths == other._routing_lengths
            and self.average_length == other.average_length
            and self.average_heading_length == other.average_heading_length
            and self.average_routing_length == other.average_routing_length
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        allowed_document_ids: frozenset[str] | None = None,
    ) -> tuple[LocalIndexDocumentSearchHit, ...]:
        allowed = None
        if allowed_document_ids is not None:
            unknown_document_ids = sorted(
                allowed_document_ids - self._document_ordinals_by_id.keys()
            )
            if unknown_document_ids:
                raise ValueError(
                    f"local index-document scope names unknown documents: {unknown_document_ids}"
                )
            allowed = {
                ordinal
                for item in allowed_document_ids
                for ordinal in self._document_ordinals_by_id[item]
            }
        scores = _field_scores(
            query,
            self.configuration,
            allowed,
            (self._text_postings, self._text_lengths, self.average_length),
            (self._heading_postings, self._heading_lengths, self.average_heading_length),
            (self._routing_postings, self._routing_lengths, self.average_routing_length),
        )
        ranked = _top_hits(
            (
                (score, self.documents[i].index_document_id)
                for i, score in scores.items()
                if score > 0
            ),
            top_k,
        )
        return tuple(
            LocalIndexDocumentSearchHit(
                index_document_id=identity,
                score=round(score, 12),
                rank=rank,
                index_kind=LocalIndexKind.lexical_bm25,
            )
            for rank, (score, identity) in enumerate(ranked, start=1)
        )


class LocalHashEmbeddingModel:
    """Deterministic signed-feature hashing for the offline reference index."""

    model_id = "super-rag-local-hash-embedding.v1"
    licence_id = "Apache-2.0"

    def __init__(self, *, dimension: int = 256) -> None:
        if dimension < 16 or dimension > 16_384:
            raise ValueError("local embedding dimension must be between 16 and 16384")
        self.dimension = dimension

    def encode(self, text: str) -> tuple[float, ...]:
        vector = [0.0] * self.dimension
        terms = _tokens(text)
        for term in terms:
            digest = hashlib.sha256(term.encode("utf-8")).digest()
            index = int.from_bytes(digest[:8], "big") % self.dimension
            sign = 1.0 if digest[8] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]
        return tuple(vector)


class LocalDenseIndex:
    implementation_id = "super-rag-local-dense-flat.v1"
    licence_id = "Apache-2.0"

    def __init__(
        self,
        leaves: tuple[IndexedLeaf, ...] | list[IndexedLeaf],
        *,
        model: LocalHashEmbeddingModel | None = None,
    ) -> None:
        self.leaves = _validate_leaves(leaves)
        self.model = model or LocalHashEmbeddingModel()
        self.vectors = {
            leaf.leaf_id: self.model.encode(_embedding_text(leaf)) for leaf in self.leaves
        }
        self.receipt = _receipt(
            self.leaves,
            LocalIndexKind.dense_feature_hash,
            f"{self.implementation_id}:{self.model.model_id}:d{self.model.dimension}",
            self.licence_id,
            payload={
                "vectors": {
                    leaf_id: [round(value, 15) for value in vector]
                    for leaf_id, vector in sorted(self.vectors.items())
                }
            },
        )

    def search(self, query: str, *, top_k: int = 5) -> tuple[LocalSearchHit, ...]:
        query_vector = self.model.encode(query)
        if not any(query_vector):
            return ()
        ranked = sorted(
            (
                sum(
                    query_value * leaf_value
                    for query_value, leaf_value in zip(
                        query_vector,
                        self.vectors[leaf.leaf_id],
                        strict=True,
                    )
                ),
                leaf.leaf_id,
            )
            for leaf in self.leaves
        )
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return tuple(
            LocalSearchHit(
                leaf_id=leaf_id,
                score=round(score, 12),
                rank=rank,
                index_kind=LocalIndexKind.dense_feature_hash,
            )
            for rank, (score, leaf_id) in enumerate(ranked[:top_k], start=1)
            if score > 0
        )


def _validate_leaves(
    leaves: tuple[IndexedLeaf, ...] | list[IndexedLeaf],
) -> tuple[IndexedLeaf, ...]:
    if not leaves:
        raise ValueError("local indexes require at least one source leaf")
    ordered = tuple(sorted(leaves, key=lambda leaf: (leaf.source_order, leaf.leaf_id)))
    ids = [leaf.leaf_id for leaf in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError("local index leaves must have unique identities")
    generations = {leaf.generation_id for leaf in ordered}
    if len(generations) != 1:
        raise ValueError("a local index cannot mix corpus generations")
    known = set(ids)
    for leaf in ordered:
        if leaf.previous_leaf_id and leaf.previous_leaf_id not in known:
            raise ValueError("indexed leaf has an unknown previous neighbor")
        if leaf.next_leaf_id and leaf.next_leaf_id not in known:
            raise ValueError("indexed leaf has an unknown next neighbor")
    return ordered


def _receipt(
    leaves: tuple[IndexedLeaf, ...],
    kind: LocalIndexKind,
    implementation_id: str,
    licence_id: str,
    *,
    payload: dict[str, object],
) -> LocalIndexReceipt:
    digest = canonical_digest(
        {
            "implementation_id": implementation_id,
            "generation_id": leaves[0].generation_id,
            "ordered_leaf_ids": [leaf.leaf_id for leaf in leaves],
            "leaf_content_digests": [leaf.content_digest for leaf in leaves],
            "payload": payload,
        }
    )
    return LocalIndexReceipt(
        receipt_id=f"receipt:{kind.value}:{digest.removeprefix('sha256:')[:32]}",
        generation_id=leaves[0].generation_id,
        index_kind=kind,
        implementation_id=implementation_id,
        licence_id=licence_id,
        leaf_count=len(leaves),
        ordered_leaf_ids=tuple(leaf.leaf_id for leaf in leaves),
        index_digest=digest,
    )


def _embedding_text(leaf: IndexedLeaf) -> str:
    return "\n".join((*leaf.heading_path, leaf.text))


def _tokens(text: str, *, mode: LexicalTokenization = LexicalTokenization.surface) -> list[str]:
    surface = [token.casefold() for token in _TOKEN.findall(text)]
    if mode == LexicalTokenization.surface:
        return surface
    expanded: list[str] = []
    for token in surface:
        expanded.append(token)
        parts = [part for part in re.split(r"[-']+", token) if part and part != token]
        expanded.extend(parts)
        if mode == LexicalTokenization.surface_parts_and_english_morphology:
            for item in (token, *parts):
                morphology_key = _english_morphology_key(item)
                if morphology_key != item:
                    expanded.append(f"morph:{morphology_key}")
    return expanded


def _english_morphology_key(token: str) -> str:
    """Return one conservative English-only comparison key.

    Surface tokens always remain in the index. The key is deliberately narrow and
    exists only in the opt-in English profile, so an imperfect normalization can add
    recall but cannot remove an exact lexical match.
    """

    if len(token) < 5 or not token.isalpha():
        return token
    analysis_family = re.match(
        r"^(?P<root>.+?)(?:ysis|yses|yse|yze|ysed|yzed|ysing|yzing)$",
        token,
    )
    if analysis_family is not None and len(analysis_family.group("root")) >= 3:
        return analysis_family.group("root") + "ys"
    if token.endswith("ies") and len(token) > 5:
        return token[:-3] + "y"
    if token.endswith("sses"):
        return token[:-2]
    for suffix in ("ingly", "edly", "ing", "ed"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            stem = token[: -len(suffix)]
            if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
                stem = stem[:-1]
            return stem
    for suffix in ("ments", "ment", "ness", "ers", "er", "ly"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")) and len(token) > 5:
        return token[:-1]
    return token


_FieldIndex = tuple[dict[str, list[tuple[int, int]]], tuple[int, ...], float]


def _field_scores(
    query: str,
    config: LexicalIndexConfiguration,
    allowed: set[int] | None,
    text: _FieldIndex,
    heading: _FieldIndex,
    routing: _FieldIndex,
) -> dict[int, float]:
    """Apply eligibility to postings while keeping document frequencies corpus-wide."""
    terms = tuple(sorted(set(_tokens(query, mode=config.tokenization))))
    if not terms or (allowed is not None and not allowed):
        return {}
    totals: dict[int, float] = {}
    for weight, (postings, lengths, average) in (
        (config.text_weight, text),
        (config.heading_weight, heading),
        (config.routing_weight, routing),
    ):
        if not weight or not postings:
            continue
        values = _posting_bm25_scores(
            terms,
            postings=postings,
            lengths=lengths,
            document_count=len(lengths),
            average_length=average,
            k1=config.k1,
            b=config.b,
            allowed_ordinals=allowed,
        )
        if weight == 1 and not totals:
            totals = values
        else:
            for ordinal, value in values.items():
                totals[ordinal] = totals.get(ordinal, 0.0) + weight * value
    return totals


def _top_hits(ranked: Iterable[tuple[float, str]], top_k: int) -> list[tuple[float, str]]:
    # Preserve the original slice semantics for callers of the in-memory indexes.
    if top_k < 0:
        return sorted(ranked, key=lambda item: (-item[0], item[1]))[:top_k]
    return heapq.nsmallest(top_k, ranked, key=lambda item: (-item[0], item[1]))


def _build_postings(
    texts: Iterable[str],
    *,
    mode: LexicalTokenization,
) -> tuple[dict[str, list[tuple[int, int]]], tuple[int, ...]]:
    return _token_postings(_tokens(text, mode=mode) for text in texts)


def _token_postings(
    token_lists: Iterable[list[str]],
) -> tuple[dict[str, list[tuple[int, int]]], tuple[int, ...]]:
    postings: dict[str, list[tuple[int, int]]] = {}
    lengths: list[int] = []
    for ordinal, tokens in enumerate(token_lists):
        frequencies = Counter(tokens)
        lengths.append(sum(frequencies.values()))
        for term, frequency in frequencies.items():
            postings.setdefault(term, []).append((ordinal, frequency))
    return postings, tuple(lengths)


def _nonempty_average(lengths: tuple[int, ...]) -> float:
    nonempty_count = sum(length > 0 for length in lengths)
    return sum(lengths) / nonempty_count if nonempty_count else 1.0


def _posting_bm25_scores(
    query_terms: tuple[str, ...],
    *,
    postings: dict[str, list[tuple[int, int]]],
    lengths: tuple[int, ...],
    document_count: int,
    average_length: float,
    k1: float,
    b: float,
    allowed_ordinals: set[int] | None,
) -> dict[int, float]:
    scores: dict[int, float] = {}
    denominator = max(average_length, 1)
    for term in query_terms:
        rows = postings.get(term)
        if not rows:
            continue
        document_frequency = len(rows)
        inverse_frequency = math.log(
            1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
        )
        for ordinal, frequency in rows:
            if allowed_ordinals is not None and ordinal not in allowed_ordinals:
                continue
            length_ratio = lengths[ordinal] / denominator
            scores[ordinal] = scores.get(ordinal, 0.0) + inverse_frequency * (
                frequency * (k1 + 1) / (frequency + k1 * (1 - b + b * length_ratio))
            )
    return scores


__all__ = [
    "RAGI_BM25_CONFIGURATION",
    "RAGI_PARAGRAPH_BM25_CONFIGURATION",
    "RAGI_PARAGRAPH_ENGLISH_MORPHOLOGY_CONFIGURATION",
    "RAGI_TABLE_ROUTING_CONFIGURATION",
    "REFERENCE_BM25_CONFIGURATION",
    "IndexDocumentKind",
    "IndexedLeaf",
    "LexicalIndexConfiguration",
    "LexicalTokenization",
    "LocalDenseIndex",
    "LocalHashEmbeddingModel",
    "LocalIndexDocument",
    "LocalIndexDocumentLexicalIndex",
    "LocalIndexDocumentReceipt",
    "LocalIndexDocumentSearchHit",
    "LocalIndexKind",
    "LocalIndexReceipt",
    "LocalLexicalIndex",
    "LocalSearchHit",
    "representation_index_document",
]
