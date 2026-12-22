"""Immutable sentence spans that resolve to exact slices of one source version."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.retrieval.contracts import text_digest

_DIGEST_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")


class _PysbdCharacterSpan(Protocol):
    sent: str
    start: int
    end: int


class _PysbdSegmenter(Protocol):
    def segment(self, text: str) -> Sequence[_PysbdCharacterSpan]: ...


def _span_identifier(
    *,
    evidence_id: str,
    ordinal: int,
    source_text_digest: str,
    start_char: int,
    end_char: int,
    span_text_digest: str,
) -> str:
    identity_digest = text_digest(
        "\0".join(
            (
                evidence_id,
                str(ordinal),
                source_text_digest,
                str(start_char),
                str(end_char),
                span_text_digest,
            )
        )
    )
    return f"{evidence_id}#sentence-{ordinal:04d}-{identity_digest[7:19]}"


class SourceBoundEvidenceSpan(BaseModel):
    """One non-empty exact source sentence with version-bound identity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    span_id: str = Field(min_length=1, max_length=600)
    evidence_id: str = Field(min_length=1, max_length=300)
    ordinal: int = Field(ge=1)
    source_text_digest: str
    span_text_digest: str
    text: str = Field(min_length=1, max_length=100_000)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    @model_validator(mode="after")
    def _identity_matches_fields(self) -> SourceBoundEvidenceSpan:
        if self.end_char - self.start_char != len(self.text):
            raise ValueError("source-bound span offsets must match its exact text length")
        if _DIGEST_PATTERN.fullmatch(self.source_text_digest) is None:
            raise ValueError("source text digest is malformed")
        if self.span_text_digest != text_digest(self.text):
            raise ValueError("source-bound span text digest differs")
        expected_id = _span_identifier(
            evidence_id=self.evidence_id,
            ordinal=self.ordinal,
            source_text_digest=self.source_text_digest,
            start_char=self.start_char,
            end_char=self.end_char,
            span_text_digest=self.span_text_digest,
        )
        if self.span_id != expected_id:
            raise ValueError("source-bound span identifier differs")
        return self

    def verify_against_source(self, source_text: str) -> None:
        if text_digest(source_text) != self.source_text_digest:
            raise ValueError("source digest differs from the span registry")
        if source_text[self.start_char : self.end_char] != self.text:
            raise ValueError("source slice differs from the registered span text")


class ExactSentenceOffset(BaseModel):
    """One exact sentence offset without assigning it evidential authority."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1, max_length=5_000_000)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    @model_validator(mode="after")
    def _offset_matches_text(self) -> ExactSentenceOffset:
        if self.end_char - self.start_char != len(self.text):
            raise ValueError("sentence offsets must match their exact text length")
        return self


def segment_exact_sentence_offsets(
    source_text: str,
    *,
    language: str = "en",
) -> tuple[ExactSentenceOffset, ...]:
    """Return nondestructive sentence offsets without creating evidence spans."""

    if not source_text or not source_text.strip():
        raise ValueError("source text must contain non-whitespace text")
    if language != "en":
        raise ValueError("sentence-offset segmentation has no registered language profile")
    # Only document processing needs the segmenter. Importing it in a command
    # client can mix third-party syntax warnings with a JSON error response.
    import pysbd  # type: ignore[import-untyped]

    segmenter_factory = cast(
        Callable[..., _PysbdSegmenter], vars(pysbd)["Segmenter"]
    )
    segmenter = segmenter_factory(language=language, clean=False, char_span=True)
    raw_segments = segmenter.segment(source_text)
    cursor = 0
    offsets: list[ExactSentenceOffset] = []
    for segment in raw_segments:
        raw_start = int(segment.start)
        raw_end = int(segment.end)
        if (
            raw_start < cursor
            or raw_end <= raw_start
            or raw_end > len(source_text)
            or segment.sent != source_text[raw_start:raw_end]
            or source_text[cursor:raw_start].strip()
        ):
            raise ValueError("sentence segmenter did not preserve the complete source text")
        cursor = raw_end
        raw_text = source_text[raw_start:raw_end]
        left_trim = len(raw_text) - len(raw_text.lstrip())
        right_trimmed = raw_text.rstrip()
        if right_trimmed[left_trim:]:
            start = raw_start + left_trim
            end = raw_start + len(right_trimmed)
            offsets.append(
                ExactSentenceOffset(
                    text=source_text[start:end],
                    start_char=start,
                    end_char=end,
                )
            )
    if source_text[cursor:].strip():
        raise ValueError("sentence segmenter did not preserve the complete source text")
    if not offsets:
        raise ValueError("sentence segmenter produced no non-empty spans")
    return tuple(offsets)


def segment_source_text(
    *, evidence_id: str, source_text: str
) -> tuple[SourceBoundEvidenceSpan, ...]:
    """Segment English text without cleaning and bind every sentence to raw offsets."""

    if not evidence_id:
        raise ValueError("evidence identifier must be non-empty")
    offsets = segment_exact_sentence_offsets(source_text, language="en")
    source_digest = text_digest(source_text)
    spans: list[SourceBoundEvidenceSpan] = []
    for offset in offsets:
        start = offset.start_char
        end = offset.end_char
        sentence = offset.text
        ordinal = len(spans) + 1
        sentence_digest = text_digest(sentence)
        spans.append(
            SourceBoundEvidenceSpan(
                span_id=_span_identifier(
                    evidence_id=evidence_id,
                    ordinal=ordinal,
                    source_text_digest=source_digest,
                    start_char=start,
                    end_char=end,
                    span_text_digest=sentence_digest,
                ),
                evidence_id=evidence_id,
                ordinal=ordinal,
                source_text_digest=source_digest,
                span_text_digest=sentence_digest,
                text=sentence,
                start_char=start,
                end_char=end,
            )
        )
    return tuple(spans)


def resolve_contiguous_span_range(
    *,
    spans: Sequence[SourceBoundEvidenceSpan],
    source_text: str,
    start_span_id: str,
    end_span_id: str,
    maximum_sentences: int,
) -> str:
    """Resolve one allow-listed, ordered sentence range to the canonical raw slice."""

    if maximum_sentences < 1:
        raise ValueError("maximum sentence count must be positive")
    if not spans:
        raise ValueError("span registry must be non-empty")
    if [span.ordinal for span in spans] != list(range(1, len(spans) + 1)):
        raise ValueError("span registry ordinals must be contiguous and ordered")
    if len({span.span_id for span in spans}) != len(spans):
        raise ValueError("span registry identifiers must be unique")
    if len({span.evidence_id for span in spans}) != 1:
        raise ValueError("a span registry must belong to one evidence source")
    for span in spans:
        span.verify_against_source(source_text)
    index_by_id = {span.span_id: index for index, span in enumerate(spans)}
    if start_span_id not in index_by_id or end_span_id not in index_by_id:
        raise ValueError("unknown span identifier")
    start_index = index_by_id[start_span_id]
    end_index = index_by_id[end_span_id]
    if start_index > end_index:
        raise ValueError("span range must be ordered")
    if end_index - start_index + 1 > maximum_sentences:
        raise ValueError("span range exceeds its sentence cap")
    start_char = spans[start_index].start_char
    end_char = spans[end_index].end_char
    resolved = source_text[start_char:end_char]
    if not resolved or resolved != source_text[start_char:end_char]:
        raise ValueError("resolved span range differs from the source slice")
    return resolved
