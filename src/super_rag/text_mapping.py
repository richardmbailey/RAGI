"""Gap-free mappings from derived text back to exact source-character ranges."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

_LINE_BREAK_SUFFIXES = frozenset(
    {
        "able",
        "al",
        "ed",
        "enced",
        "er",
        "ers",
        "est",
        "ible",
        "ic",
        "ing",
        "ity",
        "ities",
        "less",
        "ly",
        "ment",
        "ments",
        "ness",
        "ous",
        "s",
        "tion",
        "tions",
    }
)


def should_remove_visual_line_hyphen(left: str, right: str) -> bool:
    """Distinguish a word broken by layout from a compound's real hyphen."""

    if not left.endswith("-") or not right[:1].islower():
        return False
    left_token = left.rsplit(maxsplit=1)[-1][:-1]
    right_token = right.split(maxsplit=1)[0].rstrip(".,;:!?)]}\"\u2019\u201d")
    if "-" in left_token:
        return False
    return len(left_token) <= 3 or right_token.casefold() in _LINE_BREAK_SUFFIXES


class TextMappingOperation(StrEnum):
    exact_copy = "exact_copy"
    inserted_separator = "inserted_separator"
    removed_line_break_hyphen = "removed_line_break_hyphen"
    preserved_newline = "preserved_newline"
    forced_overlap = "forced_overlap"


class SourceTextRange(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_leaf_id: str = Field(min_length=1, max_length=500)
    source_element_id: str = Field(min_length=1, max_length=500)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    @model_validator(mode="after")
    def _range_is_non_empty(self) -> SourceTextRange:
        if self.end_char <= self.start_char:
            raise ValueError("source text ranges require end after start")
        return self


class TextMappingSegment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_start: int = Field(ge=0)
    output_end: int = Field(ge=0)
    operation: TextMappingOperation
    source_ranges: tuple[SourceTextRange, ...] = Field(default_factory=tuple, max_length=500)

    @model_validator(mode="after")
    def _operation_has_compatible_ranges(self) -> TextMappingSegment:
        output_length = self.output_end - self.output_start
        if output_length < 0:
            raise ValueError("text mappings require ordered output offsets")
        if self.operation == TextMappingOperation.removed_line_break_hyphen:
            if output_length != 0 or len(self.source_ranges) != 1:
                raise ValueError("removed hyphens require one source range and no output")
            source = self.source_ranges[0]
            if source.end_char - source.start_char != 1:
                raise ValueError("a removed line-break hyphen must map one source character")
            return self
        if output_length == 0:
            raise ValueError("only removed source characters may have an empty output range")
        if self.operation in {
            TextMappingOperation.exact_copy,
            TextMappingOperation.forced_overlap,
        }:
            if not self.source_ranges:
                raise ValueError("exact and overlap mappings require source ranges")
            source_length = sum(
                source.end_char - source.start_char for source in self.source_ranges
            )
            if source_length != output_length:
                raise ValueError("exact mapping source and output lengths must match")
        elif self.source_ranges:
            raise ValueError("derived separators and newlines cannot claim source ranges")
        return self


def validate_text_mapping(
    output_text: str,
    segments: Sequence[TextMappingSegment],
    *,
    source_text_by_element_id: Mapping[str, str] | None = None,
    source_leaf_id_by_element_id: Mapping[str, str] | None = None,
) -> None:
    """Validate complete output coverage and, when supplied, exact source slices."""

    if not output_text:
        raise ValueError("mapped output text must be non-empty")
    if not segments:
        raise ValueError("mapped output text requires mapping segments")
    cursor = 0
    for segment in segments:
        if segment.output_start != cursor:
            raise ValueError("text mappings must be ordered and gap free")
        output_slice = output_text[segment.output_start : segment.output_end]
        if segment.operation == TextMappingOperation.inserted_separator:
            if not output_slice or not output_slice.isspace():
                raise ValueError("inserted separators must contain only whitespace")
        elif segment.operation == TextMappingOperation.preserved_newline:
            if not output_slice or set(output_slice) - {"\r", "\n"}:
                raise ValueError("preserved newlines must contain only newline characters")
        exact_source_parts: list[str] = []
        for source in segment.source_ranges:
            if source_leaf_id_by_element_id is not None and (
                source_leaf_id_by_element_id.get(source.source_element_id)
                != source.source_leaf_id
            ):
                raise ValueError("text mapping source leaf differs from the element binding")
            if source_text_by_element_id is not None:
                try:
                    source_text = source_text_by_element_id[source.source_element_id]
                except KeyError as exc:
                    raise ValueError("text mapping references an unknown source element") from exc
                if source.end_char > len(source_text):
                    raise ValueError("text mapping source range exceeds its element text")
                exact_source_parts.append(source_text[source.start_char : source.end_char])
        if source_text_by_element_id is not None:
            if segment.operation in {
                TextMappingOperation.exact_copy,
                TextMappingOperation.forced_overlap,
            } and output_slice != "".join(exact_source_parts):
                raise ValueError("mapped output differs from the exact source slice")
            if segment.operation == TextMappingOperation.removed_line_break_hyphen and (
                exact_source_parts != ["-"]
            ):
                raise ValueError("removed line-break source character is not a hyphen")
        cursor = segment.output_end
    if cursor != len(output_text):
        raise ValueError("text mappings must cover the complete output")


__all__ = [
    "SourceTextRange",
    "TextMappingOperation",
    "TextMappingSegment",
    "should_remove_visual_line_hyphen",
    "validate_text_mapping",
]
