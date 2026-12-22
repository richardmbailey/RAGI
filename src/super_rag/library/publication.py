"""Publication details a source explicitly supplies for its passages."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator

PublicationPrecision = Literal["date", "minute", "second", "fractional_second"]
PublicationOrder = Literal["before", "after", "equal", "overlap", "unknown"]

_CIVIL_DATE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
_DATE_TIME = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?P<seconds>:\d{2})?"
    r"(?P<fraction>\.\d{1,6})?(?P<offset>Z|[+-]\d{2}:?\d{2})?",
    re.ASCII,
)


def _parse_publication_time(value: str) -> tuple[str, PublicationPrecision]:
    value = value.strip()
    if _CIVIL_DATE.fullmatch(value):
        return date.fromisoformat(value).isoformat(), "date"
    match = _DATE_TIME.fullmatch(value)
    if match is None or (match["fraction"] and not match["seconds"]):
        raise ValueError("publication date or time must be an ISO calendar date or date-time")

    offset = match["offset"]
    if offset and offset != "Z":
        hours, minutes = offset[1:3], offset[-2:]
        if int(hours) > 23 or int(minutes) > 59:
            raise ValueError("publication time has an invalid UTC offset")
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is not None:
        try:
            instant = instant.astimezone(UTC)
        except OverflowError as exc:
            raise ValueError("publication time falls outside the supported UTC calendar") from exc
    suffix = "Z" if instant.tzinfo is not None else ""
    local = instant.replace(tzinfo=None)
    if match["fraction"]:
        digits = len(match["fraction"])
        return local.isoformat(timespec="microseconds")[: 19 + digits] + suffix, "fractional_second"
    if match["seconds"]:
        return local.isoformat(timespec="seconds") + suffix, "second"
    return local.isoformat(timespec="minutes") + suffix, "minute"


class PublicationTime(BaseModel):
    """An ISO calendar date or date-time at the precision the source supplied."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    precision: PublicationPrecision
    value: str

    @field_validator("value")
    @classmethod
    def _normalize_value(cls, value: str, info: ValidationInfo) -> str:
        normalized, precision = _parse_publication_time(value)
        if precision != info.data.get("precision"):
            raise ValueError("publication time does not match its declared precision")
        return normalized

    @classmethod
    def from_value(cls, value: str) -> PublicationTime:
        normalized, precision = _parse_publication_time(value)
        return cls(precision=precision, value=normalized)


class SourcePublication(BaseModel):
    """Source document metadata independent of the passage or any query."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    publisher: str | None = None
    published_at: PublicationTime | None = None
    source_url: str | None = None

    @field_validator("publisher")
    @classmethod
    def _normalize_publisher(cls, value: str | None) -> str | None:
        return (" ".join(value.split()) or None) if value is not None else None

    @field_validator("source_url")
    @classmethod
    def _normalize_url(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        value = value.strip()
        if any(character.isspace() for character in value):
            raise ValueError("source URL may not contain unescaped whitespace")
        return value

    @classmethod
    def from_fields(
        cls,
        *,
        publisher: str | None = None,
        published_at: str | None = None,
        source_url: str | None = None,
    ) -> SourcePublication:
        if published_at is not None and not isinstance(published_at, str):
            raise ValueError("publication date or time must be supplied as ISO text")
        return cls(
            publisher=publisher,
            published_at=PublicationTime.from_value(published_at)
            if published_at is not None and published_at.strip()
            else None,
            source_url=source_url,
        )


_SECOND = 1_000_000
_DAY = 86_400 * _SECOND


def _time_bounds(value: PublicationTime) -> tuple[int, int]:
    if value.precision == "date":
        start = date.fromisoformat(value.value).toordinal() * _DAY
        return start - _DAY, start + 2 * _DAY

    instant = datetime.fromisoformat(value.value)
    seconds = instant.hour * 3600 + instant.minute * 60 + instant.second
    start = instant.toordinal() * _DAY + seconds * _SECOND + instant.microsecond
    if value.precision == "minute":
        width = 60 * _SECOND
    elif value.precision == "second":
        width = _SECOND
    else:
        digits = len(value.value.removesuffix("Z").split(".")[1])
        width = 10 ** (6 - digits)
    if instant.tzinfo is None:
        # A missing offset could shift the reported time by almost a whole day.
        return start - _DAY, start + width + _DAY
    return start, start + width


def compare_publication_times(
    left: PublicationTime | None, right: PublicationTime | None
) -> PublicationOrder:
    """Compare reported times, allowing for overlapping precision and unknown offsets."""
    if left is None or right is None:
        return "unknown"
    if left == right and left.value.endswith("Z"):
        return "equal"
    left_start, left_end = _time_bounds(left)
    right_start, right_end = _time_bounds(right)
    if left_end <= right_start:
        return "before"
    if right_end <= left_start:
        return "after"
    return "overlap"


def render_source_details(title: str, publication: SourcePublication | None = None) -> str:
    """Render source details before one passage in a representation shared by readers."""
    lines = [f"Source title: {' '.join(title.split())}"]
    if publication is None:
        return lines[0]
    if publication.publisher:
        lines.append(f"Source publisher: {publication.publisher}")
    if publication.published_at is not None:
        published = publication.published_at
        if published.precision == "date":
            lines.append(f"Source publication date: {published.value} (date only)")
        else:
            precision = published.precision.replace("_", " ")
            offset = "UTC" if published.value.endswith("Z") else "time zone unknown"
            lines.append(
                f"Source publication time: {published.value} ({offset}, {precision} precision)"
            )
    if publication.source_url:
        lines.append(f"Source URL: {publication.source_url}")
    return "\n".join(lines)
