"""Keep original coordinates through selection. Boundaries suggest what to read together."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from threading import Lock

from super_rag.retrieval.associative_evidence.policy import exact_digest

from .policy import MAX_LINE, MAX_PARTS

_STOP = re.compile(r"""[.!?][)\]}"'\u2019\u201d]*(?=\s|$)""")
_SHORT = re.compile(r"\b(?:[A-Za-z]|et al|figs?|e\.g|i\.e|dr|mr|mrs|prof|vs|no)\.$", re.I)


@dataclass(frozen=True, slots=True)
class Part:
    key: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Statement:
    parts: tuple[Part, ...]
    before: bool = False
    after: bool = False

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(p.key for p in self.parts)

    @property
    def bounded(self) -> bool:
        return not self.before and not self.after and len(self.parts) <= MAX_PARTS


def _stops(text: str) -> tuple[int, ...]:
    # A period between digits is not a break. Treat a doubtful abbreviation
    # conservatively. These are routing hints, never semantic tests.
    return tuple(
        m.end()
        for m in _STOP.finditer(text)
        if not _SHORT.search(text[max(0, m.start() - 10) : m.end()])
    )


def ended(text: str) -> bool:
    return len(text.rstrip()) in _stops(text)


def statements(
    lines: tuple[tuple[str, str], ...], *, before: bool = False
) -> tuple[Statement, ...]:
    """Split an already verified run into source intervals without changing its text."""
    found = []
    parts: list[Part] = []
    for key, text in lines:
        pos = 0
        stops = _stops(text)
        for ordinal, stop in enumerate((*stops, len(text))):
            fragment = text[pos:stop]
            if fragment.strip():
                left = pos + len(fragment) - len(fragment.lstrip())
                parts.append(Part(key, left, pos + len(fragment.rstrip())))
            pos = stop
            if ordinal < len(stops) and parts:
                found.append(Statement(tuple(parts), before))
                parts = []
                before = False
    if parts:
        found.append(Statement(tuple(parts), before, after=True))
    return tuple(found)


@dataclass(frozen=True, slots=True)
class Line:
    """No words from an unselected neighbour are retained."""

    digest: str
    previous: str | None
    following: str | None
    continues: bool


@dataclass(frozen=True, slots=True)
class WriterSource:
    alias: str
    artifact: str
    document: str
    whole: str
    spans: tuple[str, ...]
    heading: str | None


@dataclass(frozen=True, slots=True)
class Reading:
    groups: tuple[Statement, ...]
    clipped: tuple[str, ...]
    sources: tuple[tuple[str, str, str], ...]
    writer: tuple[WriterSource, ...] = ()

    def for_alias(self, alias: str) -> tuple[Statement, ...]:
        return tuple(g for g in self.groups if alias in g.keys)


class Catalogue:
    """One request's checked links, prior to source fitting. No implicit text recovery."""

    def __init__(self) -> None:
        self._rows: dict[str, Line] = {}
        self._lock = Lock()

    def remember(self, rows: Mapping[str, Line]) -> None:
        with self._lock:
            if any(k in self._rows and self._rows[k] != row for k, row in rows.items()):
                raise ValueError("changed evidence context")
            self._rows.update(rows)

    def fit(
        self, visible: Mapping[str, tuple[str, str]], *, shortened: frozenset[str] = frozenset()
    ) -> Reading:
        """Translate only intact originals into the aliases actually visible on this call."""
        with self._lock:
            rows = {key: self._rows[key] for key, _ in visible.values() if key in self._rows}
        by_id = {k: alias for alias, (k, _) in visible.items()}
        if len(by_id) != len(visible):
            raise ValueError("ambiguous evidence context")
        if not shortened <= visible.keys():
            raise ValueError("unknown shortened source")
        clipped = set(shortened)
        for k, row in tuple(rows.items()):
            alias = by_id[k]
            text = visible[alias][1]
            if alias in clipped or exact_digest(text) != row.digest or len(text) > MAX_LINE:
                clipped.add(alias)
                del rows[k]
        groups: list[Statement] = []
        used: set[str] = set()
        for first, row in rows.items():
            if row.previous in rows:
                continue
            run: list[tuple[str, str]] = []
            key: str | None = first
            while key is not None and key in rows:
                if key in used:
                    raise ValueError("ambiguous sequence in evidence context")
                used.add(key)
                alias = by_id[key]
                run.append((alias, visible[alias][1]))
                following = rows[key].following
                if following in rows and rows[following].previous != key:
                    raise ValueError("nonreciprocal evidence context")
                key = following
            groups.extend(statements(tuple(run), before=row.continues))
        if used != rows.keys():
            raise ValueError("broken or cyclic evidence context")
        return Reading(
            tuple(groups),
            tuple(a for a in visible if a in clipped),
            tuple((a, k, exact_digest(text)) for a, (k, text) in visible.items()),
        )
