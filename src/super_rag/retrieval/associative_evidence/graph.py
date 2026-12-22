"""Temporary map of attention. Nothing in this module inserts or approves a claim."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

Probability = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
Brief = Annotated[str, Field(min_length=1, max_length=420)]
Label = Annotated[str, Field(min_length=1, max_length=16)]
_NUMBERED = re.compile(r"(?<!\w)[^\W_]+(?:-[^\W_]+)*(?!\w)")
_WORD = re.compile(r"\b[^\W\d_]{4,}\b")
_COMMON = frozenset(
    "what when have does about that with where from were which should would between these their this after before there".split()
)


def anchors(text: str) -> set[str]:
    """String matches suggest places to inspect, including codes of different lengths."""
    return {
        s
        for s in _NUMBERED.findall(text.casefold())
        if any(c.isalpha() for c in s) and any(c.isdigit() for c in s)
    }


def terms(text: str) -> set[str]:
    return (set(_WORD.findall(text.casefold())) - _COMMON) | anchors(text)


@dataclass(frozen=True, slots=True)
class Passage:
    key: str
    topic: str
    version: str
    document: str
    revision: str
    name: str
    page: int
    order: int
    context: str
    start: int
    end: int
    section: str = ""

    def __post_init__(self) -> None:
        if (
            not all(
                s.strip()
                for s in (
                    self.key,
                    self.topic,
                    self.version,
                    self.document,
                    self.revision,
                    self.name,
                )
            )
            or self.page < 1
            or self.order < 0
            or not 0 <= self.start < self.end <= len(self.context)
            or not self.text.strip()
        ):
            raise ValueError("invalid source address")

    @property
    def text(self) -> str:
        return self.context[self.start : self.end]


class _Suggestion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, str_strip_whitespace=True)


class Association(_Suggestion):
    """An open description. Support can be opposition, uncertainty or mixed."""

    theme: Annotated[str, Field(min_length=1, max_length=100)]
    description: Brief
    passages: tuple[Label, ...] = Field(min_length=1, max_length=10)
    requirements: tuple[Label, ...] = Field(max_length=10)
    strength: Probability
    relevance: Probability
    support: Brief
    confidence: Probability
    explicit: bool


class Lead(_Suggestion):
    requirement: Label
    passages: tuple[Label, ...] = Field(min_length=1, max_length=6)
    gap: Brief
    query: Annotated[str, Field(max_length=220)]
    challenge: bool


class Reading(_Suggestion):
    associations: tuple[Association, ...] = Field(max_length=18)
    leads: tuple[Lead, ...] = Field(max_length=6)


@dataclass(frozen=True, slots=True)
class Link:
    left: str
    right: str
    origin: str
    strength: float
    description: str
    relevance: float | None = None
    support: str | None = None
    confidence: float | None = None
    explicit: bool | None = None


class Graph:
    def __init__(
        self, question: str, requirements: Mapping[str, str], *, capacity: int = 64
    ) -> None:
        if (
            not question.strip()
            or not 1 <= len(requirements) <= 100
            or not 1 <= capacity <= 256
            or not all(
                re.fullmatch("R[1-9][0-9]*", k) and v.strip() for k, v in requirements.items()
            )
        ):
            raise ValueError("expected a question and named requirements")
        self.question = question
        self.requirements = dict(requirements)
        self.capacity = capacity
        self.passages: dict[str, Passage] = {}
        self.associations: list[Association] = []
        self.leads: list[Lead] = []
        self.omissions: list[str] = []
        self.omission_count = 0
        self._vectors: dict[str, tuple[float, ...]] = {}

    def extend(self, items: Iterable[Passage]) -> tuple[str, ...]:
        """Reject a changed source atomically. A further interval has its own address."""
        before = len(self.passages)
        occurrences = {v: k for k, v in self.passages.items()}
        sources = {v.key: v for v in self.passages.values()}
        for p in items:
            if p in occurrences:
                continue
            if p.key in sources:
                from dataclasses import replace

                if replace(p, start=sources[p.key].start, end=sources[p.key].end) != sources[p.key]:
                    raise ValueError("source changed")
            if len(occurrences) >= self.capacity:
                raise ValueError("graph window full")
            sources[p.key] = p
            occurrences[p] = f"P{len(occurrences) + 1}"
        self.passages = {k: v for v, k in occurrences.items()}
        return tuple(self.passages)[before:]

    def vectors(self, rows: Mapping[str, Sequence[float]]) -> None:
        """Use local, aligned vectors only. Cosine is neither truth nor confidence."""
        if not rows:
            return
        if not rows.keys() <= self.passages.keys():
            raise ValueError("unknown vector source")
        combined = {**self._vectors, **rows}
        values = np.asarray(list(combined.values()), dtype=np.float64)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError("invalid vector")
        norms = np.linalg.norm(values, axis=1)
        if not np.isfinite(norms).all() or np.any(norms <= 0):
            raise ValueError("undefined cosine")
        self._vectors = {
            k: tuple(v) for k, v in zip(combined, (values / norms[:, None]).tolist(), strict=True)
        }

    def _omit(self, reason: str) -> None:
        self.omission_count += 1
        if len(self.omissions) < 72:
            self.omissions.append(reason)

    def read(self, reading: Reading, *, visible: set[str] | None = None) -> None:
        shown = set(self.passages) if visible is None else set(self.passages) & visible
        items: tuple[Association | Lead, ...] = (*reading.associations, *reading.leads)
        for item in items:
            refs = set(item.passages)
            needs = item.requirements if isinstance(item, Association) else (item.requirement,)
            if (
                not refs <= shown
                or len(refs) != len(item.passages)
                or not set(needs) <= self.requirements.keys()
                or len(set(needs)) != len(needs)
            ):
                self._omit("invalid or out-of-view reference")
            elif item in self.associations or item in self.leads:
                self._omit("repeat")
            elif (
                len(self.associations) >= 54
                if isinstance(item, Association)
                else len(self.leads) >= 18
            ):
                self._omit("display capacity")
            elif isinstance(item, Association):
                self.associations.append(item)
            else:
                self.leads.append(item)

    def _near(self) -> Iterable[Link]:
        if not self._vectors:
            return
        keys = list(self._vectors)
        matrix = np.asarray(list(self._vectors.values()))
        scores = matrix @ matrix.T
        paired = set()
        for i, k in enumerate(keys):
            for j in sorted((j for j in range(len(keys)) if j != i), key=lambda j: -scores[i, j])[
                :3
            ]:
                weight = min(1.0, float(scores[i, j]))
                pair = tuple(sorted((i, j)))
                if weight > 0 and pair not in paired:
                    paired.add(pair)
                    yield Link(k, keys[j], "embedding", weight, "Local cosine similarity")

    def links(self) -> list[Link]:
        # Bound repeated identifiers and routine terms. Explicit observations and
        # isolated passages remain visible even if they have no automatic neighbour.
        out = [Link("Q", k, "question", 1.0, text) for k, text in self.requirements.items()]
        labels = {k: terms(v) for k, v in {"Q": self.question, **self.requirements}.items()}
        words = {k: terms(p.text) for k, p in self.passages.items()}
        codes = {k: anchors(p.text) for k, p in self.passages.items()}
        for key, requested in labels.items():
            for ref, available in words.items():
                shared = requested & available
                if shared:
                    score = len(shared) / len(requested)
                    out.append(Link(key, ref, "overlap", score, ", ".join(sorted(shared)), score))
        degree: dict[str, int] = defaultdict(int)
        for (a, p), (b, q) in combinations(self.passages.items(), 2):
            same = (p.topic, p.version, p.document, p.revision) == (
                q.topic,
                q.version,
                q.document,
                q.revision,
            )
            if same and abs(p.order - q.order) == 1 and abs(p.page - q.page) <= 1:
                out.append(Link(a, b, "adjacent", 0.6, "Neighbouring document passages"))
            elif same and p.section and p.section == q.section and abs(p.order - q.order) <= 3:
                out.append(Link(a, b, "section", 0.4, p.section))
            common = codes[a] & codes[b]
            if common and max(degree[a], degree[b]) < 3:
                out.append(Link(a, b, "identifier", 0.9, ", ".join(sorted(common))))
                degree[a] += 1
                degree[b] += 1
        out.extend(self._near())
        for i, link in enumerate(self.associations, 1):
            for target in (*link.passages, *link.requirements):
                out.append(
                    Link(
                        f"M{i}",
                        target,
                        "interpretation",
                        link.strength,
                        link.description,
                        link.relevance,
                        link.support,
                        link.confidence,
                        link.explicit,
                    )
                )
        for j, lead in enumerate(self.leads, 1):
            for source in (*lead.passages, lead.requirement):
                out.append(Link(f"G{j}", source, "gap", 0.5, lead.gap))
        return out

    def view(self) -> dict[str, object]:
        return dict(
            question=self.question,
            requirements=self.requirements.copy(),
            passages={k: asdict(p) for k, p in self.passages.items()},
            links=[asdict(e) for e in self.links()],
            associations=[v.model_dump(mode="json") for v in self.associations],
            leads=[v.model_dump(mode="json") for v in self.leads],
            omissions=list(self.omissions),
            omission_count=self.omission_count,
        )
