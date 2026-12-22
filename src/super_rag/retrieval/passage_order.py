"""Request-local presentation of fitted originals. This object holds no source text."""

from collections.abc import Callable, Iterable
from threading import Lock
from typing import Literal, TypeVar

from super_rag.retrieval.contracts import text_digest

T = TypeVar("T")
Presentation = Literal["identifier", "search", "source"]


class PassageOrder:
    """Preserve first selection order and optional authenticated forward links."""

    def __init__(self, mode: Literal["search", "source"]) -> None:
        self.mode = mode
        self._entries: dict[str, tuple[int, str, str | None]] = {}
        self._lock = Lock()

    def remember(self, blocks: Iterable[tuple[str, str, str | None]]) -> None:
        # A later search can add passages. It cannot replace earlier bindings.
        with self._lock:
            for identity, digest, successor in blocks:
                self._entries.setdefault(identity, (len(self._entries), digest, successor))

    def arrange(
        self, items: tuple[T, ...], identify: Callable[[T], tuple[str, str]]
    ) -> tuple[T, ...]:
        """Return a permutation only. Keep the ordinary presentation for ambiguous inputs."""
        if len(items) < 2:
            return items
        evidence = [identify(item) for item in items]
        keys = [identity for identity, _ in evidence]
        if len(set(keys)) != len(keys):
            return items
        with self._lock:
            if any(key not in self._entries for key in keys):
                return items
            entries = {key: self._entries[key] for key in keys}
        selected = sorted(keys, key=lambda key: entries[key][0])
        by_id = dict(zip(keys, items, strict=True))
        if self.mode == "search":
            return tuple(by_id[key] for key in selected)

        # Never bridge a gap or infer a continuation from a shortened passage.
        full = {key for key, text in evidence if entries[key][1] == text_digest(text)}
        following = {
            key: nxt for key in full if (nxt := entries[key][2]) is not None and nxt in full
        }
        children = set(following.values())
        if len(children) != len(following):
            return items
        starts: dict[str, str] = {}
        runs: dict[str, list[T]] = {}
        for key in selected:
            if key in children:
                continue
            current = key
            runs[key] = []
            while True:
                starts[current] = key
                runs[key].append(by_id[current])
                if current not in following:
                    break
                current = following[current]
        if len(starts) != len(items):
            return items  # A cycle has no unambiguous first block.
        order = dict.fromkeys(starts[key] for key in selected)
        return tuple(item for key in order for item in runs[key])
