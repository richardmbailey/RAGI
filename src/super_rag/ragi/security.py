"""Small bounded controls for the single-user loopback application profile."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from threading import Lock
from time import monotonic


class LocalMutationLimiter:
    def __init__(
        self,
        *,
        maximum_requests: int = 120,
        window_seconds: float = 60.0,
        maximum_sessions: int = 1_000,
        now: Callable[[], float] = monotonic,
    ) -> None:
        if maximum_requests < 1 or window_seconds <= 0 or maximum_sessions < 1:
            raise ValueError("mutation limiter bounds must be positive")
        self.maximum_requests = maximum_requests
        self.window_seconds = window_seconds
        self.maximum_sessions = maximum_sessions
        self.now = now
        self._requests: dict[str, deque[float]] = {}
        self._lock = Lock()

    def allow(self, session_id: str) -> bool:
        timestamp = self.now()
        cutoff = timestamp - self.window_seconds
        with self._lock:
            queue = self._requests.setdefault(session_id, deque())
            while queue and queue[0] <= cutoff:
                queue.popleft()
            if len(queue) >= self.maximum_requests:
                return False
            queue.append(timestamp)
            if len(self._requests) > self.maximum_sessions:
                oldest = min(
                    self._requests,
                    key=lambda key: self._requests[key][-1]
                    if self._requests[key]
                    else float("-inf"),
                )
                if oldest != session_id:
                    self._requests.pop(oldest, None)
            return True


__all__ = ["LocalMutationLimiter"]
