"""Coordinate a user's decision while the question worker retains its progress."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import Literal
from uuid import uuid4

TimeExtensionPhase = Literal["search", "reasoning", "calls"]
CALL_INCREMENT = 4


class QuestionTimeExtension:
    def __init__(self, cancellation: threading.Event, *, report: Callable[[TimeExtensionPhase, int | None], None]) -> None:
        self._report = report
        self._cancellation = cancellation
        self._condition = threading.Condition()
        self._request_id: str | None = None
        self._minimum_minutes = 1
        self._granted = 0
        self._decision_lock = threading.Lock()
        self._phase: TimeExtensionPhase = "reasoning"
        self._search_credit_seconds = 0
        self._paused_ns = 0
        self._waiting_since: int | None = None

    def pending(self) -> tuple[str, int, TimeExtensionPhase] | None:
        with self._condition:
            if self._request_id is None or self._cancellation.is_set():
                return None
            return self._request_id, self._minimum_minutes, self._phase

    def _active_ns_locked(self) -> int:
        return (self._waiting_since or time.perf_counter_ns()) - self._paused_ns

    def active_clock_ns(self) -> int:
        with self._condition:
            return self._active_ns_locked()

    def search_clock(self) -> float:
        # Both the runner and each topic use the same allowance. Waiting for a
        # decision costs no time, and each grant extends both deadlines once.
        with self._condition:
            return self._search_clock_locked()

    def _search_clock_locked(self) -> float:
        return self._active_ns_locked() / 1_000_000_000 - self._search_credit_seconds

    def granted_search_ms(self) -> int:
        with self._condition:
            return self._search_credit_seconds * 1000

    def allow_search(self, deadline: float) -> bool:
        with self._condition:
            if self._cancellation.is_set():
                return False
            if self._waiting_since is None and self._search_clock_locked() < deadline:
                return True
        with self._decision_lock:
            while not self._cancellation.is_set():
                if self.search_clock() < deadline:
                    return True
                if not self._wait(0, "search"):
                    return False
        return False

    def wait(self, missing_seconds: float) -> int:
        with self._decision_lock:
            return self._wait(missing_seconds, "reasoning")

    def wait_for_calls(self) -> int:
        """Hold this question without granting time or starting another model call."""
        with self._decision_lock:
            return self._wait(0, "calls")

    def _wait(self, missing_seconds: float, phase: TimeExtensionPhase) -> int:
        with self._condition:
            if self._cancellation.is_set():
                return 0
            self._phase = phase
            self._request_id = uuid4().hex
            self._minimum_minutes = max(1, math.ceil(missing_seconds / 60))
            self._granted = 0
            self._waiting_since = time.perf_counter_ns()
            try:
                self._report(phase, None)
                while not self._granted and not self._cancellation.is_set():
                    self._condition.wait(timeout=0.25)
                amount = 0 if self._cancellation.is_set() else self._granted
                if phase == "search":
                    self._search_credit_seconds += amount
            finally:
                self._paused_ns += time.perf_counter_ns() - self._waiting_since
                self._waiting_since = None
                self._request_id = None

        self._report(phase, amount)
        return amount

    def grant_calls(self, request_id: str) -> bool:
        with self._condition:
            if (self._phase != "calls" or self._cancellation.is_set()
                    or not self._request_id or request_id != self._request_id):
                return False
            self._granted = CALL_INCREMENT
            self._request_id = None
            self._condition.notify_all()
            return True

    def grant(self, request_id: str, minutes: int) -> bool:
        with self._condition:
            if self._phase == "calls":
                return False
            if (self._cancellation.is_set() or request_id != self._request_id
                    or not self._minimum_minutes <= minutes <= 60):
                return False
            self._granted = minutes * 60
            self._request_id = None
            self._condition.notify_all()
            return True
