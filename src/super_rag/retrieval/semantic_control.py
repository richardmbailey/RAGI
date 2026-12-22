"""Deadline and cancellation control for bounded semantic model stages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic_ns


class SemanticGroundingCancelledError(RuntimeError):
    """Raised when an in-flight semantic grounding request is cancelled."""


@dataclass(frozen=True)
class SemanticGroundingControl:
    """One monotonic deadline and cooperative cancellation callback."""

    deadline_ns: int
    cancel_requested: Callable[[], bool]

    @classmethod
    def from_timeout_ms(
        cls,
        *,
        timeout_ms: int,
        cancel_requested: Callable[[], bool],
    ) -> SemanticGroundingControl:
        if timeout_ms < 1:
            raise ValueError("semantic grounding timeout must be positive")
        return cls(
            deadline_ns=monotonic_ns() + timeout_ms * 1_000_000,
            cancel_requested=cancel_requested,
        )

    def remaining_seconds(self) -> float:
        return max(0.0, (self.deadline_ns - monotonic_ns()) / 1_000_000_000)

    def raise_if_stopped(self) -> None:
        if self.cancel_requested():
            raise SemanticGroundingCancelledError("semantic grounding was cancelled")
        if self.remaining_seconds() <= 0:
            raise TimeoutError("semantic grounding deadline expired")


__all__ = [
    "SemanticGroundingCancelledError",
    "SemanticGroundingControl",
]
