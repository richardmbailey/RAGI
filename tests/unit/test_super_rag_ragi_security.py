"""Bounded local mutation rate controls."""

from __future__ import annotations

from super_rag.ragi.security import LocalMutationLimiter


def test_mutation_limiter_is_session_scoped_and_recovers_after_window() -> None:
    clock = [0.0]
    limiter = LocalMutationLimiter(
        maximum_requests=2,
        window_seconds=10,
        now=lambda: clock[0],
    )

    assert limiter.allow("session:one") is True
    assert limiter.allow("session:one") is True
    assert limiter.allow("session:one") is False
    assert limiter.allow("session:two") is True
    clock[0] = 11
    assert limiter.allow("session:one") is True
