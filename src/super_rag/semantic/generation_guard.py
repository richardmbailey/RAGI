"""Check a question's current permission after readiness and just before transport."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

Guard = Callable[[], None]
_GENERATION_GUARD: ContextVar[Guard | None] = ContextVar("question_generation_guard", default=None)


def generation_guard() -> Guard | None:
    return _GENERATION_GUARD.get()


@contextmanager
def guard_generation(check: Guard) -> Iterator[None]:
    previous = generation_guard()

    def joined() -> None:
        check()
        if previous is not None:
            previous()

    token = _GENERATION_GUARD.set(joined if previous is not None else check)
    try:
        yield
    finally:
        _GENERATION_GUARD.reset(token)
