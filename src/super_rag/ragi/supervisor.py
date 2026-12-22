"""One bounded worker lane per durable RAGI job kind."""

from __future__ import annotations

import logging
import sqlite3
from datetime import UTC
from threading import Event, Lock, Thread

from super_rag.ragi.contracts import JobKind, JobState
from super_rag.ragi.database import is_transient_database_contention
from super_rag.ragi.reconcile import RagiReconciler, ReconciliationReport
from super_rag.ragi.runtime import RagiRuntime

LOGGER = logging.getLogger(__name__)
_MAXIMUM_CONSECUTIVE_DATABASE_CONTENTION_RETRIES = 3


class RagiSupervisor:
    def __init__(
        self,
        runtime: RagiRuntime,
        reconciler: RagiReconciler,
        *,
        stop_event: Event | None = None,
        poll_seconds: float = 0.25,
    ) -> None:
        if poll_seconds <= 0:
            raise ValueError("worker poll interval must be positive")
        self.runtime = runtime
        self.reconciler = reconciler
        self.stop_event = stop_event or Event()
        self.poll_seconds = poll_seconds
        self.threads: dict[JobKind, Thread] = {}
        self._failure_types: dict[JobKind, str] = {}
        self._status_lock = Lock()
        self.reconciliation_report: ReconciliationReport | None = None

    def start(self) -> ReconciliationReport:
        if self.threads:
            raise RuntimeError("RAGI supervisor is already running")
        with self._status_lock:
            self._failure_types.clear()
        self.reconciliation_report = self.reconciler.run()
        for kind in JobKind:
            thread = Thread(
                target=self._worker_loop,
                args=(kind,),
                name=f"ragi-{kind.value}-worker",
                daemon=True,
            )
            self.threads[kind] = thread
            thread.start()
        return self.reconciliation_report

    def stop(self, *, timeout_seconds: float = 10.0) -> bool:
        if timeout_seconds < 0:
            raise ValueError("shutdown timeout cannot be negative")
        self.stop_event.set()
        self.runtime.cancel_active_chat_executions()
        self.runtime.cancel_active_index_executions()
        for thread in self.threads.values():
            thread.join(timeout=timeout_seconds)
        stopped = all(not thread.is_alive() for thread in self.threads.values())
        if stopped:
            self.threads.clear()
        return stopped

    @property
    def ready(self) -> bool:
        return all(self.ready_for(kind) for kind in JobKind)

    def ready_for(self, kind: JobKind) -> bool:
        thread = self.threads.get(kind)
        with self._status_lock:
            failed = kind in self._failure_types
        return thread is not None and thread.is_alive() and not failed

    def failure_reasons(self) -> tuple[str, ...]:
        with self._status_lock:
            failures = dict(self._failure_types)
        return tuple(
            f"{kind.value}_worker_failed:{failures[kind]}"
            for kind in JobKind
            if kind in failures
        )

    def _worker_loop(self, kind: JobKind) -> None:
        consecutive_database_contention = 0
        # A quick restart can precede lease expiry. Check only attempts inherited
        # at startup. A long build launched by this worker must never requeue itself.
        try:
            pending = sorted(
                self.reconciler.pending_index_leases.get(kind, ()),
                key=lambda entry: entry[0], reverse=True,
            )
            while not self.stop_event.is_set():
                try:
                    while pending:
                        now = self.runtime.now().astimezone(UTC)
                        if pending[-1][0] > now:
                            break
                        self.runtime.database.recover_expired_index_lease(
                            pending[-1][1], now=now.isoformat().replace("+00:00", "Z"),
                        )
                        pending.pop()
                        if self.stop_event.is_set():
                            return
                    job = self.runtime.process_one(kind)
                except sqlite3.OperationalError as exc:
                    if (
                        not is_transient_database_contention(exc)
                        or consecutive_database_contention
                        >= _MAXIMUM_CONSECUTIVE_DATABASE_CONTENTION_RETRIES
                    ):
                        raise
                    consecutive_database_contention += 1
                    LOGGER.warning(
                        "RAGI %s worker encountered transient SQLite contention; "
                        "retrying (%s/%s)",
                        kind.value,
                        consecutive_database_contention,
                        _MAXIMUM_CONSECUTIVE_DATABASE_CONTENTION_RETRIES,
                    )
                    self.stop_event.wait(self.poll_seconds)
                    continue
                consecutive_database_contention = 0
                if job is None:
                    self.stop_event.wait(self.poll_seconds)
                elif job.state == JobState.retryable_failure:
                    self.stop_event.wait(self.poll_seconds)
                    if not self.stop_event.is_set():
                        self.runtime.retry_job(job.job_id)
        except Exception as exc:
            with self._status_lock:
                self._failure_types[kind] = type(exc).__name__
            LOGGER.exception("RAGI %s worker stopped unexpectedly", kind.value)


__all__ = ["RagiSupervisor"]
