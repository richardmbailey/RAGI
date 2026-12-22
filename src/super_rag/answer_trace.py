"""Opt-in, private, incremental full-text traces for one RAGI question.

Trace content can contain user questions, retrieved source text, prompts, and
answers. The caller must enable tracing explicitly and choose a protected root.
The trace records explicit artifacts supplied by the application. It does not
claim to expose or reconstruct hidden model reasoning.
"""

from __future__ import annotations

import os
import re
import secrets
import threading
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Protocol


class TraceStage(StrEnum):
    """Stable section names used by answer traces."""

    original_question = "original_question"
    question_decomposition = "question_decomposition"
    conversation_resolution = "conversation_resolution"
    chain_of_abstraction = "chain_of_abstraction"
    retrieval_queries = "retrieval_queries"
    returned_chunks = "returned_chunks"
    rerank_filter = "rerank_filter"
    evidence_assessment = "evidence_assessment"
    follow_up_research = "follow_up_research"
    claims_reasoning = "claims_reasoning"
    draft_model_requests = "draft_model_requests"
    draft_model_responses = "draft_model_responses"
    first_draft = "first_draft"
    quality_checks = "quality_checks"
    revisions = "revisions"
    final_request = "final_request"
    final_answer = "final_answer"
    execution_log = "execution_log"
    referenced_figure_shortlist = "referenced_figure_shortlist"
    referenced_figure_dispatch = "referenced_figure_dispatch"
    rejected_model_outputs = "rejected_model_outputs"


class TraceStatus(StrEnum):
    """Terminal states that can be written to an answer trace."""

    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"
    interrupted = "interrupted"


# Historical pilot readers import these two names and verify exactly these files.
# Extend the current writer's layout separately to preserve those audit contracts.
_STAGE_ORDER: tuple[TraceStage, ...] = (
    TraceStage.original_question,
    TraceStage.question_decomposition,
    TraceStage.conversation_resolution,
    TraceStage.chain_of_abstraction,
    TraceStage.retrieval_queries,
    TraceStage.returned_chunks,
    TraceStage.rerank_filter,
    TraceStage.evidence_assessment,
    TraceStage.follow_up_research,
    TraceStage.claims_reasoning,
    TraceStage.draft_model_requests,
    TraceStage.draft_model_responses,
    TraceStage.first_draft,
    TraceStage.quality_checks,
    TraceStage.revisions,
    TraceStage.final_request,
    TraceStage.final_answer,
    TraceStage.execution_log,
    TraceStage.referenced_figure_shortlist,
    TraceStage.referenced_figure_dispatch,
)
_CURRENT_STAGE_ORDER = (*_STAGE_ORDER, TraceStage.rejected_model_outputs)
_CURRENT_STAGE_FILENAMES = MappingProxyType({
    stage: f"{index}_{stage.value}.txt" for index, stage in enumerate(_CURRENT_STAGE_ORDER, start=1)
})
_STAGE_FILENAMES = MappingProxyType({stage: _CURRENT_STAGE_FILENAMES[stage] for stage in _STAGE_ORDER})
_SAFE_REQUEST_ID_LENGTH = 1_000


class TraceFrameObserver(Protocol):
    """Opt-in writer observation, not authentication against hostile Python code."""

    @property
    def stage_order(self) -> tuple[TraceStage, ...]: ...
    def before_create(self, root: Path, question: str) -> None: ...
    def attach(self, trace: AnswerTrace) -> None: ...
    def bind(self, trace: AnswerTrace, request_id: str) -> None: ...
    def append(
        self,
        trace: AnswerTrace,
        stage: TraceStage,
        heading: str,
        encoded: bytes,
        content_end: int,
    ) -> None: ...
    def finished(self, trace: AnswerTrace, status: TraceStatus) -> None: ...
    def refuse(self, code: str) -> None: ...


_frame_observer_context: ContextVar[TraceFrameObserver | None] = ContextVar(
    "super_rag_trace_frame_observer", default=None,
)


@dataclass(slots=True)
class AnswerTrace:
    """Append-only trace writer for a single question execution."""

    root: Path
    directory: Path
    question_slug: str
    created_at: datetime
    _directory_fd: int = field(repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _file_descriptors: dict[TraceStage, int] = field(default_factory=dict, repr=False)
    _recorded_stages: set[TraceStage] = field(default_factory=set, repr=False)
    _finished_status: TraceStatus | None = field(default=None, repr=False)
    _frame_observer: TraceFrameObserver | None = field(default=None, repr=False)
    _frame_observer_refused: bool = field(default=False, repr=False)
    _stage_order: tuple[TraceStage, ...] = field(default=_CURRENT_STAGE_ORDER, repr=False)

    def supports_stage(self, stage: str | TraceStage) -> bool:
        """Whether this trace format includes a known diagnostic stage."""
        return _coerce_stage(stage) in self._stage_order

    @classmethod
    def create(
        cls,
        root: Path,
        question: str,
        timestamp: datetime | None = None,
        *,
        historical_pilot: bool = False,
    ) -> AnswerTrace:
        """Create a unique, private question folder and immediately record input."""

        if not isinstance(question, str):
            raise TypeError("question must be text")
        base = root.expanduser().absolute()
        observer = _frame_observer_context.get()
        stage_order = _STAGE_ORDER if historical_pilot else _CURRENT_STAGE_ORDER
        if observer is not None:
            observer.before_create(base, question)
            stage_order = observer.stage_order
        if base.is_symlink():
            raise ValueError("answer trace root cannot be a symbolic link")
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not base.is_dir():
            raise ValueError("answer trace root must be a directory")

        created_at = _utc_timestamp(timestamp)
        stamp = created_at.strftime("%Y%m%dT%H%M%S.%fZ")
        slug = _question_slug(question)
        directory: Path | None = None
        for _ in range(16):
            candidate = base / f"{stamp}_{slug}_{secrets.token_hex(4)}"
            try:
                candidate.mkdir(mode=0o700)
            except FileExistsError:
                continue
            directory = candidate
            break
        if directory is None:
            raise FileExistsError("could not create a unique answer trace directory")

        os.chmod(directory, 0o700, follow_symlinks=False)
        directory_fd = os.open(
            directory,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
        root_fd = os.open(
            base,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
        try:
            os.fsync(root_fd)
        finally:
            os.close(root_fd)
        trace = cls(
            root=base.resolve(),
            directory=directory,
            question_slug=slug,
            created_at=created_at,
            _directory_fd=directory_fd,
            _frame_observer=observer,
            _stage_order=stage_order,
        )
        try:
            if observer is not None:
                observer.attach(trace)
            trace.record(
                TraceStage.original_question,
                "Original question",
                question,
            )
        except BaseException:
            trace._refuse_frames("trace_create_failed")
            if observer is None:
                trace.close()
            else:
                # Cleanup must not replace the original observed write failure.
                try:
                    trace.close()
                except BaseException:
                    trace._refuse_frames("trace_close_failed")
            raise
        return trace

    def record(self, stage: str | TraceStage, heading: str, content: str) -> Path:
        """Append one stage entry and flush it to disk before returning."""

        try:
            return self._record(stage, heading, content)
        except BaseException:
            self._refuse_frames("trace_write_failed")
            raise

    def _record(self, stage: str | TraceStage, heading: str, content: str) -> Path:

        selected = _coerce_stage(stage)
        if selected not in self._stage_order:
            raise ValueError(f"stage is outside the selected trace format: {selected.value}")
        if not isinstance(heading, str) or not isinstance(content, str):
            raise TypeError("trace heading and content must be text")
        safe_heading = " ".join(heading.splitlines()).strip() or selected.value.replace("_", " ")
        now = datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
        payload = f"\n[{now}] {safe_heading}\n{content}"
        if not content.endswith("\n"):
            payload += "\n"
        encoded = payload.encode("utf-8")

        with self._lock:
            if self._finished_status is not None:
                raise RuntimeError("answer trace is already finished")
            try:
                descriptor = self._file_descriptors.get(selected)
                if descriptor is None:
                    descriptor = self._open_stage_file(selected)
                    self._file_descriptors[selected] = descriptor
                _write_all(descriptor, encoded)
                os.fsync(descriptor)
            except BaseException:
                self._refuse_frames("trace_write_failed")
                raise
            self._recorded_stages.add(selected)
            self._observe_frame(
                selected, safe_heading, encoded,
                len(encoded) - (0 if content.endswith("\n") else 1),
            )
            return self.directory / _CURRENT_STAGE_FILENAMES[selected]

    def has_record(self, stage: str | TraceStage) -> bool:
        """Whether this stage already contains a substantive entry."""

        selected = _coerce_stage(stage)
        with self._lock:
            return selected in self._recorded_stages

    def finish(self, status: str | TraceStatus) -> Path:
        """Record terminal status and mark sections that produced no trace data."""

        try:
            return self._finish(status)
        except BaseException:
            self._refuse_frames("trace_finish_failed")
            raise

    def _finish(self, status: str | TraceStatus) -> Path:

        try:
            terminal_status = TraceStatus(status)
        except ValueError as exc:
            raise ValueError(
                "trace status must be completed, failed, cancelled, or interrupted"
            ) from exc

        with self._lock:
            if self._finished_status is not None:
                if self._finished_status != terminal_status:
                    raise RuntimeError("answer trace already has a different terminal status")
                return self.directory

            marker = (
                "NOT REACHED OR CONDITIONAL: no stage output was recorded before this trace "
                "finished. The stage may not apply to this question, or execution may have "
                "stopped before reaching it. See the execution log for the terminal status."
            )
            for stage in self._stage_order:
                if stage not in self._recorded_stages and stage != TraceStage.execution_log:
                    self._append_locked(
                        stage,
                        "Stage not reached or conditional",
                        marker,
                    )
            self._append_locked(
                TraceStage.execution_log,
                "Trace finished",
                f"Terminal status: {terminal_status.value}",
            )
            self._finished_status = terminal_status
            self._close_file_descriptors()
            try:
                self._close_directory_descriptor()
            except BaseException:
                self._refuse_frames("trace_close_failed")
                raise
            if self._frame_observer is not None and not self._frame_observer_refused:
                try:
                    self._frame_observer.finished(self, terminal_status)
                except BaseException:
                    self._refuse_frames("trace_observer_failed")
            return self.directory

    def close(self) -> None:
        """Close open file handles without changing the trace's partial files."""

        with self._lock:
            if self._finished_status is None:
                self._refuse_frames("trace_incomplete")
            self._close_file_descriptors()
            try:
                self._close_directory_descriptor()
            except BaseException:
                self._refuse_frames("trace_close_failed")
                raise

    def _append_locked(self, stage: TraceStage, heading: str, content: str) -> None:
        now = datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
        payload = f"\n[{now}] {heading}\n{content}\n".encode()
        try:
            descriptor = self._file_descriptors.get(stage)
            if descriptor is None:
                descriptor = self._open_stage_file(stage)
                self._file_descriptors[stage] = descriptor
            _write_all(descriptor, payload)
            os.fsync(descriptor)
        except BaseException:
            self._refuse_frames("trace_write_failed")
            raise
        self._recorded_stages.add(stage)
        self._observe_frame(stage, heading, payload, len(payload) - 1)

    def _refuse_frames(self, code: str) -> None:
        if self._frame_observer is not None:
            self._frame_observer_refused = True
            try:
                self._frame_observer.refuse(code)
            except BaseException:
                # An optional observer may never replace the writer's exception.
                pass

    def _observe_frame(
        self, stage: TraceStage, heading: str, encoded: bytes, content_end: int,
    ) -> None:
        if self._frame_observer is not None and not self._frame_observer_refused:
            try:
                self._frame_observer.append(
                    self, stage, heading, encoded, content_end,
                )
            except BaseException:
                self._refuse_frames("trace_observer_failed")

    def _open_stage_file(self, stage: TraceStage) -> int:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(
            _CURRENT_STAGE_FILENAMES[stage],
            flags,
            0o600,
            dir_fd=self._directory_fd,
        )
        os.fchmod(descriptor, 0o600)
        os.fsync(self._directory_fd)
        return descriptor

    def _close_file_descriptors(self) -> None:
        for descriptor in self._file_descriptors.values():
            try:
                os.close(descriptor)
            except OSError:
                self._refuse_frames("trace_close_failed")
        self._file_descriptors.clear()

    def _close_directory_descriptor(self) -> None:
        if self._directory_fd >= 0:
            os.close(self._directory_fd)
            self._directory_fd = -1

    def __enter__(self) -> AnswerTrace:
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._frame_observer is not None and _exc and _exc[0] is not None:
            try:
                self.close()
            except BaseException:
                self._refuse_frames("trace_close_failed")
        else:
            self.close()


_registry_lock = threading.RLock()
_trace_registry: dict[str, AnswerTrace] = {}
_active_trace_context: ContextVar[AnswerTrace | None] = ContextVar(
    "super_rag_active_answer_trace",
    default=None,
)


def bind_trace(request_id: str, trace: AnswerTrace) -> None:
    """Bind one trace to an opaque request identity for worker-thread lookup."""

    try:
        key = _request_key(request_id)
    except BaseException:
        if isinstance(trace, AnswerTrace):
            trace._refuse_frames("trace_request_refused")
        raise
    if not isinstance(trace, AnswerTrace):
        raise TypeError("trace must be an AnswerTrace")
    with _registry_lock:
        existing = _trace_registry.get(key)
        if existing is not None and existing is not trace:
            trace._refuse_frames("trace_request_refused")
            raise ValueError("request ID is already bound to another answer trace")
        if trace._frame_observer is not None:
            try:
                trace._frame_observer.bind(trace, key)
            except BaseException:
                trace._refuse_frames("trace_request_refused")
                raise
        _trace_registry[key] = trace


def unbind_trace(request_id: str) -> AnswerTrace | None:
    """Remove and return the trace bound to a request identity, if present."""

    key = _request_key(request_id)
    with _registry_lock:
        return _trace_registry.pop(key, None)


def trace_for(request_id: str) -> AnswerTrace | None:
    """Return the trace bound to a request identity, if present."""

    key = _request_key(request_id)
    with _registry_lock:
        return _trace_registry.get(key)


def active_trace() -> AnswerTrace | None:
    """Return the trace set in the current context, if any."""

    return _active_trace_context.get()


@contextmanager
def use_trace(trace: AnswerTrace | None) -> Iterator[AnswerTrace | None]:
    """Temporarily set the active trace in the current context."""

    if trace is not None and not isinstance(trace, AnswerTrace):
        raise TypeError("trace must be an AnswerTrace or None")
    token = _active_trace_context.set(trace)
    try:
        yield trace
    finally:
        _active_trace_context.reset(token)


def _coerce_stage(stage: str | TraceStage) -> TraceStage:
    try:
        return TraceStage(stage)
    except ValueError as exc:
        raise ValueError(f"unknown answer trace stage: {stage!r}") from exc


def _request_key(request_id: str) -> str:
    if (
        not isinstance(request_id, str)
        or not request_id
        or len(request_id) > _SAFE_REQUEST_ID_LENGTH
    ):
        raise ValueError("request ID must be non-empty text within its length bound")
    return request_id


def _utc_timestamp(timestamp: datetime | None) -> datetime:
    selected = timestamp or datetime.now(UTC)
    if selected.tzinfo is None or selected.utcoffset() is None:
        raise ValueError("trace timestamp must include a timezone")
    return selected.astimezone(UTC)


def _question_slug(question: str) -> str:
    folded = unicodedata.normalize("NFKD", question).encode("ascii", "ignore").decode()
    words = re.findall(r"[a-z0-9]+", folded.lower())
    slug = "-".join(words)[:48].strip("-")
    return slug or "question"


def _write_all(descriptor: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise OSError("answer trace write made no progress")
        view = view[written:]


__all__ = [
    "AnswerTrace",
    "TraceStage",
    "TraceStatus",
    "active_trace",
    "bind_trace",
    "trace_for",
    "unbind_trace",
    "use_trace",
]
