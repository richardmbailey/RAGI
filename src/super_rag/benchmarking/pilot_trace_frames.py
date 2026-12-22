"""Opt-in, pre-audit writer-frame metadata for one fresh pilot request.

The live capture object is the producer boundary. A JSON file or matching hashes
alone are NOT producer authority. Gate/source binding, held-stage verification,
typed control validation and original audit-root fees belong to later callers.
Capture hashing is separately bounded and counted here, before the audit clock;
these counters are not a claim about physical memory or total compute cost.
The ordinary writer's existing payload construction is unchanged. The bounds
here govern collector work on already encoded bytes, not that earlier work.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from super_rag.answer_trace import (
    _STAGE_FILENAMES,
    _STAGE_ORDER,
    AnswerTrace,
    TraceStage,
    TraceStatus,
    _frame_observer_context,
    active_trace,
)

MAX_FRAMES = 100_000
MAX_HEADING_CHARACTERS = 4_096
MAX_METADATA_BYTES = 16 * 1024 * 1024
MAX_STAGE_BYTES = 16 * 1024 * 1024
SCHEMA_VERSION = "ragi.pilot-trace-frames.v1"


class TraceFrameCaptureRefusedError(ValueError):
    """Fixed-code refusal; no private content appears in the exception."""


def _need(condition: bool, code: str) -> None:
    if not condition:
        raise TraceFrameCaptureRefusedError(code)


@dataclass(frozen=True, slots=True)
class TraceFrameCaptureIdentity:
    """Expected identity supplied by the reviewed request owner, not trace text."""

    case_id: str
    run_id: str
    session_id: str
    question_id: str
    request_id: str
    trace_root: str
    question_sha256: str
    question_characters: int
    question_utf8_bytes: int

    def __post_init__(self) -> None:
        for value in (self.case_id, self.run_id, self.session_id, self.question_id,
                      self.request_id):
            _need(type(value) is str and 0 < len(value) <= 1_000, "trace_identity_refused")
        _need(type(self.trace_root) is str and 0 < len(self.trace_root) <= 4_096,
              "trace_identity_refused")
        root = Path(self.trace_root)
        _need(root.is_absolute() and ".." not in root.parts, "trace_identity_refused")
        _need(type(self.question_sha256) is str and len(self.question_sha256) == 64
              and all(c in "0123456789abcdef" for c in self.question_sha256),
              "trace_identity_refused")
        for count in (self.question_characters, self.question_utf8_bytes):
            _need(type(count) is int and 0 <= count <= MAX_STAGE_BYTES, "trace_identity_refused")


@dataclass(frozen=True, slots=True)
class TraceFrameCaptureLimits:
    """Capture-only bounds; callers may lower, never raise, the hard ceilings."""

    frames: int = MAX_FRAMES
    heading_characters: int = MAX_HEADING_CHARACTERS
    metadata_bytes: int = MAX_METADATA_BYTES
    stage_bytes: int = MAX_STAGE_BYTES

    def __post_init__(self) -> None:
        for value, maximum in ((self.frames, MAX_FRAMES),
                               (self.heading_characters, MAX_HEADING_CHARACTERS),
                               (self.metadata_bytes, MAX_METADATA_BYTES),
                               (self.stage_bytes, MAX_STAGE_BYTES)):
            _need(type(value) is int and 0 < value <= maximum, "trace_limit_refused")


@dataclass(frozen=True, slots=True)
class TraceFrame:
    ordinal: int
    stage: str
    filename: str
    heading: str
    start: int
    content_start: int
    content_end: int
    end: int
    byte_count: int
    sha256: str
    added_final_newline: bool


@dataclass(frozen=True, slots=True)
class CapturedTraceFrames:
    schema_version: str
    identity: TraceFrameCaptureIdentity
    trace_directory: str
    frames: tuple[TraceFrame, ...]
    stage_lengths: tuple[tuple[str, int], ...]
    terminal_status: str
    frame_hash_bytes: int
    question_hash_bytes: int
    metadata_allowance_bytes: int
    live_result_accepted: bool = False
    stage_bytes_verified: bool = False
    native_verified: bool = False


@dataclass(frozen=True, slots=True)
class PublishedTraceFrames:
    path: str
    sha256: str
    byte_count: int
    metadata_hash_bytes: int
    capture: CapturedTraceFrames = field(repr=False)


class PilotTraceFrameCapture:
    """One construction, one request binding, one terminal export attempt.

    Private state is an operational source-held boundary, not protection from
    hostile same-process Python or concurrent external filesystem mutation.
    No full frame or question body is retained or exported by this collector.
    The private trace-directory path can reveal its question-derived slug.
    """

    stage_order = _STAGE_ORDER

    def __init__(self, identity: TraceFrameCaptureIdentity,
                 limits: TraceFrameCaptureLimits | None = None) -> None:
        if limits is None:
            limits = TraceFrameCaptureLimits()
        _need(type(identity) is TraceFrameCaptureIdentity, "trace_identity_refused")
        _need(type(limits) is TraceFrameCaptureLimits, "trace_limit_refused")
        self._identity = identity
        self._limits = limits
        self._lock = threading.RLock()
        self._trace: AnswerTrace | None = None
        self._frames: list[TraceFrame] = []
        self._lengths = dict.fromkeys(_STAGE_ORDER, 0)
        self._refusal: str | None = None
        self._entered = False
        self._context_closed = False
        self._created = False
        self._bound = False
        self._terminal: TraceStatus | None = None
        self._publication_attempted = False
        self._published: PublishedTraceFrames | None = None
        self._published_capture: CapturedTraceFrames | None = None
        self._frame_hash_bytes = 0
        self._question_hash_bytes = 0
        # JSON ensure_ascii can require 12 bytes per Unicode character. Fixed
        # overhead covers keys, bounded integers, hashes, all 20 stage lengths,
        # and the writer's bounded directory suffix. Root occurs twice: inside
        # identity and trace_directory. This is a conservative ASCII wire-size
        # reservation, not an exact allocation count or an audit-root payment.
        self._metadata_bytes = 4_096 + 12 * sum(
            len(value) for value in (identity.case_id, identity.run_id, identity.session_id,
                                    identity.question_id, identity.request_id,
                                    identity.trace_root, identity.trace_root)
        )
        _need(self._metadata_bytes <= limits.metadata_bytes, "trace_metadata_bound")

    @property
    def identity(self) -> TraceFrameCaptureIdentity:
        return self._identity

    @property
    def limits(self) -> TraceFrameCaptureLimits:
        return self._limits

    @property
    def refusal_code(self) -> str | None:
        with self._lock:
            return self._refusal

    def refuse(self, code: str) -> None:
        with self._lock:
            if self._refusal is None:
                self._refusal = code

    def _active(self) -> None:
        _need(self._refusal is None, "trace_capture_refused")
        _need(self._entered and not self._context_closed, "trace_context_refused")

    def before_create(self, root: Path, question: str) -> None:
        with self._lock:
            try:
                self._active()
                _need(not self._created and active_trace() is None, "trace_owner_refused")
                _need(str(root) == self.identity.trace_root, "trace_root_refused")
                _need(len(question) == self.identity.question_characters, "trace_question_refused")
                self._created = True
            except BaseException:
                self.refuse("trace_create_refused")
                raise

    def attach(self, trace: AnswerTrace) -> None:
        with self._lock:
            self._active()
            _need(self._created and self._trace is None, "trace_owner_refused")
            _need(str(trace.directory.parent) == self.identity.trace_root, "trace_root_refused")
            self._trace = trace

    def bind(self, trace: AnswerTrace, request_id: str) -> None:
        with self._lock:
            self._active()
            _need(trace is self._trace and request_id == self.identity.request_id,
                  "trace_request_refused")
            _need(not self._bound, "trace_request_refused")
            self._bound = True

    def append(self, trace: AnswerTrace, stage: TraceStage, heading: str,
               encoded: bytes, content_end: int) -> None:
        """Consume the existing writer bytes; called only after write and fsync."""
        with self._lock:
            try:
                self._active()
                _need(trace is self._trace and self._terminal is None, "trace_owner_refused")
                _need(len(self._frames) < self.limits.frames, "trace_frame_bound")
                _need(len(heading) <= self.limits.heading_characters, "trace_heading_bound")
                start = self._lengths[stage]
                end = start + len(encoded)
                _need(end <= self.limits.stage_bytes, "trace_stage_bound")
                allowance = 1_024 + 12 * len(heading)
                _need(self._metadata_bytes + allowance <= self.limits.metadata_bytes,
                      "trace_metadata_bound")
                # These bounds precede scanning or hashing the existing bytes.
                content_start = encoded.find(b"\n", 1) + 1
                _need(0 < content_start <= content_end <= len(encoded), "trace_frame_refused")
                if not self._frames:
                    _need(stage == TraceStage.original_question and heading == "Original question",
                          "trace_question_refused")
                    size = content_end - content_start
                    _need(size == self.identity.question_utf8_bytes, "trace_question_refused")
                    self._question_hash_bytes += size
                    digest = hashlib.sha256(memoryview(encoded)[content_start:content_end]).hexdigest()
                    _need(digest == self.identity.question_sha256, "trace_question_refused")
                self._frame_hash_bytes += len(encoded)
                digest = hashlib.sha256(encoded).hexdigest()
                frame = TraceFrame(
                    len(self._frames) + 1, stage.value, _STAGE_FILENAMES[stage], heading,
                    start, start + content_start, start + content_end, end, len(encoded),
                    digest, content_end != len(encoded),
                )
                self._frames.append(frame)
                self._lengths[stage] = end
                self._metadata_bytes += allowance
            except BaseException as exc:
                self.refuse(str(exc) if isinstance(exc, TraceFrameCaptureRefusedError)
                            else "trace_observer_failed")
                raise

    def finished(self, trace: AnswerTrace, status: TraceStatus) -> None:
        with self._lock:
            self._active()
            _need(trace is self._trace and self._bound, "trace_request_refused")
            _need(self._terminal is None and all(self._lengths.values()), "trace_finish_refused")
            self._terminal = status
            if status != TraceStatus.completed:
                self.refuse("trace_terminal_refused")

    def snapshot(self) -> CapturedTraceFrames:
        """Return complete immutable metadata, never a partial acceptance record."""
        with self._lock:
            _need(self._refusal is None, "trace_capture_refused")
            _need(self._context_closed and self._terminal == TraceStatus.completed
                  and self._bound and self._trace is not None, "trace_incomplete")
            trace = self._trace
            assert trace is not None
            terminal = self._terminal
            assert terminal is not None
            return CapturedTraceFrames(
                SCHEMA_VERSION, self.identity, str(trace.directory), tuple(self._frames),
                tuple((_STAGE_FILENAMES[stage], self._lengths[stage]) for stage in _STAGE_ORDER),
                terminal.value, self._frame_hash_bytes, self._question_hash_bytes,
                self._metadata_bytes,
            )

    def publish(self, destination: Path) -> PublishedTraceFrames:
        """Create a private sidecar outside the trace folder, without rereads.

        Publication is attempted once. Any uncertain write/fsync/close outcome
        permanently refuses this capture; partial artifacts are not retried or
        deleted. This API does not authenticate later reads of the JSON sidecar.
        metadata_hash_bytes declares a separate pre-audit pass over the admitted
        serialized metadata, not an original audit-root payment or physical proof.
        """
        with self._lock:
            if self._publication_attempted:
                self.refuse("trace_publication_refused")
                raise TraceFrameCaptureRefusedError("trace_publication_attempted")
            self._publication_attempted = True
            parent_fd: int | None = None
            descriptor: int | None = None
            try:
                captured = self.snapshot()
                _need(isinstance(destination, Path), "trace_publication_path")
                _need(len(str(destination)) <= 4_096 and destination.is_absolute()
                      and ".." not in destination.parts and 0 < len(destination.name) <= 255,
                      "trace_publication_path")
                _need(not destination.is_relative_to(Path(captured.trace_directory)),
                      "trace_publication_path")
                # The metadata allowance was reserved before retention and bounds
                # this dataclass conversion, JSON serialization and UTF-8 encode.
                raw = (json.dumps(asdict(captured), sort_keys=True, ensure_ascii=True,
                                  allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
                _need(len(raw) <= self._metadata_bytes, "trace_metadata_bound")
                parent_fd = _private_parent(destination.parent)
                descriptor = os.open(destination.name,
                                     os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                     0o600, dir_fd=parent_fd)
                os.fchmod(descriptor, 0o600)
                remaining = memoryview(raw)
                while remaining:
                    written = os.write(descriptor, remaining)
                    _need(written > 0, "trace_publication_write")
                    remaining = remaining[written:]
                os.fsync(descriptor)
                closing, descriptor = descriptor, None
                os.close(closing)
                os.fsync(parent_fd)
                closing, parent_fd = parent_fd, None
                os.close(closing)
                result = PublishedTraceFrames(str(destination), hashlib.sha256(raw).hexdigest(),
                                              len(raw), len(raw), captured)
                self._published_capture = captured
                self._published = result
                return result
            except BaseException:
                self.refuse("trace_publication_refused")
                raise
            finally:
                for opened in (descriptor, parent_fd):
                    if opened is not None:
                        try:
                            os.close(opened)
                        except BaseException:
                            self.refuse("trace_publication_refused")

    def require_publication(
        self,
        publication: PublishedTraceFrames,
        expected_identity: TraceFrameCaptureIdentity,
    ) -> None:
        """Guard retained objects without scans, snapshots, reads or hashing.

        This operational identity check is not runner/gate/source authority.
        The later reviewed factory must supply the original collector itself.
        Any failed guard permanently refuses this collector.
        """
        with self._lock:
            try:
                _need(
                    self._refusal is None
                    and self._context_closed is True
                    and self._bound is True
                    and self._terminal is TraceStatus.completed
                    and self._trace is not None
                    and self._trace._finished_status is TraceStatus.completed
                    and self._publication_attempted is True
                    and type(publication) is PublishedTraceFrames
                    and publication is self._published
                    and type(publication.capture) is CapturedTraceFrames
                    and publication.capture is self._published_capture
                    and expected_identity is self._identity
                    and publication.capture.identity is self._identity
                    and publication.capture.live_result_accepted is False
                    and publication.capture.stage_bytes_verified is False
                    and publication.capture.native_verified is False,
                    "trace_publication_guard_refused",
                )
            except BaseException:
                self.refuse("trace_publication_guard_refused")
                raise


def _private_parent(parent: Path) -> int:
    """Traverse without symlinks and require a private caller-owned final parent."""
    ancestor_access = getattr(os, "O_SEARCH", os.O_RDONLY)
    root_access = os.O_RDONLY if parent == Path(parent.anchor) else ancestor_access
    descriptor = os.open(parent.anchor, root_access | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for index, part in enumerate(parent.parts[1:]):
            access = os.O_RDONLY if index == len(parent.parts) - 2 else ancestor_access
            following = os.open(part, access | os.O_DIRECTORY | os.O_NOFOLLOW,
                                dir_fd=descriptor)
            previous, descriptor = descriptor, following
            os.close(previous)
        info = os.fstat(descriptor)
        _need(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
              and stat.S_IMODE(info.st_mode) & 0o077 == 0, "trace_publication_parent")
        return descriptor
    except BaseException:
        try:
            os.close(descriptor)
        except BaseException:
            pass
        raise


@contextmanager
def capture_trace_frames(
    identity: TraceFrameCaptureIdentity,
    *, limits: TraceFrameCaptureLimits | None = None,
) -> Iterator[PilotTraceFrameCapture]:
    """Bind once around run_question; worker writes use the trace-owned observer."""
    _need(active_trace() is None and _frame_observer_context.get() is None, "trace_context_refused")
    capture = PilotTraceFrameCapture(identity, limits)
    capture._entered = True
    token = _frame_observer_context.set(capture)
    try:
        yield capture
    except BaseException:
        capture.refuse("trace_context_failed")
        raise
    finally:
        _frame_observer_context.reset(token)
        with capture._lock:
            capture._context_closed = True
            if capture._terminal is None:
                capture.refuse("trace_incomplete")
        if capture._trace is not None and capture._trace._finished_status is None:
            # Cleanup preserves a request exception already in flight.
            try:
                capture._trace.close()
            except BaseException:
                capture.refuse("trace_close_failed")
