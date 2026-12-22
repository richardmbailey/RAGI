"""Private request-owned audit capture; never a public trace or run authority.

Capture bounds are conservative declarations on JSON content. Bounded copies
and snapshots still allocate Python/Pydantic objects; this is no peak-memory
proof. The caller must stop request work before selecting its terminal status.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import stat
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path

from super_rag.semantic.invocation_audit import (
    InMemorySemanticInvocationAuditSink,
    SemanticInvocationAuditEvent,
    SemanticInvocationAuditLimits,
)
from super_rag.semantic.runtime import SemanticCallRecord, _canonical_json

_KINDS = frozenset({"invocation_started", "attempt_prompt_prepared", "attempt_record_captured",
                    "reuse_record_captured", "owner_completed", "invocation_returned",
                    "invocation_failed", "inflight_follower_joined", "inflight_follower_failed",
                    "inflight_follower_returned", "completed_cache_reuse"})
_TERMINAL = frozenset({"owner_completed", "invocation_returned", "invocation_failed",
                       "inflight_follower_failed", "inflight_follower_returned", "completed_cache_reuse"})
# The runtime reuse key excludes task_id. Canonical JSON strings below retain
# the exact binding/provider/disclosure/figure identities captured by runtime.
_REUSE_IDENTITY_FIELDS = ("semantic_profile_id", "request_id", "task_kind", "base_prompt_digest",
    "ordered_artifact_digests", "registered_binding_json", "strict_output_schema_digest",
    "provider_identity_json", "disclosure_identity_json", "figure_source_binding_json", "figure_call_stage")


class AuditExportRefusedError(Exception):
    """Fixed code only: no captured content or native exception is attached."""


def _need(condition: bool, code: str) -> None:
    if not condition:
        raise AuditExportRefusedError(code)


def _digest(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _utf8_size(value: str, remaining: int) -> int:
    """Count without making an encoded copy; stop as soon as the limit fails."""
    total = 0
    for character in value:
        point = ord(character)
        _need(not 0xD800 <= point <= 0xDFFF, "event_refused")
        total += 1 if point < 0x80 else 2 if point < 0x800 else 3 if point < 0x10000 else 4
        _need(total <= remaining, "capture_bound")
    return total


def _valid_digest(value: str | None) -> bool:
    return (value is not None and len(value) == 71 and value.startswith("sha256:")
            and all(character in "0123456789abcdef" for character in value[7:]))


def _json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _json_object_utf8_size(items: Iterable[tuple[str, object]], limit: int) -> int | None:
    total = 2  # JSON braces.
    if total > limit:
        return limit + 1
    for index, (key, item) in enumerate(items):
        if type(key) is not str:
            return None
        if index:
            total += 1
        key_size = _json_utf8_size(key, limit - total)
        if key_size is None:
            return None
        total += key_size + 1  # key and colon.
        if total > limit:
            return limit + 1
        item_size = _json_utf8_size(item, limit - total)
        if item_size is None:
            return None
        total += item_size
        if total > limit:
            return limit + 1
    return total


def _json_utf8_size(value: object, limit: int) -> int | None:
    """Count compact UTF-8 JSON bytes without building the serialized value."""
    if value is None:
        return 4
    if type(value) is bool:
        return 4 if value else 5
    if type(value) is str:
        total = 2  # JSON quotes.
        if total > limit:
            return limit + 1
        for character in value:
            point = ord(character)
            if 0xD800 <= point <= 0xDFFF:
                return None
            total += (2 if point in (0x22, 0x5C, 0x08, 0x09, 0x0A, 0x0C, 0x0D)
                      else 6 if point < 0x20
                      else 1 if point < 0x80
                      else 2 if point < 0x800
                      else 3 if point < 0x10000 else 4)
            if total > limit:
                return limit + 1
        return total
    if type(value) is int:
        if value.bit_length() > 128:
            return None
        total = len(str(value))
        return total if total <= limit else limit + 1
    if type(value) is tuple or type(value) is list:
        total = 2  # JSON brackets.
        if total > limit:
            return limit + 1
        for index, item in enumerate(value):
            if index:
                total += 1
            item_size = _json_utf8_size(item, limit - total)
            if item_size is None:
                return None
            total += item_size
            if total > limit:
                return limit + 1
        return total
    if type(value) is dict:
        return _json_object_utf8_size(value.items(), limit)
    return None


def _private_event_json_size(event: SemanticInvocationAuditEvent, limit: int) -> int | None:
    """Count the private snapshot fields without creating a snapshot dictionary."""
    def fields() -> Iterator[tuple[str, object]]:
        for name in SemanticInvocationAuditEvent.model_fields:
            if name != "captured_prompt":
                yield name, getattr(event, name)
        if event.captured_prompt is not None:
            yield "captured_prompt", event.captured_prompt

    return _json_object_utf8_size(fields(), limit)


def _size(value: object) -> int:
    """Bound event primitives before copying, encoding or taking a snapshot."""
    if value is None or type(value) is bool:
        return 5
    if type(value) is str:
        return 12 * len(value) + 16
    if type(value) is int:
        _need(value.bit_length() <= 128, "capture_bound")
        return 64
    if type(value) is tuple:
        _need(len(value) <= 1000, "capture_bound")
        return 2 + sum(_size(item) + 1 for item in value)
    raise AuditExportRefusedError("event_refused")


class _OwnedSink(InMemorySemanticInvocationAuditSink):
    def __init__(self, capture: PilotInvocationAuditCapture):
        super().__init__()
        self._capture = capture

    def append(self, event: SemanticInvocationAuditEvent) -> None:
        self._capture._append(self, event)


class PilotInvocationAuditCapture:
    """One zero-argument workflow sink factory and one private terminal export.

    The boundary is explicitly supplied by the trusted caller. The case must
    already be claimed as boundary/question_id. No directories are created or
    relaxed here. A refused append poisons completed export, but a failed-case
    export can retain the accepted prefix. Status is not scientific acceptance.
    """

    def __init__(self, *, trusted_case_boundary: Path, case_directory: Path,
                 study_id: str, question_id: str, run_id: str, request_id: str,
                 semantic_profile_id: str, audit_limits: SemanticInvocationAuditLimits,
                 maximum_export_utf8_bytes: int):
        identity = dict(study_id=study_id, question_id=question_id, run_id=run_id,
                        request_id=request_id, semantic_profile_id=semantic_profile_id)
        _need(all(type(v) is str and 0 < len(v) <= 300 for v in identity.values()), "identity_refused")
        _need("/" not in study_id and "/" not in question_id and question_id not in {".", ".."}
              and question_id.startswith(study_id + "-") and run_id == f"{study_id}:{question_id}",
              "identity_refused")
        boundary, case = Path(trusted_case_boundary), Path(case_directory)
        _need(boundary.is_absolute() and case.is_absolute() and ".." not in boundary.parts
              and ".." not in case.parts and case == boundary / question_id, "identity_refused")
        _need(type(audit_limits) is SemanticInvocationAuditLimits, "limits_refused")
        _need(type(maximum_export_utf8_bytes) is int and 0 < maximum_export_utf8_bytes <= 2_000_000_000,
              "limits_refused")
        try:
            self._identity_digest = _digest(_json(identity))
            self._audit_limits = SemanticInvocationAuditLimits.model_validate(audit_limits.model_dump())
        except (ValueError, TypeError, UnicodeError):
            raise AuditExportRefusedError("identity_refused") from None
        self._identity = identity
        self._case = case
        self._maximum_export = maximum_export_utf8_bytes
        self._lock = threading.RLock()
        self._sink: _OwnedSink | None = None
        self._count = self._prompt_bytes = self._metadata_bound = self._export_bound = 0
        self._invocations: dict[int, tuple[str, str]] = {}
        self._attempts: dict[int, int] = {}
        self._recorded_attempts: set[tuple[int, int]] = set()
        self._followers: dict[int, int] = {}
        self._cache_owners: dict[int, int] = {}
        self._reuse_identities: dict[int, tuple[object, ...]] = {}
        self._terminal: dict[int, str] = {}
        self._records: dict[int, SemanticCallRecord] = {}
        self._record_events: dict[int, SemanticInvocationAuditEvent] = {}
        self._completions: dict[int, SemanticInvocationAuditEvent] = {}
        self._base_prompts: dict[int, tuple[str | None, int | None]] = {}
        self._attempt_prompts: dict[int, tuple[str | None, int | None]] = {}
        self._poisoned = self._finished = False

    @property
    def audit_limits(self) -> SemanticInvocationAuditLimits:
        """The same explicit limits to forward when constructing the runtime."""
        return self._audit_limits

    def sink_factory(self) -> InMemorySemanticInvocationAuditSink:
        with self._lock:
            _need(self._sink is None, "factory_already_used")
            self._sink = _OwnedSink(self)
            return self._sink

    def _append(self, sink: _OwnedSink, event: SemanticInvocationAuditEvent) -> None:
        with self._lock:
            try:
                self._append_checked(sink, event)
            except AuditExportRefusedError:
                self._poisoned = True
                raise
            except Exception:
                self._poisoned = True
                raise AuditExportRefusedError("capture_bound" if self._bound_failed else "event_refused") from None

    def _append_checked(self, sink: _OwnedSink, event: SemanticInvocationAuditEvent) -> None:
        self._bound_failed = False
        _need(not self._finished and not self._poisoned and sink is self._sink, "event_refused")
        _need(type(event) is SemanticInvocationAuditEvent, "event_refused")
        limits = self.audit_limits
        metadata = 4096
        for name in SemanticInvocationAuditEvent.model_fields:
            if name != "captured_prompt":
                metadata += _size(getattr(event, name))
        prompt = event.captured_prompt
        _need(prompt is None or type(prompt) is str, "event_refused")
        prompt_characters = len(prompt) if prompt is not None else 0
        self._bound_failed = (self._count >= limits.maximum_events
            or prompt_characters > limits.maximum_prompt_utf8_bytes - self._prompt_bytes
            or metadata > limits.maximum_event_metadata_utf8_bytes
            or metadata > limits.maximum_metadata_utf8_bytes - self._metadata_bound)
        _need(not self._bound_failed, "capture_bound")
        if prompt is not None:
            _utf8_size(prompt, limits.maximum_prompt_utf8_bytes - self._prompt_bytes)
        prompt_raw = prompt.encode("utf-8") if prompt is not None else b""
        self._bound_failed = len(prompt_raw) > limits.maximum_prompt_utf8_bytes - self._prompt_bytes
        _need(not self._bound_failed, "capture_bound")
        _need(event.request_id == self._identity["request_id"]
              and event.semantic_profile_id == self._identity["semantic_profile_id"]
              and event.event_ordinal == self._count + 1 and event.event_kind in _KINDS, "event_refused")
        number, kind = event.invocation_ordinal, event.event_kind
        identity = (event.task_id, event.task_kind)
        if kind == "invocation_started":
            _need(number == len(self._invocations) + 1 and prompt is not None
                  and event.prompt_kind == "base", "event_refused")
            _need((event.base_prompt_digest, event.base_prompt_characters, event.base_prompt_utf8_bytes)
                  == (_digest(prompt_raw), prompt_characters, len(prompt_raw)), "event_refused")
        else:
            _need(self._invocations.get(number) == identity, "event_refused")
            _need(number not in self._terminal or
                  (self._terminal[number] == "owner_completed"
                   and kind in {"invocation_returned", "invocation_failed"}),
                  "event_refused")
        if prompt is not None:
            _need(kind in {"invocation_started", "attempt_prompt_prepared"}
                  and (event.prompt_digest, event.prompt_characters, event.prompt_utf8_bytes)
                  == (_digest(prompt_raw), prompt_characters, len(prompt_raw)), "event_refused")
        if kind == "attempt_prompt_prepared":
            _need(prompt is not None and event.prompt_kind == "attempt"
                  and event.attempt_ordinal == self._attempts.get(number, 0) + 1, "event_refused")
            previous = self._attempts.get(number)
            _need(previous is None or (number, previous) in self._recorded_attempts, "event_refused")
        if kind == "attempt_record_captured":
            _need(event.attempt_ordinal is not None
                  and event.attempt_ordinal == self._attempts.get(number)
                  and (number, event.attempt_ordinal) not in self._recorded_attempts, "event_refused")
        owner = event.owner_invocation_ordinal
        if owner is not None:
            _need(owner == number or owner in self._invocations, "event_refused")
        if kind in {"inflight_follower_joined", "inflight_follower_returned", "completed_cache_reuse"}:
            _need(owner is not None and owner != number and owner in self._invocations, "event_refused")
            assert owner is not None
            _need(self._reuse_identities[number] == self._reuse_identities[owner], "event_refused")
        if kind in {"inflight_follower_returned", "completed_cache_reuse"}:
            assert owner is not None
            _need(self._terminal.get(owner, "") in {"owner_completed", "invocation_returned"}, "event_refused")
        if kind == "inflight_follower_failed":
            _need(number in self._followers and self._followers[number] == owner, "event_refused")
        if kind == "inflight_follower_returned":
            joined_owner = self._followers.get(number)
            _need(joined_owner is not None and owner == self._cache_owners.get(joined_owner, joined_owner),
                  "event_refused")
        if kind == "inflight_follower_joined":
            _need(number not in self._followers, "event_refused")
        if kind == "owner_completed":
            _need((number, self._attempts.get(number, 0)) in self._recorded_attempts, "event_refused")
        if kind == "invocation_returned":
            _need(self._terminal.get(number) == "owner_completed", "event_refused")
        record = None
        if kind in {"attempt_record_captured", "reuse_record_captured"}:
            # The primitive metadata declaration above bounds the raw JSON
            # before native validation or canonical serialization allocates.
            # These are bounded logical copies, not a physical memory proof.
            raw = event.call_record_json
            _need(raw is not None and event.call_record_digest is not None, "event_refused")
            assert raw is not None
            record = SemanticCallRecord.model_validate_json(raw)
            canonical = _canonical_json(record.model_dump(mode="json"))
            _need(raw == canonical and event.call_record_digest == _digest(canonical.encode("utf-8")),
                  "event_refused")
            _need((record.request_id, record.task_id, record.task_kind.value, record.semantic_profile_id)
                  == (event.request_id, event.task_id, event.task_kind, event.semantic_profile_id), "event_refused")
            _need((event.output_digest, event.validation_failure_codes,
                   event.failure_code, event.provider_started_ns, event.provider_completed_ns,
                   event.result_invocation_digest)
                  == (record.output_digest, record.validation_failure_codes,
                      record.failure_code, record.provider_started_ns, record.provider_completed_ns,
                      record.reused_from_invocation_digest), "event_refused")
            reused = kind == "reuse_record_captured"
            _need(reused == (record.reused_from_invocation_digest is not None), "event_refused")
            if record.completed:
                _need(event.output_characters is not None and event.output_utf8_bytes is not None
                      and event.output_characters <= event.output_utf8_bytes <= 4 * event.output_characters
                      and _valid_digest(event.output_digest), "event_refused")
            if reused:
                _need(number not in self._records and event.attempt_ordinal is None, "event_refused")
                _need((record.input_digest, record.input_chars) == self._base_prompts[number], "event_refused")
            else:
                _need(event.attempt_ordinal == record.attempt_count
                      and event.output_characters == record.output_chars, "event_refused")
                _need((record.input_digest, record.input_chars) == self._attempt_prompts[number], "event_refused")
        if kind == "owner_completed":
            previous_record = self._records.get(number)
            previous_event = self._record_events.get(number)
            _need(previous_record is not None and previous_record.completed
                  and previous_record.reused_from_invocation_digest is None
                  and previous_record.failure_code is None and previous_event is not None
                  and owner == number and _valid_digest(event.result_invocation_digest)
                  and _valid_digest(event.output_digest), "event_refused")
            assert previous_event is not None
            _need((event.output_digest, event.output_characters, event.output_utf8_bytes,
                   event.provider_started_ns, event.provider_completed_ns)
                  == (previous_event.output_digest, previous_event.output_characters,
                      previous_event.output_utf8_bytes, previous_event.provider_started_ns,
                      previous_event.provider_completed_ns), "event_refused")
        if kind == "invocation_returned":
            completed = self._completions[number]
            _need(owner == number and (event.result_invocation_digest, event.output_digest)
                  == (completed.result_invocation_digest, completed.output_digest), "event_refused")
        if kind in {"completed_cache_reuse", "inflight_follower_returned"}:
            assert owner is not None
            completed = self._completions[owner]
            for field in ("output_digest", "output_characters", "output_utf8_bytes",
                          "provider_started_ns", "provider_completed_ns"):
                provided = getattr(event, field)
                _need(provided is None or provided == getattr(completed, field), "event_refused")
            reused_record = self._records.get(number)
            _need(reused_record is not None
                  and reused_record.reused_from_invocation_digest == completed.result_invocation_digest
                  and event.result_invocation_digest == completed.result_invocation_digest
                  and reused_record.output_digest == completed.output_digest, "event_refused")
            reused_event = self._record_events[number]
            _need((reused_event.output_digest, reused_event.output_characters, reused_event.output_utf8_bytes)
                  == (completed.output_digest, completed.output_characters, completed.output_utf8_bytes),
                  "event_refused")
            # The reuse call record describes compact proposal output, whereas
            # its audit event and the owner event describe the raw response.
            # The record and event character counts need not be equal.
        # Count the private snapshot shape before constructing the copied
        # event or the final serialized export. The append remains accepted;
        # persist applies the unchanged export refusal before making its snapshot.
        if self._export_bound > self._maximum_export:
            next_export_bound = self._maximum_export + 1
        else:
            comma = 1 if self._count else 0
            remaining = self._maximum_export - self._export_bound - comma
            event_bytes = _private_event_json_size(event, remaining)
            if event_bytes is None:
                # Preserve refusal behavior for values the schema counter does
                # not support; persist still performs the original real dump.
                event_bytes = metadata + 12 * prompt_characters + 64
            next_export_bound = min(self._maximum_export + 1,
                                    self._export_bound + comma + event_bytes)

        # Pydantic models are only shallow-frozen; validate and copy after the
        # primitive size checks, before storing a request-owned event.
        owned = SemanticInvocationAuditEvent.model_validate(event.private_snapshot()).model_copy(deep=True)
        InMemorySemanticInvocationAuditSink.append(sink, owned)
        if record is not None:
            self._records[number] = record
            self._record_events[number] = owned
        if kind == "owner_completed":
            self._completions[number] = owned
        if kind == "completed_cache_reuse":
            assert owner is not None
            # A flight leader can reuse an earlier completed owner. Record
            # this edge only after its record/result/output joins validated.
            self._cache_owners[number] = owner
        self._invocations[number] = identity
        if kind == "invocation_started":
            self._base_prompts[number] = (event.prompt_digest, event.prompt_characters)
            self._reuse_identities[number] = tuple(getattr(owned, field) for field in _REUSE_IDENTITY_FIELDS)
        if kind == "attempt_prompt_prepared":
            assert event.attempt_ordinal is not None
            self._attempts[number] = event.attempt_ordinal
            self._attempt_prompts[number] = (event.prompt_digest, event.prompt_characters)
        if kind == "attempt_record_captured":
            assert event.attempt_ordinal is not None
            self._recorded_attempts.add((number, event.attempt_ordinal))
        if kind == "inflight_follower_joined":
            assert owner is not None
            self._followers[number] = owner
        if kind in _TERMINAL:
            self._terminal[number] = kind
        self._count += 1
        self._prompt_bytes += len(prompt_raw)
        self._metadata_bound += metadata
        self._export_bound = next_export_bound

    def persist(self, *, terminal_status: str) -> dict[str, object]:
        with self._lock:
            _need(terminal_status in {"completed", "failed"}, "status_refused")
            _need(not self._finished, "export_already_used")
            _need(self._sink is not None, "missing_capture")
            _need(self._count > 0, "empty_capture")
            if terminal_status == "completed":
                # Reuse-enabled owners end at owner_completed; the ordinary
                # runtime branch adds invocation_returned. Neither event is a
                # substitute for the caller's explicit request terminal status.
                _need(not self._poisoned and len(self._terminal) == len(self._invocations), "incomplete_capture")
            # Reject before tuple/dict snapshots or serialization. The exact
            # empty envelope includes all fixed keys and bounded identity data.
            envelope_bound = _json_utf8_size(
                {"schema_version": "ragi-pilot-private-invocation-audit.v1",
                 "identity": self._identity, "identity_sha256": self._identity_digest,
                 "terminal_status": terminal_status, "capture_refused": self._poisoned,
                 "events": []},
                self._maximum_export,
            )
            _need(envelope_bound is not None, "serialization_refused")
            assert envelope_bound is not None
            # The empty envelope includes ``events: []``. The accumulated event
            # count contains each event object and the commas between them.
            _need(self._export_bound + envelope_bound <= self._maximum_export, "export_bound")
            assert self._sink is not None
            try:
                payload = _json({"schema_version": "ragi-pilot-private-invocation-audit.v1",
                                 "identity": self._identity, "identity_sha256": self._identity_digest,
                                 "terminal_status": terminal_status, "capture_refused": self._poisoned,
                                 "events": self._sink.private_snapshot()})
            except Exception:
                raise AuditExportRefusedError("serialization_refused") from None
            _need(len(payload) <= self._maximum_export, "export_bound")
            self._finished = True
            _persist(self._case, payload)
            return {"path": str(self._case / "invocation-audit.json"), "sha256": _digest(payload),
                    "event_count": self._count, "terminal_status": terminal_status}


def _open_case(case: Path) -> int:
    """Walk with directory descriptors: no symlink-following or path reopens."""
    ancestor_access = getattr(os, "O_SEARCH", os.O_RDONLY)
    root_access = os.O_RDONLY if case == Path("/") else ancestor_access
    descriptor = os.open("/", root_access | os.O_DIRECTORY)
    try:
        for index, component in enumerate(case.parts[1:]):
            access = os.O_RDONLY if index == len(case.parts) - 2 else ancestor_access
            child = os.open(component, access | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
            info = os.fstat(descriptor)
            mode = stat.S_IMODE(info.st_mode)
            final = index == len(case.parts) - 2
            safe_shared_root = info.st_uid == 0 and bool(info.st_mode & stat.S_ISVTX)
            _need(info.st_uid in {0, os.getuid()}, "persist_refused")
            _need(not mode & 0o022 or safe_shared_root, "persist_refused")
            if final:
                _need(mode == 0o700 and info.st_uid == os.getuid(), "persist_refused")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _persist(case: Path, payload: bytes) -> None:
    directory = descriptor = None
    temporary = ".invocation-audit-" + secrets.token_hex(16)
    created = False
    try:
        directory = _open_case(case)
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=directory)
        created = True
        os.fchmod(descriptor, 0o600)
        remaining = memoryview(payload)
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError("short write")
            remaining = remaining[written:]
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = None
        # Hard-link publication is atomic and refuses any existing destination.
        os.link(temporary, "invocation-audit.json", src_dir_fd=directory, dst_dir_fd=directory,
                follow_symlinks=False)
        os.unlink(temporary, dir_fd=directory)
        created = False
        os.fsync(directory)
    except Exception:
        raise AuditExportRefusedError("persist_refused") from None
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        if directory is not None:
            try:
                if created:
                    os.unlink(temporary, dir_fd=directory)
            except OSError:
                pass
            finally:
                try:
                    os.close(directory)
                except OSError:
                    pass
