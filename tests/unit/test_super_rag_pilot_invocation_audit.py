"""Invented private audit events and real temporary filesystem boundaries."""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from super_rag.benchmarking.pilot_invocation_audit import (
    AuditExportRefusedError,
    PilotInvocationAuditCapture,
)
from super_rag.semantic.invocation_audit import (
    SemanticInvocationAuditEvent,
    SemanticInvocationAuditLimits,
)


def limits(**updates):
    return SemanticInvocationAuditLimits(
        **(dict(maximum_events=20, maximum_prompt_utf8_bytes=10_000,
               maximum_event_metadata_utf8_bytes=20_000, maximum_metadata_utf8_bytes=100_000,
               ) | updates)
    )


def capture(tmp_path, **updates):
    boundary = tmp_path / "cases"
    boundary.mkdir(mode=0o700, exist_ok=True)
    case = boundary / "invented-q01"
    case.mkdir(mode=0o700, exist_ok=True)
    return PilotInvocationAuditCapture(
        trusted_case_boundary=boundary, case_directory=case,
        study_id="invented", question_id="invented-q01", run_id="invented:invented-q01",
        request_id="request:invented", semantic_profile_id=updates.pop("semantic_profile_id", "semantic:invented"),
        audit_limits=updates.pop("audit_limits", limits()),
        maximum_export_utf8_bytes=updates.pop("maximum_export_utf8_bytes", 200_000), **updates,
    )


def event(ordinal=1, kind="invocation_started", prompt="invented é 🌍", **updates):
    data = dict(event_ordinal=ordinal, invocation_ordinal=1, event_kind=kind,
                request_id="request:invented", task_id="task:invented", task_kind="answer-draft",
                semantic_profile_id="semantic:invented")
    if prompt is not None:
        data.update(captured_prompt=prompt, prompt_kind="base" if ordinal == 1 else "attempt",
                    prompt_digest="sha256:" + hashlib.sha256(prompt.encode()).hexdigest(),
                    prompt_characters=len(prompt), prompt_utf8_bytes=len(prompt.encode()))
        if ordinal == 1:
            data.update(base_prompt_digest=data["prompt_digest"], base_prompt_characters=len(prompt),
                        base_prompt_utf8_bytes=len(prompt.encode()))
    data.update(updates)
    return SemanticInvocationAuditEvent(**data)


def test_exact_private_prompts_metadata_and_create_only_modes(tmp_path):
    owner = capture(tmp_path)
    sink = owner.sink_factory()
    events = [event(), event(2, "attempt_prompt_prepared", "invented retry\n🌍", attempt_ordinal=1),
              event(3, "invocation_failed", None, failure_code="invented_failure")]
    for item in events:
        sink.append(item)
    assert "captured_prompt" not in sink.snapshot()[0]
    receipt = owner.persist(terminal_status="failed")
    path = Path(receipt["path"])
    raw = path.read_bytes()
    exported = json.loads(raw)
    assert exported["events"] == [item.private_snapshot() for item in events]
    assert exported["terminal_status"] == receipt["terminal_status"] == "failed"
    assert exported["identity"]["request_id"] == "request:invented"
    assert receipt["sha256"] == "sha256:" + hashlib.sha256(raw).hexdigest()
    assert receipt["event_count"] == 3 and "events" not in receipt
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    with pytest.raises(AuditExportRefusedError):
        owner.persist(terminal_status="failed")
    assert path.read_bytes() == raw


def test_completed_and_failed_partial_capture(tmp_path):
    owner = capture(tmp_path)
    sink = owner.sink_factory()
    sink.append(event())
    with pytest.raises(AuditExportRefusedError, match="incomplete_capture"):
        owner.persist(terminal_status="completed")
    receipt = owner.persist(terminal_status="failed")
    assert receipt["terminal_status"] == "failed"


def test_completed_capture(tmp_path):
    owner = capture(tmp_path, semantic_profile_id="invented-semantic-profile.v1",
                    audit_limits=limits(maximum_event_metadata_utf8_bytes=100_000,
                                        maximum_metadata_utf8_bytes=1_000_000),
                    maximum_export_utf8_bytes=1_000_000)
    sink = owner.sink_factory()
    for row in recorded_runtime_events():
        sink.append(row)
    assert owner.persist(terminal_status="completed")["terminal_status"] == "completed"
    with pytest.raises(AuditExportRefusedError):
        sink.append(event(5, "invocation_returned", None))


def test_single_factory_missing_sink_and_empty_capture(tmp_path):
    owner = capture(tmp_path)
    with pytest.raises(AuditExportRefusedError, match="missing_capture"):
        owner.persist(terminal_status="failed")
    owner.sink_factory()
    with pytest.raises(AuditExportRefusedError, match="factory_already_used"):
        owner.sink_factory()
    with pytest.raises(AuditExportRefusedError, match="empty_capture"):
        owner.persist(terminal_status="failed")


@pytest.mark.parametrize("changes", [{"request_id": "other"}, {"semantic_profile_id": "other"},
    {"event_ordinal": 2}, {"invocation_ordinal": 2}, {"prompt_digest": "sha256:" + "0" * 64}])
def test_mixed_or_inconsistent_events_refuse_without_retaining_prompt(tmp_path, changes):
    owner = capture(tmp_path)
    sink = owner.sink_factory()
    with pytest.raises(AuditExportRefusedError) as error:
        sink.append(event(**changes))
    assert "invented é" not in str(error.value)
    assert sink.private_snapshot() == ()


@pytest.mark.parametrize("dimension,value", [("maximum_events", 1), ("maximum_prompt_utf8_bytes", 3),
    ("maximum_event_metadata_utf8_bytes", 100), ("maximum_metadata_utf8_bytes", 100)])
def test_capture_bounds_before_snapshot(tmp_path, dimension, value):
    custom = limits().model_copy(update={dimension: value})
    owner = capture(tmp_path, audit_limits=custom)
    sink = owner.sink_factory()
    with pytest.raises(AuditExportRefusedError, match="capture_bound"):
        sink.append(event())
        sink.append(event(2, "attempt_prompt_prepared", "another", attempt_ordinal=1))


def test_export_bound_prevents_output(tmp_path, monkeypatch):
    owner = capture(tmp_path, maximum_export_utf8_bytes=100)
    sink = owner.sink_factory()
    sink.append(event())
    with pytest.raises(AuditExportRefusedError, match="export_bound"):
        owner.persist(terminal_status="failed")
    assert list((tmp_path / "cases" / "invented-q01").iterdir()) == []

    prompt = "invented é 🌍\n\x01\"\\"

    def persisted_bytes(root: Path, maximum: int) -> bytes:
        root.mkdir(mode=0o700)
        bounded = capture(root, maximum_export_utf8_bytes=maximum)
        bounded.sink_factory().append(event(prompt=prompt))
        receipt = bounded.persist(terminal_status="failed")
        return Path(receipt["path"]).read_bytes()

    probe = persisted_bytes(tmp_path / "probe", 200_000)
    exact = persisted_bytes(tmp_path / "exact", len(probe))
    assert len(exact) == len(probe)

    below_root = tmp_path / "below"
    below_root.mkdir(mode=0o700)
    below = capture(below_root, maximum_export_utf8_bytes=len(probe) - 1)
    below.sink_factory().append(event(prompt=prompt))
    monkeypatch.setattr(
        "super_rag.benchmarking.pilot_invocation_audit._json",
        lambda _value: pytest.fail("aggregate serialization ran before export refusal"),
    )
    with pytest.raises(AuditExportRefusedError, match="export_bound"):
        below.persist(terminal_status="failed")
    assert list((below_root / "cases" / "invented-q01").iterdir()) == []


@pytest.mark.parametrize("target", ["file", "symlink", "directory"])
def test_existing_export_is_never_overwritten(tmp_path, target):
    owner = capture(tmp_path)
    owner.sink_factory().append(event())
    path = tmp_path / "cases" / "invented-q01" / "invocation-audit.json"
    if target == "file":
        path.write_text("existing")
    elif target == "directory":
        path.mkdir()
    else:
        path.symlink_to(tmp_path / "never-created")
    with pytest.raises(AuditExportRefusedError, match="persist_refused"):
        owner.persist(terminal_status="failed")
    if target == "file":
        assert path.read_text() == "existing"
    assert not (tmp_path / "never-created").exists()


@pytest.mark.parametrize("unsafe", ["symlink", "permissions", "ancestor", "ancestor_symlink"])
def test_unsafe_case_directory_refuses(tmp_path, unsafe):
    owner = capture(tmp_path)
    owner.sink_factory().append(event())
    case = tmp_path / "cases" / "invented-q01"
    if unsafe == "symlink":
        case.rmdir()
        case.symlink_to(tmp_path, target_is_directory=True)
    elif unsafe == "permissions":
        case.chmod(0o755)
    elif unsafe == "ancestor":
        (tmp_path / "cases").chmod(0o777)
    else:
        (tmp_path / "cases").rename(tmp_path / "moved-cases")
        (tmp_path / "cases").symlink_to(tmp_path / "moved-cases", target_is_directory=True)
    with pytest.raises(AuditExportRefusedError, match="persist_refused"):
        owner.persist(terminal_status="failed")
    assert not (case / "invocation-audit.json").exists()


def test_escaped_case_boundary_and_invalid_identity_refuse(tmp_path):
    for change in ({"question_id": "../outside"}, {"run_id": "other"},
                   {"case_directory": tmp_path / "outside"}):
        args = dict(trusted_case_boundary=tmp_path, case_directory=tmp_path / "invented-q01",
                    study_id="invented", question_id="invented-q01", run_id="invented:invented-q01",
                    request_id="request:invented", semantic_profile_id="semantic:invented",
                    audit_limits=limits(), maximum_export_utf8_bytes=100_000)
        args.update(change)
        with pytest.raises(AuditExportRefusedError, match="identity_refused"):
            PilotInvocationAuditCapture(**args)


def test_failed_export_retains_only_accepted_prefix_after_refusal(tmp_path):
    owner = capture(tmp_path)
    sink = owner.sink_factory()
    sink.append(event())
    with pytest.raises(AuditExportRefusedError):
        sink.append(event(2, "attempt_prompt_prepared", "wrong-request", request_id="other", attempt_ordinal=1))
    with pytest.raises(AuditExportRefusedError):
        owner.persist(terminal_status="completed")
    receipt = owner.persist(terminal_status="failed")
    export = json.loads(Path(receipt["path"]).read_bytes())
    assert export["capture_refused"] is True and len(export["events"]) == 1
    assert "wrong-request" not in Path(receipt["path"]).read_text()


@pytest.mark.parametrize("bad", [
    event(2, "invocation_started", invocation_ordinal=1),
    event(2, "attempt_prompt_prepared", attempt_ordinal=2),
    event(2, "attempt_record_captured", None, attempt_ordinal=1),
    event(2, "completed_cache_reuse", None, owner_invocation_ordinal=2),
    event(2, "owner_completed", None, task_id="other-task"),
    event(2, "owner_completed", None),
    event(2, "invocation_returned", None),
])
def test_invalid_invocation_and_attempt_order_refuses(tmp_path, bad):
    owner = capture(tmp_path)
    sink = owner.sink_factory()
    sink.append(event())
    with pytest.raises(AuditExportRefusedError):
        sink.append(bad)
    assert len(sink.private_snapshot()) == 1


def test_unicode_byte_limit_and_invalid_unicode_are_fixed_refusals(tmp_path):
    owner = capture(tmp_path, audit_limits=limits(maximum_prompt_utf8_bytes=3))
    sink = owner.sink_factory()
    with pytest.raises(AuditExportRefusedError, match="capture_bound"):
        sink.append(event(prompt="🌍"))
    separate = tmp_path / "separate"
    separate.mkdir(mode=0o700)
    second = capture(separate)
    invalid = event().model_copy(update={"captured_prompt": "\ud800"})
    with pytest.raises(AuditExportRefusedError, match="event_refused"):
        second.sink_factory().append(invalid)


def test_owned_event_copy_survives_caller_mutation(tmp_path):
    owner = capture(tmp_path)
    sink = owner.sink_factory()
    original = event()
    sink.append(original)
    object.__setattr__(original, "captured_prompt", "caller-mutated")
    result = owner.persist(terminal_status="failed")
    exported = json.loads(Path(result["path"]).read_bytes())
    assert exported["events"][0]["captured_prompt"] == "invented é 🌍"


@pytest.mark.parametrize("mode", ["ordinary", "retry", "cache", "follower"])
@pytest.mark.parametrize("unicode_whitespace", [False, True])
def test_actual_runtime_event_grammar_and_private_export(tmp_path, mode, unicode_whitespace):
    # Existing provider is an in-process invented response queue: no CLI/network.
    from tests.unit.test_super_rag_semantic_invocation_audit import _invocation, _Provider, _runtime

    owner = capture(tmp_path, semantic_profile_id="invented-semantic-profile.v1",
                    audit_limits=limits(maximum_event_metadata_utf8_bytes=100_000,
                                        maximum_metadata_utf8_bytes=1_000_000),
                    maximum_export_utf8_bytes=1_000_000)
    sink = owner.sink_factory()
    entered, release = threading.Event(), threading.Event()
    responses = ("not json", '{"answer":"recovered"}') if mode == "retry" else ('{"answer":"ok"}',)
    if unicode_whitespace:
        responses = (*responses[:-1], '{ "answer" : "é 🌍" }')
    provider = _Provider(responses, entered=entered if mode == "follower" else None,
                         release=release if mode == "follower" else None)
    runtime = _runtime(provider, audit_sink=sink, audit_limits=owner.audit_limits,
                       retries=1 if mode == "retry" else 0, reuse=mode in {"cache", "follower"})
    if mode == "follower":
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(runtime.invoke, _invocation())
            try:
                assert entered.wait(timeout=2)
                second = pool.submit(runtime.invoke, _invocation())
                deadline = time.monotonic() + 2
                while not any(e["event_kind"] == "inflight_follower_joined" for e in sink.snapshot()):
                    assert time.monotonic() < deadline
                    time.sleep(0.005)
            finally:
                release.set()
            assert first.result().invocation_digest == second.result().invocation_digest
    else:
        result = runtime.invoke(_invocation())
        if mode == "cache":
            assert result.invocation_digest == runtime.invoke(_invocation()).invocation_digest
    captured = sink.private_snapshot()
    kinds = [e["event_kind"] for e in captured]
    assert kinds[-1] == {"ordinary": "invocation_returned", "retry": "invocation_returned",
                         "cache": "completed_cache_reuse", "follower": "inflight_follower_returned"}[mode]
    actual_prompts = [e["captured_prompt"] for e in captured if e["event_kind"] == "attempt_prompt_prepared"]
    assert actual_prompts == provider.prompts
    if unicode_whitespace and mode in {"cache", "follower"}:
        reuse_event = next(e for e in captured if e["event_kind"] == "reuse_record_captured")
        record = json.loads(reuse_event["call_record_json"])
        assert reuse_event["output_characters"] != record["output_chars"]
        assert reuse_event["output_utf8_bytes"] == len(responses[-1].encode("utf-8"))
    receipt = owner.persist(terminal_status="completed")
    assert json.loads(Path(receipt["path"]).read_bytes())["events"] == list(captured)


def test_oversized_astral_prompt_is_refused_before_str_encode(tmp_path):
    owner = capture(tmp_path, audit_limits=limits(maximum_prompt_utf8_bytes=3))
    sink = owner.sink_factory()
    item = event(prompt="🌍")
    encoded = []

    def record(frame, kind, function):
        if (kind == "c_call" and getattr(function, "__name__", None) == "encode"
                and getattr(function, "__self__", None) is item.captured_prompt):
            encoded.append(True)

    previous = sys.getprofile()
    try:
        sys.setprofile(record)
        with pytest.raises(AuditExportRefusedError, match="capture_bound"):
            sink.append(item)
    finally:
        sys.setprofile(previous)
    assert encoded == []


def recorded_runtime_events(*, cache=False, follower=False, task_id="task:invented"):
    from super_rag.semantic.invocation_audit import InMemorySemanticInvocationAuditSink
    from tests.unit.test_super_rag_semantic_invocation_audit import _invocation, _Provider, _runtime

    sink = InMemorySemanticInvocationAuditSink()
    entered, release = threading.Event(), threading.Event()
    provider = _Provider(entered=entered if follower else None, release=release if follower else None)
    runtime = _runtime(provider, audit_sink=sink, reuse=cache or follower)
    invocation = _invocation().model_copy(update={"task_id": task_id})
    if follower:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(runtime.invoke, invocation)
            try:
                assert entered.wait(timeout=2)
                second = pool.submit(runtime.invoke, invocation)
                deadline = time.monotonic() + 2
                while not any(row["event_kind"] == "inflight_follower_joined" for row in sink.snapshot()):
                    assert time.monotonic() < deadline
                    time.sleep(0.005)
            finally:
                release.set()
            assert first.result().invocation_digest == second.result().invocation_digest
    else:
        runtime.invoke(invocation)
        if cache:
            runtime.invoke(invocation)
    return [SemanticInvocationAuditEvent.model_validate(row) for row in sink.private_snapshot()]


@pytest.mark.parametrize("mutation", ["record_missing", "digest_missing", "digest_mismatch",
    "record_noncanonical", "record_invalid", "record_identity", "record_output",
    "result_missing", "result_mismatch", "owner_output", "reuse_missing", "reuse_result",
    "reuse_record_missing", "reuse_digest_missing", "reuse_raw_chars", "reuse_raw_bytes",
    "record_input", "record_failure", "record_timestamp", "record_bytes_missing"])
def test_complete_export_requires_consistent_record_and_completion_artifacts(tmp_path, mutation):
    rows = recorded_runtime_events(cache=mutation.startswith("reuse_"))
    target_kind = ("completed_cache_reuse" if mutation == "reuse_result" else
                   "reuse_record_captured" if mutation.startswith("reuse_") else
                   "owner_completed" if mutation in {"result_missing", "result_mismatch", "owner_output"}
                   else "attempt_record_captured")
    target = next(i for i, row in enumerate(rows) if row.event_kind == target_kind)
    record_text = next(row.call_record_json for row in rows if row.event_kind == "attempt_record_captured")
    assert record_text is not None
    updates = {
        "record_missing": {"call_record_json": None},
        "digest_missing": {"call_record_digest": None},
        "digest_mismatch": {"call_record_digest": "sha256:" + "f" * 64},
        "record_noncanonical": {"call_record_json": record_text + " "},
        "record_invalid": {"call_record_json": "{}"},
        "record_identity": {"call_record_json": record_text.replace("request:invented", "request:other")},
        "record_output": {"output_digest": "sha256:" + "f" * 64},
        "result_missing": {"result_invocation_digest": None},
        "result_mismatch": {"result_invocation_digest": "sha256:" + "f" * 64},
        "owner_output": {"output_digest": "sha256:" + "f" * 64},
        "reuse_result": {"result_invocation_digest": "sha256:" + "f" * 64},
        "reuse_record_missing": {"call_record_json": None},
        "reuse_digest_missing": {"call_record_digest": None},
        "reuse_raw_chars": {"output_characters": 999},
        "reuse_raw_bytes": {"output_utf8_bytes": 999},
        "record_failure": {"failure_code": "invented"},
        "record_timestamp": {"provider_completed_ns": 1},
        "record_bytes_missing": {"output_utf8_bytes": None},
    }
    if mutation == "record_input":
        payload = json.loads(record_text)
        payload["input_digest"] = "sha256:" + "f" * 64
        modified = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        updates[mutation] = {"call_record_json": modified,
                             "call_record_digest": "sha256:" + hashlib.sha256(modified.encode()).hexdigest()}
    if mutation == "reuse_missing":
        del rows[target]
        rows = [row.model_copy(update={"event_ordinal": i + 1}) for i, row in enumerate(rows)]
    else:
        rows[target] = rows[target].model_copy(update=updates[mutation])
    owner = capture(tmp_path, semantic_profile_id="invented-semantic-profile.v1",
                    audit_limits=limits(maximum_event_metadata_utf8_bytes=100_000,
                                        maximum_metadata_utf8_bytes=1_000_000),
                    maximum_export_utf8_bytes=1_000_000)
    sink = owner.sink_factory()
    with pytest.raises(AuditExportRefusedError):
        for row in rows:
            sink.append(row)
        owner.persist(terminal_status="completed")


def test_runtime_unicode_call_record_keeps_existing_ascii_canonical_bytes(tmp_path):
    rows = recorded_runtime_events(task_id="task:é🌍")
    record = next(row for row in rows if row.event_kind == "attempt_record_captured")
    assert record.call_record_json is not None
    assert "\\u00e9" in record.call_record_json and "\\ud83c\\udf0d" in record.call_record_json
    owner = capture(tmp_path, semantic_profile_id="invented-semantic-profile.v1",
                    audit_limits=limits(maximum_event_metadata_utf8_bytes=100_000,
                                        maximum_metadata_utf8_bytes=1_000_000),
                    maximum_export_utf8_bytes=1_000_000)
    sink = owner.sink_factory()
    for row in rows:
        sink.append(row)
    receipt = owner.persist(terminal_status="completed")
    exported = json.loads(Path(receipt["path"]).read_bytes())
    assert exported["events"][2]["call_record_json"] == record.call_record_json


def test_surrogate_prompt_refuses_before_encoding(tmp_path):
    owner = capture(tmp_path)
    sink = owner.sink_factory()
    with pytest.raises(AuditExportRefusedError, match="event_refused"):
        sink.append(event().model_copy(update={"captured_prompt": "\ud800"}))


@pytest.mark.parametrize("mode", ["cache", "follower"])
@pytest.mark.parametrize("field", ["output_digest", "output_characters", "output_utf8_bytes",
                                   "provider_started_ns", "provider_completed_ns"])
@pytest.mark.parametrize("mismatch", [False, True])
def test_optional_reuse_terminal_fields_join_owner(tmp_path, mode, field, mismatch):
    rows = recorded_runtime_events(cache=mode == "cache", follower=mode == "follower")
    completed = next(row for row in rows if row.event_kind == "owner_completed")
    terminal = rows[-1]
    assert terminal.event_kind == ("completed_cache_reuse" if mode == "cache" else "inflight_follower_returned")
    assert getattr(terminal, field) is None  # Preserve the actual runtime's omission.
    expected = getattr(completed, field)
    assert expected is not None
    provided = expected
    if mismatch:
        provided = "sha256:" + "f" * 64 if field == "output_digest" else expected + 1
        assert provided != expected
    rows[-1] = terminal.model_copy(update={field: provided})
    owner = capture(tmp_path, semantic_profile_id="invented-semantic-profile.v1",
                    audit_limits=limits(maximum_event_metadata_utf8_bytes=100_000,
                                        maximum_metadata_utf8_bytes=1_000_000),
                    maximum_export_utf8_bytes=1_000_000)
    sink = owner.sink_factory()
    for row in rows[:-1]:
        sink.append(row)
    if mismatch:
        with pytest.raises(AuditExportRefusedError, match="event_refused"):
            sink.append(rows[-1])
        with pytest.raises(AuditExportRefusedError, match="incomplete_capture"):
            owner.persist(terminal_status="completed")
    else:
        sink.append(rows[-1])
        assert owner.persist(terminal_status="completed")["terminal_status"] == "completed"


def test_runtime_follower_of_cache_reusing_leader(tmp_path, monkeypatch):
    from tests.unit.test_super_rag_semantic_invocation_audit import _invocation, _Provider, _runtime

    owner = capture(tmp_path, semantic_profile_id="invented-semantic-profile.v1",
                    audit_limits=limits(maximum_event_metadata_utf8_bytes=100_000,
                                        maximum_metadata_utf8_bytes=1_000_000),
                    maximum_export_utf8_bytes=1_000_000)
    sink = owner.sink_factory()
    runtime = _runtime(_Provider(), audit_sink=sink, reuse=True)
    original_result = runtime.invoke(_invocation())
    invoke_owner = runtime._invoke_owner
    entered, release = threading.Event(), threading.Event()

    def pause_second_leader(invocation, *, audit_invocation_ordinal=None):
        # Scheduling seam only: the real owner method still performs all cache
        # lookup, record creation and audit emission after the follower joins.
        if audit_invocation_ordinal == 2:
            entered.set()
            assert release.wait(timeout=2)
        return invoke_owner(invocation, audit_invocation_ordinal=audit_invocation_ordinal)

    monkeypatch.setattr(runtime, "_invoke_owner", pause_second_leader)
    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(runtime.invoke, _invocation())
        try:
            assert entered.wait(timeout=2)
            follower = pool.submit(runtime.invoke, _invocation())
            deadline = time.monotonic() + 2
            while not any(row["event_kind"] == "inflight_follower_joined" for row in sink.snapshot()):
                assert time.monotonic() < deadline
                time.sleep(0.005)
        finally:
            release.set()
        assert leader.result().invocation_digest == original_result.invocation_digest
        assert follower.result().invocation_digest == original_result.invocation_digest
    rows = sink.private_snapshot()
    joined = next(row for row in rows if row["event_kind"] == "inflight_follower_joined")
    returned = next(row for row in rows if row["event_kind"] == "inflight_follower_returned")
    assert joined["owner_invocation_ordinal"] == 2
    assert returned["owner_invocation_ordinal"] == 1
    assert owner.persist(terminal_status="completed")["event_count"] == len(rows)


def test_follower_cannot_switch_to_unrelated_equal_result_owner(tmp_path):
    rows = recorded_runtime_events(follower=True)
    # Capture a second genuine completed owner with the same deterministic
    # result. Equal result hashes alone must not authorize a different lineage.
    extra = recorded_runtime_events()
    owner_rows = [row for row in rows if row.invocation_ordinal == 1]
    extra_rows = [row.model_copy(update={"invocation_ordinal": 2,
        "owner_invocation_ordinal": 2 if row.owner_invocation_ordinal is not None else None}) for row in extra]
    follower_rows = [row.model_copy(update={"invocation_ordinal": 3})
                     for row in rows if row.invocation_ordinal == 2]
    follower_rows[-1] = follower_rows[-1].model_copy(update={"owner_invocation_ordinal": 2})
    combined = [row.model_copy(update={"event_ordinal": i + 1})
                for i, row in enumerate([*owner_rows, *extra_rows, *follower_rows])]
    completions = [row for row in combined if row.event_kind == "owner_completed"]
    assert completions[0].result_invocation_digest == completions[1].result_invocation_digest
    owner = capture(tmp_path, semantic_profile_id="invented-semantic-profile.v1",
                    audit_limits=limits(maximum_event_metadata_utf8_bytes=100_000,
                                        maximum_metadata_utf8_bytes=1_000_000),
                    maximum_export_utf8_bytes=1_000_000)
    sink = owner.sink_factory()
    for row in combined[:-1]:
        sink.append(row)
    with pytest.raises(AuditExportRefusedError, match="event_refused"):
        sink.append(combined[-1])


@pytest.mark.parametrize("mode", ["cache", "follower"])
@pytest.mark.parametrize("field,value", [
    ("ordered_artifact_digests", ("sha256:" + "a" * 64,)),
    ("registered_binding_json", '{"invented":"different binding"}'),
    ("provider_identity_json", '{"invented":"different provider"}'),
    ("strict_output_schema_digest", "sha256:" + "a" * 64),
    ("disclosure_identity_json", '{"invented":"different disclosure"}'),
    ("figure_source_binding_json", '{"invented":"different figure"}'),
    ("figure_call_stage", "invented-different-stage"),
])
def test_reuse_requires_equal_captured_reuse_identity(tmp_path, mode, field, value):
    rows = recorded_runtime_events(cache=mode == "cache", follower=mode == "follower")
    rows = [row.model_copy(update={field: value}) if row.invocation_ordinal == 2 else row for row in rows]
    owner = capture(tmp_path, semantic_profile_id="invented-semantic-profile.v1",
                    audit_limits=limits(maximum_event_metadata_utf8_bytes=100_000,
                                        maximum_metadata_utf8_bytes=1_000_000),
                    maximum_export_utf8_bytes=1_000_000)
    sink = owner.sink_factory()
    with pytest.raises(AuditExportRefusedError, match="event_refused"):
        for row in rows:
            sink.append(row)
