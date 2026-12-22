from pathlib import Path

import pytest

from super_rag.library.services import DocumentLibraryServices
from super_rag.library.workflow import DocumentLibraryApplication
from super_rag.ragi.chat_time_budgets import load_chat_time_budgets
from super_rag.ragi.contracts import JobKind
from super_rag.retrieval.answer_pipeline import ReaderVariant
from super_rag.semantic.profiles import OLLAMA_SEMANTIC_PROFILE_V2
from tests.unit.test_super_rag_ragi_api import _client

PATH = "/api/v1/chat/time-budgets"
EMPTY = {"brief": {}, "standard": {}, "expanded": {}}


def test_chat_time_defaults_persist_replace_and_reject_stale_updates(tmp_path: Path):
    client = _client(tmp_path, run_workers=False, answer_detail_supported=True)
    assert client.get(PATH).json() == {"profile_minutes": None, "overrides": EMPTY}
    matrix = {
        "brief": {"standard": 1, "thorough": 2},
        "standard": {"standard": 3, "thorough": 4},
        "expanded": {"standard": 5, "thorough": 60},
    }
    saved = client.patch(PATH, json={"overrides": matrix, "expected_overrides": EMPTY})
    assert saved.status_code == 200
    assert load_chat_time_budgets(tmp_path / "library").model_dump(mode="json") == matrix
    runtime = client.app.state.runtime
    for detail, efforts in matrix.items():
        for effort, minutes in efforts.items():
            session = runtime.create_session()
            request = client.post(
                f"/api/v1/chat/sessions/{session.session_id}/messages",
                json={
                    "question": "Which source is cited?",
                    "answer_detail": detail,
                    "effort": effort,
                },
                headers={"Idempotency-Key": "time-matrix"},
            )
            assert request.status_code == 202, request.text
            policy = runtime.database.chat_execution_policy(request.json()["message_id"])
            assert policy.semantic_wall_seconds == minutes * 60
    for invalid in (0, 61, 1.2, "10", True, None):
        assert (
            client.patch(PATH, json={"overrides": {"expanded": {"thorough": invalid}}}).status_code
            == 422
        )
    for invalid in ({"deep": {}}, {"standard": {"fast": 5}}):
        assert client.patch(PATH, json={"overrides": invalid}).status_code == 422
    assert (
        client.patch(PATH, json={"overrides": {}, "expected_overrides": EMPTY}).status_code == 409
    )
    assert client.get(PATH).json()["overrides"] == matrix
    assert (
        client.patch(PATH, json={"overrides": {}, "expected_overrides": matrix}).json()["overrides"]
        == EMPTY
    )
    (tmp_path / "library/state/chat-time-budgets.json").write_text("invalid")
    assert client.get(PATH).status_code == 503


@pytest.mark.parametrize("saved", (False, True), ids=("active", "saved"))
def test_question_uses_admitted_time_for_semantic_runtime(tmp_path: Path, monkeypatch, saved: bool):
    client = _client(tmp_path, with_corpus=True, run_workers=False, project_selection_enabled=True)
    runtime = client.app.state.runtime
    application = DocumentLibraryApplication(
        runtime.store,
        reader_variant=ReaderVariant.claim_plan,
        semantic_pipeline_profile=OLLAMA_SEMANTIC_PROFILE_V2,
    )
    runtime.services = DocumentLibraryServices(application)
    pointer = runtime.knowledge_bodies.read_active_pointer()
    result = client.post(
        "/api/v1/knowledge-bodies/save",
        json={
            "command": {
                "idempotency_key": "save-time-test",
                "expected_body_id": pointer.body_id,
                "expected_working_instance_id": pointer.working_instance_id,
                "expected_pointer_digest": pointer.pointer_digest,
            },
            "display_name": "Time test",
        },
    )
    assert result.status_code == 200, result.text
    topic = result.json()["saved_version"]["body_id"]
    scope = {"project_ids": [topic]} if saved else {"working_topic_id": topic}
    assert client.patch(PATH, json={"overrides": {"standard": {"thorough": 7}}}).status_code == 200
    session_id = client.post("/api/v1/chat/sessions").json()["session_id"]
    url = f"/api/v1/chat/sessions/{session_id}/messages"
    payload = {
        "question": "What does the synthetic policy note contain?",
        "effort": "thorough",
        **scope,
    }
    if saved:
        payload["interactive_time_budget"] = True
    headers = {"Idempotency-Key": "frozen-time"}
    queued = client.post(url, json=payload, headers=headers)
    assert queued.status_code == 202, queued.text
    assert client.patch(PATH, json={"overrides": {}}).status_code == 200
    replay = client.post(url, json=payload, headers=headers).json()
    assert replay["message_id"] == queued.json()["message_id"]
    policy = client.get(f"/api/v1/chat/messages/{replay['message_id']}/execution-policy").json()
    assert policy["semantic_wall_seconds"] == 420

    # Use a real semantic runtime, ending the test before any model call.
    original = application.question_semantic_session

    class ReachedModelBoundary(BaseException):
        pass

    def check_runtime(**kwargs):
        session = original(**kwargs)
        assert session.runtime.budget == OLLAMA_SEMANTIC_PROFILE_V2.budget.model_copy(
            update={"maximum_wall_seconds": 420},
        )
        assert bool(session.runtime.request_wall_extension) is saved
        raise ReachedModelBoundary()

    monkeypatch.setattr(application, "question_semantic_session", check_runtime)
    with pytest.raises(ReachedModelBoundary):
        runtime.process_one(JobKind.chat)
    assert (
        client.get(PATH).json()["profile_minutes"]
        == OLLAMA_SEMANTIC_PROFILE_V2.budget.maximum_wall_seconds / 60
    )
    assert original(figure_image_budget=0).runtime.budget == OLLAMA_SEMANTIC_PROFILE_V2.budget


def test_one_minute_interactive_allowance_asks_before_first_long_call():
    from super_rag.semantic.contracts import SemanticTaskKind
    from super_rag.semantic.runtime import (
        SemanticInvocation,
        SemanticRuntime,
        SemanticRuntimeBudget,
        SemanticTaskRegistration,
    )
    from super_rag.semantic.testing import StubSemanticProvider, StubSemanticResponse
    from tests.unit.test_super_rag_semantic_runtime import _binding, _identity, _Output

    provider = StubSemanticProvider(
        identity=_identity(), responses=(StubSemanticResponse(output_json='{"answer":"ok"}'),)
    )
    runtime = SemanticRuntime(
        semantic_profile_id="short-time-test",
        provider=provider,
        clock=lambda: 0.0,
        registrations=(
            SemanticTaskRegistration(
                binding=_binding().model_copy(update={"timeout_seconds": 300}),
                output_model=_Output,
            ),
        ),
        budget=SemanticRuntimeBudget(maximum_wall_seconds=60),
    )
    requested = []

    def grant(missing_seconds):
        assert provider.invocation_count == 0
        requested.append(missing_seconds)
        return 240

    runtime.request_wall_extension = grant
    runtime.invoke(
        SemanticInvocation(
            request_id="request:short-time",
            task_id="initial-call",
            task_kind=SemanticTaskKind.answer_draft,
            prompt="bounded input",
        )
    )
    assert requested == [240]
    assert provider.invocation_count == 1


@pytest.mark.parametrize("continue_search", [True, False], ids=["grant", "stop"])
@pytest.mark.parametrize("first_timer", ["runner", "topic"])
def test_saved_search_and_runner_wait_for_one_decision_on_the_same_work(continue_search, first_timer):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from threading import Event
    from time import monotonic, sleep

    from super_rag.library.provider import RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE
    from super_rag.ragi.contracts import ChatProjectScope, SavedProjectVersion
    from super_rag.ragi.saved_project_search import SavedProjectSearch
    from super_rag.runtime.budget import RequestBudget
    from super_rag.runtime.executor import CancellationToken, _wait_for_retrieval
    from super_rag.runtime.time_extension import QuestionTimeExtension

    token = CancellationToken()
    decisions = []
    extension = QuestionTimeExtension(token.event, report=lambda phase, seconds: decisions.append((phase, seconds)))
    token.time_extension = extension
    topic = SavedProjectVersion(project_id="knowledge-body:" + "a" * 32, title="Farm",
                                version_id="knowledge-body-version:" + "b" * 32,
                                manifest_digest="sha256:" + "a" * 64)
    release = Event()
    visited = []
    with ExitStack() as resources, ThreadPoolExecutor(max_workers=2) as pool:
        search = SavedProjectSearch(None, ChatProjectScope(projects=(topic,), explicit_selection=True),
                                    profile=RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE, top_k=1,
                                    budget=RequestBudget(total_ms=100, synthesis_reserve_ms=50),
                                    cancellation=token, resources=resources)

        def search_papers():
            visited.append("first")
            if first_timer == "runner":
                release.wait(2)
            else:
                sleep(0.07)
            if not search._should_stop():
                visited.append("second")

        worker = pool.submit(search_papers)
        outer_ms = 50 if first_timer == "runner" else 250
        observer = pool.submit(_wait_for_retrieval, (worker,), outer_ms, token)
        try:
            end = monotonic() + 2
            while not (pending := extension.pending()):
                assert monotonic() < end
                sleep(0.005)
            release.set()
            sleep(0.10)
            assert visited == ["first"] and not observer.done()
            assert pending[2] == "search" and decisions == [("search", None)]
            if continue_search:
                assert extension.grant(pending[0], 1)
                assert not extension.grant(pending[0], 1)
            else:
                token.cancel()
            observer.result(timeout=2)
            worker.result(timeout=2)
            assert visited == (["first", "second"] if continue_search else ["first"])
            assert decisions == [("search", None), ("search", 60 if continue_search else 0)]
        finally:
            token.cancel()
            release.set()


def test_user_granted_search_time_pays_search_costs_and_preserves_reserve_and_stage_cap():
    from super_rag.runtime.budget import (
        BudgetExhaustedError,
        BudgetLedger,
        RequestBudget,
        RunnerStage,
    )

    budget = RequestBudget(total_ms=100, synthesis_reserve_ms=50,
                           stage_limits_ms={RunnerStage.retrieval: 200})
    ledger = BudgetLedger(budget, granted_search_ms=lambda: 60_000)
    ledger.consume(RunnerStage.retrieval, 125)
    assert ledger.remaining_ms == 50
    assert ledger.available_for(RunnerStage.assessment) == 0
    assert ledger.available_for(RunnerStage.synthesis) == 50
    assert ledger.available_for(RunnerStage.retrieval) == 75
    with pytest.raises(BudgetExhaustedError):
        ledger.charge_attempt(RunnerStage.retrieval, 76)
    assert ledger.consumed_by_stage[RunnerStage.retrieval] == 200
    assert ledger.remaining_ms == 50
