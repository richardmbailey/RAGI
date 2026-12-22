"""Exercise the ordinary launcher and the same on-disk index across both settings."""

import threading
import time
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import uvicorn
from fastapi.testclient import TestClient

from super_rag.library.learned_runtime import (
    build_dense_index_for_active_snapshot,
    build_internal_reference_base_for_active_snapshot,
)
from super_rag.library.provider import RAGI_HYBRID_QWEN3_4B_PROFILE
from super_rag.ragi.cli import main
from super_rag.ragi.reranker_settings import MODEL, RERANKER_PATH, RerankerSetup
from super_rag.retrieval.learned_dense import RecordedEmbeddingProvider
from super_rag.retrieval.learned_index_store import compile_embedding_projection_inputs
from super_rag.retrieval.learned_profiles import learned_index_profile_bundle_by_id
from super_rag.retrieval.learned_retrieval_contracts import (
    project_embedding_passage,
    project_embedding_query,
)
from super_rag.retrieval.local_reranker import LocalRerankerError
from super_rag.semantic.codex_cli import CodexCliSemanticProvider
from super_rag.semantic.providers import SemanticProviderReadiness
from tests.unit.test_super_rag_ragi_runtime import _runtime


def launch(root, monkeypatch):
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: apps.append(app))
    monkeypatch.setattr(
        CodexCliSemanticProvider,
        "preflight",
        lambda self: SemanticProviderReadiness(ready=True, execution_identity=self.identity),
    )
    assert (
        main(
            [
                "serve",
                "--root",
                str(root),
                "--application-profile",
                "ragi-application-v0.42",
                "--evidence-lane-profile",
                "ragi-evidence-lanes-utility-seed-production.v1",
                "--no-workers",
            ]
        )
        == 0
    )
    client = TestClient(apps[0])
    token = client.get("/api/v1/browser-session").json()["csrf_token"]
    client.headers.update({"Origin": "http://testserver", "X-CSRF-Token": token})
    return client


def test_switch_reuses_existing_passage_embeddings_and_writer(tmp_path, monkeypatch):
    fixture, _, _ = _runtime(tmp_path)
    store = fixture.store
    snapshot = store.active_snapshot()
    profile = RAGI_HYBRID_QWEN3_4B_PROFILE
    bundle = learned_index_profile_bundle_by_id(profile.learned_index_profile_id)
    inputs = compile_embedding_projection_inputs(
        snapshot=snapshot,
        paragraph_bundles=store.load_paragraph_bundles(snapshot),
        representation_kinds=bundle.projection.representation_kinds,
    )
    query = "Which measurements are reported?"
    vector = (1.0,) + (0.0,) * (bundle.model.output_dimensions - 1)
    vectors = {
        project_embedding_passage(
            source=item, projection_profile=bundle.projection, model_profile=bundle.model
        ).text_digest: vector
        for item in inputs
    }
    vectors[
        project_embedding_query(
            query=query, lane_id="retrieval-lane:original", model_profile=bundle.model
        ).text_digest
    ] = vector
    embedding = RecordedEmbeddingProvider(bundle.model, vectors_by_text_digest=vectors)
    receipt = build_dense_index_for_active_snapshot(
        store, profiles=bundle, provider=embedding, cancellation=threading.Event()
    )
    build_internal_reference_base_for_active_snapshot(store)
    assert receipt.computed_vector_count > 0
    monkeypatch.setattr(
        "super_rag.retrieval.ollama_embedding.OllamaEmbeddingProvider",
        lambda *args, **kwargs: embedding,
    )
    service = {"running": False, "calls": 0}

    def transport(url, payload, timeout):
        if not service["running"]:
            raise LocalRerankerError("service stopped")
        if url.endswith("/health"):
            return {
                "ready": True,
                **MODEL.model_dump(
                    include={
                        "model_id",
                        "provider_id",
                        "model_revision",
                        "model_manifest_digest",
                        "scoring_contract_id",
                    }
                ),
            }
        service["calls"] += 1
        return {
            "request_id": payload["request_id"],
            "scores": [
                {"candidate_alias": item["alias"], "score": 0.8} for item in payload["candidates"]
            ],
        }

    monkeypatch.setattr("super_rag.retrieval.local_reranker._request_json", transport)
    root = tmp_path / "library"
    from super_rag.ragi.contracts import ChatProjectScope, SavedProjectVersion
    from super_rag.ragi.knowledge_body import (
        KnowledgeBodyLineage,
        build_active_body_closure,
        make_knowledge_body_manifest,
        new_body_id,
        new_body_instance_id,
        new_body_version_id,
    )
    from super_rag.ragi.saved_project_search import (
        SavedProjectSearch,
        prepare_saved_project_index,
        saved_project_index_missing,
    )
    from super_rag.runtime.budget import RequestBudget
    from super_rag.runtime.executor import CancellationToken

    saved = fixture.knowledge_bodies
    manifest = make_knowledge_body_manifest(
        body_id=new_body_id(),
        version_id=new_body_version_id(),
        source_working_instance_id=new_body_instance_id(),
        display_name="Measurements",
        created_at="2026-12-08T10:00:00Z",
        lineage=KnowledgeBodyLineage(),
        closure=build_active_body_closure(store.root),
        corpus_generation_id=snapshot.generation.generation_id,
        wiki_generation_id=None,
        question_graph_generation_id=None,
        document_count=1,
    )
    saved.publish_package(source_body_root=store.root, manifest=manifest)
    topic = SavedProjectVersion(
        project_id=manifest.body_id,
        title=manifest.display_name,
        version_id=manifest.version_id,
        manifest_digest=manifest.digest,
        corpus_generation_id=manifest.corpus_generation_id,
    )
    prepare_saved_project_index(saved, topic, profile, embedding_provider=embedding)
    passage_calls = [call for call in embedding.call_receipts if call.purpose != "query"]
    client = launch(root, monkeypatch)
    runtime = client.app.state.runtime
    application = runtime.services.application
    before = client.get("/api/v1/reasoning-model").json()
    ordinary_id = application.application_runtime_profile_id
    writer = application.writer_input_policy
    assert client.get(RERANKER_PATH).json()["enabled"] is False
    denied = client.patch(RERANKER_PATH, json={"enabled": True})
    assert (
        denied.status_code == 409 and denied.json()["code"] == "reranker_install_consent_required"
    )
    assert not RerankerSetup(root).preference.exists()

    # After the user starts an existing authenticated service, no download is needed.
    service["running"] = True
    matrix_stamps = {
        p: (p.stat().st_ino, p.stat().st_mtime_ns)
        for p in (store.root / "indexes").rglob("*")
        if p.is_file() and p.suffix != ".sqlite3"
    }
    assert matrix_stamps
    for enabled in (False, True, False):
        response = client.patch(RERANKER_PATH, json={"enabled": enabled})
        assert response.status_code == 200, response.text
        assert response.json()["enabled"] == RerankerSetup(root).requested() == enabled
        assert client.get("/api/v1/reasoning-model").json() == before
        assert application.writer_input_policy == writer == "approved-claims.v5"
        assert (application.application_runtime_profile_id != ordinary_id) == enabled
        assert runtime.saved_hybrid_profile == application.retrieval_profile
        provider = application.retrieval_provider_factory(
            snapshot=snapshot,
            question=SimpleNamespace(top_k=5),
            question_plan=None,
            request_started_ns=time.monotonic_ns(),
        )
        assert provider.learned_dense_runtime.index.index_id == receipt.index_id
        assert (provider.learned_reranker_runtime is not None) == enabled
        prior = service["calls"]
        observation = provider.retrieve(query, generation=snapshot.generation)
        assert observation.source_leaves
        assert (service["calls"] > prior) == enabled
        assert not saved_project_index_missing(saved, topic, runtime.saved_hybrid_profile)
        with ExitStack() as resources:
            search = SavedProjectSearch(
                saved,
                ChatProjectScope(projects=(topic,), explicit_selection=True),
                profile=runtime.saved_hybrid_profile,
                top_k=5,
                budget=RequestBudget(),
                cancellation=CancellationToken(),
                resources=resources,
                embedding_provider=embedding,
            )
            prior = service["calls"]
            result = search.retrieve(query, generation=search.generation)
            assert result.source_leaves
            assert (service["calls"] > prior) == enabled
    assert [call for call in embedding.call_receipts if call.purpose != "query"] == passage_calls
    assert all(
        (p.stat().st_ino, p.stat().st_mtime_ns) == stamp for p, stamp in matrix_stamps.items()
    )


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_browser_offers_install_and_restores_verified_choice(tmp_path, monkeypatch):
    from playwright.sync_api import expect, sync_playwright

    from tests.integration.test_super_rag_ragi_browser import _available_port

    state = {"installed": False, "ready": False, "installs": 0}

    def install(self):
        state["installs"] += 1
        state["installed"] = True

    monkeypatch.setattr(RerankerSetup, "install", install)
    monkeypatch.setattr(RerankerSetup, "installed", lambda self: state["installed"])
    monkeypatch.setattr(RerankerSetup, "ready", lambda self: state["ready"])

    def start(self):
        state["ready"] = True

    monkeypatch.setattr(RerankerSetup, "start", start)

    # Exercise startup restoration without contacting an embedding server.
    from super_rag.retrieval.learned_retrieval_contracts import (
        EmbeddingProviderReadiness,
        EmbeddingReadinessState,
    )
    from super_rag.retrieval.ollama_embedding import OllamaEmbeddingProvider

    model = learned_index_profile_bundle_by_id(
        RAGI_HYBRID_QWEN3_4B_PROFILE.learned_index_profile_id
    ).model
    observation = EmbeddingProviderReadiness(
        provider=model.provider,
        state=EmbeddingReadinessState.ready,
        model_profile_digest=model.digest,
        observed_provider_runtime_version=model.admitted_provider_runtime_version,
        admitted_model_manifest_digest=model.model_manifest_digest,
        dimensions=model.output_dimensions,
    )
    monkeypatch.setattr(OllamaEmbeddingProvider, "prepare_startup", lambda *a, **kw: observation)
    monkeypatch.setattr(OllamaEmbeddingProvider, "readiness", lambda *a, **kw: observation)

    app = launch(tmp_path, monkeypatch).app
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 15
        while not server.started:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}")
            page.locator("#status-panel-open").click()
            switch = page.get_by_role("switch", name="Use local reranker")
            expect(switch).not_to_be_checked()
            switch.click()
            button = page.get_by_role("button", name="Install and enable")
            expect(button).to_be_visible()
            page.locator("#cancel-reranker").click()
            expect(switch).not_to_be_checked()
            assert state["installs"] == 0
            switch.click()
            button.click()
            expect(switch).to_be_checked()
            assert state["installs"] == 1
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)

    state["ready"] = False
    with launch(tmp_path, monkeypatch) as restarted:
        assert restarted.get(RERANKER_PATH).json()["enabled"]
        assert restarted.patch(RERANKER_PATH, json={"enabled": False}).status_code == 200
        assert not RerankerSetup(tmp_path).requested()
        assert state["installs"] == 1


def test_switch_preserves_saved_local_answering_model(tmp_path, monkeypatch):
    from super_rag.ragi.reasoning_settings import save_selection
    from tests.unit.test_super_rag_reasoning_settings import fake_ollama, local_selection

    selected = local_selection(context_tokens=8192)
    save_selection(tmp_path, selected)
    monkeypatch.setattr("super_rag.semantic.ollama._request_json", fake_ollama)
    monkeypatch.setattr(RerankerSetup, "ready", lambda self: True)
    client = launch(tmp_path, monkeypatch)
    app = client.app.state.runtime.services.application
    ordinary_digest = app.application_runtime_profile_digest
    model = client.get("/api/v1/reasoning-model").json()
    assert model["selection"] == selected.model_dump(mode="json")
    for enabled in (True, False):
        assert client.patch(RERANKER_PATH, json={"enabled": enabled}).status_code == 200
        assert client.get("/api/v1/reasoning-model").json() == model
        assert (app.application_runtime_profile_digest != ordinary_digest) == enabled
