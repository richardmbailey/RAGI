from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from fastapi import FastAPI
from fastapi.testclient import TestClient

from super_rag.ragi.chat_preferences import CHAT_PREFERENCES_PATH, install_chat_preference_routes


def client_for(root: Path) -> TestClient:
    app = FastAPI()
    install_chat_preference_routes(app, root=root)
    return TestClient(app)


def test_chat_preferences_initialize_only_and_restart(tmp_path):
    client = client_for(tmp_path)
    initial = client.get(CHAT_PREFERENCES_PATH).json()
    assert initial == {"answer_detail": "standard", "effort": "standard", "configured": False}
    assert not (tmp_path / "state").exists()
    migrated = client.patch(CHAT_PREFERENCES_PATH, json={
        "answer_detail": "brief", "effort": "thorough", "initialize_only": True,
    }).json()
    assert migrated == {"answer_detail": "brief", "effort": "thorough", "configured": True}
    second = client_for(tmp_path)
    assert second.patch(CHAT_PREFERENCES_PATH, json={
        "answer_detail": "expanded", "initialize_only": True,
    }).json() == migrated
    assert second.get(CHAT_PREFERENCES_PATH).json() == migrated
    for invalid in ({}, {"effort": None}, {"effort": "fast"}, {"extra": 1}):
        assert second.patch(CHAT_PREFERENCES_PATH, json=invalid).status_code == 422
    assert second.get(CHAT_PREFERENCES_PATH).json() == migrated


def test_two_clients_update_separate_chat_preferences(tmp_path):
    clients = [client_for(tmp_path), client_for(tmp_path)]
    barrier = Barrier(2)

    def write_one(index, update):
        barrier.wait(timeout=5)
        clients[index].patch(CHAT_PREFERENCES_PATH, json=update).raise_for_status()

    with ThreadPoolExecutor(max_workers=2) as pool:
        detail = pool.submit(write_one, 0, {"answer_detail": "expanded"})
        effort = pool.submit(write_one, 1, {"effort": "thorough"})
        detail.result()
        effort.result()
    assert clients[0].get(CHAT_PREFERENCES_PATH).json() == {
        "answer_detail": "expanded", "effort": "thorough", "configured": True,
    }
