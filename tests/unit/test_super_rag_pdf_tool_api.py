"""PDF tool settings are available before a topic opens and protected against cross-origin writes."""

from fastapi.testclient import TestClient

from super_rag.ingestion import pdf_tool_compatibility
from super_rag.ingestion.components import ComponentAdmissionError
from super_rag.ragi.api import create_app


class FakePdfToolCompatibility:
    def __init__(self):
        self.observation = {
            "state": "untested",
            "messages": ["Poppler version 26.12 is new to RAGI."],
            "tested_available": True,
            "use_tested": False,
            "notice_id": "version-a",
            "full_test_passed": False,
        }
        self.full_checks = 0
        self.full_check_passes = False

    def status(self):
        return self.observation.copy()

    def check(self, *, full):
        assert full
        self.full_checks += 1
        if self.full_check_passes:
            self.observation.update(state="tested", full_test_passed=True, messages=[])
        else:
            self.observation.update(
                state="unavailable", full_test_passed=False,
                messages=["Tesseract could not read the sample document."],
            )
        return self.status()

    def select_tested(self, *, enabled):
        if enabled and not self.observation["tested_available"]:
            raise ComponentAdmissionError("tested tools missing")
        self.observation.update(
            use_tested=enabled,
            state="tested" if enabled else "compatible",
            full_test_passed=False,
            messages=[],
            notice_id=None,
        )
        return self.status()


def test_pdf_tool_settings_before_initialization(tmp_path, monkeypatch):
    service = FakePdfToolCompatibility()

    def compatibility(root):
        assert root == tmp_path
        return service

    monkeypatch.setattr(pdf_tool_compatibility, "PdfToolCompatibility", compatibility)
    client = TestClient(create_app(tmp_path, run_workers=False))
    path = "/api/v1/pdf-tools"
    assert client.get(path).json()["state"] == "untested"
    assert service.full_checks == 0
    assert client.post(f"{path}/check").status_code == 403
    assert client.put(path, json={"use_tested": True}).status_code == 403
    token = client.get("/api/v1/browser-session").json()["csrf_token"]
    client.headers.update({"Origin": "http://testserver", "X-CSRF-Token": token})

    failure = client.post(f"{path}/check")
    assert failure.status_code == 200
    assert failure.json() == client.get(path).json()
    assert failure.json()["state"] == "unavailable"
    assert failure.json()["messages"] == ["Tesseract could not read the sample document."]
    assert service.full_checks == 1

    assert client.put(path, json={"use_tested": "true"}).status_code == 422
    assert client.put(path, json={"use_tested": True}).json()["use_tested"] is True
    assert client.put(path, json={"use_tested": False}).json()["use_tested"] is False
    service.observation["tested_available"] = False
    refused = client.put(path, json={"use_tested": True})
    assert refused.status_code == 409
    assert refused.json()["code"] == "tested_pdf_tools_unavailable"
    assert client.get(path).json()["use_tested"] is False


def test_saved_import_method_before_opening_a_topic_survives_restart(tmp_path):
    root = tmp_path / "library"
    policy = tmp_path / "missing-marker-policy.json"
    url = "/api/v1/ingestion-settings"
    app = create_app(root, run_workers=False, pdf_extractor="marker", marker_policy=policy)
    client = TestClient(app)
    assert client.get(url).json()["marker_available"] is False
    assert client.put(url, json={"default_extractor": "original"}).status_code == 403
    token = client.get("/api/v1/browser-session").json()["csrf_token"]
    client.headers.update({"Origin": "http://testserver", "X-CSRF-Token": token})
    assert client.put(url, json={"default_extractor": "original"}).json()["default_extractor"] == "original"
    assert client.put(url, json={"default_extractor": "invalid"}).status_code == 422
    assert client.put(url, json={"default_extractor": "marker"}).status_code == 409
    restarted = create_app(root, run_workers=False, pdf_extractor="marker", marker_policy=policy)
    assert TestClient(restarted).get(url).json()["default_extractor"] == "original"
    assert restarted.state.upload_manager.bind_preparation().extractor == "original"
