"""Exercise PDF checks, tool selection and notice suppression in a real browser."""

import json
import threading
import time

import pytest
import uvicorn
from playwright.sync_api import expect, sync_playwright

from super_rag.ingestion import pdf_tool_compatibility
from super_rag.ragi.api import create_app
from tests.integration.test_super_rag_ragi_browser import _available_port
from tests.unit.test_super_rag_pdf_tool_api import FakePdfToolCompatibility


@pytest.mark.integration
@pytest.mark.super_rag_ragi_browser
def test_pdf_tool_settings_and_version_notices_in_browser(tmp_path, monkeypatch):
    service = FakePdfToolCompatibility()
    service.observation.update(
        state="compatible",
        messages=[
            "Homebrew updated poppler from 26.09.0 to 26.12.0.",
            "The updated tools read a text PDF and a scan correctly. To check a rotated document and an encrypted PDF too, choose Test with sample PDFs in Settings.",
        ],
    )
    monkeypatch.setattr(pdf_tool_compatibility, "PdfToolCompatibility", lambda root: service)
    policy = tmp_path / "marker-policy.json"
    policy.write_text(json.dumps({"runtime_root": str(tmp_path)}))
    executable = tmp_path / "venv/bin/marker_single"
    executable.parent.mkdir(parents=True)
    executable.touch(mode=0o755)
    app = create_app(tmp_path, run_workers=False, marker_policy=policy)
    port = _available_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 1000})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{port}")
            notice = page.get_by_role("region", name="PDF tool notice")
            expect(notice).to_be_visible()
            expect(notice).to_contain_text("Homebrew updated poppler from 26.09.0 to 26.12.0.")
            expect(notice).to_contain_text("choose Test with sample PDFs in Settings.")
            notice.get_by_role("button", name="PDF tool settings").click()
            expect(page.get_by_role("heading", name="PDF tools", exact=True)).to_be_focused()
            expect(page.locator("#pdf-tool-messages")).to_contain_text("26.09.0 to 26.12.0")
            sample_check = page.get_by_role("button", name="Test with sample PDFs")
            expect(sample_check).to_have_accessible_description(page.locator("#pdf-check-help").inner_text())
            expect(page.locator("#pdf-check-help")).to_contain_text("an encrypted PDF is flagged and set aside")
            sample_check.click()
            expect(page.locator("#pdf-tool-feedback")).to_contain_text("could not complete the sample check")
            expect(page.locator("#pdf-tool-messages")).to_contain_text("Tesseract could not read")
            original = page.get_by_role("radio", name="Text and scan reader", exact=True)
            marker = page.get_by_role("radio", name="Marker", exact=True)
            expect(original).to_be_checked()
            marker.check()
            expect(page.locator("#pdf-extractor")).to_have_value("marker")
            expect(page.locator("#pdf-method-feedback")).to_contain_text("Saved for new PDF imports")
            assert app.state.upload_manager.bind_preparation().extractor == "marker"

            installed = page.get_by_role("radio", name="current versions")
            tested = page.get_by_role("radio", name="tested versions")
            expect(installed).to_be_checked()
            tested.check()
            expect(tested).to_be_checked()
            expect(page.locator("#pdf-tool-feedback")).to_contain_text("New PDF imports will use the RAGI-tested versions")
            service.full_check_passes = True
            page.get_by_role("button", name="Test with sample PDFs").click()
            expect(page.locator("#pdf-tool-feedback")).to_contain_text("Sample check complete")
            page.get_by_role("button", name="Close status and settings").click()
            page.route("**/api/v1/pdf-tools", lambda route: route.abort(), times=1)
            page.locator("#status-panel-open").click()
            expect(page.locator("#pdf-tool-current")).to_contain_text("last successful check")
            expect(installed).to_be_disabled()
            page.reload()
            page.locator("#status-panel-open").click()
            expect(page.locator("#pdf-tool-current")).to_contain_text("All four samples gave the expected result")
            expect(marker).to_be_checked()
            installed.check()
            expect(page.locator("#pdf-tool-feedback")).to_contain_text("New PDF imports will use the installed versions")
            expect(installed).to_be_checked()
            expect(page.locator("#pdf-tool-current")).to_contain_text("a text PDF and a scan")

            service.observation.update(
                state="untested", notice_id="version-a", tested_available=False,
                messages=["A later check is needed for this version."],
            )
            page.reload()
            page.locator("#status-panel-open").click()
            expect(page.locator("#pdf-tool-messages")).to_contain_text("A later check is needed")
            expect(tested).to_be_visible()
            expect(tested).to_be_disabled()
            expect(page.locator("#pdf-tested-availability")).to_be_visible()
            original.check()
            expect(page.locator("#pdf-method-feedback")).to_contain_text("Saved for new PDF imports")
            executable.unlink()
            page.reload()
            page.locator("#status-panel-open").click()
            expect(marker).to_be_disabled()
            expect(original).to_be_checked()
            expect(page.locator("#pdf-marker-availability")).to_be_visible()
            page.get_by_role("button", name="Close status and settings").click()
            expect(notice).to_be_hidden()

            service.observation.update(
                state="unavailable", notice_id="version-b", tested_available=True,
                messages=[
                    "Homebrew updated poppler from 26.12.0 to 27.01.0.",
                    "The PDF compatibility check failed on the sample document.",
                ],
            )
            page.reload()
            expect(notice).to_be_visible()
            expect(notice).to_contain_text("Homebrew updated poppler from 26.12.0 to 27.01.0.")
            expect(notice).to_contain_text("Open PDF tool settings to switch to the RAGI-tested tools.")
            notice.get_by_role("button", name="Dismiss").click()
            expect(notice).to_be_hidden()
            expect(page.locator("#status-panel-open")).to_be_focused()
            page.reload()
            page.locator("#status-panel-open").click()
            expect(page.locator("#pdf-tool-messages")).to_contain_text("26.12.0 to 27.01.0")
            page.get_by_role("button", name="Close status and settings").click()
            expect(notice).to_be_hidden()

            service.observation.update(
                state="compatible", notice_id="version-c",
                messages=["Homebrew updated poppler from 27.01.0 to 27.02.0."],
            )
            page.reload()
            expect(notice).to_contain_text("Homebrew updated poppler from 27.01.0 to 27.02.0.")
            expect(notice).to_be_visible()
            assert service.full_checks == 2
            assert errors == []
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()
