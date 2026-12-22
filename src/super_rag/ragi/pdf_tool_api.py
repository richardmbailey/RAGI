"""Browser controls for checking and selecting RAGI's local PDF tools."""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException
from pydantic import StrictBool, TypeAdapter

from super_rag.ingestion.components import ComponentAdmissionError
from super_rag.ingestion.preparation import PdfExtractor, check_marker_installation
from super_rag.ragi.knowledge_body import _atomic_replace_file
from super_rag.ragi.uploads import UploadManager

INGESTION_SETTINGS_PATH = "/api/v1/ingestion-settings"
PDF_TOOLS_PATH = "/api/v1/pdf-tools"
PDF_TOOL_SETTINGS_PATHS = frozenset({INGESTION_SETTINGS_PATH, PDF_TOOLS_PATH, f"{PDF_TOOLS_PATH}/check"})


def install_pdf_tool_routes(app: FastAPI, *, root: Path) -> None:
    from super_rag.ingestion.pdf_tool_compatibility import PdfToolCompatibility

    compatibility = PdfToolCompatibility(root)

    @app.get(PDF_TOOLS_PATH)
    def pdf_tool_status() -> dict[str, object]:
        return compatibility.status()

    @app.post(f"{PDF_TOOLS_PATH}/check")
    def check_pdf_tools() -> dict[str, object]:
        return compatibility.check(full=True)

    @app.put(PDF_TOOLS_PATH)
    def select_pdf_tools(
        use_tested: Annotated[StrictBool, Body(embed=True)],
    ) -> dict[str, object]:
        try:
            return compatibility.select_tested(enabled=use_tested)
        except ComponentAdmissionError as exc:
            code = "tested_pdf_tools_unavailable" if use_tested else "installed_pdf_tools_unavailable"
            raise HTTPException(status_code=409, detail=code) from exc


def install_extractor_routes(app: FastAPI, *, root: Path, manager: UploadManager) -> None:
    preference = root / "state" / "pdf-extractor.json"
    extractor_type: TypeAdapter[PdfExtractor] = TypeAdapter(PdfExtractor)
    write_lock = Lock()
    preference_warning = None
    try:
        if preference.is_symlink():
            raise ValueError("PDF extractor preference must be a regular file")
        manager.default_extractor = extractor_type.validate_json(preference.read_bytes())
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        preference_warning = "RAGI could not read the saved import method. The launcher default is selected."

    def marker_available() -> bool:
        try:
            check_marker_installation(manager.marker_policy)
        except (KeyError, OSError, TypeError, ValueError):
            return False
        return True

    @app.get(INGESTION_SETTINGS_PATH)
    def settings() -> dict[str, object]:
        return {
            "default_extractor": manager.default_extractor,
            "marker_available": marker_available(),
            "preference_warning": preference_warning,
            "extractors": [
                {"id": "original", "label": "Text and scan reader"},
                {"id": "marker", "label": "Marker (local OCR)"},
            ],
        }

    @app.put(INGESTION_SETTINGS_PATH)
    def select(default_extractor: Annotated[PdfExtractor, Body(embed=True)]) -> dict[str, object]:
        nonlocal preference_warning
        if default_extractor == "marker" and not marker_available():
            raise HTTPException(409, detail="marker_installation_unavailable")
        with write_lock:
            _atomic_replace_file(preference, extractor_type.dump_json(default_extractor), mode=0o600)
            manager.default_extractor = default_extractor
            preference_warning = None
            return settings()
