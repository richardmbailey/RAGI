"""Browser controls for checking and activating a reasoning model."""

from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Callable
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field, SecretStr, model_validator

from super_rag.library.reader_factory import ReaderAssembly
from super_rag.ragi.reasoning_settings import (
    ReasoningSelection,
    check_compatible_selection,
    check_local_selection,
    installed_models,
    selected_reader,
)
from super_rag.semantic.providers import (
    SemanticProviderTimeoutError,
    SemanticProviderUnavailableError,
)


class ReasoningCheck(ReasoningSelection):
    api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)

    @model_validator(mode="after")
    def validate_input(self) -> ReasoningCheck:
        if self.api_key is not None:
            key = self.api_key.get_secret_value()
            if (
                self.provider != "openai-compatible" or not 1 <= len(key) <= 4096
                or any(not 33 <= ord(character) <= 126 for character in key)
                or any(key == value or (len(key) >= 8 and key in value)
                       for value in (self.endpoint, self.model or "", self.reported_model or ""))
            ):
                raise ValueError("invalid API key or address")
        return self


def install_reasoning_routes(
    app: FastAPI,
    *,
    base: ReaderAssembly,
    state: Callable[[bool], dict[str, object]],
    apply: Callable[[ReasoningSelection, str, SecretStr | None], dict[str, object]],
) -> None:
    checks: dict[str, tuple[ReasoningSelection, str, float, SecretStr | None]] = {}
    check_lock = threading.Lock()
    expiry: threading.Timer | None = None

    def forget(token: str) -> None:
        with check_lock:
            checks.pop(token, None)

    @app.exception_handler(RequestValidationError)
    async def safe_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI normally includes the submitted input in its validation errors.
        if request.url.path.startswith("/api/v1/reasoning-model"):
            return JSONResponse({"code": "reasoning_settings_invalid"}, status_code=422)
        return await request_validation_exception_handler(request, exc)

    @app.get("/api/v1/reasoning-model")
    def get_reasoning() -> dict[str, object]:
        return state(True)

    @app.get("/api/v1/reasoning-model/models")
    def get_models(endpoint: str = "http://127.0.0.1:11434") -> dict[str, object]:
        try:
            return {"models": installed_models(endpoint)}
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        except (SemanticProviderUnavailableError, SemanticProviderTimeoutError) as exc:
            raise HTTPException(503, detail=str(exc)) from exc

    @app.post("/api/v1/reasoning-model/check")
    def check_reasoning(request: ReasoningCheck) -> dict[str, object]:
        nonlocal expiry
        selection = ReasoningSelection.model_validate(request.model_dump())
        if not check_lock.acquire(blocking=False):
            raise HTTPException(409, detail="reasoning_check_in_progress")
        try:
            digest = str(state(False)["profile_digest"])
            if selection.provider == "ollama":
                checked = check_local_selection(selection)
            elif selection.provider == "openai-compatible":
                checked = check_compatible_selection(selection, request.api_key)
            else:
                checked = selection
            reader = selected_reader(base, checked, api_key=request.api_key)
            ready, failure = reader.provider_status(refresh=True)
            if not ready:
                raise HTTPException(409, detail=failure or "reasoning_model_unavailable")
            token = secrets.token_urlsafe(24)
            checks.clear()
            checks[token] = (checked, digest, time.monotonic(), request.api_key)
            if expiry:
                expiry.cancel()
            if request.api_key is not None:
                expiry = threading.Timer(600, forget, args=(token,))
                expiry.daemon = True
                expiry.start()
            return {
                "check_id": token,
                "selection": checked.model_dump(mode="json"),
                "message": (
                    "Compatibility check passed. Answer quality has not been evaluated."
                    if checked.provider != "codex-cli"
                    else "Codex is compatible and signed in. Access to the selected model is checked when you ask a question."
                ),
            }
        except (SemanticProviderUnavailableError, SemanticProviderTimeoutError) as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        except ValueError:
            raise HTTPException(422, detail="reasoning_settings_invalid") from None
        finally:
            check_lock.release()

    @app.put("/api/v1/reasoning-model")
    def apply_reasoning(
        check_id: Annotated[str, Body(embed=True, max_length=100)],
    ) -> dict[str, object]:
        with check_lock:
            checked = checks.get(check_id)
            if checked is None or time.monotonic() - checked[2] > 600:
                checks.pop(check_id, None)
                raise HTTPException(409, detail="reasoning_check_required")
            try:
                result = apply(checked[0], checked[1], checked[3])
            except (SemanticProviderUnavailableError, SemanticProviderTimeoutError) as exc:
                raise HTTPException(409, detail=str(exc)) from exc
            except ValueError:
                raise HTTPException(409, detail="reasoning_settings_invalid") from None
            checks.pop(check_id, None)
            if expiry:
                expiry.cancel()
            return result
