"""Library-wide defaults for the Chat composer and external clients."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, StrictBool, model_validator

from super_rag.locking import operating_system_advisory_lock
from super_rag.ragi.chat_switches import (
    ADDITIONAL_REVIEW,
    PASSAGE_SEARCH,
    ChatSwitch,
    ChatSwitchSetting,
)
from super_rag.ragi.chat_time_budgets import (
    ChatTimeBudgetOverrides,
    load_chat_time_budgets,
)
from super_rag.ragi.knowledge_body import _atomic_replace_file
from super_rag.retrieval.answer_detail import AnswerDetailPreference
from super_rag.runtime.profiles import ChatEffort, EffortMode

CHAT_PREFERENCES_PATH = "/api/v1/chat/preferences"
CHAT_TIME_BUDGETS_PATH = "/api/v1/chat/time-budgets"
CHAT_PASSAGE_SEARCH_PATH = f"/api/v1/chat/{PASSAGE_SEARCH.name}"
CHAT_ADDITIONAL_REVIEW_PATH = f"/api/v1/chat/{ADDITIONAL_REVIEW.name}"
ChatSwitchAvailability = Literal["ready", "needs_model", "unavailable", "legacy_chat"]


class ChatSwitchUpdate(ChatSwitchSetting):
    expected_enabled: StrictBool


class ChatSwitchView(ChatSwitchSetting):
    availability: ChatSwitchAvailability


class ChatTimeBudgetUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overrides: ChatTimeBudgetOverrides
    expected_overrides: ChatTimeBudgetOverrides | None = None


class ChatTimeBudgetView(BaseModel):
    profile_minutes: float | None
    overrides: ChatTimeBudgetOverrides


class ChatPreferences(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_detail: AnswerDetailPreference = AnswerDetailPreference.standard
    effort: ChatEffort = EffortMode.standard
    configured: bool = False


class ChatPreferenceUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_detail: AnswerDetailPreference | None = None
    effort: ChatEffort | None = None
    initialize_only: StrictBool = False

    @model_validator(mode="after")
    def require_changes(self) -> ChatPreferenceUpdate:
        fields = self.model_fields_set - {"initialize_only"}
        if not fields or any(getattr(self, name) is None for name in fields):
            raise ValueError("Supply an answer detail or effort setting.")
        return self


def install_chat_preference_routes(
    app: FastAPI, *, root: Path, profile_minutes: Callable[[], float | None] = lambda: None,
    passage_availability: Callable[[], ChatSwitchAvailability] = lambda: "needs_model",
    review_availability: Callable[[], ChatSwitchAvailability] = lambda: "legacy_chat",
) -> None:
    path = root / "state" / "chat-preferences.json"

    @app.get(CHAT_PREFERENCES_PATH)
    def chat_preferences() -> ChatPreferences:
        if path.is_symlink():
            raise HTTPException(503, detail="chat_preferences_unavailable")
        try:
            return ChatPreferences.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            return ChatPreferences()
        except (OSError, ValueError) as exc:
            raise HTTPException(503, detail="chat_preferences_unavailable") from exc

    @app.patch(CHAT_PREFERENCES_PATH)
    def update_chat_preferences(update: ChatPreferenceUpdate) -> ChatPreferences:
        with operating_system_advisory_lock(
            path.with_suffix(".lock"), shared=False, blocking=True,
            busy_message="chat preferences are busy",
        ):
            current = chat_preferences()
            if current.configured and update.initialize_only:
                return current
            changes = update.model_dump(exclude_unset=True, exclude={"initialize_only"})
            selected = current.model_copy(update={**changes, "configured": True})
            _atomic_replace_file(path, selected.model_dump_json().encode(), mode=0o600)
            return selected

    def install_switch(
        route: str, switch: ChatSwitch, availability: Callable[[], ChatSwitchAvailability],
    ) -> None:
        code = switch.name.replace("-", "_")

        @app.get(route, name=f"get_{code}")
        def get_setting() -> ChatSwitchView:
            try:
                current = switch.read(root)
            except (OSError, ValueError) as exc:
                raise HTTPException(503, detail=f"{code}_unavailable") from exc
            return ChatSwitchView(enabled=current.enabled, availability=availability())

        @app.patch(route, name=f"update_{code}")
        def update_setting(update: ChatSwitchUpdate) -> ChatSwitchView:
            saved = switch.path(root)
            try:
                with operating_system_advisory_lock(
                    saved.with_suffix(".lock"), shared=False, blocking=True,
                    busy_message="Chat settings are busy",
                ):
                    if switch.read(root).enabled != update.expected_enabled:
                        raise HTTPException(409, detail=f"{code}_changed")
                    selected = ChatSwitchSetting(enabled=update.enabled)
                    _atomic_replace_file(saved, selected.model_dump_json().encode(), mode=0o600)
            except (OSError, ValueError) as exc:
                raise HTTPException(503, detail=f"{code}_unavailable") from exc
            return ChatSwitchView(enabled=selected.enabled, availability=availability())

    install_switch(CHAT_PASSAGE_SEARCH_PATH, PASSAGE_SEARCH, passage_availability)
    install_switch(CHAT_ADDITIONAL_REVIEW_PATH, ADDITIONAL_REVIEW, review_availability)

    @app.get(CHAT_TIME_BUDGETS_PATH)
    def chat_time_budgets() -> ChatTimeBudgetView:
        return ChatTimeBudgetView(profile_minutes=profile_minutes(), overrides=load_chat_time_budgets(root))

    @app.patch(CHAT_TIME_BUDGETS_PATH)
    def update_chat_time_budgets(update: ChatTimeBudgetUpdate) -> ChatTimeBudgetView:
        budget_path = root / "state" / "chat-time-budgets.json"
        with operating_system_advisory_lock(
            budget_path.with_suffix(".lock"), shared=False, blocking=True,
            busy_message="chat time budgets are busy",
        ):
            current = load_chat_time_budgets(root)
            if update.expected_overrides is not None and update.expected_overrides != current:
                raise HTTPException(409, detail="time_budgets_changed")
            _atomic_replace_file(budget_path, update.overrides.model_dump_json().encode(), mode=0o600)
            return ChatTimeBudgetView(profile_minutes=profile_minutes(), overrides=update.overrides)
