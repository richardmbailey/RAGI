"""Library-wide semantic time allowances used when admitting new Chat questions."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from super_rag.retrieval.answer_detail import AnswerDetailPreference
from super_rag.runtime.profiles import ChatEffort

# Leave time for independent review and corrections after a long first reading.
FULL_TEXT_CHAT_MINUTES = 60


class ChatTimeBudgetSettingsError(RuntimeError):
    """Saved time defaults could not be read safely."""


Minutes = Annotated[int, Field(strict=True, ge=1, le=60)]


class ChatTimeBudgetOverrides(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brief: dict[ChatEffort, Minutes] = Field(default_factory=dict)
    standard: dict[ChatEffort, Minutes] = Field(default_factory=dict)
    expanded: dict[ChatEffort, Minutes] = Field(default_factory=dict)

    def minutes_for(self, detail: AnswerDetailPreference, effort: ChatEffort) -> int | None:
        return getattr(self, detail.value).get(effort)


def load_chat_time_budgets(root: Path) -> ChatTimeBudgetOverrides:
    path = root / "state" / "chat-time-budgets.json"
    if path.is_symlink():
        raise ChatTimeBudgetSettingsError("chat_time_budgets_unavailable")
    try:
        return ChatTimeBudgetOverrides.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return ChatTimeBudgetOverrides()
    except (OSError, ValueError) as exc:
        raise ChatTimeBudgetSettingsError("chat_time_budgets_unavailable") from exc
