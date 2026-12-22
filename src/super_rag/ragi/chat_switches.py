"""Read the library preference once, when a new Chat job is admitted."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, StrictBool


class ChatSwitchSetting(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    enabled: StrictBool


@dataclass(frozen=True, slots=True)
class ChatSwitch:
    name: str
    default: bool

    def path(self, root: Path) -> Path:
        return root / "state" / f"chat-{self.name}.json"

    def read(self, root: Path) -> ChatSwitchSetting:
        return _read(self.path(root), default=self.default)


PASSAGE_SEARCH = ChatSwitch("passage-search", default=False)
ADDITIONAL_REVIEW = ChatSwitch("additional-scientific-review", default=True)


def additional_review_choice(root: Path) -> bool | None:
    """Unreadable is different from a missing setting. Reserve all resources for ordinary review."""
    try:
        return ADDITIONAL_REVIEW.read(root).enabled
    except (ValueError, OSError):
        return None


def _only_setting(fields: list[tuple[str, object]]) -> dict[str, object]:
    if len(fields) != 1:
        raise ValueError("expected one unambiguous Chat switch setting")
    return dict(fields)


def _read(path: Path, *, default: bool) -> ChatSwitchSetting:
    """A missing file is the factory default. Never follow a link or block on a pipe."""
    if path.is_symlink():
        raise ValueError("invalid Chat switch setting")
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | os.O_NONBLOCK)
    except FileNotFoundError:
        return ChatSwitchSetting(enabled=default)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > 4096:
            raise ValueError("invalid Chat switch setting")
        data = os.read(fd, 4097)
        if len(data) != info.st_size:
            raise ValueError("incomplete Chat switch setting")
    finally:
        os.close(fd)
    try:
        return ChatSwitchSetting.model_validate(
            json.loads(data, object_pairs_hook=_only_setting)
        )
    except RecursionError as exc:
        raise ValueError("invalid Chat switch setting") from exc
