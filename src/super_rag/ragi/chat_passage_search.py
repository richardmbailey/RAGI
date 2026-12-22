"""Passage search is a separate preference for the ranked Chat reader."""

from pathlib import Path

from super_rag.ragi.chat_switches import PASSAGE_SEARCH
from super_rag.runtime.profiles import PassageSearchSkip


def setting_file(root: Path) -> Path:
    return PASSAGE_SEARCH.path(root)


def passage_search_choice(
    root: Path, *, semantic: bool, fresh: bool
) -> tuple[bool, PassageSearchSkip | None]:
    try:
        setting = PASSAGE_SEARCH.read(root)
    except (ValueError, OSError):
        return False, "settings_unavailable"
    if not setting.enabled:
        return False, None
    if not fresh:
        return False, "no_fresh_search"
    if not semantic:
        return False, "no_model"
    return True, None
