"""Read-only topic-library projections over authenticated saved bodies."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from enum import StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from super_rag.ragi.knowledge_body import (
    BODY_ID_PATTERN,
    BODY_VERSION_ID_PATTERN,
    NO_TOPIC_WORKSPACE_ID,
    SHA256_PATTERN,
    ActiveKnowledgeBodyPointer,
)
from super_rag.ragi.knowledge_body_lifecycle import SavedKnowledgeBodyView


class _ClosedModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TopicPreviewState(StrEnum):
    unavailable = "unavailable"
    ready = "ready"
    stale = "stale"
    failed = "failed"


class TopicPreviewView(_ClosedModel):
    state: TopicPreviewState = TopicPreviewState.unavailable
    reason_code: str = Field(default="preview_not_generated", min_length=1, max_length=200)
    artifact_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    resource_path: str | None = Field(default=None, pattern=r"^/api/v1/topics/")
    content_type: Literal["image/svg+xml"] | None = None


class TopicCountsView(_ClosedModel):
    document_count: int = Field(ge=0)
    wiki_entry_count: int = Field(ge=0)
    byte_size: int = Field(ge=0)


class TopicCardView(_ClosedModel):
    guidance_damaged: bool = Field(default=False, exclude_if=lambda v: not v)
    guidance_revision: int | None = Field(default=None, exclude_if=lambda v: v is None)
    guidance_active: bool = Field(default=False, exclude_if=lambda v: not v)
    guidance_available: bool = Field(default=False, exclude_if=lambda v: not v)
    schema_version: str = Field(default="ragi-topic-card.v1", pattern=r"^ragi-topic-card\.v1$")
    body_id: str = Field(pattern=BODY_ID_PATTERN)
    selected_version_id: str = Field(pattern=BODY_VERSION_ID_PATTERN)
    title: str = Field(min_length=1, max_length=200)
    title_source: str = Field(min_length=1, max_length=100)
    saved_at: str = Field(min_length=1, max_length=100)
    counts: TopicCountsView
    current_counts: TopicCountsView | None = None
    is_active: bool
    is_modified: bool
    working_pointer_digest: str | None = Field(default=None, exclude_if=lambda value: value is None)
    active_version_id: str | None = Field(default=None, pattern=BODY_VERSION_ID_PATTERN)
    saved_version_count: int = Field(ge=1)
    preview: TopicPreviewView = TopicPreviewView()
    saved_search_missing: bool = Field(default=False, exclude_if=lambda value: not value)
    saved_search_preparation: str | None = Field(default=None, exclude_if=lambda value: value is None)
    saved_search_components: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)


class UnsavedTopicWorkView(_ClosedModel):
    schema_version: Literal["ragi-unsaved-topic-work.v1"] = "ragi-unsaved-topic-work.v1"
    body_id: str = Field(pattern=BODY_ID_PATTERN)
    title: Literal["Unsaved work"] = "Unsaved work"
    counts: TopicCountsView
    is_active: Literal[True] = True
    is_modified: Literal[True] = True
    preview: TopicPreviewView = TopicPreviewView(
        state=TopicPreviewState.unavailable,
        reason_code="unsaved_work_has_no_saved_preview",
    )


class TopicLibraryView(_ClosedModel):
    schema_version: str = Field(
        default="ragi-topic-library.v1",
        pattern=r"^ragi-topic-library\.v1$",
    )
    unsaved_work: UnsavedTopicWorkView | None = None
    cards: tuple[TopicCardView, ...] = ()
    single_chat_enabled: bool = Field(default=False, exclude_if=lambda value: not value)
    full_text_chat: bool = Field(default=False, exclude_if=lambda value: not value)
    project_selection_enabled: bool = Field(default=False, exclude_if=lambda value: not value)
    selected_wiki_enabled: bool = Field(default=False, exclude_if=lambda value: not value)
    active_topic_paused: bool = Field(default=False, exclude_if=lambda value: not value)
    editing_closed: bool = Field(default=False, exclude_if=lambda value: not value)


class TopicTitleSource(Protocol):
    source_id: str

    def title_for(self, saved: SavedKnowledgeBodyView) -> str: ...


class TopicPreviewProvider(Protocol):
    def view_for(self, saved: SavedKnowledgeBodyView) -> TopicPreviewView: ...


class ManifestTopicTitleSource:
    source_id = "authenticated_manifest_display_name.v1"

    def title_for(self, saved: SavedKnowledgeBodyView) -> str:
        return saved.display_name


class TopicProjectionError(ValueError):
    """The complete saved-body set cannot be represented safely as topic cards."""


class TopicCardProjector:
    """Project complete saved versions without acquiring lifecycle authority."""

    def __init__(
        self,
        title_source: TopicTitleSource | None = None,
        preview_provider: TopicPreviewProvider | None = None,
    ) -> None:
        self._title_source = title_source or ManifestTopicTitleSource()
        self._preview_provider = preview_provider

    def project(
        self,
        saved_versions: tuple[SavedKnowledgeBodyView, ...],
        *,
        active_pointer: ActiveKnowledgeBodyPointer | None,
        modified: bool | None,
        active_counts: TopicCountsView | None = None,
        saved_search_missing: Callable[[SavedKnowledgeBodyView], bool] | None = None,
    ) -> TopicLibraryView:
        grouped: dict[str, list[SavedKnowledgeBodyView]] = defaultdict(list)
        for saved in saved_versions:
            grouped[saved.body_id].append(saved)

        cards: list[TopicCardView] = []
        titles: dict[str, str] = {}
        for body_id, versions in grouped.items():
            manifest_names = {item.display_name for item in versions}
            if len(manifest_names) != 1:
                raise TopicProjectionError(
                    f"saved topic {body_id} has conflicting immutable display names"
                )
            selected = max(versions, key=lambda item: (item.created_at, item.version_id))
            title = self._title_source.title_for(selected).strip()
            if not title:
                raise TopicProjectionError(f"saved topic {body_id} has no display title")
            title_key = title.casefold()
            conflicting_body = titles.get(title_key)
            if conflicting_body is not None and conflicting_body != body_id:
                raise TopicProjectionError(
                    f"saved topics {conflicting_body} and {body_id} use the same display title"
                )
            titles[title_key] = body_id
            is_active = active_pointer is not None and active_pointer.body_id == body_id
            active_version_id = (
                active_pointer.base_saved_body_version_id
                if active_pointer is not None and is_active
                else None
            )
            cards.append(
                TopicCardView(
                    body_id=body_id,
                    selected_version_id=selected.version_id,
                    title=title,
                    title_source=self._title_source.source_id,
                    saved_at=selected.created_at,
                    counts=TopicCountsView(
                        document_count=selected.document_count,
                        wiki_entry_count=selected.wiki_entry_count,
                        byte_size=selected.byte_size,
                    ),
                    current_counts=active_counts if is_active else None,
                    is_active=is_active,
                    is_modified=bool(modified) if is_active else False,
                    working_pointer_digest=(
                        active_pointer.pointer_digest if active_pointer is not None and is_active else None
                    ),
                    active_version_id=active_version_id,
                    saved_version_count=len(versions),
                    saved_search_missing=saved_search_missing(selected) if saved_search_missing else False,
                    preview=(
                        self._preview_provider.view_for(selected)
                        if self._preview_provider is not None
                        else TopicPreviewView()
                    ),
                )
            )

        cards.sort(key=lambda card: (card.title.casefold(), card.body_id))
        editing_closed = active_pointer is not None and active_pointer.body_id == NO_TOPIC_WORKSPACE_ID
        unsaved_work = None
        if active_pointer is not None and active_pointer.base_saved_body_version_id is None and not editing_closed:
            unsaved_work = UnsavedTopicWorkView(
                body_id=active_pointer.body_id,
                counts=active_counts or TopicCountsView(
                    document_count=0,
                    wiki_entry_count=0,
                    byte_size=0,
                ),
            )
        return TopicLibraryView(unsaved_work=unsaved_work, cards=tuple(cards), editing_closed=editing_closed)


__all__ = [
    "ManifestTopicTitleSource",
    "TopicCardProjector",
    "TopicCardView",
    "TopicCountsView",
    "TopicLibraryView",
    "TopicPreviewProvider",
    "TopicPreviewState",
    "TopicPreviewView",
    "TopicProjectionError",
    "TopicTitleSource",
    "UnsavedTopicWorkView",
]
