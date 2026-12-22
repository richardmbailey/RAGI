"""The document versions a Chat message can use, independent of its entry point."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from super_rag.library.store import DocumentLibraryStore
from super_rag.ragi.contracts import (
    BODY_INSTANCE_ID_PATTERN,
    SHA256_PATTERN,
    ChatProjectScope,
    ChatSelection,
    ProjectId,
    SavedProjectVersion,
)
from super_rag.ragi.knowledge_body import KnowledgeBodyStore
from super_rag.retrieval.contracts import canonical_digest


class SelectionChangedError(RuntimeError):
    """The document selection displayed to the user is no longer available."""


class WorkingGeneration(BaseModel):
    """Reference an immutable corpus generation. Do not save another copy of private PDFs."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    project_id: ProjectId
    working_instance_id: str = Field(pattern=BODY_INSTANCE_ID_PATTERN)
    active_epoch: int = Field(ge=1)
    generation_id: str
    snapshot_digest: str = Field(pattern=SHA256_PATTERN)
    corpus_root: str = Field(pattern=SHA256_PATTERN)
    sources_root: str = Field(pattern=SHA256_PATTERN)

    @classmethod
    def capture(
        cls,
        bodies: KnowledgeBodyStore,
        store: DocumentLibraryStore,
        *,
        project_id: str,
        expected_pointer: str | None,
        paused: bool,
    ) -> WorkingGeneration:
        pointer = bodies.read_active_pointer()
        if paused:
            raise SelectionChangedError("active_topic_paused")
        if (
            pointer is None
            or pointer.body_id != project_id
            or (expected_pointer is not None and expected_pointer != pointer.pointer_digest)
        ):
            raise SelectionChangedError("active_topic_changed")
        metadata = store.active_generation_metadata()
        if not metadata or bodies.read_active_pointer() != pointer:
            raise SelectionChangedError("working_generation_unavailable")
        return cls(
            project_id=project_id,
            working_instance_id=pointer.working_instance_id,
            active_epoch=pointer.active_epoch,
            generation_id=metadata.generation.generation_id,
            snapshot_digest=metadata.snapshot_digest,
            corpus_root=pointer.component_roots.corpus,
            sources_root=pointer.component_roots.sources,
        )

    def verify(
        self, bodies: KnowledgeBodyStore, store: DocumentLibraryStore, *, paused: bool
    ) -> None:
        if self != self.capture(
            bodies, store, project_id=self.project_id, expected_pointer=None, paused=paused
        ):
            raise SelectionChangedError("working_generation_changed")

    def as_project(self, base: SavedProjectVersion) -> SavedProjectVersion:
        # Exclude the working version from the saved catalogue so a reader cannot
        # resolve an unsaved edit as a saved source.
        digest = canonical_digest({"working_generation": self.model_dump(mode="json")})
        return SavedProjectVersion(
            project_id=self.project_id,
            version_id="knowledge-body-version:" + digest[-32:],
            title=base.title[:180] + " (unsaved edits)",
            manifest_digest=digest,
            corpus_generation_id=self.generation_id,
        )

    def matches_saved(self, bodies: KnowledgeBodyStore, base: SavedProjectVersion) -> bool:
        pointer = bodies.read_active_pointer()
        if (
            pointer is None
            or base.project_id != self.project_id
            or base.version_id != pointer.base_saved_body_version_id
            or base.manifest_digest != pointer.base_manifest_digest
            or base.corpus_generation_id != self.generation_id
        ):
            return False
        manifest = bodies.read_verified_package_metadata(
            bodies._package_path(base.project_id, base.version_id)
        )
        return (
            manifest.body_id == base.project_id
            and manifest.version_id == base.version_id
            and manifest.digest == base.manifest_digest
            and manifest.corpus_generation_id == self.generation_id
            and manifest.component_roots.sources == self.sources_root
            and manifest.component_roots.corpus == self.corpus_root
        )


class ChatSourceBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    message_id: str
    request_identity: str = Field(pattern=SHA256_PATTERN)
    scope: ChatProjectScope
    working: WorkingGeneration | None = None
    single_chat: bool = False
    direct_policy_digest: str | None = Field(
        default=None, pattern=SHA256_PATTERN, exclude_if=lambda value: value is None,
    )

    @property
    def execution_scope(self) -> ChatProjectScope:
        if not self.single_chat:
            return self.scope
        return self.scope.model_copy(
            update={
                "projects": tuple(
                    sorted(self.scope.projects, key=lambda project: project.project_id)
                ),
            }
        )

    def verify_saved(self, bodies: KnowledgeBodyStore, cited: set[SavedProjectVersion]) -> None:
        """Recheck release authority, including when recovering a checked result."""
        if not cited.issubset(self.scope.projects):
            raise SelectionChangedError("citation_outside_topic_scope")
        for project in cited:
            if self.working and self.working.project_id == project.project_id:
                if self.working.as_project(project).manifest_digest == project.manifest_digest:
                    continue
            try:
                path = bodies._package_path(project.project_id, project.version_id)
                if path.resolve(strict=True) != path:
                    raise SelectionChangedError("saved_topic_changed")
                lineage = bodies.package_storage_lineage_metadata(path)
                if any(base.resolve(strict=True) != base for base, _ in lineage):
                    raise SelectionChangedError("saved_topic_changed")
                manifest = lineage[0][1]
            except (ValueError, RuntimeError, OSError) as exc:
                raise SelectionChangedError("saved_topic_unavailable") from exc
            if (
                manifest.digest != project.manifest_digest
                or manifest.body_id != project.project_id
                or manifest.version_id != project.version_id
                or manifest.corpus_generation_id != project.corpus_generation_id
            ):
                raise SelectionChangedError("saved_topic_changed")

    @property
    def identity(self) -> str:
        return canonical_digest(
            {
                "projects": [
                    p.model_dump(mode="json")
                    for p in sorted(self.scope.projects, key=lambda p: p.project_id)
                ]
            }
        )


def request_identity(selection: ChatSelection | None, working_topic_id: str | None) -> str:
    return (
        selection.identity
        if selection
        else canonical_digest({"working_topic_id": working_topic_id})
    )


def bind_sources(
    *,
    message_id: str,
    scope: ChatProjectScope,
    selection: ChatSelection | None,
    working_topic_id: str | None,
    bodies: KnowledgeBodyStore,
    store: DocumentLibraryStore,
    paused: bool,
) -> ChatSourceBinding:
    if selection is not None:
        expected = {item.project_id: item.version_id for item in selection.topics}
        if expected != {item.project_id: item.version_id for item in scope.projects}:
            raise SelectionChangedError("saved_topic_changed")
    choice = selection.working if selection else None
    active_id = choice.project_id if choice else working_topic_id
    working = None
    if active_id is not None:
        working = WorkingGeneration.capture(
            bodies,
            store,
            project_id=active_id,
            expected_pointer=choice.working_pointer_digest if choice else None,
            paused=paused,
        )
        scope = scope.model_copy(
            update={
                "projects": tuple(
                    working.as_project(project)
                    if project.project_id == active_id
                    and not working.matches_saved(bodies, project)
                    else project
                    for project in scope.projects
                )
            }
        )
    return ChatSourceBinding(
        message_id=message_id,
        scope=scope,
        working=working,
        request_identity=request_identity(selection, working_topic_id),
    )
