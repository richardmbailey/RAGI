"""Disposable, label-free graph previews for saved topic cards."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.library.store import DocumentLibraryStore
from super_rag.ragi.contracts import SavedProjectVersion, WikiGraphView
from super_rag.ragi.knowledge_body import (
    BODY_ID_PATTERN,
    BODY_VERSION_ID_PATTERN,
    SHA256_PATTERN,
    KnowledgeBodyStore,
)
from super_rag.ragi.knowledge_body_lifecycle import SavedKnowledgeBodyView
from super_rag.ragi.saved_project_search import _SavedFiles
from super_rag.ragi.topic_library import TopicPreviewState, TopicPreviewView
from super_rag.retrieval.contracts import canonical_digest, canonical_json_bytes
from super_rag.wiki.contracts import WikiGenerationManifest
from super_rag.wiki.store import WikiStore

_LOGGER = logging.getLogger(__name__)
_MAX_WIKI_FILE_BYTES = 32 * 1024 * 1024
_PreviewNodeType = Literal["entry", "revision", "claim", "source_leaf"]
_NODE_TYPES = ("entry", "revision", "claim", "source_leaf")
_PALETTE = {
    "entry": "#6366f1",
    "revision": "#14b8a6",
    "claim": "#f59e0b",
    "source_leaf": "#f43f5e",
}


class _ClosedModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PreviewShapeNode(_ClosedModel):
    key: str = Field(pattern=r"^n[0-9]{4}$")
    node_type: _PreviewNodeType


class PreviewShapeEdge(_ClosedModel):
    source_key: str = Field(pattern=r"^n[0-9]{4}$")
    target_key: str = Field(pattern=r"^n[0-9]{4}$")


class SanitizedGraphShape(_ClosedModel):
    schema_version: Literal["ragi-sanitized-graph-shape.v1"] = (
        "ragi-sanitized-graph-shape.v1"
    )
    graph_digest: str = Field(pattern=SHA256_PATTERN)
    nodes: tuple[PreviewShapeNode, ...] = Field(max_length=2_000)
    edges: tuple[PreviewShapeEdge, ...] = Field(max_length=6_000)
    width: int = Field(default=320, ge=160, le=640)
    height: int = Field(default=180, ge=100, le=480)

    @model_validator(mode="after")
    def _is_closed(self) -> SanitizedGraphShape:
        keys = [node.key for node in self.nodes]
        if len(keys) != len(set(keys)):
            raise ValueError("preview shape contains duplicate anonymous nodes")
        known = set(keys)
        if any(
            edge.source_key not in known or edge.target_key not in known
            for edge in self.edges
        ):
            raise ValueError("preview shape edge references an unknown anonymous node")
        payload = self.model_dump(mode="json", exclude={"graph_digest"})
        if canonical_digest(payload) != self.graph_digest:
            raise ValueError("preview shape digest is invalid")
        return self


class RenderedGraphPreview(_ClosedModel):
    content_type: Literal["image/svg+xml"] = "image/svg+xml"
    content: bytes = Field(max_length=500_000)


class GraphPreviewRenderer(Protocol):
    renderer_id: str
    visual_policy_digest: str

    def render(self, shape: SanitizedGraphShape) -> RenderedGraphPreview: ...


class RingSvgGraphPreviewRenderer:
    renderer_id = "ragi-ring-svg-preview.v1"
    visual_policy_digest = canonical_digest(
        {
            "layout": "four-concentric-rings",
            "palette": _PALETTE,
            "labels": False,
            "node_shape": "circle",
        }
    )

    def render(self, shape: SanitizedGraphShape) -> RenderedGraphPreview:
        width = shape.width
        height = shape.height
        centre_x = width / 2
        centre_y = height / 2
        ring_step = min(width, height) * 0.105
        positions: dict[str, tuple[float, float]] = {}
        by_type = {
            node_type: [node for node in shape.nodes if node.node_type == node_type]
            for node_type in _NODE_TYPES
        }
        for ring_index, node_type in enumerate(_NODE_TYPES, start=1):
            nodes = by_type[node_type]
            radius = ring_step * ring_index
            for index, node in enumerate(nodes):
                angle = -math.pi / 2 + (2 * math.pi * index / max(1, len(nodes)))
                positions[node.key] = (
                    centre_x + radius * math.cos(angle),
                    centre_y + radius * math.sin(angle),
                )

        lines = []
        for edge in shape.edges:
            source = positions[edge.source_key]
            target = positions[edge.target_key]
            lines.append(
                f'<line x1="{source[0]:.2f}" y1="{source[1]:.2f}" '
                f'x2="{target[0]:.2f}" y2="{target[1]:.2f}" />'
            )
        circles = []
        for node in shape.nodes:
            x, y = positions[node.key]
            circles.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" '
                f'fill="{_PALETTE[node.node_type]}" />'
            )
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" '
            'aria-label="Graph structure preview">'
            '<rect width="100%" height="100%" rx="12" fill="#f8fafc" />'
            '<g stroke="#94a3b8" stroke-width="1" stroke-opacity="0.45">'
            + "".join(lines)
            + "</g><g>"
            + "".join(circles)
            + "</g></svg>"
        )
        return RenderedGraphPreview(content=svg.encode("utf-8"))


class TopicPreviewManifest(_ClosedModel):
    schema_version: Literal["ragi-topic-preview-manifest.v1"] = (
        "ragi-topic-preview-manifest.v1"
    )
    body_id: str = Field(pattern=BODY_ID_PATTERN)
    version_id: str = Field(pattern=BODY_VERSION_ID_PATTERN)
    saved_manifest_digest: str = Field(pattern=SHA256_PATTERN)
    wiki_generation_id: str | None = Field(default=None, max_length=300)
    graph_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    renderer_id: str = Field(min_length=1, max_length=100)
    visual_policy_digest: str = Field(pattern=SHA256_PATTERN)
    state: TopicPreviewState
    reason_code: str = Field(min_length=1, max_length=200)
    artifact_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    manifest_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _is_authenticated(self) -> TopicPreviewManifest:
        if (self.state == TopicPreviewState.ready) != (self.artifact_digest is not None):
            raise ValueError("ready preview state and artifact digest must be paired")
        payload = self.model_dump(mode="json", exclude={"manifest_digest"})
        if canonical_digest(payload) != self.manifest_digest:
            raise ValueError("topic preview manifest digest is invalid")
        return self


def sanitize_wiki_graph(
    graph: WikiGraphView,
    *,
    width: int = 320,
    height: int = 180,
) -> SanitizedGraphShape:
    return _sanitize_graph(
        ((node.node_id, node.node_type) for node in graph.nodes),
        ((edge.source_id, edge.target_id) for edge in graph.edges),
        width=width,
        height=height,
    )


def _sanitize_graph(
    graph_nodes: Iterable[tuple[str, _PreviewNodeType]],
    graph_edges: Iterable[tuple[str, str]],
    *,
    width: int = 320,
    height: int = 180,
) -> SanitizedGraphShape:
    selected_nodes = sorted(graph_nodes)[:2_000]
    anonymous = {node_id: f"n{index:04d}" for index, (node_id, _) in enumerate(selected_nodes)}
    nodes = tuple(
        PreviewShapeNode(key=anonymous[node_id], node_type=node_type)
        for node_id, node_type in selected_nodes
    )
    edges = tuple(
        PreviewShapeEdge(source_key=anonymous[source], target_key=anonymous[target])
        for source, target in sorted(
            (source, target)
            for source, target in graph_edges
            if source in anonymous and target in anonymous
        )[:6_000]
    )
    payload = {
        "schema_version": "ragi-sanitized-graph-shape.v1",
        "nodes": [node.model_dump(mode="json") for node in nodes],
        "edges": [edge.model_dump(mode="json") for edge in edges],
        "width": width,
        "height": height,
    }
    return SanitizedGraphShape.model_validate(
        {**payload, "graph_digest": canonical_digest(payload)}
    )


class TopicPreviewStore:
    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().absolute()

    def _directory(self, saved: SavedKnowledgeBodyView) -> Path:
        return (
            self.root
            / saved.body_id.replace(":", "_")
            / saved.version_id.replace(":", "_")
        )

    def write(
        self,
        saved: SavedKnowledgeBodyView,
        *,
        renderer: GraphPreviewRenderer,
        state: TopicPreviewState,
        reason_code: str,
        graph_digest: str | None,
        artifact: RenderedGraphPreview | None,
    ) -> TopicPreviewManifest:
        directory = self._directory(saved)
        directory.mkdir(parents=True, exist_ok=True)
        artifact_digest = (
            f"sha256:{hashlib.sha256(artifact.content).hexdigest()}"
            if artifact is not None
            else None
        )
        payload = {
            "schema_version": "ragi-topic-preview-manifest.v1",
            "body_id": saved.body_id,
            "version_id": saved.version_id,
            "saved_manifest_digest": saved.manifest_digest,
            "wiki_generation_id": saved.wiki_generation_id,
            "graph_digest": graph_digest,
            "renderer_id": renderer.renderer_id,
            "visual_policy_digest": renderer.visual_policy_digest,
            "state": state.value,
            "reason_code": reason_code,
            "artifact_digest": artifact_digest,
        }
        manifest = TopicPreviewManifest.model_validate(
            {**payload, "manifest_digest": canonical_digest(payload)}
        )
        if artifact is not None:
            self._replace(directory / "preview.svg", artifact.content)
        self._replace(directory / "preview.json", canonical_json_bytes(manifest))
        return manifest

    def view_for(
        self,
        saved: SavedKnowledgeBodyView,
        *,
        renderer: GraphPreviewRenderer,
    ) -> TopicPreviewView:
        directory = self._directory(saved)
        try:
            manifest = TopicPreviewManifest.model_validate_json(
                (directory / "preview.json").read_bytes()
            )
            if (
                manifest.body_id != saved.body_id
                or manifest.version_id != saved.version_id
                or manifest.saved_manifest_digest != saved.manifest_digest
                or manifest.wiki_generation_id != saved.wiki_generation_id
                or manifest.renderer_id != renderer.renderer_id
                or manifest.visual_policy_digest != renderer.visual_policy_digest
            ):
                return TopicPreviewView(
                    state=TopicPreviewState.stale,
                    reason_code="preview_binding_stale",
                )
            if manifest.state != TopicPreviewState.ready:
                return TopicPreviewView(
                    state=manifest.state,
                    reason_code=manifest.reason_code,
                )
            artifact = (directory / "preview.svg").read_bytes()
            if f"sha256:{hashlib.sha256(artifact).hexdigest()}" != manifest.artifact_digest:
                raise ValueError("preview artifact digest is invalid")
            return TopicPreviewView(
                state=TopicPreviewState.ready,
                reason_code=manifest.reason_code,
                artifact_digest=manifest.artifact_digest,
                resource_path=f"/api/v1/topics/{saved.body_id}/{saved.version_id}/preview",
                content_type="image/svg+xml",
            )
        except FileNotFoundError:
            return TopicPreviewView()
        except (OSError, ValueError):
            return TopicPreviewView(
                state=TopicPreviewState.failed,
                reason_code="preview_invalid",
            )

    def read_ready_artifact(
        self,
        saved: SavedKnowledgeBodyView,
        *,
        renderer: GraphPreviewRenderer,
    ) -> bytes:
        view = self.view_for(saved, renderer=renderer)
        if view.state != TopicPreviewState.ready:
            raise ValueError("topic preview is not ready")
        artifact = (self._directory(saved) / "preview.svg").read_bytes()
        digest = f"sha256:{hashlib.sha256(artifact).hexdigest()}"
        if digest != view.artifact_digest:
            raise ValueError("topic preview changed after validation")
        return artifact

    @staticmethod
    def _replace(path: Path, content: bytes) -> None:
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_bytes(content)
        os.replace(temporary, path)


class SavedTopicPreviewProjector:
    def __init__(
        self,
        bodies: KnowledgeBodyStore,
        store: TopicPreviewStore,
        renderer: GraphPreviewRenderer,
    ) -> None:
        self.bodies = bodies
        self.store = store
        self.renderer = renderer

    def project(self, saved: SavedKnowledgeBodyView) -> None:
        if saved.wiki_generation_id is None or saved.wiki_entry_count == 0:
            self.store.write(
                saved,
                renderer=self.renderer,
                state=TopicPreviewState.unavailable,
                reason_code="saved_topic_has_no_wiki_graph",
                graph_digest=None,
                artifact=None,
            )
            return
        reason = "preview_saved_graph_unavailable"
        try:
            project = SavedProjectVersion(
                project_id=saved.body_id,
                title=saved.display_name,
                version_id=saved.version_id,
                manifest_digest=saved.manifest_digest,
                corpus_generation_id=saved.corpus_generation_id,
            )
            files = _SavedFiles(self.bodies, project, lambda: None)
            generation_id = saved.wiki_generation_id
            if files.manifest.wiki_generation_id != generation_id:
                raise ValueError("saved topic preview names another Wiki generation")
            # The saved graph artifact already contains topology without question or claim text.
            wiki = WikiStore(DocumentLibraryStore(files.body).wiki_root)
            generation_path = wiki._generation_path(generation_id).relative_to(files.body)
            manifest = WikiGenerationManifest.model_validate_json(files.read_bytes(
                (generation_path / "manifest.json").as_posix(), maximum=_MAX_WIKI_FILE_BYTES,
            ))
            if manifest.generation_id != generation_id:
                raise ValueError("saved Wiki manifest names another generation")
            graph = files.read_bytes(
                (generation_path / "graph.json").as_posix(), maximum=_MAX_WIKI_FILE_BYTES,
            )
            if f"sha256:{hashlib.sha256(graph).hexdigest()}" != manifest.file_digests.get("graph.json"):
                raise ValueError("saved Wiki graph digest differs from its generation")
            files.require_read_files_unchanged()
            topology = json.loads(graph)
            shape = _sanitize_graph(
                ((node["id"], node["type"]) for node in topology["nodes"]),
                ((edge["source"], edge["target"]) for edge in topology["edges"]),
            )
            reason = "preview_render_failed"
            artifact = self.renderer.render(shape)
        except Exception as error:
            _LOGGER.warning(
                "Topic preview failed for %s (%s, %s)",
                saved.version_id,
                reason,
                type(error).__name__,
            )
            self.store.write(
                saved,
                renderer=self.renderer,
                state=TopicPreviewState.failed,
                reason_code=reason,
                graph_digest=None,
                artifact=None,
            )
            return
        self.store.write(
            saved,
            renderer=self.renderer,
            state=TopicPreviewState.ready,
            reason_code="preview_ready",
            graph_digest=shape.graph_digest,
            artifact=artifact,
        )

    def recover(self, saved_versions: tuple[SavedKnowledgeBodyView, ...]) -> None:
        # Only the latest saved version of each topic appears on the Topics page.
        latest = {
            saved.body_id: saved
            for saved in sorted(saved_versions, key=lambda item: (item.created_at, item.version_id))
        }
        for saved in latest.values():
            if not saved.wiki_generation_id or not saved.wiki_entry_count:
                continue
            preview = self.store.view_for(saved, renderer=self.renderer)
            if preview.state == TopicPreviewState.ready:
                continue
            try:
                self.project(saved)
            except OSError as error:
                _LOGGER.warning(
                    "Topic preview cache could not be written for %s (%s)",
                    saved.version_id,
                    type(error).__name__,
                )


class ConfiguredTopicPreviewProvider:
    def __init__(self, store: TopicPreviewStore, renderer: GraphPreviewRenderer) -> None:
        self.store = store
        self.renderer = renderer

    def view_for(self, saved: SavedKnowledgeBodyView) -> TopicPreviewView:
        return self.store.view_for(saved, renderer=self.renderer)


__all__ = [
    "ConfiguredTopicPreviewProvider",
    "GraphPreviewRenderer",
    "PreviewShapeEdge",
    "PreviewShapeNode",
    "RenderedGraphPreview",
    "RingSvgGraphPreviewRenderer",
    "SanitizedGraphShape",
    "SavedTopicPreviewProjector",
    "TopicPreviewManifest",
    "TopicPreviewStore",
    "sanitize_wiki_graph",
]
