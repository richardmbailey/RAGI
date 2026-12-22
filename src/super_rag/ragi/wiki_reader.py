"""Authenticated, bounded projections of the active verified-answer wiki."""

from __future__ import annotations

import base64
import json
import logging
import re
from pathlib import Path
from typing import Literal

from super_rag.library.citation_presentation import (
    CitationPresentationSource,
    QuestionAnswerPresentation,
    build_question_answer_presentation,
)
from super_rag.library.citation_projection import ResolvedCitationEntry
from super_rag.library.contracts import QuestionCitationBinding
from super_rag.library.provider import (
    paragraph_evidence_leaves,
    paragraph_evidence_source_lineage,
    reconstruct_retrieval_evidence,
)
from super_rag.library.store import DocumentLibraryStore
from super_rag.ragi.contracts import (
    WIKI_GRAPH_LABEL_LIMIT,
    GraphEdge,
    GraphNode,
    GraphPosition,
    WikiCitationBindingView,
    WikiClaimView,
    WikiEntryPage,
    WikiEntrySummary,
    WikiEntryView,
    WikiGraphView,
)
from super_rag.ragi.wiki_semantic_layout import (
    load_cached_semantic_positions,
    semantic_layout_input_digest,
    semantic_source_positions,
    store_cached_semantic_positions,
)
from super_rag.retrieval.contracts import canonical_digest, canonical_json_bytes
from super_rag.wiki.contracts import WikiRevision
from super_rag.wiki.store import VerifiedWikiGeneration, WikiStore

_REVISION_LABEL_PREFIX = re.compile(
    r"^\s*Revision\s*[-\u2013\u2014\u00b7:]\s*", re.IGNORECASE
)
_LOGGER = logging.getLogger(__name__)


def _question_node_label(title: str) -> str:
    match = _REVISION_LABEL_PREFIX.match(title)
    if match is None:
        return title
    label = title[match.end() :].strip()
    return label or title


def _graph_node_label(text: str) -> str:
    if len(text) <= WIKI_GRAPH_LABEL_LIMIT:
        return text
    return text[:WIKI_GRAPH_LABEL_LIMIT - 1].rstrip() + "…"


class WikiCursorError(ValueError):
    pass


class WikiReader:
    def __init__(
        self,
        library_root: Path,
        *,
        document_store: DocumentLibraryStore | None = None,
    ) -> None:
        expected_root = library_root.expanduser().absolute().resolve()
        if document_store is not None and document_store.root != expected_root:
            raise ValueError("Wiki reader document store belongs to another library")
        self.library = document_store or DocumentLibraryStore(library_root)
        self.library.initialize()
        self.store = WikiStore(self.library.wiki_root)
        self.store.initialize()
        self._semantic_positions_cache: dict[
            tuple[str, str], dict[str, GraphPosition]
        ] = {}

    def graph(
        self,
        *,
        limit: int = 1_000,
        query: str | None = None,
        entry_id: str | None = None,
        include_semantic_positions: bool = False,
    ) -> WikiGraphView:
        if limit < 2 or limit > 10_000:
            raise ValueError("wiki graph limit must be between 2 and 10000")
        verified = self._active_generation()
        generation_id, revisions = verified.manifest.generation_id, verified.entries
        artifact = verified.graph()
        artifact_nodes = {node["id"]: node["type"] for node in artifact["nodes"]}
        artifact_edges = {
            (edge["source"], edge["target"], edge["type"]) for edge in artifact["edges"]
        }
        selected = self._selected_entries(revisions, query=query, entry_id=entry_id)
        included: set[str] = set()
        truncated = False
        for selected_entry_id in selected:
            revision = revisions[selected_entry_id]
            group = {
                selected_entry_id,
                revision.revision_id,
                *(binding.claim_id for binding in revision.claim_bindings),
                *(binding.source_leaf_id for binding in revision.citation_bindings),
            }
            if included and len(included | group) > limit:
                truncated = True
                break
            if not included and len(group) > limit:
                included.update((selected_entry_id, revision.revision_id))
                truncated = True
                break
            included.update(group)
        if len(selected) < len(revisions):
            truncated = truncated or (query is None and entry_id is None)

        ownership: dict[str, set[str]] = {}
        labels: dict[str, str] = {}
        for owner, revision in revisions.items():
            labels[owner] = revision.title
            labels[revision.revision_id] = _question_node_label(revision.title)
            ownership.setdefault(owner, set()).add(owner)
            ownership.setdefault(revision.revision_id, set()).add(owner)
            for claim in revision.claim_bindings:
                labels[claim.claim_id] = claim.claim_text
                ownership.setdefault(claim.claim_id, set()).add(owner)
            for citation in revision.citation_bindings:
                labels[citation.source_leaf_id] = citation.citation_label
                ownership.setdefault(citation.source_leaf_id, set()).add(owner)
        semantic_positions = {}
        if include_semantic_positions:
            try:
                semantic_positions = self._semantic_positions(
                    generation_id,
                    revisions,
                )
            except (OSError, ValueError, MemoryError) as exc:
                _LOGGER.warning("wiki semantic layout is unavailable: %s", exc)
        nodes = tuple(
            GraphNode(
                node_id=node_id,
                node_type=artifact_nodes[node_id],  # type: ignore[arg-type]
                label=_graph_node_label(labels.get(node_id, node_id)),
                entry_ids=tuple(sorted(ownership.get(node_id, ()))),
                semantic_position=semantic_positions.get(node_id),
            )
            for node_id in sorted(included)
        )
        edges = tuple(
            GraphEdge(
                edge_id=(
                    "graph-edge:"
                    + canonical_digest(
                        {"source": source, "target": target, "type": edge_type}
                    ).removeprefix("sha256:")[:40]
                ),
                source_id=source,
                target_id=target,
                edge_type=edge_type,  # type: ignore[arg-type]
            )
            for source, target, edge_type in sorted(artifact_edges)
            if source in included and target in included
        )
        return WikiGraphView(
            generation_id=generation_id,
            nodes=nodes,
            edges=edges,
            truncated=truncated,
        )

    def _semantic_positions(
        self,
        wiki_generation_id: str,
        revisions: dict[str, WikiRevision],
    ) -> dict[str, GraphPosition]:
        corpus_generation_ids = tuple(
            sorted({revision.corpus_generation_id for revision in revisions.values()})
        )
        input_digest = semantic_layout_input_digest(
            self.library.root,
            corpus_generation_ids=corpus_generation_ids,
        )
        cache_key = (wiki_generation_id, input_digest)
        if cache_key in self._semantic_positions_cache:
            return self._semantic_positions_cache[cache_key]
        cache_root = self.library.scratch / "wiki-presentation-cache"
        cached = load_cached_semantic_positions(
            cache_root,
            wiki_generation_id=wiki_generation_id,
            input_digest=input_digest,
        )
        if cached is not None:
            self._semantic_positions_cache = {cache_key: cached}
            return cached

        semantic_leaf_ids_by_node: dict[str, set[str]] = {}
        semantic_generation_by_leaf: dict[str, set[str]] = {}
        semantic_lineage_by_generation: dict[str, dict[str, tuple[str, ...]]] = {}
        for revision in revisions.values():
            generation_id = revision.corpus_generation_id
            projection_entries = self._citation_projection_entries(revision)
            if generation_id not in semantic_lineage_by_generation:
                try:
                    snapshot = self.library.load_snapshot(generation_id)
                    semantic_lineage_by_generation[generation_id] = (
                        paragraph_evidence_source_lineage(
                            snapshot.leaves,
                            self.library.load_paragraph_bundles(snapshot),
                        )
                    )
                except (OSError, ValueError):
                    semantic_lineage_by_generation[generation_id] = {}
            for citation in revision.citation_bindings:
                projected = projection_entries.get(citation.evidence_id)
                if projected is None:
                    continue
                semantic_leaf_ids = semantic_lineage_by_generation[generation_id].get(
                    projected.source_leaf_id,
                    (projected.source_leaf_id,),
                )
                semantic_leaf_ids_by_node.setdefault(
                    citation.source_leaf_id, set()
                ).update(semantic_leaf_ids)
                for semantic_leaf_id in semantic_leaf_ids:
                    semantic_generation_by_leaf.setdefault(
                        semantic_leaf_id, set()
                    ).add(generation_id)
        requested_leaf_ids = {
            leaf_id for leaf_ids in semantic_leaf_ids_by_node.values() for leaf_id in leaf_ids
        }
        projected_positions = semantic_source_positions(
            self.library.root,
            source_leaf_ids_by_generation={
                generation_id: tuple(
                    sorted(
                        leaf_id
                        for leaf_id in requested_leaf_ids
                        if generation_id in semantic_generation_by_leaf.get(leaf_id, ())
                    )
                )
                for generation_id in corpus_generation_ids
            },
        )
        positions: dict[str, GraphPosition] = {}
        for node_id, leaf_ids in semantic_leaf_ids_by_node.items():
            available = [
                projected_positions[leaf_id]
                for leaf_id in sorted(leaf_ids)
                if leaf_id in projected_positions
            ]
            if available:
                positions[node_id] = GraphPosition(
                    x=sum(point.x for point in available) / len(available),
                    y=sum(point.y for point in available) / len(available),
                )
        self._semantic_positions_cache = {cache_key: positions}
        try:
            store_cached_semantic_positions(
                cache_root,
                wiki_generation_id=wiki_generation_id,
                input_digest=input_digest,
                positions=positions,
            )
        except (OSError, ValueError) as exc:
            _LOGGER.warning("wiki semantic layout cache could not be stored: %s", exc)
        return positions

    def entries(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
        query: str | None = None,
    ) -> WikiEntryPage:
        if limit < 1 or limit > 200:
            raise ValueError("wiki entry page limit must be between 1 and 200")
        verified = self._active_generation()
        generation_id, revisions = verified.manifest.generation_id, verified.entries
        normalized = " ".join((query or "").casefold().split())
        selected = [
            revision
            for revision in revisions.values()
            if not normalized
            or normalized in revision.title.casefold()
            or any(normalized in alias.casefold() for alias in revision.aliases)
        ]
        selected.sort(key=lambda revision: (revision.title.casefold(), revision.entry_id))
        offset = _decode_cursor(cursor, generation_id=generation_id, query=normalized)
        if offset > len(selected):
            raise WikiCursorError("wiki cursor offset exceeds the active generation")
        page = selected[offset : offset + limit]
        next_offset = offset + len(page)
        current_digests = self._current_source_digests_for_revisions(page)
        return WikiEntryPage(
            generation_id=generation_id,
            items=tuple(
                WikiEntrySummary(
                    entry_id=revision.entry_id,
                    revision_id=revision.revision_id,
                    title=revision.title,
                    aliases=tuple(revision.aliases),
                    verified_at=revision.verified_at,
                    expires_at=revision.expires_at,
                    source_revalidation=_source_revalidation(
                        revision,
                        current_digests,
                    ),
                )
                for revision in page
            ),
            next_cursor=(
                _encode_cursor(generation_id, normalized, next_offset)
                if next_offset < len(selected)
                else None
            ),
        )

    def entry(self, entry_id: str) -> WikiEntryView:
        revisions = self._active_generation().entries
        try:
            revision = revisions[entry_id]
        except KeyError as exc:
            raise KeyError(entry_id) from exc
        current_digests = self._current_source_digests_for_revisions((revision,))
        projection_entries = self._citation_projection_entries(revision)
        citation_views = tuple(
            WikiCitationBindingView(
                evidence_id=citation.evidence_id,
                source_leaf_id=citation.source_leaf_id,
                document_id=citation.document_id,
                citation_label=citation.citation_label,
                source_content_digest=citation.source_content_digest,
                current=(
                    current_digests is not None
                    and current_digests.get(citation.source_leaf_id)
                    == citation.source_content_digest
                ),
                document_name=(
                    projection_entries[citation.evidence_id].document_name
                    if citation.evidence_id in projection_entries
                    else None
                ),
                page_index=(
                    projection_entries[citation.evidence_id].page_index
                    if citation.evidence_id in projection_entries
                    else None
                ),
                excerpt=(
                    projection_entries[citation.evidence_id].excerpt
                    if citation.evidence_id in projection_entries
                    else None
                ),
            )
            for citation in revision.citation_bindings
        )
        revalidation = _source_revalidation(revision, current_digests)
        answer_presentation = self._answer_presentation(
            revision,
            projection_entries=projection_entries,
        )
        return WikiEntryView(
            entry_id=revision.entry_id,
            revision_id=revision.revision_id,
            title=revision.title,
            answer_text=revision.answer_text,
            answer_presentation=answer_presentation,
            verified_at=revision.verified_at,
            expires_at=revision.expires_at,
            claim_ids=tuple(binding.claim_id for binding in revision.claim_bindings),
            source_leaf_ids=tuple(
                binding.source_leaf_id for binding in revision.citation_bindings
            ),
            source_revalidation=revalidation,
            aliases=tuple(revision.aliases),
            limitations=tuple(revision.limitations),
            claims=tuple(
                WikiClaimView(
                    claim_id=claim.claim_id,
                    claim_text=claim.claim_text,
                    evidence_ids=tuple(claim.evidence_ids),
                    source_leaf_ids=tuple(claim.source_leaf_ids),
                )
                for claim in revision.claim_bindings
            ),
            citations=citation_views,
        )

    def _answer_presentation(
        self,
        revision: WikiRevision,
        *,
        projection_entries: dict[str, ResolvedCitationEntry],
    ) -> QuestionAnswerPresentation | None:
        if not revision.answer_unit_bindings:
            return None
        try:
            evidence_ids = tuple(
                dict.fromkeys(
                    evidence_id
                    for unit in revision.answer_unit_bindings
                    for evidence_id in unit.evidence_ids
                )
            )
            resolved = tuple(projection_entries[evidence_id] for evidence_id in evidence_ids)
            return build_question_answer_presentation(
                bindings=tuple(
                    QuestionCitationBinding(
                        unit_index=unit.unit_index,
                        unit_text=unit.unit_text,
                        unit_digest=unit.unit_digest,
                        evidence_ids=tuple(unit.evidence_ids),
                    )
                    for unit in revision.answer_unit_bindings
                ),
                sources=tuple(
                    CitationPresentationSource(
                        evidence_id=item.evidence_id,
                        document_id=item.document_id,
                        document_name=item.document_name,
                        page_index=item.page_index,
                        source_leaf_id=item.source_leaf_id,
                    )
                    for item in resolved
                ),
            )
        except (KeyError, OSError, ValueError):
            return None

    def _citation_projection_entries(
        self,
        revision: WikiRevision,
    ) -> dict[str, ResolvedCitationEntry]:
        try:
            evidence_ids = tuple(
                dict.fromkeys(
                    citation.evidence_id for citation in revision.citation_bindings
                )
            )
            return {
                item.evidence_id: item
                for item in self.library.resolve_citation_entries(
                    revision.corpus_generation_id,
                    evidence_ids,
                )
            }
        except (OSError, ValueError):
            return {}

    def _active_generation(self) -> VerifiedWikiGeneration:
        generation_id = self.store.active_generation_id()
        if generation_id is None:
            raise RuntimeError("active wiki is unavailable")
        return self.store.read_verified_generation(generation_id)

    def _current_source_digests(self) -> dict[str, str] | None:
        try:
            snapshot = self.library.active_snapshot()
            if snapshot is None:
                return None
            current_leaves = list(reconstruct_retrieval_evidence(snapshot.leaves))
            if snapshot.paragraph_artifacts:
                current_leaves.extend(
                    paragraph_evidence_leaves(
                        snapshot.leaves,
                        self.library.load_paragraph_bundles(snapshot),
                    )
                )
            return {
                f"source-leaf:{leaf.leaf_id.removeprefix('leaf:')}": leaf.content_digest
                for leaf in current_leaves
            }
        except (OSError, ValueError):
            return None

    def _current_source_digests_for_revisions(
        self,
        revisions: tuple[WikiRevision, ...] | list[WikiRevision],
    ) -> dict[str, str] | None:
        """Revalidate current-generation revisions without rebuilding corpus evidence."""

        try:
            metadata = self.library.active_generation_metadata()
        except (OSError, ValueError):
            return None
        if metadata is None:
            return None
        active_generation_id = metadata.generation.generation_id
        if any(
            revision.corpus_generation_id != active_generation_id
            for revision in revisions
        ):
            # Cross-generation freshness still requires content identities. Keep the
            # established exact comparison for this uncommon path.
            return self._current_source_digests()
        return {
            citation.source_leaf_id: citation.source_content_digest
            for revision in revisions
            for citation in revision.citation_bindings
        }

    @staticmethod
    def _selected_entries(
        revisions: dict[str, WikiRevision],
        *,
        query: str | None,
        entry_id: str | None,
    ) -> tuple[str, ...]:
        if entry_id is not None:
            if entry_id not in revisions:
                raise KeyError(entry_id)
            return (entry_id,)
        normalized = " ".join((query or "").casefold().split())
        if not normalized:
            return tuple(sorted(revisions))
        return tuple(
            sorted(
                candidate
                for candidate, revision in revisions.items()
                if normalized in revision.title.casefold()
                or any(normalized in alias.casefold() for alias in revision.aliases)
            )
        )


def _encode_cursor(generation_id: str, query: str, offset: int) -> str:
    return base64.urlsafe_b64encode(
        canonical_json_bytes(
            {"generation_id": generation_id, "offset": offset, "query": query, "version": 1}
        )
    ).decode("ascii").rstrip("=")


def _source_revalidation(
    revision: WikiRevision,
    current_digests: dict[str, str] | None,
) -> Literal["current", "stale", "unavailable"]:
    if current_digests is None:
        return "unavailable"
    if all(
        current_digests.get(citation.source_leaf_id) == citation.source_content_digest
        for citation in revision.citation_bindings
    ):
        return "current"
    return "stale"


def _decode_cursor(cursor: str | None, *, generation_id: str, query: str) -> int:
    if cursor is None:
        return 0
    try:
        padding = "=" * (-len(cursor) % 4)
        payload = json.loads(base64.urlsafe_b64decode(cursor + padding))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise WikiCursorError("wiki cursor is malformed") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("version") != 1
        or payload.get("generation_id") != generation_id
        or payload.get("query") != query
        or not isinstance(payload.get("offset"), int)
        or payload["offset"] < 0
    ):
        raise WikiCursorError("wiki cursor does not match the active query and generation")
    return payload["offset"]


__all__ = ["WikiCursorError", "WikiReader"]
