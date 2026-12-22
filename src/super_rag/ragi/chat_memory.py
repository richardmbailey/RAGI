"""Revalidate selected-topic evidence before use and publish only released answers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from super_rag.library.store import DocumentLibraryStore
from super_rag.library.workflow import DocumentLibraryApplication
from super_rag.retrieval.contracts import GenerationRef, SourceLeafRef, text_digest
from super_rag.wiki.admission import WikiAdmissionBundle, WikiRetentionPolicy, admit_verified_answer
from super_rag.wiki.memory import (
    CallableSourceResolver,
    WikiMemoryCoordinator,
    WikiMemoryRunResult,
    graph_allows_exact_answer_reuse,
)
from super_rag.wiki.retrieval import load_compatible_exact_answer_contract
from super_rag.wiki.routing_contracts import EvidenceLaneProfile, RoutingSafetyScope
from super_rag.wiki.routing_store import QuestionGraphStore
from super_rag.wiki.store import WikiStore

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from super_rag.ragi.contracts import ChatMessageView, CitationView
    from super_rag.ragi.saved_project_search import SavedProjectSearch
    from super_rag.retrieval.contracts.requirements import QuestionRequirementPlan
    from super_rag.runtime.executor import DeterministicRequestRunner, RunnerRequest


def _entry_id(resolved_question: str) -> str:
    return "wiki-entry:" + text_digest(resolved_question).removeprefix("sha256:")


class MemoryPublication(BaseModel):
    """Pending work written in the transaction that makes the answer visible."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    admission: WikiAdmissionBundle
    profile: EvidenceLaneProfile
    scope: RoutingSafetyScope
    constraints: str
    predecessor: str | None
    wiki_predecessor: str | None = None
    seeds: dict[str, tuple[str, ...]]
    leaves: tuple[SourceLeafRef, ...]
    epoch: str = ""
    graph_enabled: bool


class ChatMemory:
    def __init__(self, root: Path, generation: GenerationRef, epoch: str = "") -> None:
        self.generation = generation
        self.epoch = epoch
        self.exact_revisions: frozenset[str] = frozenset()
        key = generation.manifest_digest.removeprefix("sha256:")
        self.namespace = f"chat:{key}"
        self.body_id = f"knowledge-body:{key[:32]}"
        directory = root / "state" / "chat-memory" / key
        if epoch:
            directory = directory / epoch.removeprefix("sha256:")
        if directory.resolve() != directory:
            raise ValueError("unsafe chat history directory")
        self.store = DocumentLibraryStore(directory)
        self.wiki = WikiStore(self.store.wiki_root)
        self.graph = QuestionGraphStore(self.store.question_graph_root)

    def active_sources(self, origins: dict[str, ChatMessageView]) -> dict[str, CitationView]:
        generation = self.wiki.active_generation_id()
        if generation is None:
            return {}
        verified = self.wiki.read_verified_generation(generation)
        manifest = verified.manifest
        # Refuse to rank any part of a history containing inaccessible graph nodes.
        revisions = {
            item for history in manifest.entry_revision_history.values() for item in history
        }
        if not revisions <= origins.keys():
            raise ValueError("history includes a withdrawn message")
        sources: dict[str, CitationView] = {}
        for revision in verified.entries.values():
            revision_id = revision.revision_id
            origin = origins[revision_id]
            if (
                revision.corpus_manifest_digest != self.generation.manifest_digest
                or revision.entry_id != _entry_id(origin.resolved_question or origin.question)
                or revision.originating_request_id != origin.request_id
                or revision.answer_text != origin.answer_text
            ):
                raise ValueError("memory outside selected scope")
            sources.update({citation.evidence_id: citation for citation in origin.citations})
        return sources

    def exact_plan(
        self,
        request: RunnerRequest,
        provider: SavedProjectSearch,
        profile: EvidenceLaneProfile,
        now: datetime,
        shape: str,
        detail: str,
        policy: str | None,
        *,
        linked_answer_review: bool = False,
    ) -> QuestionRequirementPlan | None:
        if not (
            request.allow_search_shortcuts
            and profile.exact_memory_shortcut_enabled
            and profile.answer_memory_enabled
            and self.exact_revisions
            and provider.history_states
        ):
            return None
        return load_compatible_exact_answer_contract(
            store=self.wiki,
            query=request.user_query,
            requested_answer_shape=shape,
            generation_id=self.generation.generation_id,
            manifest_digest=self.generation.manifest_digest,
            source_states=provider.history_states,
            tenant_scope=request.tenant_scope,
            allowed_access_scope=request.allowed_access_scope,
            now=timestamp(now),
            logical_body_id=self.body_id,
            requested_answer_detail=detail,
            requested_answer_detail_policy_id=policy,
            linked_answer_review=linked_answer_review,
            graph_compatibility=lambda revision: (
                revision.revision_id in self.exact_revisions
                and (
                    not profile.graph_routing_enabled
                    or graph_allows_exact_answer_reuse(
                        self.graph.active_snapshot(), revision, graph_store=self.graph
                    )
                )
            ),
        )

    def run(
        self,
        request: RunnerRequest,
        provider: SavedProjectSearch,
        runner: DeterministicRequestRunner,
        profile: EvidenceLaneProfile,
        now: Callable[[], datetime],
        shape: str,
        continuation_ids: tuple[str, ...] = (),
        *,
        semantic_digest: str | None = None,
    ) -> WikiMemoryRunResult:
        coordinator = WikiMemoryCoordinator(
            store=self.wiki,
            permitted_exact_revisions=self.exact_revisions,
            current_semantic_profile_digest=semantic_digest,
            partial_continuation_states=tuple(
                provider.history_states[item] for item in continuation_ids
            ),
            graph_store=self.graph,
            corpus_providers=runner.providers,
            source_resolver=CallableSourceResolver(provider.resolve_sources),
            now=lambda: timestamp(now()),
            evidence_lane_profile=profile,
            library_namespace=self.namespace,
            logical_body_id=self.body_id,
            follow_up_proposer=runner.follow_up_proposer,
            semantic_sufficiency_assessor=runner.semantic_sufficiency_assessor,
            semantic_answer_reviewer=runner.semantic_answer_reviewer,
            answer_repairer=runner.answer_repairer,
            reader_variant=runner.reader_variant,
            semantic_requirement_grounder=runner.semantic_requirement_grounder,
            semantic_answer_slice=runner.semantic_answer_slice,
            progress=runner.progress,
            structural_recovery_policy=runner.structural_recovery_policy,
            reference_traversal_policy=runner.reference_traversal_policy,
            semantic_reference_resolver=runner.semantic_reference_resolver,
            referenced_figure_dispatcher=runner.referenced_figure_dispatcher,
        )
        return coordinator.run(
            request, allowed_access_scope=request.allowed_access_scope, requested_answer_shape=shape
        )

    def prepare(
        self,
        result: WikiMemoryRunResult,
        question: str,
        shape: str,
        now: datetime,
        semantic_digest: str | None,
    ) -> MemoryPublication | None:
        run = result.run
        if (
            not result.answer_memory_mutation_allowed
            or result.exact_memory_shortcut_used
            or result.routing_safety_scope is None
            or run.canonical_run is None
        ):
            return None
        bundle = admit_verified_answer(
            result=run,
            entry_id=_entry_id(question),
            title=question.replace("<", " less than ").replace(">", " greater than ")[:500],
            tenant_scope="public",
            access_scope=("public",),
            verified_at=timestamp(now),
            expires_at=timestamp(now + timedelta(days=365)),
            retention_policy=WikiRetentionPolicy(),
            answer_shape=shape,
            logical_body_id=self.body_id,
            semantic_pipeline_profile_digest=semantic_digest,
        )
        if bundle.revision is None:
            return None
        active = self.wiki.active_generation_id()
        previous = (
            self.wiki.load_manifest(active).entry_revision_ids.get(bundle.revision.entry_id)
            if active else None
        )
        return MemoryPublication(
            admission=bundle,
            wiki_predecessor=previous,
            epoch=self.epoch,
            profile=result.evidence_lane_profile,
            scope=result.routing_safety_scope,
            constraints=result.request_constraints_digest,
            predecessor=result.pinned_graph_generation_id,
            seeds=(
                result.graph_traversal.contributing_seed_ids_by_leaf
                if result.graph_traversal
                else {}
            ),
            leaves=tuple(run.canonical_run.evidence.source_leaves),
            graph_enabled=result.graph_mutation_allowed
            and result.evidence_lane_profile.graph_routing_enabled,
        )

    def publish_wiki(self, pending: MemoryPublication) -> str | None:
        revision = pending.admission.revision
        if not revision or revision.corpus_manifest_digest != self.generation.manifest_digest:
            raise ValueError("wiki publication outside selected scope")
        active = self.wiki.active_generation_id()
        manifest = self.wiki.load_manifest(active) if active else None
        if manifest and revision.revision_id in manifest.entry_revision_history.get(revision.entry_id, []):
            return active
        # Recovery can run after a later answer has become active, even if its
        # database acknowledgement was lost. Only replace the entry we saw.
        current = manifest.entry_revision_ids.get(revision.entry_id) if manifest else None
        if current != pending.wiki_predecessor:
            return None
        self.store.initialize()
        self.wiki.initialize()
        DocumentLibraryApplication(self.store)._publish_wiki_bundle(
            self.wiki,
            pending.admission,
            actor=revision.originating_request_id,
            created_at=pending.admission.decision.decided_at,
        )
        active = self.wiki.active_generation_id()
        if not active:
            raise ValueError("wiki publication missing")
        return active

    def publish_graph(self, pending: MemoryPublication) -> str | None:
        revision = pending.admission.revision
        if not revision or revision.corpus_manifest_digest != self.generation.manifest_digest:
            raise ValueError("graph publication outside selected scope")
        active = self.graph.active_snapshot()
        if active:
            audit = next(
                (
                    a
                    for a in active.answer_audits
                    if a.revision_id == revision.revision_id and a.graph_written
                ),
                None,
            )
            if audit is not None:
                while (
                    active.sequence > audit.published_graph_sequence
                    and active.predecessor_generation_id
                ):
                    active = self.graph.load_snapshot(active.predecessor_generation_id)
                if (
                    active.sequence == audit.published_graph_sequence
                    and audit in active.answer_audits
                ):
                    return active.generation_id
                raise ValueError("graph publication history differs")
            if pending.predecessor != active.generation_id:
                return None
        return self.graph.publish_answer(
            revision=revision,
            source_leaves=pending.leaves,
            profile=pending.profile,
            library_namespace=self.namespace,
            request_constraints_digest=pending.constraints,
            routing_safety_scope=pending.scope,
            pinned_graph_generation_id=pending.predecessor,
            contributing_seed_ids_by_leaf=pending.seeds,
            created_at=pending.admission.decision.decided_at,
            actor=revision.originating_request_id,
        ).generation_id


def timestamp(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
