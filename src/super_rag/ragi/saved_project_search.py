"""One checked Chat workflow over pinned saved and working sources."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import stat
from bisect import bisect_left
from collections import Counter, OrderedDict
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from pydantic import BaseModel

from super_rag.ingestion.contracts import ElementType, TableCell
from super_rag.ingestion.preparation import (
    PDF_ORIGINAL_FALLBACK_ARTIFACT,
    PdfOriginalFallbackReceipt,
)
from super_rag.ingestion.reading_order import continues_unfinished_text, prose_neighbours
from super_rag.library.citation_presentation import (
    QuestionAnswerPresentation,
    released_reviewed_claims,
    reviewed_passage_projections,
    reviewed_source_context_ranges,
    run_citation_bindings,
)
from super_rag.library.contracts import QuestionCitationBinding, StoredDocument
from super_rag.library.learned_runtime import (
    build_dense_index_for_active_snapshot,
    build_internal_reference_base_for_active_snapshot,
    open_internal_reference_runtime,
    open_learned_dense_runtime,
    open_learned_reranker_runtime,
)
from super_rag.library.migration import _load_retained_document_ir
from super_rag.library.provider import (
    CaptionDiscoveryOrigin,
    CaptionDiscoveryResolution,
    InternalReferenceRuntime,
    LocalLibraryProvider,
    RawFigureReferenceOrigin,
    RawFigureReferenceResolution,
    _effective_paragraph_lexical_configuration,
    _index_cache_key,
    _paragraph_index_documents,
    _policy,
    caption_discovery_enabled_for_profile,
    index_storage_profile,
    persistent_lexical_profile_digest,
    prepare_persistent_lexical_index,
)
from super_rag.library.publication import render_source_details
from super_rag.library.question_planning import (
    create_semantic_question_planner,
    plan_reviewed_question,
    report_question_plan,
)
from super_rag.library.source_layout import SourceLayout
from super_rag.library.store import (
    ActiveCorpusMetadata,
    DocumentLibraryStore,
    pdf_original_fallback_digest,
    read_bound_pdf_original_fallback,
)
from super_rag.library.structure_discovery import discover_structure_records
from super_rag.library.table_routing import RetainedTableCompositeGuard
from super_rag.library.workflow import (
    REFERENCED_FIGURE_CAPTION_PROFILES,
    _question_citation_bindings,
    build_referenced_figure_dispatcher,
)
from super_rag.ragi.chat_continuation import continuation_identity, resume
from super_rag.ragi.chat_memory import ChatMemory, MemoryPublication
from super_rag.ragi.chat_sources import SelectionChangedError, WorkingGeneration
from super_rag.ragi.citation_excerpts import publication_leaf_id, render_citation, saved_source_text
from super_rag.ragi.contracts import (
    AnswerShortfallView,
    ChatMessageView,
    ChatProjectScope,
    CitationView,
    ProjectSearchOutcome,
    ProjectSearchStatus,
    SavedProjectVersion,
    TopicSearchReading,
)
from super_rag.ragi.knowledge_body import KnowledgeBodyStore, _authenticated_file_observation
from super_rag.ragi.publication_qualification import reconcile_publication_qualifications
from super_rag.ragi.reasoning_failures import reasoning_failure
from super_rag.ragi.reviewed_claims import (
    ReviewedAnswerClaims,
    ReviewedClaimBinding,
    saved_citation_digest,
)
from super_rag.ragi.surrounding_prose import fit_windows, join_companions, original_window
from super_rag.retrieval.admission import AccessClass, SourcePolicyRecord
from super_rag.retrieval.answer_detail import (
    AdaptiveContextMode,
    AnswerDetailPreference,
    ContextBudgetDisposition,
    decide_remote_context_disclosure,
)
from super_rag.retrieval.claim_verification import ClaimEvidence
from super_rag.retrieval.contracts import (
    ExtractionAssurance,
    GenerationRef,
    SourceLeafRef,
    TerminalOutcome,
    TerminalOutcomeKind,
    canonical_digest,
    text_digest,
)
from super_rag.retrieval.contracts.requirements import DocumentRetrievalScope
from super_rag.retrieval.direct_scientific_answers import modes as direct_modes
from super_rag.retrieval.evidence_limitations import merge_evidence_limitations
from super_rag.retrieval.internal_reference_store import (
    InternalReferenceArtifactStore,
    resolve_table_captions,
)
from super_rag.retrieval.learned_index_store import PersistentLearnedDenseIndexStore
from super_rag.retrieval.learned_profiles import learned_index_profile_bundle_by_id
from super_rag.retrieval.learned_retrieval_contracts import FusionKind
from super_rag.retrieval.local_index import IndexedLeaf, LocalLexicalIndex, _tokens
from super_rag.retrieval.passage_order import PassageOrder
from super_rag.retrieval.passage_search import PASSAGE_LIMIT
from super_rag.retrieval.persistent_lexical import PersistentLocalIndexDocumentLexicalIndex
from super_rag.retrieval.query_planning import (
    QueryClarificationRequiredError,
    StructureDiscoveryRecord,
    pinned_request_scope_digest,
)
from super_rag.retrieval.representations import (
    RepresentationArtifact,
    RepresentationSource,
    build_text_representations,
)
from super_rag.retrieval.semantic_answer_slice import CheckpointRecoveryDecision
from super_rag.retrieval.semantic_capabilities import (
    QuestionPlanContractError,
    SemanticEvidenceAssessor,
)
from super_rag.retrieval.structural_context import (
    StructuralContextRecoveryPolicy,
    StructuralContextRecoveryRecord,
    StructuralContextRecoveryRequest,
    build_structural_context_envelopes,
    resolve_structural_neighbours,
)
from super_rag.retrieval.sufficiency import (
    FollowUpProposal,
    RequirementCoverageState,
    requirements_from_plan,
)
from super_rag.runner import RetrievalObservation
from super_rag.runtime.executor import (
    DeterministicRequestRunner,
    RunnerRequest,
    RuntimeRetrievalProvider,
)
from super_rag.runtime.progress import (
    QuestionProgressStage,
    QuestionProgressStatus,
    report_question_progress,
)
from super_rag.semantic.contracts import SemanticTaskKind
from super_rag.semantic.providers import SemanticProviderUnavailableError
from super_rag.semantic.runtime import SemanticCancellationError, SemanticInvalidOutputError
from super_rag.wiki.memory import WikiMemoryRunResult
from super_rag.wiki.retrieval import CurrentSourceState
from super_rag.wiki.routing_contracts import evidence_lane_profile_by_id

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from super_rag.library.contracts import CorpusSnapshot
    from super_rag.library.figure_assets import ResolvedFigureAsset
    from super_rag.library.partial_continuation import (
        PartialAnswerWorkingCheckpoint,
        PartialContinuationIdentity,
    )
    from super_rag.library.provider import LibraryRetrievalProfile
    from super_rag.library.workflow import DocumentLibraryApplication
    from super_rag.ragi.database import RagiDatabase
    from super_rag.ragi.durable_semantic import DurableSemanticAttemptRunner
    from super_rag.ragi.guided_question import GuidedQuestion
    from super_rag.ragi.knowledge_body import (
        KnowledgeBodyManifest,
        VerifiedKnowledgeBodyManifestMetadata,
    )
    from super_rag.retrieval.associative_evidence.session import Session as EvidenceSession
    from super_rag.retrieval.contracts import ReasoningPlan
    from super_rag.retrieval.contracts.requirements import QuestionRequirementPlan
    from super_rag.retrieval.direct_scientific_answers.science import Guidance
    from super_rag.retrieval.evidence_context.lines import Catalogue
    from super_rag.retrieval.internal_reference_contracts import (
        ReferenceMentionSpan,
        ReferenceResolutionDecision,
        ReferenceResolutionRequest,
        SemanticReferenceProposal,
    )
    from super_rag.retrieval.learned_retrieval_contracts import EmbeddingProvider
    from super_rag.retrieval.local_index import LocalIndexDocument
    from super_rag.retrieval.paragraph_chunking import ParagraphRepresentationBundle
    from super_rag.retrieval.reference_following import ReferenceFollowResult
    from super_rag.retrieval.sufficiency import CoverageReport
    from super_rag.runtime.budget import RequestBudget
    from super_rag.runtime.executor import CancellationToken, DeterministicRunResult
    from super_rag.runtime.profiles import ChatExecutionPolicy
    from super_rag.runtime.progress import QuestionProgressCallback
    from super_rag.semantic.profiles import SemanticPipelineSession
    from super_rag.semantic.runtime import DurableSemanticAttemptRunner as SemanticAttemptRunner


LOGGER = logging.getLogger(__name__)


class ProjectSearchBudgetError(TimeoutError):
    """The search window ended before the remaining scoped work could finish."""


def _directory_members(names: tuple[str, ...], relative: str) -> tuple[str, ...]:
    """Find the contiguous range for one directory in the sorted file inventory."""
    prefix = relative.removesuffix("/") + "/"
    start = stop = bisect_left(names, prefix)
    while stop < len(names) and names[stop].startswith(prefix):
        stop += 1
    return names[start:stop]


class _SavedFiles:
    """Use the existing package lineage to resolve and authenticate files as needed."""

    def __init__(
        self, store: KnowledgeBodyStore, project: SavedProjectVersion, check: Callable[[], None]
    ) -> None:
        package = store._package_path(project.project_id, project.version_id)
        if package.resolve(strict=True) != package:
            raise ValueError("saved project package resolves outside its expected path")
        manifest = store.read_package_manifest(package)
        if (
            manifest.digest != project.manifest_digest
            or manifest.body_id != project.project_id
            or manifest.version_id != project.version_id
            or manifest.corpus_generation_id != project.corpus_generation_id
            or manifest.display_name != project.title
        ):
            raise ValueError("saved project no longer matches its pinned manifest")
        lineage = store._package_lineage(package, manifest)
        inventory = store._resolve_lineage_inventory(lineage)
        check()
        self.manifest = manifest
        self.body = package / "body"
        self._inventory = {file.relative_path: file for file in inventory}
        # The resolved lineage is sorted by relative path. Keep that order for
        # repeated lookups instead of scanning every paper for each directory.
        self._names = tuple(self._inventory)
        self._sources: dict[str, Path] = {}
        # The existing storage rules specify which physical package owns each file.
        for index, (path, version) in enumerate(reversed(lineage)):
            parent = lineage[len(lineage) - index][1] if index else None
            for file in store.package_files_to_store(version, parent_manifest=parent):
                self._sources[file.relative_path] = path / "body" / file.relative_path
        self._check = check
        self._verified: dict[Path, tuple[int, ...]] = {}

    def pdf_original_fallback(self, document: StoredDocument) -> PdfOriginalFallbackReceipt | None:
        if pdf_original_fallback_digest(document) is None:
            return None
        relative = f"{document.artifact_directory}/{PDF_ORIGINAL_FALLBACK_ARTIFACT}.json"
        path = self.path(relative)
        payload = path.read_bytes()
        self.require_unchanged(path)
        return read_bound_pdf_original_fallback(payload, document)

    @staticmethod
    def _identity(path: Path) -> tuple[int, ...]:
        if path.resolve(strict=True) != path:
            raise ValueError("saved project file resolves through a symbolic link")
        info = path.stat(follow_symlinks=False)
        return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def path(self, relative: str) -> Path:
        self._check()
        expected = self._inventory.get(relative)
        source = self._sources.get(relative)
        if expected is None or source is None:
            raise ValueError("saved project omits a required search file")
        before = self._identity(source)
        if source not in self._verified:
            observed = _authenticated_file_observation(source, maximum=expected.byte_size, check=self._check)
            if observed != (expected.byte_size, expected.content_digest, expected.mode):
                raise ValueError("saved project file differs from its manifest")
            self._verified[source] = before
        self._check()
        self.require_unchanged(source)
        return source

    def directory(self, relative: str) -> Path:
        members = _directory_members(self._names, relative)
        if not members:
            raise ValueError("saved project omits a required source directory")
        paths = tuple(self.path(name) for name in members)
        directory = paths[0].parents[len(Path(members[0]).relative_to(relative).parts) - 1]
        if (
            any(directory / Path(name).relative_to(relative) != path
                for name, path in zip(members, paths, strict=True))
            or {item for item in directory.rglob("*") if item.is_file() or item.is_symlink()}
            != set(paths)
        ):
            raise ValueError("saved source directory differs from its exact manifest")
        return directory

    def project_dense_index(
        self, target: Path, generation: str, index_profile_digest: str,
    ) -> bool:
        indexes = PersistentLearnedDenseIndexStore(target, maximum_open_indexes=1)
        try:
            manifest = indexes.manifest_path(generation, index_profile_digest).relative_to(target)
        finally:
            indexes.close()
        if manifest.as_posix() not in self._inventory:
            return False
        # Match the pinned generation and full index profile before copying. The
        # normal runtime verifier checks corpus, model and vector bindings below.
        prefix = manifest.parent.as_posix() + "/"
        for name in self._inventory:
            if name.startswith(prefix):
                source = self.path(name)
                destination = target / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
                self.require_unchanged(source)
        return True

    def project_reference_inputs(self, target: Path, generation: str) -> None:
        prefix = f"indexes/internal-references/{generation}/"
        for name in self._inventory:
            if name.startswith(prefix) and (
                name == prefix + "ASSOCIATIONS_COMMITTED.json"
                or name.startswith(prefix + "associations/")
            ):
                source = self.path(name)
                destination = target / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
                self.require_unchanged(source)

    def require_unchanged(self, path: Path) -> None:
        if self._identity(path) != self._verified[path]:
            raise ValueError("saved project file changed during search")

    def require_read_files_unchanged(self) -> None:
        for path in self._verified:
            self.require_unchanged(path)

    def read_bytes(self, relative: str, *, maximum: int) -> bytes:
        expected = self._inventory.get(relative)
        if expected is None or expected.byte_size > maximum:
            raise ValueError("saved project file is absent or outside the read limit")
        path = self.path(relative)
        with path.open("rb") as stream:
            payload = stream.read(expected.byte_size + 1)
        self.require_unchanged(path)
        if (
            len(payload) != expected.byte_size
            or f"sha256:{hashlib.sha256(payload).hexdigest()}" != expected.content_digest
        ):
            raise ValueError("saved project bytes differ from its manifest")
        return payload


class _WorkingCorpus(DocumentLibraryStore):
    """Expose just the admitted generation to index and reference readers."""

    def __init__(self, store: KnowledgeBodyStore, working: WorkingGeneration) -> None:
        super().__init__(store.active_body_root)
        self.bodies = store
        self.working = working
        self.require_read_files_unchanged()
        self.pinned_snapshot = self.load_snapshot(working.generation_id)
        if self.pinned_snapshot.generation.generation_id != working.generation_id:
            raise SelectionChangedError("working_generation_changed")
        self.require_read_files_unchanged()

    def active_snapshot(self) -> CorpusSnapshot:
        return self.pinned_snapshot

    def require_read_files_unchanged(self) -> None:
        self.working.verify(self.bodies, self, paused=False)


class _SavedCorpus(DocumentLibraryStore):
    """Reuse corpus and paragraph validators with files resolved across saved deltas."""

    def __init__(self, workspace_root: Path, files: _SavedFiles) -> None:
        super().__init__(workspace_root)
        self._files = files
        self.pinned_snapshot: CorpusSnapshot | None = None

    def active_snapshot(self) -> CorpusSnapshot | None:
        return self.pinned_snapshot

    def active_generation_metadata(self) -> ActiveCorpusMetadata | None:
        snapshot = self.pinned_snapshot
        if snapshot is None:
            return None
        return ActiveCorpusMetadata(
            schema_version=snapshot.schema_version, generation=snapshot.generation,
            snapshot_digest=snapshot.storage_digest or snapshot.generation.manifest_digest,
            created_at=snapshot.created_at, documents=snapshot.documents,
            paragraph_artifacts=tuple(snapshot.paragraph_artifacts),
            source_leaf_counts=tuple(Counter(leaf.document_id for leaf in snapshot.leaves).items()),
        )

    def retained_source_directory(self, relative_path: str) -> Path:
        return self._files.directory(relative_path)

    def _snapshot_path(self, generation_id: str) -> Path:
        relative = super()._snapshot_path(generation_id).relative_to(self.root)
        return self._files.path(relative.as_posix())

    def _paragraph_artifact_path(self, relative_path: str) -> Path:
        return self._files.path(relative_path)


class _SavedDocumentInventory(BaseModel):
    # Both full and append snapshots carry the complete document inventory.
    generation: GenerationRef
    documents: tuple[StoredDocument, ...]


def saved_document_names(store: KnowledgeBodyStore, project: SavedProjectVersion) -> list[str]:
    files = _SavedFiles(store, project, lambda: None)
    if project.corpus_generation_id is None:
        if files.manifest.document_count:
            raise ValueError("saved documents have no corpus generation")
        return []
    # Resolve inherited files and authenticate their bytes through the saved package.
    # Browsing only needs the inventory, never the passages or retrieval indexes.
    corpus = _SavedCorpus(files.body, files)
    path = corpus._snapshot_path(project.corpus_generation_id)
    inventory = _SavedDocumentInventory.model_validate_json(path.read_bytes())
    files.require_read_files_unchanged()
    if (inventory.generation.generation_id != project.corpus_generation_id
            or len(inventory.documents) != files.manifest.document_count):
        raise ValueError("saved document inventory differs from the pinned topic")
    return sorted((doc.original_name for doc in inventory.documents), key=str.casefold)


def _saved_index_path(
    store: KnowledgeBodyStore, project: SavedProjectVersion, profile: LibraryRetrievalProfile,
) -> Path:
    key = canonical_digest({
        "version_id": project.version_id, "manifest_digest": project.manifest_digest,
        "profile": index_storage_profile(profile).model_dump(mode="json"),
    })
    return store.saved_body_root / "search-indexes" / key.removeprefix("sha256:")


class _ReadinessStore(KnowledgeBodyStore):
    """Record exactly which package paths the normal lineage reader authenticates."""

    def __init__(self, store: KnowledgeBodyStore) -> None:
        super().__init__(store.root, saved_body_root=store.saved_body_root)
        self.dependencies: dict[Path, tuple[int, ...]] = {}

    def _remember_package(self, package_path: Path) -> None:
        for path in (package_path / "MANIFEST.json", package_path / "body"):
            identity = _SavedFiles._identity(path)
            if self.dependencies.setdefault(path, identity) != identity:
                raise ValueError("saved project package changed while checking readiness")

    def read_package_manifest(self, package_path: Path) -> KnowledgeBodyManifest:
        self._remember_package(package_path)
        return super().read_package_manifest(package_path)

    def read_verified_package_metadata(
        self, package_path: Path,
    ) -> VerifiedKnowledgeBodyManifestMetadata:
        self._remember_package(package_path)
        return super().read_verified_package_metadata(package_path)


# Topic cards repeatedly check the same saved sources. Keep only file identities
# from successful authentication and inspect those paths again on each check.
_SOURCE_READINESS_LIMIT = 64
_SOURCE_READINESS_LOCK = Lock()
_SOURCE_READINESS: OrderedDict[
    tuple[Path, SavedProjectVersion], dict[Path, tuple[int, ...]]
] = OrderedDict()


def _source_dependencies_unchanged(dependencies: dict[Path, tuple[int, ...]]) -> bool:
    return all(_SavedFiles._identity(path) == identity for path, identity in dependencies.items())


def _check_saved_source(store: KnowledgeBodyStore, project: SavedProjectVersion) -> None:
    if project.corpus_generation_id is None:
        raise ValueError("saved search source has no corpus generation")
    key = (store.saved_body_root, project)
    with _SOURCE_READINESS_LOCK:
        cached = _SOURCE_READINESS.get(key)
        if cached is not None:
            _SOURCE_READINESS.move_to_end(key)
    if cached is not None and _source_dependencies_unchanged(cached):
        return

    tracked_store = _ReadinessStore(store)
    files = _SavedFiles(tracked_store, project, lambda: None)
    corpus = _SavedCorpus(files.body, files)
    corpus.corpus_generation_chain(project.corpus_generation_id)
    dependencies = {**tracked_store.dependencies, **files._verified}
    if not _source_dependencies_unchanged(dependencies):
        raise ValueError("saved project source changed while checking readiness")
    with _SOURCE_READINESS_LOCK:
        _SOURCE_READINESS[key] = dependencies
        _SOURCE_READINESS.move_to_end(key)
        if len(_SOURCE_READINESS) > _SOURCE_READINESS_LIMIT:
            _SOURCE_READINESS.popitem(last=False)


def saved_project_index_missing(
    store: KnowledgeBodyStore, project: SavedProjectVersion, profile: LibraryRetrievalProfile,
) -> bool:
    """Check serving readiness without loading paragraph bundles or opening indexes."""
    destination = _saved_index_path(store, project, profile)
    try:
        if profile.learned_index_profile_id is not None:
            _hybrid_index_directory(destination, require_references=profile.reference_traversal_policy is not None)
        else:
            index, _ = _lexical_index_receipt(destination)
            _regular_index_file(index, 4_000_000_000)
        _check_saved_source(store, project)
    except (OSError, ValueError):
        return True
    return False


def _file_digest(path: Path, check: Callable[[], None]) -> str:
    if path.resolve(strict=True) != path:
        raise ValueError("saved search index resolves through a symbolic link")
    return _authenticated_file_observation(path, maximum=4_000_000_000, check=check)[1]


def prepare_saved_project_index(
    store: KnowledgeBodyStore, project: SavedProjectVersion, profile: LibraryRetrievalProfile,
    *,
    embedding_provider: EmbeddingProvider | None = None,
    cancellation: Event | None = None,
    read_only_passage_cache: Path | None = None,
) -> Path:
    """Build version-scoped serving artifacts outside any saved package."""

    cancellation = cancellation or Event()

    def check() -> None:
        if cancellation.is_set():
            raise ProjectSearchBudgetError("saved-topic index preparation was cancelled")

    if project.corpus_generation_id is None:
        raise ValueError("an empty saved project does not need a search index")
    destination = _saved_index_path(store, project, profile)
    files = _SavedFiles(store, project, check)
    corpus = _SavedCorpus(store._package_path(project.project_id, project.version_id) / "body", files)
    snapshot = corpus.load_snapshot(project.corpus_generation_id)
    bundles = corpus.load_paragraph_bundles(snapshot)
    if profile.learned_index_profile_id is not None:
        if embedding_provider is None:
            raise ValueError("saved hybrid preparation requires the configured embedding provider")
        return _prepare_hybrid_index(
            destination, files, project, profile, snapshot, bundles, embedding_provider, cancellation, check,
            read_only_passage_cache=read_only_passage_cache,
        )
    if destination.resolve() != destination:
        raise ValueError("saved search index storage resolves through a symbolic link")
    try:
        opened = _open_project_index(destination, project, profile, snapshot, bundles, check)
    except FileNotFoundError:
        pass
    else:
        opened.index.close()
        return opened.index.index_path

    destination.mkdir(parents=True, exist_ok=True)
    if destination.resolve(strict=True) != destination:
        raise ValueError("saved search index storage resolves through a symbolic link")
    with TemporaryDirectory(prefix=".prepare-", dir=destination) as work:
        staging = Path(work) / "index"
        prepare_persistent_lexical_index(snapshot, profile, paragraph_bundles=bundles, root=staging)
        index, = staging.glob("*.sqlite3")
        filename = f"{uuid4().hex}.sqlite3"
        receipt = staging / "manifest.json"
        receipt.write_text(json.dumps({"file": filename, "sha256": _file_digest(index, check)}), encoding="utf-8")
        files.require_read_files_unchanged()
        check()
        # Publish the receipt only after the replacement index is available.
        os.replace(index, destination / filename)
        os.replace(receipt, destination / "manifest.json")
    return destination / filename


def _regular_index_file(path: Path, maximum: int) -> None:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > maximum or path.resolve(strict=True) != path:
        raise ValueError("saved search index metadata is unsafe")


def _usable_hybrid_components(
    destination: Path, *, require_references: bool,
) -> tuple[Path, dict[str, tuple[str, ...]]]:
    pointer = destination / "CURRENT"
    _regular_index_file(pointer, 100)
    name = pointer.read_text(encoding="ascii").strip()
    if len(name) != 32 or any(char not in "0123456789abcdef" for char in name):
        raise ValueError("saved hybrid index pointer is invalid")
    selected = destination / name
    if selected.resolve(strict=True) != selected:
        raise ValueError("saved hybrid index pointer is unsafe")
    receipt = selected / "READY.json"
    _regular_index_file(receipt, 256 * 1024)
    payload = json.loads(receipt.read_bytes())
    if (
        not isinstance(payload, dict)
        or payload.get("subject") != destination.name
        or not isinstance(payload.get("files"), dict)
    ):
        raise ValueError("saved hybrid index receipt does not match the pinned version and profile")
    files = payload["files"]
    members: dict[str, list[str]] = {"keyword": [], "semantic": []}
    if require_references:
        members["internal_references"] = []
    for name in files:
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("saved hybrid index readiness record contains an invalid path")
        if name.startswith("indexes/learned-dense/"):
            members["semantic"].append(name)
        elif require_references and name.startswith("indexes/internal-references/"):
            members["internal_references"].append(name)
        elif name == "manifest.json" or (name.endswith(".sqlite3") and "/" not in name):
            members["keyword"].append(name)
    verified = {}
    for component, paths in members.items():
        needed = "manifest.json" in paths and any(item.endswith(".sqlite3") for item in paths)
        if component != "keyword":
            needed = any(item.endswith("/manifest.json") for item in paths) and len(paths) > 1
        if not needed:
            continue
        try:
            if all(list(_SavedFiles._identity(selected / item)) == files[item] for item in paths):
                verified[component] = tuple(paths)
        except (OSError, ValueError):
            continue
    return selected, verified


def _hybrid_index_directory(destination: Path, *, require_references: bool) -> Path:
    directory, components = _usable_hybrid_components(destination, require_references=require_references)
    if len(components) != (3 if require_references else 2):
        raise ValueError("saved hybrid index is missing an authenticated component")
    return directory


def saved_hybrid_readiness(
    store: KnowledgeBodyStore, project: SavedProjectVersion, profile: LibraryRetrievalProfile,
) -> dict[str, str]:
    references = profile.reference_traversal_policy is not None
    wanted = ("keyword", "semantic", "internal_references") if references else ("keyword", "semantic")
    try:
        _, ready = _usable_hybrid_components(_saved_index_path(store, project, profile), require_references=references)
        if ready:
            _check_saved_source(store, project)
    except (OSError, ValueError):
        ready = {}
    return {component: "ready" if component in ready else "needs_preparation" for component in wanted}


def _reuse_components(
    destination: Path, staging: Path, *, require_references: bool, check: Callable[[], None],
) -> set[str]:
    try:
        previous, components = _usable_hybrid_components(destination, require_references=require_references)
    except (OSError, ValueError):
        return set()
    reused = set()
    for component, paths in components.items():
        for name in paths:
            check()
            source = previous / name
            stamp = _SavedFiles._identity(source)
            point = staging / name
            point.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, point)
            if _SavedFiles._identity(source) != stamp:
                raise ValueError("saved hybrid component changed during reuse")
        reused.add(component)
    return reused


def _prepare_hybrid_index(
    destination: Path, files: _SavedFiles, project: SavedProjectVersion,
    profile: LibraryRetrievalProfile, snapshot: CorpusSnapshot,
    bundles: tuple[ParagraphRepresentationBundle, ...], provider: EmbeddingProvider,
    cancellation: Event, check: Callable[[], None], *, read_only_passage_cache: Path | None = None,
) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    if destination.resolve(strict=True) != destination:
        raise ValueError("saved hybrid index destination is unsafe")
    try:
        current = _hybrid_index_directory(destination, require_references=profile.reference_traversal_policy is not None)
        opened = _open_project_index(current, project, profile, snapshot, bundles, check)
        opened.index.close()
        corpus = _SavedCorpus(current, files)
        corpus.pinned_snapshot = snapshot
        _verify_saved_dense_index(corpus, profile, provider, cancellation)
        if profile.reference_traversal_policy is not None:
            open_internal_reference_runtime(corpus, retrieval_profile=profile, resolver_profile_digest="")
        return opened.index.index_path
    except (OSError, ValueError, sqlite3.DatabaseError):
        pass

    with TemporaryDirectory(prefix=".prepare-", dir=destination) as work:
        staging = Path(work) / "index"
        reused = _reuse_components(
            destination, staging, require_references=profile.reference_traversal_policy is not None,
            check=check,
        )
        if "keyword" not in reused:
            prepare_persistent_lexical_index(snapshot, profile, paragraph_bundles=bundles, root=staging)
            index, = staging.glob("*.sqlite3")
            (staging / "manifest.json").write_text(json.dumps({
                "file": index.name, "sha256": _file_digest(index, check),
            }), encoding="utf-8")
        index, = staging.glob("*.sqlite3")
        corpus = _SavedCorpus(staging, files)
        corpus.pinned_snapshot = snapshot
        if "semantic" not in reused:
            assert profile.learned_index_profile_id is not None
            profiles = learned_index_profile_bundle_by_id(profile.learned_index_profile_id)
            if not files.project_dense_index(
                staging, snapshot.generation.generation_id, profiles.index.digest,
            ):
                build_dense_index_for_active_snapshot(
                    corpus, profiles=profiles, provider=provider, cancellation=cancellation,
                    read_only_passage_cache=read_only_passage_cache,
                )
        if profile.reference_traversal_policy is not None:
            if "internal_references" not in reused:
                files.project_reference_inputs(staging, snapshot.generation.generation_id)
                build_internal_reference_base_for_active_snapshot(
                    corpus, progress=lambda _update: check(),
                )
            open_internal_reference_runtime(corpus, retrieval_profile=profile, resolver_profile_digest="")
        _verify_saved_dense_index(corpus, profile, provider, cancellation)
        probe = _open_project_index(staging, project, profile, snapshot, bundles, check)
        probe.index.close()
        files.require_read_files_unchanged()
        check()
        signature = {
            item.relative_to(staging).as_posix(): list(_SavedFiles._identity(item))
            for item in (index, staging / "manifest.json", *(staging / "indexes").rglob("*"))
            if item.is_file() or item.is_symlink()
        }
        (staging / "READY.json").write_text(
            json.dumps({"subject": destination.name, "files": signature}), encoding="utf-8",
        )
        revision = uuid4().hex
        published = destination / revision
        staging.rename(published)
        pointer = Path(work) / "CURRENT"
        pointer.write_text(revision, encoding="ascii")
        os.replace(pointer, destination / "CURRENT")
        return published / index.name


def _verify_saved_dense_index(
    corpus: _SavedCorpus, profile: LibraryRetrievalProfile, provider: EmbeddingProvider,
    cancellation: Event,
) -> None:
    indexes = PersistentLearnedDenseIndexStore(corpus.root, maximum_open_indexes=1)
    try:
        open_learned_dense_runtime(
            corpus, retrieval_profile=profile, provider=provider,
            index_store=indexes, cancellation=cancellation,
        )
    finally:
        indexes.close()


def _lexical_index_receipt(directory: Path) -> tuple[Path, str]:
    manifest = directory / "manifest.json"
    _regular_index_file(manifest, 4096)
    record = json.loads(manifest.read_bytes())
    if not isinstance(record, dict):
        raise ValueError("saved search index manifest is malformed")
    file = record.get("file")
    if not isinstance(file, str) or Path(file).name != file or not file.endswith(".sqlite3"):
        raise ValueError("saved search index has an unsafe filename")
    digest = record.get("sha256")
    if not isinstance(digest, str):
        raise ValueError("saved search index has no receipt digest")
    return directory / file, digest


def _verified_index_file(
    directory: Path, check: Callable[[], None],
) -> tuple[Path, tuple[int, ...]]:
    index, digest = _lexical_index_receipt(directory)
    _regular_index_file(index, 4_000_000_000)
    identity = _SavedFiles._identity(index)
    if _file_digest(index, check) != digest or _SavedFiles._identity(index) != identity:
        raise ValueError("saved search index differs from its receipt")
    return index, identity


@dataclass(frozen=True)
class _Passage:
    project: SavedProjectVersion
    document: StoredDocument
    leaf: IndexedLeaf
    route: str = ""
    route_rank: int = 0
    expansion_rank: int = 0
    requirement_ids: tuple[str, ...] = ()
    # Rank of the selected hit within each requirement or material obligation's lane.
    requirement_ranks: tuple[tuple[str, int], ...] = ()
    # Lower tiers reserve a representative before filling the packet with neighbours.
    selection_priority: tuple[int, int] = (3, 0)
    table_companions: tuple[IndexedLeaf, ...] = ()


def _scoped_document_id(project: SavedProjectVersion, document_id: str) -> str:
    digest = canonical_digest([project.project_id, document_id])
    return f"document:{digest.removeprefix('sha256:')}"


def _scoped_leaf_key(project: SavedProjectVersion, leaf_id: str) -> str:
    return canonical_digest([project.project_id, project.version_id, leaf_id]).removeprefix("sha256:")


def _saved_citation_label(document_name: str, page_index: int | None) -> str:
    if page_index is None:
        return f"[{document_name}, publication details]"
    return f"[{document_name}, page {page_index + 1}]"


def legacy_saved_citation_bindings(
    answer_text: str, citations: tuple[CitationView, ...],
) -> tuple[QuestionCitationBinding, ...]:
    """Recover only the exact citation suffixes emitted by the older saved-answer renderer."""

    labels = {
        _saved_citation_label(citation.document_name, citation.page_index): citation.evidence_id
        for citation in citations
        if citation.page_index is not None
    }
    if not labels or len(labels) != len(citations):
        return ()

    bindings: list[QuestionCitationBinding] = []
    paragraphs: list[str] = []
    seen: set[str] = set()
    for paragraph in answer_text.split("\n\n"):
        evidence_ids: list[str] = []
        while paragraph:
            for label, evidence_id in labels.items():
                if paragraph == label or paragraph.endswith(" " + label):
                    evidence_ids.append(evidence_id)
                    paragraph = paragraph.removesuffix(label).removesuffix(" ")
                    break
            else:
                break
        if paragraph:
            paragraphs.append(paragraph)
        if evidence_ids:
            if not paragraphs:
                return ()
            text = "\n\n".join(paragraphs)
            ordered = tuple(dict.fromkeys(reversed(evidence_ids)))
            bindings.append(QuestionCitationBinding(
                unit_index=len(bindings), unit_text=text, unit_digest=text_digest(text), evidence_ids=ordered,
            ))
            seen.update(ordered)
            paragraphs.clear()
    return tuple(bindings) if not paragraphs and seen == set(labels.values()) else ()


def _source_key(passage: _Passage) -> str:
    return _scoped_leaf_key(passage.project, passage.leaf.leaf_id)


def _merge_ranked_topic_passages(groups: list[tuple[_Passage, ...]]) -> list[_Passage]:
    interleaved = (item for row in zip_longest(*groups) for item in row if item is not None)
    ranked = sorted(interleaved, key=lambda item: item.selection_priority)
    # A requirement shared by several topics spends its first slot once. A
    # different requirement can therefore survive even with many selected topics.
    best: dict[str, tuple[int, _Passage]] = {}
    for passage in ranked:
        for requirement, rank in passage.requirement_ranks:
            if requirement not in best or rank < best[requirement][0]:
                best[requirement] = rank, passage
    representatives = list({(item.project.project_id, item.leaf.leaf_id): item
                            for _, item in best.values()}.values())
    represented_ids = {(item.project.project_id, item.leaf.leaf_id) for item in representatives}
    return representatives + [item for item in ranked
                              if (item.project.project_id, item.leaf.leaf_id) not in represented_ids]


@dataclass(frozen=True)
class _TableSources:
    body: IndexedLeaf
    headers: tuple[IndexedLeaf, ...]
    labels: tuple[IndexedLeaf, ...]


@dataclass
class _ProjectIndex:
    project: SavedProjectVersion
    index: PersistentLocalIndexDocumentLexicalIndex
    identity: tuple[int, ...]
    paragraphs: Mapping[str, LocalIndexDocument]
    leaves: dict[str, IndexedLeaf]
    documents: dict[str, StoredDocument]
    snapshot: CorpusSnapshot
    hybrid_provider: LocalLibraryProvider | None = None
    dense_fallback: bool = False
    files: _SavedFiles | _WorkingCorpus | None = None
    corpus: DocumentLibraryStore | None = None
    supplemental_lexical: LocalLexicalIndex | None = None
    recent_context: dict[str, RepresentationArtifact] = field(default_factory=dict)

    # Keep only source-to-parent identities after the ranked context is replaced.
    parent_ids_by_leaf: dict[str, set[str]] = field(default_factory=dict)

    prose_navigation_by_document: dict[str, dict[str, tuple[str | None, str | None]]] = field(default_factory=dict)

    declared_continuations: dict[str, set[tuple[str, str]]] = field(default_factory=dict)
    split_word_lines: dict[str, tuple[IndexedLeaf, ...]] = field(default_factory=dict)
    pdf_original_fallbacks: dict[str, PdfOriginalFallbackReceipt | None] = field(default_factory=dict)
    read_together: Mapping[str, IndexedLeaf] = field(default_factory=dict)
    issued: dict[str, IndexedLeaf] = field(default_factory=dict)
    pinned_reading: Mapping[str, IndexedLeaf] | None = field(init=False, default=None, repr=False)

    def bind_reading(self, paragraphs: Mapping[str, IndexedLeaf]) -> None:
        from types import MappingProxyType

        if self.pinned_reading is not None or self.issued:
            raise ValueError("cannot change an established reading")
        self.pinned_reading = self.read_together = MappingProxyType(dict(paragraphs))

    def source(self, key: str) -> IndexedLeaf:
        """Only selected mapped paragraphs can accompany the request's original leaves."""
        return self.issued[key] if key in self.issued else self.leaves[key]

    def pdf_original_fallback(self, document: StoredDocument) -> PdfOriginalFallbackReceipt | None:
        if self.files is None:
            return None
        if document.document_id not in self.pdf_original_fallbacks:
            self.pdf_original_fallbacks[document.document_id] = self.files.pdf_original_fallback(document)
        return self.pdf_original_fallbacks[document.document_id]

    def native_continuation(self, previous: IndexedLeaf, following: IndexedLeaf) -> bool:
        if previous.modality != "paragraph" or following.modality != "paragraph":
            return False
        navigation = self.prose_navigation(previous.document_id)
        return (
            previous.document_id == following.document_id
            and navigation.get(previous.leaf_id, (None, None))[1] == following.leaf_id
            and (previous.leaf_id, following.leaf_id) in self.declared_continuations.get(previous.document_id, ())
        )

    def split_prose_companions(
        self, leaf: IndexedLeaf, *, reciprocal: bool = False,
    ) -> tuple[IndexedLeaf, ...]:
        """Find the other native passages of a sentence across verified prose boundaries."""
        if leaf.modality != "paragraph" or self.corpus is None:
            return ()
        navigation = self.prose_navigation(leaf.document_id)
        group = self.split_word_lines.get(leaf.leaf_id, ())
        if group and leaf not in group:
            return ()
        before, after = navigation.get(leaf.leaf_id, (None, None))
        if reciprocal:
            adjacent = {part.leaf_id for part in original_window(leaf, self.leaves, navigation, radius=1)}
            before = before if before in adjacent else None
            after = after if after in adjacent else None
        companions = {item.leaf_id: item for item in group if item != leaf}
        for left_id, right_id in ((before, leaf.leaf_id), (leaf.leaf_id, after)):
            if left_id is None or right_id is None:
                continue
            left, right = self.leaves[left_id], self.leaves[right_id]
            if (left.modality == right.modality == "paragraph"
                    and continues_unfinished_text(left.text, right.text, verified_prose=True,
                                                  declared_continuation=self.native_continuation(left, right))):
                other = left if right_id == leaf.leaf_id else right
                for part in self.split_word_lines.get(other.leaf_id, (other,)):
                    if part.leaf_id != leaf.leaf_id:
                        companions[part.leaf_id] = part
        return tuple(sorted(companions.values(), key=lambda item: item.source_order))

    def verified_continuation(self, artifact: RepresentationArtifact) -> bool:
        if not artifact.reference.source_leaf_ids:
            return False
        identity = artifact.reference.source_leaf_ids[0]
        leaf = self.leaves[identity]
        before, _ = self.prose_navigation(leaf.document_id).get(identity, (None, None))
        if before is None:
            return False
        previous = self.leaves[before]
        return (
            continues_unfinished_text(previous.text, leaf.text, verified_prose=(
                previous.modality == leaf.modality == "paragraph"
            ), declared_continuation=self.native_continuation(previous, leaf))
            and (artifact.retrieval_text or "").lstrip().startswith(leaf.text.strip()[:30])
        )

    def prose_navigation(self, document_id: str) -> dict[str, tuple[str | None, str | None]]:
        """Map authenticated parser neighbours to unique, page-specific source leaves."""
        if self.corpus is None:
            return {}
        if document_id not in self.prose_navigation_by_document:
            document = self.documents[document_id]
            ir = _load_retained_document_ir(self.corpus, document)
            neighbours = prose_neighbours(ir)
            pages = {item.element_id: item.page_index for item in ir.elements}
            by_element: dict[str, str | None] = {}
            document_leaves = [leaf for leaf in self.leaves.values() if leaf.document_id == document_id]
            for leaf in document_leaves:
                if len(leaf.element_ids) != 1:
                    continue
                element_id = leaf.element_ids[0]
                if element_id in neighbours and pages[element_id] == leaf.page_index:
                    by_element[element_id] = None if element_id in by_element else leaf.leaf_id
            self.declared_continuations[document_id] = {
                (left, right) for edge in ir.reading_order if edge.relation == "continuation"
                if (left := by_element.get(edge.from_element_id)) and (right := by_element.get(edge.to_element_id))
            }
            navigation = {
                leaf_id: (by_element.get(previous or ""), by_element.get(following or ""))
                for element_id, (previous, following) in neighbours.items()
                if (leaf_id := by_element.get(element_id)) is not None
            }
            layout = SourceLayout(ir, document_leaves)
            for start, end in layout.uncertain_turns(neighbours):
                left_id, right_id = by_element.get(start), by_element.get(end)
                if left_id and right_id:
                    navigation[left_id] = (navigation[left_id][0], None)
                    navigation[right_id] = (None, navigation[right_id][1])
            for group in layout.split_words(neighbours):
                if any(item.leaf_id not in navigation or item.leaf_id in self.split_word_lines
                       or self.leaves.get(item.leaf_id) != item for item in group):
                    continue
                left, right = group[0].leaf_id, group[1].leaf_id
                if navigation[left][1] not in (None, right) or navigation[right][0] not in (None, left):
                    continue
                navigation[left] = (navigation[left][0], right)
                navigation[right] = (left, navigation[right][1])
                for item in group:
                    self.split_word_lines[item.leaf_id] = group
            self.prose_navigation_by_document[document_id] = navigation
        return self.prose_navigation_by_document[document_id]

    rows_by_source_element: dict[tuple[str, int, str], list[IndexedLeaf]] | None = None
    table_composite_guard: RetainedTableCompositeGuard | None = None

    table_sources_by_element: dict[str, dict[str, _TableSources]] = field(default_factory=dict)

    def _table_witness(self, leaf: IndexedLeaf) -> tuple[IndexedLeaf, tuple[IndexedLeaf, ...]]:
        """Select separately citable table material with the same authenticated table identity."""
        if self.corpus is None or self.hybrid_provider is None or leaf.modality not in {"table", "table_cell"}:
            return leaf, ()
        if leaf.document_id not in self.table_sources_by_element:
            self.table_sources_by_element[leaf.document_id] = self._table_sources(leaf.document_id)
        bindings = self.table_sources_by_element[leaf.document_id]
        group = bindings.get(leaf.element_ids[0])
        if (group is None or group.body.generation_id != leaf.generation_id or group.body.page_index != leaf.page_index
                or not all(bindings.get(identity) is group for identity in leaf.element_ids)):
            return leaf, ()
        budget = self.hybrid_provider.profile.parent_context_budget_characters
        if leaf.modality == "table" or len(group.body.text) <= budget:
            primary, companions = group.body, group.labels
        else:
            primary, companions = leaf, (*group.headers, *group.labels)
        # Already ranked originals remain valid. Expansion spends only the remaining allowance.
        remaining = max(0, budget - len(primary.text))
        context = []
        for item in companions:
            if item.leaf_id != primary.leaf_id and len(item.text) <= remaining:
                context.append(item)
                remaining -= len(item.text)
        return primary, tuple(context)

    def _table_sources(self, document_id: str) -> dict[str, _TableSources]:
        if self.corpus is None:
            return {}
        ir = _load_retained_document_ir(self.corpus, self.documents[document_id])
        elements = {element.element_id: element for element in ir.elements}
        captions = resolve_table_captions(ir)
        table_captions = captions.declared | captions.inferred
        by_elements: dict[tuple[str, ...], list[IndexedLeaf]] = {}
        for source in self.leaves.values():
            if source.document_id == document_id:
                by_elements.setdefault(source.element_ids, []).append(source)

        def exact(ids: tuple[str, ...], text: str, page: int) -> IndexedLeaf | None:
            matches = [item for item in by_elements.get(ids, ()) if item.text == text and item.page_index == page]
            return matches[0] if len(matches) == 1 else None

        bindings = {}
        for table in ir.tables:
            original = elements[table.element_id]
            body = exact((table.element_id,), (original.text or "").strip(), table.page_index)
            if (body is None or body.modality != "table" or original.requires_review
                    or original.extraction_assurance.value == "unverified"
                    or any(elements[cell.element_id].requires_review for cell in table.cells)):
                continue
            label_kinds: dict[str, set[ElementType]] = {}
            caption = table_captions.get(table.element_id)
            if caption is not None:
                label_kinds[caption.element_id] = {caption.element_type}
            for identity in table.footnote_element_ids:
                if identity not in label_kinds:
                    label_kinds[identity] = {ElementType.footnote}
            labels = []
            for identity, kinds in label_kinds.items():
                element = elements.get(identity)
                if (element is None or element.element_type not in kinds
                        or element.requires_review or element.extraction_assurance.value == "unverified"):
                    continue
                label = exact((identity,), (element.text or "").strip(), table.page_index)
                if label and label.generation_id == body.generation_id and label.modality == element.element_type.value:
                    labels.append(label)
            header_rows: list[tuple[IndexedLeaf, ...]] = []
            rows: dict[int, list[TableCell]] = {}
            for cell in table.cells:
                rows.setdefault(cell.row_index, []).append(cell)
            for row_index in sorted(rows):
                cells = sorted(rows[row_index], key=lambda c: c.column_index)
                populated = [cell for cell in cells if cell.text.strip()]
                if not populated:
                    continue
                if any(not cell.is_header for cell in populated):
                    break
                if any(elements[c.element_id].text != c.text or elements[c.element_id].extraction_assurance.value == "unverified" for c in populated):
                    break
                row = exact(tuple(c.element_id for c in cells), " | ".join(c.text.strip() for c in populated), table.page_index)
                if row and row.generation_id == body.generation_id and row.modality == "table_cell":
                    header_rows.append((row,))
                else:
                    singles = [exact((c.element_id,), c.text.strip(), table.page_index) for c in populated]
                    verified = tuple(item for item in singles if item is not None and item.generation_id == body.generation_id and item.modality == "table_cell")
                    if len(verified) == len(singles):
                        header_rows.append(verified)
            # Most specific column labels precede broader groups when slots are scarce.
            group = _TableSources(body, tuple(item for row in reversed(header_rows) for item in row), tuple(labels))
            bindings[table.element_id] = group
            for cell in table.cells:
                bindings[cell.element_id] = group
        return bindings

    def _complete_row(self, leaf: IndexedLeaf) -> IndexedLeaf:
        """Prefer a uniquely bound complete row that contains this cell's exact elements."""
        if leaf.modality != "table_cell":
            return leaf
        if self.rows_by_source_element is None:
            self.rows_by_source_element = {}
            for row in self.leaves.values():
                if row.modality == "table_cell" and row.routing_context[-1:] == ("Complete row",):
                    for element in row.element_ids:
                        key = (row.document_id, row.page_index, element)
                        self.rows_by_source_element.setdefault(key, []).append(row)
        matches = [row for row in self.rows_by_source_element.get(
            (leaf.document_id, leaf.page_index, leaf.element_ids[0]), (),
        ) if set(leaf.element_ids) <= set(row.element_ids)
            and (self.table_composite_guard is None or self.table_composite_guard.permits(row))]
        if not matches:
            return leaf
        # A reviewed enriched row can contain its legacy alternative. Two
        # incomparable rows (e.g. from a vertically merged cell) are ambiguous.
        maximal = max(matches, key=lambda row: len(row.element_ids))
        if all(row == maximal or set(row.element_ids) < set(maximal.element_ids) for row in matches):
            return maximal
        return leaf

    def prose_neighbourhood(
        self, leaf: IndexedLeaf, *, generation_id: str,
    ) -> tuple[tuple[_Passage, RepresentationArtifact], ...]:
        if leaf.modality not in {"paragraph", "list_item", "recommendation"}:
            return ()
        navigation = self.prose_navigation(leaf.document_id)
        if self.issued:
            from super_rag.ragi.direct_paragraphs import reading_links

            navigation = reading_links(self, navigation)
        if leaf.leaf_id not in navigation:
            return ()
        document = self.documents[leaf.document_id]

        def locator(leaf_id: str | None) -> str | None:
            return "saved-prose:" + _scoped_leaf_key(self.project, leaf_id) if leaf_id else None

        neighbourhood = []
        for leaf_id in (leaf.leaf_id, *navigation[leaf.leaf_id]):
            if leaf_id is None:
                continue
            neighbour = self.source(leaf_id)
            scoped_leaf_id = "leaf:" + _scoped_leaf_key(self.project, leaf_id)
            artifact, = build_text_representations(
                RepresentationSource(
                    generation_id=generation_id, source_leaf_id=scoped_leaf_id,
                    document_title=document.original_name, source_text=neighbour.text, access_scope=("public",),
                ),
                include_contextual_prefix=False, include_late_chunk=False,
            )
            before, after = navigation[leaf_id]
            artifact = artifact.model_copy(update={
                "reference": artifact.reference.model_copy(update={"representation_id": locator(leaf_id)}),
                "previous_representation_id": locator(before), "next_representation_id": locator(after),
                "source_element_ids": neighbour.element_ids, "page_indexes": (neighbour.page_index,),
            })
            neighbourhood.append((_Passage(self.project, document, neighbour), artifact))
        return tuple(neighbourhood)

    def exact_passages(
        self, observation: RetrievalObservation, *, query: str | None = None,
        scoped_correction: bool = False,
    ) -> tuple[_Passage, ...]:
        provider = self.hybrid_provider
        if provider is None:
            return ()
        if self.files is not None:
            self.files.require_read_files_unchanged()
        if observation.diagnostics.get("reference_resolution_method") != "printed_caption":
            self.recent_context.update(
                (item.reference.representation_id, item) for item in observation.retrieval_context
            )
        for representation_id in set(observation.candidate_representation_id_by_source_leaf_id.values()):
            parent = provider.structural_parent(representation_id)
            if parent is not None:
                for original in parent.reference.source_leaf_ids:
                    self.parent_ids_by_leaf.setdefault(original, set()).add(parent.reference.representation_id)
        for parent in observation.retrieval_context:
            if parent.child_representation_ids:
                for original in parent.reference.source_leaf_ids:
                    self.parent_ids_by_leaf.setdefault(original, set()).add(parent.reference.representation_id)
        candidate_ids = set(observation.candidate_source_leaf_ids)
        closures = {
            source.leaf_id: provider.exact_constituent_ids(observation, source)
            for source in observation.source_leaves
            if query is None or not candidate_ids or source.leaf_id in candidate_ids
        }
        originals = dict.fromkeys(item for group in closures.values() for item in group if item in self.leaves)
        passages = {
            item: _Passage(self.project, self.documents[self.leaves[item].document_id], self.leaves[item],
                           expansion_rank=position)
            for position, item in enumerate(originals, start=1)
        }
        if query is None:
            for key, passage in passages.items():
                if passage.leaf.modality == "table":
                    _, companions = self._table_witness(passage.leaf)
                    passages[key] = replace(passage, table_companions=companions)
            return tuple(passages.values())

        # The underlying provider authenticates the whole parent. Its ranked hit,
        # however, identified a particular child, or a directly indexed table cell.
        # Keep one exact constituent of each selected hit ahead of surrounding prose.
        requirements = observation.diagnostics.get("requirement_lane_contributions", {})
        pools = dict(observation.diagnostics.get("requirement_evidence_pools", requirements))
        plan = getattr(provider, "question_requirement_plan", None)
        if plan is not None:
            material_ids = {item.requirement_id for item in plan.requirements if item.material}
            pools = {key: hits for key, hits in pools.items() if key in material_ids}
            obligations = observation.diagnostics.get("obligation_evidence_pools", {})
            pools.update({item.obligation_id: obligations.get(item.obligation_id, ())
                          for item in plan.retrieval_obligations if item.materiality.value == "material"})
        pools.update(observation.diagnostics.get("material_lane_pools", {}))
        query_terms = set(_tokens(query))
        kind_counts: Counter[str] = Counter()
        routes = observation.diagnostics.get("selected_routes", ())
        if scoped_correction and not observation.diagnostics.get("reranker_observation"):
            # The lexical protection in fusion can consume a small corrective packet.
            # Keep its first paragraph, then give already selected semantic hits a turn
            # before expanding the paragraphs into complete, citable source groups.
            paragraph_routes = {r["index_document_id"]: r for r in routes if r["route"] == "paragraph_child"}
            dense_ids = (
                hit["index_document_id"]
                for lane in observation.diagnostics.get("learned_dense_observations", ())
                for hit in lane["hits"] if hit["index_document_id"] in paragraph_routes
            )
            balanced = dict.fromkeys(
                identity for pair in zip_longest(paragraph_routes, dense_ids) for identity in pair if identity
            )
            ordered_paragraphs = iter(paragraph_routes[identity] for identity in balanced)
            routes = [next(ordered_paragraphs) if r["route"] == "paragraph_child" else r for r in routes]
        for route in routes:
            identity, kind = route["index_document_id"], route["route"]
            kind_counts[kind] += 1
            ids = tuple(dict.fromkeys(
                item for source in route["source_leaf_ids"] for item in closures.get(source, ())
                if item in passages
            ))
            if not ids:
                continue
            child = self.paragraphs.get(identity) if kind != "source_leaf" else None
            child_ids = set(child.source_leaf_ids) if child is not None else set()
            eligible = [item for item in ids if item in child_ids] or list(ids)
            representative = (eligible[0] if len(eligible) == 1 else max(
                eligible, key=lambda item: len(query_terms.intersection(_tokens(self.leaves[item].text))),
            ))
            served = tuple(key for key, hits in requirements.items() if identity in hits)
            ranks = tuple((key, hits.index(identity) + 1) for key, hits in pools.items() if identity in hits)
            if kind == "source_leaf":
                complete, companions = self._table_witness(self._complete_row(self.leaves[representative]))
                if complete.leaf_id != representative:
                    representative = complete.leaf_id
                    ids = tuple(dict.fromkeys((representative, *ids)))
                    passages.setdefault(representative, _Passage(
                        self.project, self.documents[complete.document_id], complete,
                        expansion_rank=len(passages) + 1,
                    ))
                if companions:
                    passages[representative] = replace(passages[representative], table_companions=companions)
            leads_requirement = any(rank == 1 for _, rank in ranks)
            position = kind_counts[kind]
            for item in ids:
                priority = (
                    (0 if leads_requirement or position == 1 else 1, position)
                    if item == representative else (2, position)
                )
                prior = passages[item]
                passages[item] = replace(
                    prior, requirement_ids=tuple(dict.fromkeys((*prior.requirement_ids, *served))),
                    requirement_ranks=(*prior.requirement_ranks, *(ranks if item == representative else ())),
                    **({"route": kind, "route_rank": route["rank"], "selection_priority": priority}
                       if priority < prior.selection_priority else {}),
                )
        for position, leaf_id in enumerate(observation.diagnostics.get("explicit_table_composite_leaf_ids", ()), 1):
            if leaf_id in passages:
                prior = passages[leaf_id]
                priority = (0 if position == 1 else 1, position)
                if priority < prior.selection_priority:
                    passages[leaf_id] = replace(prior, route="explicit_table", route_rank=position,
                                                selection_priority=priority)
        return tuple(sorted(passages.values(), key=lambda passage: passage.selection_priority))

    def search(
        self, query: str, *, top_k: int, should_stop: Callable[[], bool],
        allowed_scoped_document_ids: frozenset[str] = frozenset(),
        corrective: bool = False,
    ) -> tuple[_Passage, ...]:
        if _SavedFiles._identity(self.index.index_path) != self.identity:
            raise ValueError("saved search index changed before search")
        document_ids = None
        if allowed_scoped_document_ids:
            document_ids = frozenset(
                identity for identity in self.documents
                if _scoped_document_id(self.project, identity) in allowed_scoped_document_ids
            )
            if not document_ids:
                return ()
        if self.hybrid_provider is not None:
            provider = self.hybrid_provider
            if corrective:
                observation = provider.retrieve_corrective_scoped(
                    query, generation=self.snapshot.generation,
                    allowed_document_ids=document_ids or frozenset(self.documents),
                )
            elif document_ids is not None:
                observation = provider.retrieve_scoped(
                    query, generation=self.snapshot.generation, allowed_document_ids=document_ids,
                )
            else:
                observation = provider.retrieve(query, generation=self.snapshot.generation)
            if should_stop():
                raise ProjectSearchBudgetError("saved-project retrieval window closed")
            if _SavedFiles._identity(self.index.index_path) != self.identity:
                raise ValueError("saved search index changed during hybrid search")
            self.dense_fallback |= bool(observation.diagnostics.get("learned_dense_fallback", {}).get("used"))
            return self.exact_passages(observation, query=query, scoped_correction=corrective and len(allowed_scoped_document_ids) == 1)
        hits = self.index.search(
            query, top_k=top_k, should_stop=should_stop, allowed_document_ids=document_ids,
        )
        if _SavedFiles._identity(self.index.index_path) != self.identity:
            raise ValueError("saved search index changed during search")
        passages = []
        for hit in hits:
            if should_stop():
                raise ProjectSearchBudgetError("saved-project retrieval window closed")
            paragraph = self.paragraphs[hit.index_document_id]
            leaves = tuple(self.leaves[leaf_id] for leaf_id in paragraph.source_leaf_ids)
            if any(leaf.document_id != paragraph.document_id for leaf in leaves):
                raise ValueError("saved paragraph search returned a leaf from another document")
            ranked = LocalLexicalIndex(leaves).search(query, top_k=1)
            leaf = self.leaves[ranked[0].leaf_id] if ranked else leaves[0]
            passages.append(_Passage(self.project, self.documents[leaf.document_id], leaf))
        # Some authenticated leaves (including references and headings) have no
        # paragraph child. Let them compete for the same bounded result slots.
        if self.supplemental_lexical is not None:
            extra = self.supplemental_lexical
            eligible = frozenset(
                item.document_id for item in extra.leaves
                if document_ids is None or item.document_id in document_ids
            )
            if eligible:
                for match in extra.search(query, top_k=top_k, allowed_document_ids=eligible):
                    leaf = self.leaves[match.leaf_id]
                    passages.append(_Passage(self.project, self.documents[leaf.document_id], leaf))
                terms = set(_tokens(query))
                passages.sort(key=lambda item: -len(terms.intersection(_tokens(item.leaf.text))))
                if should_stop():
                    raise ProjectSearchBudgetError("keyword retrieval window closed")
                return tuple(passages[:top_k])
        return tuple(passages)


def _open_project_index(
    directory: Path,
    project: SavedProjectVersion,
    profile: LibraryRetrievalProfile,
    snapshot: CorpusSnapshot,
    bundles: tuple[ParagraphRepresentationBundle, ...],
    check: Callable[[], None],
) -> _ProjectIndex:
    leaves = {leaf.leaf_id: leaf for leaf in snapshot.leaves}
    paragraphs = _paragraph_index_documents(bundles, mode=profile.paragraph_mode, source_leaves=leaves)
    index_path, identity = _verified_index_file(directory, check)
    index = PersistentLocalIndexDocumentLexicalIndex(
        index_path=index_path,
        documents=paragraphs,
        configuration=_effective_paragraph_lexical_configuration(profile, bundles),
        cache_key=_index_cache_key(snapshot, profile),
        generation_id=snapshot.generation.generation_id,
        persistence_key=persistent_lexical_profile_digest(snapshot, profile),
        immutable=True,
    )
    try:
        if _SavedFiles._identity(index_path) != identity:
            raise ValueError("saved search index changed while opening")
    except (OSError, ValueError):
        index.close()
        raise
    return _ProjectIndex(
        project, index, identity, paragraphs, leaves,
        {document.document_id: document for document in snapshot.documents}, snapshot,
    )


class _SearchCancellation(Event):
    def __init__(self, should_stop: Callable[[], bool]) -> None:
        super().__init__()
        self._should_stop = should_stop

    def is_set(self) -> bool:
        return super().is_set() or self._should_stop()


def saved_chat_generation(scope: ChatProjectScope) -> GenerationRef:
    digest = canonical_digest([project.model_dump(mode="json") for project in scope.projects])
    return GenerationRef(
        generation_id=f"project-scope:{digest.removeprefix('sha256:')}",
        manifest_digest=digest, corpus_root_digest=digest, activation_sequence=0,
    )


def _reference_for_question(
    runtime: InternalReferenceRuntime, resources: ExitStack, *, isolated: bool,
) -> InternalReferenceRuntime:
    """Keep a study's semantic choices local to the question using the normal cache checks."""
    if not isolated or runtime.store is None:
        return runtime
    # Opening the real catalogue above verified the source, structure and
    # generation. Only the decisions about ambiguous mentions are disposable.
    temporary = resources.enter_context(TemporaryDirectory(prefix="ragi-reference-"))
    return replace(runtime, store=InternalReferenceArtifactStore(Path(temporary)))


class SavedProjectSearch:
    """One retrieval provider whose entire authority comes from the pinned scope."""

    name = "saved-project-search"

    def __init__(
        self,
        store: KnowledgeBodyStore,
        scope: ChatProjectScope,
        *,
        profile: LibraryRetrievalProfile,
        top_k: int,
        budget: RequestBudget,
        cancellation: CancellationToken,
        resources: ExitStack,
        embedding_provider: EmbeddingProvider | None = None,
        resolver_profile_digest: str = "",
        fallback_profile: LibraryRetrievalProfile | None = None,
        progress: QuestionProgressCallback | None = None,
        final_evidence_limit: int | None = None,
        discovery_limit: int = 0,
        working: WorkingGeneration | None = None,
        single_chat: bool = False,
        isolated_study: bool = False,
        surrounding_prose: bool = False,
        presentation: PassageOrder | None = None,
    ) -> None:
        self.guidance: GuidedQuestion | None = None
        self.full_text_guidance: Guidance | None = None
        self._evidence_guard: Callable[[], None] | None = None
        self.initial_evidence_queries: dict[str, frozenset[str]] = {}
        self._presentation = presentation if single_chat else None
        self._surrounding_prose = single_chat and surrounding_prose
        self._statement_context: Catalogue | None = None
        self._direct_session: EvidenceSession | None = None
        self._paragraph_bytes = 0
        self._paper_groups: tuple[tuple[str, ...], ...] = ()
        self._paper_added = False
        self._working = working
        self._single_chat = single_chat
        self._isolated_study = isolated_study
        self._store = store
        self._embedding_provider = embedding_provider
        self._resolver_profile_digest = resolver_profile_digest
        self._fallback_profile = fallback_profile
        self._projects = scope.projects
        self._profile = profile
        self._top_k = top_k
        self._final_evidence_limit = min(top_k, final_evidence_limit) if final_evidence_limit else top_k
        self._discovery_limit = min(top_k, discovery_limit, PASSAGE_LIMIT)
        self._clock = cancellation.time_extension.search_clock if cancellation.time_extension else monotonic
        self._search_seconds = (budget.total_ms - budget.synthesis_reserve_ms) / 1000
        self._deadline = self._project_deadline = self._clock() + self._search_seconds
        self._requirement_plan: QuestionRequirementPlan | None = None
        self._progress = progress
        self._lock = Lock()
        self._stopped = Event()
        self._project_cancellation = _SearchCancellation(self._should_stop)
        self._round_limit = budget.max_retrieval_rounds
        self._round = 0
        self._structural_selected_count = 0
        self._publication_selected_count = 0
        self._cancellation = cancellation
        self._resources = resources
        self._indexes: dict[str, _ProjectIndex] = {}
        self._status: dict[str, ProjectSearchOutcome] = {}
        self._counts: dict[str, int] = {}
        self.reading_report: TopicSearchReading | None = None
        self.search_calls: Counter[str] = Counter()
        self.citations: dict[str, CitationView] = {}
        self._candidate_evidence_ids: set[str] = set()
        self._publication_owners: dict[str, str] = {}
        self._origins: dict[str, set[str]] = {}
        self._refinement_projects: dict[str, SavedProjectVersion | None] = {}
        self.generation = saved_chat_generation(scope)
        self.history_states: dict[str, CurrentSourceState] = {}

    def _passage_identity(self, passage: _Passage) -> str:
        if not self._single_chat:
            return passage.document.raw_digest
        # Two indexes of the same PDF may surface different relevant passages.
        # Use the original location as well as the bytes to identify duplicates.
        leaf = passage.leaf
        return canonical_digest([
            passage.document.raw_digest, leaf.page_index, leaf.element_ids,
            leaf.region_ids, leaf.content_digest,
        ])

    def _should_stop(self) -> bool:
        if self._stopped.is_set() or self._cancellation.cancelled:
            return True
        extension = self._cancellation.time_extension
        if extension is not None:
            return not extension.allow_search(self._project_deadline)
        return self._clock() >= self._project_deadline

    def _check(self) -> None:
        if self._should_stop():
            raise ProjectSearchBudgetError("saved-project retrieval window closed")

    def answer_citations(
        self, result: DeterministicRunResult,
    ) -> tuple[tuple[CitationView, ...], dict[str, set[str]]]:
        outcome = result.terminal_outcome
        for opened in self._indexes.values():
            if opened.files is not None:
                opened.files.require_read_files_unchanged()
        citations = tuple(self.citations[evidence_id] for evidence_id in outcome.evidence_ids)
        if not outcome.answer_text:
            return citations, {}
        sources = {}
        for citation in citations:
            project = citation.saved_project
            index = self._indexes.get(project.project_id) if project else None
            leaf = (index.leaves.get(citation.source_leaf_id) or index.issued.get(citation.source_leaf_id)
                    if index and index.project == project else None)
            if index and index.project == project and project is not None:
                text = saved_source_text(citation, index.documents.get(citation.document_id), leaf)
                if text and citation.evidence_id == f"source-leaf:{_scoped_leaf_key(project, citation.source_leaf_id)}":
                    sources[citation.evidence_id] = text
        projections = reviewed_passage_projections(result, sources)
        contexts = reviewed_source_context_ranges(result, sources)
        displayed = []
        for citation in citations:
            eid = citation.evidence_id
            view = projections.get(eid)
            displayed.append(render_citation(
                citation, sources.get(eid), view.ranges if view else (), reviewed_range=contexts.get(eid),
            ))
        return tuple(displayed), {eid: view.visible_quotes for eid, view in projections.items()}

    def finish(self) -> None:
        self._stopped.set()
        with self._lock:
            self._resources.close()

    def _open(
        self, project: SavedProjectVersion, *, profile: LibraryRetrievalProfile | None = None,
    ) -> _ProjectIndex | None:
        profile = profile or self._profile
        files: _WorkingCorpus | _SavedFiles
        corpus: DocumentLibraryStore
        if self._working is not None and self._working.project_id == project.project_id:
            if (self._working.as_project(project).manifest_digest != project.manifest_digest
                    and not self._working.matches_saved(self._store, project)):
                raise SelectionChangedError("working_source_mismatch")
            files = _WorkingCorpus(self._store, self._working)
            corpus = files
            snapshot = files.pinned_snapshot
            directory = files.root
            bundles = files.load_paragraph_bundles(snapshot)
            leaves = {leaf.leaf_id: leaf for leaf in snapshot.leaves}
            paragraphs = _paragraph_index_documents(bundles, mode=profile.paragraph_mode, source_leaves=leaves)
            lexical = PersistentLocalIndexDocumentLexicalIndex.open_or_build(
                root=directory / "indexes" / "paragraph-bm25", documents=paragraphs,
                configuration=_effective_paragraph_lexical_configuration(profile, bundles),
                cache_key=_index_cache_key(snapshot, profile),
                generation_id=snapshot.generation.generation_id,
                persistence_key=persistent_lexical_profile_digest(snapshot, profile),
                cancellation=self._project_cancellation,
            )
            self._resources.callback(lexical.close)
            opened = _ProjectIndex(
                project, lexical, _SavedFiles._identity(lexical.index_path), paragraphs, leaves,
                {doc.document_id: doc for doc in snapshot.documents}, snapshot,
            )
        else:
            files = _SavedFiles(self._store, project, self._check)
            if project.corpus_generation_id is None:
                return None
            saved = _SavedCorpus(files.body, files)
            snapshot = saved.load_snapshot(project.corpus_generation_id)
            bundles = saved.load_paragraph_bundles(snapshot)
            directory = _saved_index_path(self._store, project, profile)
            if profile.learned_index_profile_id is not None:
                directory = _hybrid_index_directory(directory, require_references=profile.reference_traversal_policy is not None)
            opened = _open_project_index(directory, project, profile, snapshot, bundles, self._check)
            self._resources.callback(opened.index.close)
            saved = _SavedCorpus(directory, files)
            saved.pinned_snapshot = snapshot
            corpus = saved
        opened.files = files
        if self._direct_session and self._direct_session.direct_answer in direct_modes.MAPPED and len(self._projects) == 1:
            from super_rag.ragi.direct_paragraphs import catalogue

            self._check()
            if self._direct_session.direct_answer in direct_modes.DISPLAYS:
                opened.corpus = corpus
            opened.bind_reading(catalogue(snapshot, bundles))
            self._check()
        if profile.learned_index_profile_id is None:
            if not self._single_chat:
                return opened
            if (self._statement_context is not None or opened.read_together
                    or (self._direct_session and self._direct_session.direct_answer == "primary")):
                # A lexical lookup still has an authenticated original in these copies.
                # The opt-in reader needs its parser map to check any proposed neighbour.
                opened.corpus = corpus
            covered = {leaf for doc in opened.paragraphs.values() for leaf in doc.source_leaf_ids}
            remaining = tuple(leaf for leaf in snapshot.leaves if leaf.leaf_id not in covered)
            if remaining:
                opened.supplemental_lexical = LocalLexicalIndex(remaining)
            return opened
        if self._embedding_provider is None:
            raise ValueError("hybrid search requires a configured embedding provider")
        dense_store = PersistentLearnedDenseIndexStore(directory, maximum_open_indexes=1)
        self._resources.callback(dense_store.close)
        dense = open_learned_dense_runtime(
            corpus, retrieval_profile=profile, provider=self._embedding_provider,
            index_store=dense_store, cancellation=self._project_cancellation,
        )
        reranker = (
            replace(
                open_learned_reranker_runtime(retrieval_profile=profile),
                cancellation=self._project_cancellation,
            )
            if profile.reranker_profile is not None else None
        )
        def open_references():
            runtime = open_internal_reference_runtime(
                corpus, retrieval_profile=profile, resolver_profile_digest=self._resolver_profile_digest,
            )
            return _reference_for_question(runtime, self._resources, isolated=self._isolated_study)

        opened.corpus = corpus
        opened.table_composite_guard = RetainedTableCompositeGuard(corpus, snapshot)
        opened.hybrid_provider = LocalLibraryProvider(
            snapshot, top_k=self._top_k, profile=profile, paragraph_bundles=bundles,
            learned_dense_runtime=dense, learned_reranker_runtime=reranker,
            internal_reference_runtime_factory=(
                open_references if profile.reference_traversal_policy is not None else None
            ), cancellation=self._project_cancellation,
            prepared_paragraph_index=opened.index,
            verified_continuation=opened.verified_continuation, native_continuation=opened.native_continuation,
            table_composite_guard=opened.table_composite_guard,
            pdf_original_fallback=opened.pdf_original_fallback,
            plan_document_ids={
                _scoped_document_id(project, document_id): document_id
                for document_id in opened.documents
            },
            caption_discovery_enabled=caption_discovery_enabled_for_profile(profile),
            progress=self._progress,
        )
        if self._requirement_plan is not None:
            self._apply_plan(opened, self._requirement_plan)
        return opened

    def _index(self, project: SavedProjectVersion) -> _ProjectIndex | None:
        if self._status.get(project.project_id) == ProjectSearchOutcome.unavailable:
            return None
        index = self._indexes.get(project.project_id)
        if index is None:
            try:
                index = self._open(project)
            except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                fusion = self._profile.learned_fusion_profile
                if (
                    self._fallback_profile is None or fusion is None or
                    fusion.kind not in {FusionKind.protected_rrf, FusionKind.protected_ranked_rrf}
                ):
                    raise
                LOGGER.info("Using saved lexical fallback for %s: %s", project.version_id, type(exc).__name__)
                index = self._open(project, profile=self._fallback_profile)
                if index is not None:
                    index.dense_fallback = True
            if index is not None:
                self._indexes[project.project_id] = index
        return index

    def discover_structure(
        self, question: str,
    ) -> tuple[tuple[StructureDiscoveryRecord, ...], dict[str, str]]:
        self._deadline = self._clock() + self._search_seconds
        records: list[tuple[StructureDiscoveryRecord, ...]] = []
        documents: dict[str, str] = {}
        for offset, project in enumerate(self._projects):
            now = self._clock()
            self._project_deadline = now + max(0, self._deadline - now) / (len(self._projects) - offset)
            try:
                self._check()
                index = self._index(project)
            except TimeoutError:
                self._status[project.project_id] = ProjectSearchOutcome.budget_exhausted
                continue
            except (KeyError, OSError, ValueError, sqlite3.DatabaseError):
                self._status[project.project_id] = ProjectSearchOutcome.unavailable
                continue
            if index is None:
                continue
            records.append(tuple(record.model_copy(update={
                "record_id": "structure-record:" + canonical_digest(
                    [project.version_id, record.record_id]
                ).removeprefix("sha256:"),
                "generation_id": self.generation.generation_id,
                "document_id": _scoped_document_id(project, record.document_id),
                "source_leaf_id": (
                    f"leaf:{_scoped_leaf_key(project, record.source_leaf_id)}"
                    if record.source_leaf_id else None
                ),
            }) for record in discover_structure_records(
                snapshot=index.snapshot, user_query=question, allowed_access_scope=frozenset({"public"}),
            )))
            documents.update(
                (_scoped_document_id(project, document.document_id), document.original_name)
                for document in index.documents.values()
            )
        self._search_seconds = max(0, self._deadline - self._clock())
        interleaved = tuple(record for group in zip_longest(*records) for record in group if record)
        return interleaved[:12], documents

    def configure_plan(
        self, plan: QuestionRequirementPlan, progress: QuestionProgressCallback,
    ) -> None:
        self._requirement_plan = plan
        self._progress = progress
        for opened in self._indexes.values():
            self._apply_plan(opened, plan)

    @property
    def publication_records_available(self) -> bool:
        return any(
            document.publication is not None
            for index in self._indexes.values()
            for document in index.documents.values()
        )

    def _apply_plan(self, index: _ProjectIndex, plan: QuestionRequirementPlan) -> None:
        if index.hybrid_provider is None:
            return
        index.hybrid_provider.question_requirement_plan = plan
        index.hybrid_provider.semantic_authoritative = True
        index.hybrid_provider.progress = self._progress

    @property
    def initial_evidence_documents(self) -> frozenset[str]:
        return frozenset(
            _scoped_document_id(index.project, key)
            for index in self._indexes.values() for key in index.documents
        )

    def _record_initial_search(
        self, index: _ProjectIndex, query: str, allowed: frozenset[str],
    ) -> None:
        """Record each successful search on the documents the index actually queried."""
        mapping = {_scoped_document_id(index.project, key): key for key in index.documents}
        documents = frozenset(mapping)
        if allowed:
            documents &= allowed
        if index.hybrid_provider is None:
            lanes: tuple[tuple[str, frozenset[str]], ...] = ((query, documents),)
        else:
            from super_rag.library.provider import _paragraph_query_wave

            _, specs = _paragraph_query_wave(
                query=query, requirement_plan=index.hybrid_provider.question_requirement_plan,
                plan_document_ids=mapping,
            )
            lanes = tuple((
                lane.query,
                documents if lane.allowed_document_ids is None else frozenset(
                    key for key in documents if mapping[key] in lane.allowed_document_ids
                ),
            ) for lane in specs)
        for wording, scope in lanes:
            if scope:
                previous = self.initial_evidence_queries.get(wording, frozenset())
                self.initial_evidence_queries[wording] = previous | scope

    def _search(
        self, project: SavedProjectVersion, queries: tuple[str, ...],
        allowed_document_ids: frozenset[str],
        *,
        corrective: bool,
    ) -> tuple[_Passage, ...]:
        project_id = project.project_id
        if self._status.get(project_id) == ProjectSearchOutcome.unavailable:
            if self._evidence_guard:
                raise ValueError("unavailable study index")
            return ()
        passages: list[tuple[_Passage, ...]] = []
        try:
            self._check()
            index = self._index(project)
            if index is None:
                self._status[project_id] = ProjectSearchOutcome.no_evidence
                return ()
            self._counts[project_id] = self._counts.get(project_id, 0) + 1
            for query in (queries[:1] if index.hybrid_provider is not None else queries):
                self._check()
                method = "hybrid" if index.hybrid_provider else "bm25"
                self.search_calls[method] += 1
                passages.append(index.search(
                    query, top_k=self._top_k, should_stop=self._should_stop,
                    allowed_scoped_document_ids=allowed_document_ids, corrective=corrective,
                ))
                if self._evidence_guard and self._round == 1 and not corrective:
                    self._record_initial_search(index, query, allowed_document_ids)
        except TimeoutError:
            self._status[project_id] = ProjectSearchOutcome.budget_exhausted
            if self._evidence_guard or (self._discovery_limit and corrective):
                raise
        except (KeyError, OSError, ValueError, sqlite3.DatabaseError):
            self._status[project_id] = ProjectSearchOutcome.unavailable
            if self._evidence_guard or (self._discovery_limit and corrective):
                # A previously admitted index may have changed or lost access.
                raise
            return ()
        merged = tuple(passage for row in zip_longest(*passages) for passage in row if passage)
        if self._status.get(project_id) != ProjectSearchOutcome.budget_exhausted:
            if merged or project_id not in self._status:
                self._status[project_id] = (
                    ProjectSearchOutcome.searched if merged else ProjectSearchOutcome.no_evidence
                )
        return merged

    def _refinement_project(self, question_terms: list[str]) -> SavedProjectVersion | None:
        available = tuple(project for project in self._projects
                          if self._status.get(project.project_id) in {
                              ProjectSearchOutcome.searched, ProjectSearchOutcome.no_evidence,
                          } and project.corpus_generation_id is not None)
        if len(available) < 2:
            return None
        normalized = " " + " ".join(question_terms) + " "
        named = tuple(project for project in available
                      if (title := _tokens(project.title)) and " " + " ".join(title) + " " in normalized)
        if named:
            return named[0] if len(named) == 1 else None
        terms = {term for term in question_terms if term.isalpha() and len(term) >= 4}
        matches: dict[str, set[str]] = {project.project_id: set() for project in available}
        for evidence_id, citation in self.citations.items():
            if evidence_id not in self._candidate_evidence_ids:
                continue
            if citation.saved_project is not None and citation.saved_project.project_id in matches:
                matches[citation.saved_project.project_id].update(terms.intersection(_tokens(citation.excerpt)))
        counts = Counter(term for overlap in matches.values() for term in overlap)
        candidates = tuple(project for project in available
                           if sum(counts[term] == 1 for term in matches[project.project_id]) >= 2)
        return candidates[0] if len(candidates) == 1 else None

    def prepare_refinement(self, question: str) -> str | None:
        """Keep a focused search grounded in the selection or use a shared keyword query."""

        terms = _tokens(question)
        focus = self._refinement_project(terms)
        keywords = " ".join(dict.fromkeys(terms))
        query = f"{focus.title} {keywords}" if focus is not None else keywords
        if not query or len(query) > 8_000 or query.casefold() == question.casefold().strip():
            return None
        identity = query.casefold()
        if identity in self._refinement_projects:
            return None
        self._refinement_projects[identity] = focus
        return query

    def retrieve(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
        with self._lock:
            return self._retrieve(query, generation=generation)

    def retrieve_corrective(self, query: str, *, generation: GenerationRef) -> RetrievalObservation:
        with self._lock:
            return self._retrieve(query, generation=generation, corrective=True)

    def retrieve_scoped(
        self, query: str, *, generation: GenerationRef, allowed_document_ids: frozenset[str],
    ) -> RetrievalObservation:
        with self._lock:
            return self._retrieve(
                query, generation=generation, allowed_document_ids=allowed_document_ids,
            )

    def retrieve_corrective_scoped(
        self, query: str, *, generation: GenerationRef, allowed_document_ids: frozenset[str],
    ) -> RetrievalObservation:
        with self._lock:
            return self._retrieve(
                query, generation=generation, allowed_document_ids=allowed_document_ids,
                corrective=True,
            )

    def retrieve_excluding(
        self, query: str, *, generation: GenerationRef, excluded_document_ids: frozenset[str],
    ) -> RetrievalObservation:
        """Search the other authenticated documents once, without widening an empty scope."""
        if not excluded_document_ids:
            return self.retrieve(query, generation=generation)
        with self._lock:
            return self._retrieve(
                query, generation=generation, corrective=True,
                excluded_document_ids=excluded_document_ids,
            )

    def _remaining_documents(self, excluded: frozenset[str]) -> dict[str, frozenset[str]]:
        # Identical documents in different Topics have distinct scoped identities.
        # Validate the whole exclusion before sending any query, even if no hits can remain.
        unknown = set(excluded)
        remaining = {}
        for i, project in enumerate(self._projects):
            now = self._clock()
            self._project_deadline = now + max(0, self._deadline - now) / (len(self._projects) - i)
            self._check()
            index = self._index(project)
            if index is None:
                continue
            if _SavedFiles._identity(index.index.index_path) != index.identity:
                raise ValueError("saved search index changed before exclusion")
            current = frozenset(_scoped_document_id(project, key) for key in index.documents)
            self._check()
            unknown.difference_update(current)
            if allowed := current - excluded:
                remaining[project.project_id] = allowed
        if unknown:
            raise ValueError("exclusion names documents outside the authenticated Topic scope")
        return remaining

    def _retrieve(
        self, query: str, *, generation: GenerationRef, corrective: bool = False,
        allowed_document_ids: frozenset[str] = frozenset(),
        excluded_document_ids: frozenset[str] = frozenset(),
    ) -> RetrievalObservation:
        if self._stopped.is_set():
            raise ProjectSearchBudgetError("saved-project search has already closed")
        if generation != self.generation:
            raise ValueError("retrieval requested a generation outside the saved-project scope")
        if self.guidance and self.guidance.copied(query, self.guidance.question):
            raise ValueError("guidance_in_shared_query")
        # The semantic runner charges a wave of corrective queries as a single round.
        if self._requirement_plan is None and self._round >= self._round_limit:
            raise ProjectSearchBudgetError("saved-project retrieval round limit reached")
        self._round += 1
        self._deadline = self._clock() + self._search_seconds
        initial = self._round == 1 and not corrective
        plan = self._requirement_plan if initial else None
        queries = tuple(dict.fromkeys((query, *(
            obligation.query_expansions[0] for obligation in plan.retrieval_obligations
        )))) if plan is not None else (query,)
        if plan is not None:
            report_question_progress(
                self._progress, stage=QuestionProgressStage.searching_documents,
                status=QuestionProgressStatus.started,
                safe_message="Searching the selected saved topics for the reviewed requirements.",
            )
        # Every project gets an initial share. A refinement checks its focus first
        # and can still use the other projects when that search supplies no evidence.
        focus = self._refinement_projects.get(query.casefold()) if corrective else None
        projects = self._projects if focus is None else (
            focus, *(project for project in self._projects if project != focus),
        )
        remaining = None
        calls_before = sum(self.search_calls.values())
        if excluded_document_ids:
            if allowed_document_ids or not corrective:
                raise ValueError("inconsistent saved document constraints")
            remaining = self._remaining_documents(excluded_document_ids)
            projects = tuple(p for p in projects if p.project_id in remaining)
        attempted = []
        groups = []
        for index in self._indexes.values():
            index.recent_context.clear()
        for offset, project in enumerate(projects):
            now = self._clock()
            remaining_projects = len(projects) - offset
            self._project_deadline = now + max(0, self._deadline - now) / remaining_projects
            attempted.append(project.project_id)
            allowed = remaining[project.project_id] if remaining is not None else allowed_document_ids
            if self._evidence_guard:
                self._evidence_guard()
            passages = self._search(project, queries, allowed, corrective=corrective)
            if self._evidence_guard:
                self._evidence_guard()
            if self._direct_session and self._direct_session.direct_answer in direct_modes.LOOKUP:
                from super_rag.ragi.direct_search import prepare

                passages = prepare(self, self._direct_session, passages, project, allowed, queries)
            elif corrective:
                if self._direct_session and self._direct_session.direct_answer in direct_modes.MAPPED and passages:
                    from super_rag.ragi.direct_paragraphs import already_read

                    index = self._indexes[project.project_id]
                    passages = tuple(p for p in passages if not already_read(index, p.leaf))
                passages = tuple(passage for passage in passages if (
                    self._publication_owners.get(self._passage_identity(passage), project.project_id) == project.project_id
                    and f"source-leaf:{_source_key(passage)}" not in self._candidate_evidence_ids
                ))
            groups.append(passages)
            if focus == project and passages:
                break
        # Every ordinary search finishes first. Optional queries use one existing
        # index only and never enter the shared plan or later correction waves.
        if plan and self.guidance and not allowed_document_ids and not excluded_document_ids:
            extras = self.guidance.searches(8 - len(plan.retrieval_obligations))
            for key, project_id, term in extras:
                optional_index = self._indexes.get(project_id)
                if self._status.get(project_id) not in {ProjectSearchOutcome.searched, ProjectSearchOutcome.no_evidence}:
                    continue
                if optional_index is None or self._cancellation.cancelled or self._clock() >= self._deadline:
                    continue
                self._project_deadline = self._deadline
                method = "hybrid" if optional_index.hybrid_provider else "bm25"
                self.search_calls[method] += 1
                self._counts[project_id] = self._counts.get(project_id, 0) + 1
                try:
                    extra = optional_index.search(term, top_k=self._top_k, should_stop=self._should_stop, corrective=True)
                except TimeoutError:
                    break
                except (OSError, sqlite3.DatabaseError, SemanticProviderUnavailableError):
                    continue
                self.guidance.searched.add(key)
                if extra:
                    self._status[project_id] = ProjectSearchOutcome.searched
                    groups.append(tuple(replace(p, requirement_ranks=(), requirement_ids=()) for p in extra))
        self._search_seconds = max(0, self._deadline - self._clock())
        diagnostics: dict[str, object] = {
            "attempted_project_ids": attempted, "query_digest": text_digest(query),
        }
        if excluded_document_ids:
            diagnostics.update(
                retrieval_kind="authenticated_document_exclusion",
                excluded_document_count=len(excluded_document_ids),
                retrieval_search_calls=sum(self.search_calls.values()) - calls_before,
            )
        result = self._scope_passages(
            _merge_ranked_topic_passages(groups), diagnostics=diagnostics,
            pair_prose=True, discovery=initial and self._discovery_limit > 0,
            read_surroundings=initial and self._surrounding_prose and not self._complete_reading_scope(),
        )
        if initial and self._surrounding_prose:
            self._search_seconds = max(0, self._deadline - self._clock())
        if any(leaf.document_id in excluded_document_ids for leaf in result.source_leaves):
            raise ValueError("saved search returned an excluded document")
        if plan is not None:
            report_question_progress(
                self._progress, stage=QuestionProgressStage.searching_documents,
                status=QuestionProgressStatus.completed,
                safe_message=f"Found {len(result.candidate_source_leaf_ids)} source passages across the selected saved topics.",
            )
        return result

    def _split_for_reading(self, index: _ProjectIndex, leaf: IndexedLeaf) -> tuple[IndexedLeaf, ...]:
        if self._statement_context is not None:
            return index.split_prose_companions(leaf, reciprocal=True)
        return index.split_prose_companions(leaf)

    def _original_source(
        self, passage: _Passage, incomplete_pdf_pages: dict[str, list[int]],
        *, staged: dict[str, CitationView] | None = None,
    ) -> tuple[SourceLeafRef, SourcePolicyRecord]:
        project, document, leaf = passage.project, passage.document, passage.leaf
        source_key = _source_key(passage)
        evidence_id = f"source-leaf:{source_key}"
        scoped_doc_id = _scoped_document_id(project, document.document_id)
        continuation_id = None
        index = self._indexes.get(project.project_id)
        if index is not None and scoped_doc_id not in incomplete_pdf_pages:
            receipt = index.pdf_original_fallback(document)
            if receipt is not None and not receipt.permits_complete_document_scope:
                incomplete_pdf_pages[scoped_doc_id] = list(receipt.unresolved_page_indexes)
        if index is not None and leaf.modality == "paragraph" and index.corpus is not None:
            following = index.prose_navigation(leaf.document_id).get(leaf.leaf_id, (None, None))[1]
            if following and index.leaves.get(following) in self._split_for_reading(index, leaf):
                continuation_id = f"source-leaf:{_scoped_leaf_key(project, following)}"
        source = SourceLeafRef(
            sentence_continuation_id=continuation_id,
            evidence_id=evidence_id,
            leaf_id=f"leaf:{source_key}",
            document_id=scoped_doc_id,
            generation_id=self.generation.generation_id,
            citation_label=_saved_citation_label(document.original_name, leaf.page_index),
            content_digest=leaf.content_digest,
            extraction_assurance=ExtractionAssurance.verified,
            source_modality=leaf.modality,
            element_ids=list(leaf.element_ids),
            region_ids=list(leaf.region_ids),
        )
        policy = _policy(source, document)
        if policy.source_series_id is not None:
            policy = policy.model_copy(update={
                "source_series_id": f"{project.project_id}:{policy.source_series_id}",
                "replaces_document_id": (
                    "document:" + canonical_digest(
                        [project.project_id, policy.replaces_document_id]
                    ).removeprefix("sha256:") if policy.replaces_document_id else None
                ),
            })
        citations = self.citations if staged is None else staged
        citations[evidence_id] = CitationView(
            evidence_id=evidence_id,
            document_id=document.document_id,
            document_name=document.original_name,
            publication=document.publication,
            page_index=leaf.page_index,
            source_leaf_id=leaf.leaf_id,
            content_digest=leaf.content_digest,
            excerpt=leaf.text[:4000],
            saved_project=project,
        )
        return source, policy

    def load_history_sources(self, citations: dict[str, CitationView]) -> None:
        for eid, citation in citations.items():
            self._check()
            project = citation.saved_project
            if project is None or project not in self._projects:
                raise ValueError("history outside selected scope")
            index = self._index(project)
            if index is None:
                raise ValueError("history source unavailable")
            leaf = index.leaves.get(citation.source_leaf_id)
            if not leaf or leaf.document_id != citation.document_id or leaf.content_digest != citation.content_digest:
                continue
            passage = _Passage(project, index.documents[leaf.document_id], leaf)
            source, policy = self._original_source(passage, {})
            if source.evidence_id != eid:
                raise ValueError("history citation changed")
            self.history_states[eid] = CurrentSourceState(
                source_leaf=source, source_text=leaf.text, source_policy=policy,
                tenant_scope="public", access_scope=("public",),
            )
        self._search_seconds = max(0, self._deadline - self._clock())

    def resolve_sources(
        self, generation: GenerationRef, tenant: str, access: frozenset[str],
    ) -> dict[str, CurrentSourceState]:
        if generation != self.generation or tenant != "public" or access != {"public"}:
            raise ValueError("memory request outside source scope")
        return self.history_states

    def _complete_reading_scope(self) -> bool:
        plan = self._requirement_plan
        reading_scopes = {
            AdaptiveContextMode.section_complete, AdaptiveContextMode.document_complete, AdaptiveContextMode.multi_scope,
        }
        return plan is not None and (
            plan.retrieval_scope == DocumentRetrievalScope.document_complete
            or bool(reading_scopes.intersection(plan.adaptive_context_modes))
        )

    @property
    def reading_limit(self) -> int:
        """The usual review allowance, independent of extra discovery candidates."""
        return (
            max(self._top_k, self._profile.maximum_complete_scope_evidence_items)
            if self._complete_reading_scope() and self._profile.learned_index_profile_id is not None
            else self._final_evidence_limit
        )

    def _surrounding_candidates(
        self,
        selected: dict[str, _Passage],
        *,
        anchors: list[str],
        protected: set[str],
        prose_groups: dict[str, tuple[str, ...]],
        previous_owners: set[str],
        diagnostics: dict[str, object],
    ) -> dict[str, _Passage]:
        """Offer neighbours of authenticated hits without giving them a retrieval rank."""
        original = tuple(selected)
        choices = selected.copy()
        windows: dict[str, tuple[str, ...]] = {}
        dependencies: dict[str, tuple[str, ...]] = {}
        represented: set[str] = set()
        topics: set[str] = set()
        for identity, passage in selected.items():
            if (passage.leaf.modality != "paragraph" or passage.table_companions
                    or passage.project.project_id not in topics
                    or not represented.issuperset(passage.requirement_ids)):
                protected.add(identity)
            topics.add(passage.project.project_id)
            represented.update(passage.requirement_ids)
        protected.update(prose_groups)
        protected.update(anchors[:2])
        # Required companions can lack a search rank and still own their original location.
        locations = {self._passage_identity(value): key for key, value in selected.items()}
        unavailable: dict[str, str] = {}

        def expired() -> bool:
            if self._stopped.is_set() or self._cancellation.cancelled:
                raise ProjectSearchBudgetError("cancelled while reading surrounding prose")
            return self._clock() >= self._deadline

        # A compulsory companion is not a new search hit. Otherwise following
        # the companion's own two neighbours could silently reach a third one.
        for identity in anchors:
            if expired():
                break
            passage = selected[identity]
            project, document = passage.project, passage.document
            index = self._indexes.get(project.project_id)
            if (
                passage.leaf.modality != "paragraph" or index is None or index.corpus is None
                or project not in self._projects or index.project != project
                or index.documents.get(passage.leaf.document_id) != document
            ):
                unavailable[identity] = "not_prose" if passage.leaf.modality != "paragraph" else "source_unavailable"
                continue
            links = index.prose_navigation(document.document_id)
            neighbours = original_window(passage.leaf, index.leaves, links)
            if len(neighbours) < 2:
                unavailable[identity] = "no_verified_neighbour"
                continue
            # Fresh neighbours receive no vote for the anchor's route or requirements.
            proposed = {
                f"source-leaf:{_scoped_leaf_key(project, leaf.leaf_id)}": _Passage(project, document, leaf)
                for leaf in neighbours
            }
            if not proposed.keys() - selected.keys():
                unavailable[identity] = "already_selected"
                continue
            new_dependencies = {}
            for key, candidate in proposed.items():
                if key in selected:
                    continue
                location = self._passage_identity(candidate)
                if (self._publication_owners.get(location, project.project_id) != project.project_id
                        or locations.get(location, key) != key):
                    unavailable[identity] = "duplicate_origin"
                    break
                if any(k is not None and k not in index.leaves for k in links[candidate.leaf.leaf_id]):
                    unavailable[identity] = "missing_original"
                    break
                required = tuple(
                    f"source-leaf:{_scoped_leaf_key(project, item.leaf_id)}"
                    for item in index.split_prose_companions(candidate.leaf)
                )
                if any(k not in proposed for k in required):
                    unavailable[identity] = "missing_companion"
                    break
                if required:
                    new_dependencies[key] = required
            else:
                windows[identity] = tuple(proposed)
                dependencies.update(new_dependencies)
                for key, candidate in proposed.items():
                    locations.setdefault(self._passage_identity(candidate), key)
                    choices.setdefault(key, candidate)

        lengths = {key: len(p.leaf.text) for key, p in choices.items()}
        order, fitted_anchors, skipped = fit_windows(original, protected, windows, lengths)
        if expired():
            diagnostics["surrounding_prose"] = {
                "original": original, "added": [], "displaced": [], "anchors": {},
                "skipped": "search_budget", "unavailable": {},
                "original_characters": sum(lengths[k] for k in original),
                "selected_characters": sum(lengths[k] for k in original),
            }
            return selected
        added = [key for key in order if key not in selected]
        displaced = [key for key in original if key not in order]
        diagnostics["surrounding_prose"] = {
            "original": original, "added": added, "displaced": displaced,
            "original_characters": sum(lengths[k] for k in original),
            "selected_characters": sum(lengths[k] for k in order),
            "anchors": fitted_anchors, "unavailable": {**unavailable, **skipped},
        }
        for key in displaced:
            location = self._passage_identity(selected[key])
            if location not in previous_owners:
                self._publication_owners.pop(location, None)
        for key in added:
            passage = choices[key]
            location = self._passage_identity(passage)
            self._publication_owners[location] = passage.project.project_id
            self._origins.setdefault(location, set()).add(key)
            if key in dependencies:
                join_companions(prose_groups, key, dependencies[key])
        return {key: choices[key] for key in order}

    def _record_passage_order(
        self, chosen: dict[str, _Passage], presentation: PassageOrder,
    ) -> None:
        """Capture only a position and a checked next address. Never request more text."""
        def expired() -> bool:
            if self._stopped.is_set() or self._cancellation.cancelled:
                raise ProjectSearchBudgetError("cancelled while arranging original passages")
            return self._clock() >= self._deadline

        records: list[tuple[str, str, str | None]] = []
        for identity, passage in chosen.items():
            if expired():
                return
            project, document, leaf = passage.project, passage.document, passage.leaf
            successor = None
            index = self._indexes.get(project.project_id)
            if (
                presentation.mode == "source" and index is not None
                and leaf.modality == "paragraph" and leaf.page_index is not None
                and project in self._projects and index.project == project
                and index.documents.get(leaf.document_id) == document
                and identity == f"source-leaf:{_source_key(passage)}"
            ):
                links = index.prose_navigation(document.document_id)
                window = original_window(leaf, index.leaves, links)
                for other in window:
                    if other.source_order == leaf.source_order + 1:
                        successor = f"source-leaf:{_scoped_leaf_key(project, other.leaf_id)}"
                        break
                group = index.split_word_lines.get(leaf.leaf_id)
                if group and leaf == group[0]:
                    successor = f"source-leaf:{_scoped_leaf_key(project, group[1].leaf_id)}"
            records.append((identity, leaf.content_digest, successor))
        if not expired():
            presentation.remember(records)

    def _scope_passages(
        self, passages: Iterable[_Passage], *, diagnostics: dict[str, object], pair_prose: bool = False,
        publication_requirement_ids: frozenset[str] = frozenset(), discovery: bool = False,
        read_surroundings: bool = False,
        caption_views: tuple[RepresentationArtifact, ...] = (),
    ) -> RetrievalObservation:
        sources, policies, texts = [], [], {}
        publications: set[str] = set()
        exact_evidence: set[str] = set()
        incomplete_pdf_pages: dict[str, list[int]] = {}
        context_characters = 0
        context: list[RepresentationArtifact] = []
        representation_by_leaf: dict[str, str] = {}
        mapped_continuations: dict[str, str] = {}
        plan = self._requirement_plan
        limit = self.reading_limit
        if discovery:
            # Only the first admission can supply the discovery pool. The question's
            # original evidence limit still applies to assessment and final reading.
            limit = max(limit, self._discovery_limit)
        def append_source(passage: _Passage) -> None:
            source_key = _source_key(passage)
            if source_key in exact_evidence:
                return
            exact_evidence.add(source_key)
            source, policy = self._original_source(passage, incomplete_pdf_pages)
            evidence_id = source.evidence_id
            if evidence_id in mapped_continuations:
                source = source.model_copy(update={"sentence_continuation_id": mapped_continuations[evidence_id]})
            leaf = passage.leaf
            sources.append(source)
            policies.append(policy)
            texts[evidence_id] = leaf.text

        publication_groups: dict[str, tuple[str, ...]] = {}
        publication_requirements = {
            item.requirement_id: item.planning
            for item in plan.requirements
            if item.material and item.planning
            and ("publication_details" in item.planning.allowed_evidence_kinds
                 or item.requirement_id in publication_requirement_ids)
        } if plan else {}
        publication_leads: dict[str, _Passage] = {}

        def add_publication(passage: _Passage, lead_id: str) -> None:
            document, project = passage.document, passage.project
            if document.publication is None or plan is None:
                return
            served = set(passage.requirement_ids)
            served.update(key for key, _ in passage.requirement_ranks)
            for obligation in plan.retrieval_obligations:
                if obligation.obligation_id in served:
                    served.update(obligation.parent_requirement_ids)
            served.intersection_update(item.requirement_id for item in plan.requirements)
            scoped_document = _scoped_document_id(project, document.document_id)
            if not any(
                (not served or requirement_id in served)
                and (not need.allowed_document_ids or scoped_document in need.allowed_document_ids)
                for requirement_id, need in publication_requirements.items()
            ):
                return
            local_id = publication_leaf_id(document)
            scoped_key = _scoped_leaf_key(project, local_id)
            evidence_id = f"source-leaf:{scoped_key}"
            if evidence_id not in texts:
                text = render_source_details(document.original_name, document.publication)
                digest = text_digest(text)
                source = SourceLeafRef(
                    evidence_id=evidence_id, leaf_id=f"leaf:{scoped_key}",
                    document_id=_scoped_document_id(project, document.document_id),
                    generation_id=self.generation.generation_id,
                    citation_label=_saved_citation_label(document.original_name, None),
                    content_digest=digest, extraction_assurance=ExtractionAssurance.verified,
                    source_modality="publication_details",
                    registered_publication_time=(
                        document.publication.published_at.value if document.publication.published_at else None
                    ),
                )
                # Inherit the passage's already scoped authorization and lineage.
                lead_policy = next(policy for policy in policies if policy.evidence_id == lead_id)
                policies.append(lead_policy.model_copy(update={"evidence_id": evidence_id, "content_digest": digest}))
                sources.append(source)
                texts[evidence_id] = text
                self.citations[evidence_id] = CitationView(
                    evidence_id=evidence_id, document_id=document.document_id,
                    document_name=document.original_name, publication=document.publication,
                    source_leaf_id=local_id, content_digest=digest, excerpt=text[:4000], saved_project=project,
                )
            publication_groups[lead_id] = (evidence_id,)

        selection: list[dict[str, Any]] = []
        companion_groups: dict[str, list[str]] = {}
        ranked_groups: dict[str, list[tuple[int, str]]] = {}
        required_groups = {}
        prose_groups: dict[str, tuple[str, ...]] = {}
        deferred: list[tuple[str, _Passage, IndexedLeaf]] = []
        alternative_companions: list[tuple[str, _Passage, IndexedLeaf]] = []

        chosen: dict[str, _Passage] = {}
        anchors: list[str] = []
        previous_owners = set(self._publication_owners) if read_surroundings or self._statement_context else set()

        def keep(passage: _Passage) -> None:
            chosen.setdefault(f"source-leaf:{_source_key(passage)}", passage)

        def add_companion(
            lead_id: str, passage: _Passage, leaf: IndexedLeaf, *, prioritise_in_writer: bool = True,
        ) -> None:
            companion = replace(passage, leaf=leaf, table_companions=())
            identity = f"source-leaf:{_source_key(companion)}"
            if identity in chosen or len(chosen) < limit:
                keep(companion)
                if prioritise_in_writer:
                    companions = companion_groups.setdefault(lead_id, [])
                    if identity not in companions:
                        companions.append(identity)

        def required_companions(passage: _Passage) -> tuple[tuple[IndexedLeaf, ...], tuple[IndexedLeaf, ...]]:
            essential = tuple(
                leaf for leaf in passage.table_companions
                if passage.leaf.modality == "table_cell" and leaf.modality != "footnote"
                and not set(leaf.element_ids).issubset(passage.leaf.element_ids)
            )
            index = self._indexes.get(passage.project.project_id)
            prose = self._split_for_reading(index, passage.leaf) if index and pair_prose else ()
            return essential, prose

        def companion_ids(passage: _Passage, leaves: tuple[IndexedLeaf, ...]) -> tuple[str, ...]:
            return tuple(
                f"source-leaf:{_scoped_leaf_key(passage.project, leaf.leaf_id)}" for leaf in leaves
            )

        ranked = tuple(enumerate(passages, 1))
        best: dict[str, tuple[int, int]] = {}
        for pos, passage in ranked:
            for requirement, rank in passage.requirement_ranks:
                if requirement not in best or rank < best[requirement][0]:
                    best[requirement] = (rank, pos)
        material_positions = {pos for _, pos in best.values()}
        material_ranked = [(pos, passage) for pos, passage in ranked if pos in material_positions]
        remaining_ranked = [(pos, passage) for pos, passage in ranked if pos not in material_positions]
        obligation_ids = {
            item.obligation_id for item in plan.retrieval_obligations if item.materiality.value == "material"
        } if plan is not None else set()
        shared_alternative = None
        if len(obligation_ids) > 1:
            # When several material searches rank the same additional source near
            # the top, give it one chance after the separate leading sources.
            ranked_support = (
                (len({key for key, rank in passage.requirement_ranks if key in obligation_ids and rank <= 2}), -pos)
                for pos, passage in remaining_ranked
            )
            supporting_lanes, negative_position = max(ranked_support, default=(0, 0))
            if supporting_lanes > 1 and -negative_position != remaining_ranked[0][0]:
                shared_alternative = -negative_position
        # Spend a slot on secondary table context only after the different
        # material lanes have each had a chance to supply an interpretable source.
        for reserve_material, ranked_group in ((True, material_ranked), (False, remaining_ranked)):
            if not reserve_material:
                for lead_id, passage, leaf in deferred:
                    add_companion(lead_id, passage, leaf)
                if shared_alternative is not None:
                    alternative = next(passage for pos, passage in ranked_group if pos == shared_alternative)
                    alternative_id = f"source-leaf:{_source_key(alternative)}"
                    essential, prose = required_companions(alternative)
                    missing = set((alternative_id, *companion_ids(alternative, essential + prose))).difference(chosen)
                    if alternative_id in chosen or len(chosen) + len(missing) > limit:
                        shared_alternative = None
                    else:
                        ranked_group.sort(key=lambda item: item[0] != shared_alternative)
            for merged_position, passage in ranked_group:
                project_id = passage.project.project_id
                raw_digest = self._passage_identity(passage)
                evidence_id = f"source-leaf:{_source_key(passage)}"
                if self._single_chat:
                    self._origins.setdefault(raw_digest, set()).add(evidence_id)
                position = None
                essential, prose = required_companions(passage)
                required_ids = companion_ids(passage, essential + prose)
                missing = set((evidence_id, *required_ids)).difference(chosen)
                conflict = self._statement_context is not None and any(
                    self._publication_owners.get(
                        self._passage_identity(replace(passage, leaf=other)), project_id,
                    ) != project_id for other in prose
                )
                if conflict:
                    reason = "publication_owned_by_other_topic"
                elif len(chosen) + len(missing) > limit:
                    reason = "packet_limit"
                elif self._profile.learned_index_profile_id is None and raw_digest in publications:
                    reason = "publication_already_selected"
                elif self._publication_owners.setdefault(raw_digest, project_id) != project_id:
                    reason = "publication_owned_by_other_topic"
                elif evidence_id in chosen:
                    reason = "duplicate_source"
                else:
                    if essential:
                        required_groups[evidence_id] = required_ids
                    publications.add(raw_digest)
                    keep(passage)
                    anchors.append(evidence_id)
                    position = len(chosen)
                    reason = "selected"
                    for requirement, rank in passage.requirement_ranks:
                        ranked_groups.setdefault(requirement, []).append((rank, evidence_id))
                    if merged_position == shared_alternative:
                        # Give the writer-side packer a chance to keep the same
                        # source without counting it as another material obligation.
                        ranked_groups["route:shared_material_alternative"] = [(position, evidence_id)]
                    if passage.route and passage.selection_priority[0] <= 1:
                        ranked_groups.setdefault("route:" + passage.route, []).append((position, evidence_id))
                if evidence_id in chosen:
                    if prose and not conflict and reason != "packet_limit":
                        for leaf in prose:
                            adjacent = replace(passage, leaf=leaf)
                            if self._statement_context is not None:
                                location = self._passage_identity(adjacent)
                                self._publication_owners[location] = project_id
                                self._origins.setdefault(location, set()).add(f"source-leaf:{_source_key(adjacent)}")
                            keep(adjacent)
                        if read_surroundings or self._statement_context is not None:
                            # Both ends can rank independently and share a required
                            # middle passage. Keep the sentence intact under refitting.
                            join_companions(prose_groups, evidence_id, required_ids)
                        else:
                            group = (evidence_id, *required_ids)
                            for identity in group:
                                prose_groups[identity] = tuple(dict.fromkeys((
                                    *prose_groups.get(identity, ()), *(item for item in group if item != identity),
                                )))
                    for leaf in passage.table_companions:
                        if reserve_material and leaf not in essential:
                            deferred.append((evidence_id, passage, leaf))
                        elif merged_position == shared_alternative and leaf not in essential:
                            alternative_companions.append((evidence_id, passage, leaf))
                        else:
                            add_companion(evidence_id, passage, leaf)
                    if publication_requirements:
                        publication_leads.setdefault(evidence_id, passage)
                if passage.route or passage.expansion_rank:
                    selection.append({
                        "evidence_id": evidence_id, "requirement_ids": passage.requirement_ids,
                        "requirement_ranks": passage.requirement_ranks,
                        "route": passage.route, "route_rank": passage.route_rank,
                        "expansion_rank": passage.expansion_rank, "merged_rank": merged_position,
                        "packet_position": position, "reason": reason,
                        **({"priority": "shared_material_alternative"} if merged_position == shared_alternative else {}),
                    })
        for lead_id, passage, leaf in alternative_companions:
            add_companion(lead_id, passage, leaf, prioritise_in_writer=False)
        if caption_views and chosen:
            keys = tuple(chosen)
            join_companions(prose_groups, keys[0], keys[1:])
        if read_surroundings or self._statement_context is not None:
            # Two ranked ends may supply separate pairs. Check for a required
            # join between their unranked middle pieces without fetching more.
            for key in tuple(prose_groups):
                passage = chosen[key]
                _, links = required_companions(passage)
                missing_links = tuple(
                    other for other in companion_ids(passage, links)
                    if other in chosen and other not in prose_groups[key]
                )
                if missing_links:
                    join_companions(prose_groups, key, missing_links)
            protected = {min(values, key=lambda pair: pair[0])[1] for values in ranked_groups.values()}
            protected.update(companion_groups)
            protected.update(k for group in companion_groups.values() for k in group)
            protected.update(k for k, p in publication_leads.items() if p.document.publication is not None)
            if self._statement_context is not None:
                from super_rag.ragi.statement_selection import reconsider

                chosen = reconsider(
                    self, self._statement_context, chosen, protected=protected, required=prose_groups,
                    prior=previous_owners, diagnostics=diagnostics,
                    expand=pair_prose and not discovery and not self._complete_reading_scope(),
                )
            else:
                chosen = self._surrounding_candidates(
                    chosen, anchors=anchors, protected=protected, prose_groups=prose_groups,
                    previous_owners=previous_owners, diagnostics=diagnostics,
                )
            positions = {key: n for n, key in enumerate(chosen, 1)}
            for row in selection:
                if row["reason"] == "selected":
                    row["packet_position"] = positions.get(row["evidence_id"])
                    if row["packet_position"] is None:
                        row["reason"] = (
                            "displaced_by_evidence_context" if self._statement_context
                            else "displaced_by_surrounding_prose"
                        )
            ranked_groups = {
                key: [(rank, item) for rank, item in values if item in chosen]
                for key, values in ranked_groups.items()
            }
        if self._presentation is not None and not self._complete_reading_scope():
            self._record_passage_order(chosen, self._presentation)
            self._search_seconds = max(0, self._deadline - self._clock())
        owners: dict[str, str] = {}
        if pair_prose and chosen and self._direct_session and self._direct_session.direct_answer in direct_modes.MAPPED:
            from super_rag.ragi import direct_paragraphs
            from super_rag.retrieval.associative_evidence.session import observe

            self._direct_session.guard()
            if direct_paragraphs.preserve_inventory(self._requirement_plan):
                observe("direct_paragraphs", dict(skipped="complete scope"))
            elif len(self._projects) == 1:
                index = self._indexes[self._projects[0].project_id]
                protected_ids = set(companion_groups) | set(required_groups)
                protected_ids.update(k for values in companion_groups.values() for k in values)
                protected_ids.update(k for values in required_groups.values() for k in values)
                chosen, owners, used = direct_paragraphs.reopen(
                    index, chosen, direct_paragraphs.MAX_BYTES - self._paragraph_bytes, protected_ids,
                )
                displays: list[list[str]] = []
                details: dict[str, object] = {}
                if self._direct_session.direct_answer in direct_modes.DISPLAYS:
                    from super_rag.ragi import direct_displays

                    displays, extra = direct_displays.attach(
                        index, chosen, limit, direct_paragraphs.MAX_BYTES - self._paragraph_bytes - used,
                        self._candidate_evidence_ids, protected_ids,
                    )
                    used += extra
                    details.update(displays=displays, limit=limit)
                splits, extra = direct_paragraphs.complete_splits(
                    index, chosen, owners, protected_ids.union(k for group in displays for k in group),
                    limit=limit, remaining=direct_paragraphs.MAX_BYTES - self._paragraph_bytes - used,
                )
                if splits:
                    details.update(split_paragraphs=splits)
                used += extra
                self._paragraph_bytes += used
                prose_groups = direct_paragraphs.requirements(prose_groups, owners)
                mode = self._direct_session.direct_answer
                if mode in direct_modes.PAPERS and self._round == 1 and self._paper_groups:
                    from super_rag.ragi.paper_reading import include

                    paper_selection = include(index, ranked, chosen, self._paper_groups, guard=self._check)
                    reader = self._direct_session.corrections
                    if reader is None:
                        raise ValueError("missing reading budget")
                    for extra_group in paper_selection["added"]:
                        ids = tuple(extra_group["sources"])
                        reader.supplements += (ids,)
                        if len(ids) > 1:
                            join_companions(prose_groups, ids[0], ids[1:])
                    self._paper_added = bool(paper_selection["added"])
                    details.update(paper_selection=paper_selection)
                elif mode in direct_modes.TEXTUAL and (
                    self._round == 1 or (mode in direct_modes.INQUIRY and self._direct_session.revisit)
                ):
                    from super_rag.ragi import direct_reading

                    details.update(direct_reading.extend(
                        index, ranked, chosen, self._candidate_evidence_ids,
                        self._direct_session, prose_groups, self._check,
                    ))
                    if mode in direct_modes.INQUIRY and self._direct_session.revisit:
                        from super_rag.ragi.direct_search import append_nearby

                        nearby, extra = append_nearby(self, index, chosen)
                        if nearby:
                            details["nearby"] = nearby
                            used += extra
                            self._paragraph_bytes += extra
                for split in splits:
                    mapped_continuations[split[0]] = split[1]
                    join_companions(prose_groups, split[0], split[1:])
                for display_group in displays:
                    join_companions(prose_groups, display_group[0], tuple(display_group[1:]))
                ranked_groups = {
                    lane: [(position, owners[key]) for position, key in hits]
                    for lane, hits in ranked_groups.items()
                }
                positions = {key: n for n, key in enumerate(chosen, 1)}
                for row in selection:
                    key = row["evidence_id"]
                    if key in owners and owners[key] != key:
                        row.update(original=key, evidence_id=owners[key])
                        if row["packet_position"] is not None:
                            row["packet_position"] = positions[owners[key]]
                    elif row["packet_position"] is not None:
                        row["packet_position"] = positions[key]
                observe("direct_paragraphs", dict(
                    before=list(owners), after=list(chosen), owners=owners,
                    bytes=used, total=self._paragraph_bytes, **details,
                ))
            else:
                observe("direct_paragraphs", dict(skipped="multiple Topics"))
            self._direct_session.guard()
            self._search_seconds = max(0, self._deadline - self._clock())
        # No citation, source policy or history eligibility for a displaced hit.
        for passage in chosen.values():
            append_source(passage)
        if self._single_chat:
            diagnostics["duplicate_passage_origins"] = [
                sorted(items) for items in self._origins.values() if len(items) > 1
            ]
        if selection:
            diagnostics = {
                **diagnostics, "passage_selection": selection,
                "ranked_evidence_groups": {
                    key: tuple(dict.fromkeys(item for _, item in sorted(values, key=lambda pair: pair[0])))
                    for key, values in ranked_groups.items()
                },
            }
        # Only selected passages can supply records. Finish assigning ranked
        # passage and context slots before attaching their citable metadata.
        for lead_id, passage in publication_leads.items():
            target = owners.get(lead_id, lead_id)
            if target in chosen:
                add_publication(passage, target)
        if publication_groups:
            diagnostics = {**diagnostics, "publication_companion_evidence_ids": publication_groups}
        if prose_groups:
            diagnostics = {**diagnostics, "split_prose_required_evidence_ids": prose_groups}
        if companion_groups:
            diagnostics = {
                **diagnostics, "table_companion_evidence_ids": companion_groups,
                "table_required_evidence_ids": required_groups,
            }
        self._candidate_evidence_ids.update(item.evidence_id for item in sources)
        candidate_leaf_ids = tuple(item.leaf_id for item in sources)
        selected_leaf_ids = set(candidate_leaf_ids)
        for index in self._indexes.values():
            for artifact in caption_views or index.recent_context.values():
                scoped = self._scope_representation(index, artifact)
                if scoped is None:
                    continue
                contributing = selected_leaf_ids.intersection(scoped.reference.source_leaf_ids)
                if not contributing:
                    continue
                length = len(scoped.retrieval_text or "")
                if context_characters + length > self._profile.parent_context_budget_characters:
                    continue
                supporting_leaves = tuple(index.leaves[item] for item in artifact.reference.source_leaf_ids)
                if not self._single_chat and any(
                    self._publication_owners.get(index.documents[item.document_id].raw_digest)
                    != index.project.project_id
                    for item in supporting_leaves
                ):
                    continue
                # Keep exact sources for the selected context outside the ranked evidence limit,
                # as working-copy retrieval does. They do not become search candidates.
                for item in supporting_leaves:
                    append_source(_Passage(index.project, index.documents[item.document_id], item))
                context_characters += length
                context.append(scoped)
                for leaf_id in contributing:
                    representation_by_leaf.setdefault(leaf_id, scoped.reference.representation_id)
        return RetrievalObservation(
            provider_name=self.name,
            source_leaves=tuple(sources),
            answer_text="",
            diagnostics={
                **diagnostics,
                **self._complete_scope_inventory(),
                **({"incomplete_pdf_pages_by_document": incomplete_pdf_pages} if incomplete_pdf_pages else {}),
            },
            returned_text_by_evidence_id=texts,
            source_policy_records=tuple(policies),
            retrieval_context=tuple(context),
            candidate_source_leaf_ids=candidate_leaf_ids,
            candidate_representation_id_by_source_leaf_id=representation_by_leaf,
        )

    def _complete_scope_inventory(self) -> dict[str, object]:
        """Carry the required original leaves, not a claim that retrieval found them all.

        The consumer verifies this version-bound inventory against the leaves it
        actually admits. Derived hits and publication records cannot stand in for
        missing original content. A mixed plan keeps its focused search unrestricted.
        """
        plan = self._requirement_plan
        if plan is None or plan.retrieval_scope != DocumentRetrievalScope.document_complete:
            return {}
        targets: dict[str, tuple[str, ...]] = dict.fromkeys(plan.adaptive_context_document_ids, ())
        for index in self._indexes.values():
            for document_id, document in index.documents.items():
                scoped_id = _scoped_document_id(index.project, document_id)
                if scoped_id not in targets:
                    continue
                receipt = index.pdf_original_fallback(document)
                if receipt is not None and not receipt.permits_complete_document_scope:
                    continue
                targets[scoped_id] = tuple(
                    f"leaf:{_scoped_leaf_key(index.project, leaf.leaf_id)}"
                    for leaf in index.snapshot.leaves if leaf.document_id == document_id
                )
        return {"complete_document_scope_by_document": {k: list(v) for k, v in targets.items()}} if targets else {}

    def _scope_representation(
        self, index: _ProjectIndex, artifact: RepresentationArtifact,
    ) -> RepresentationArtifact | None:
        originals = artifact.reference.source_leaf_ids
        if artifact.reference.generation_id != index.snapshot.generation.generation_id or any(
            leaf_id not in index.leaves for leaf_id in originals
        ):
            return None
        leaf_ids = {leaf_id: f"leaf:{_scoped_leaf_key(index.project, leaf_id)}" for leaf_id in originals}

        def representation_id(local: str) -> str:
            return "saved-representation:" + _scoped_leaf_key(index.project, local)

        mappings = tuple(
            mapping.model_copy(update={"source_ranges": tuple(
                source.model_copy(update={"source_leaf_id": leaf_ids[source.source_leaf_id]})
                for source in mapping.source_ranges
            )})
            for mapping in artifact.text_mappings
        )
        mapping_digest = canonical_digest([item.model_dump(mode="json") for item in mappings]) if mappings else None
        scoped_ids = list(leaf_ids.values())
        ref = artifact.reference.model_dump(mode="json")
        ref.update(
            representation_id=representation_id(artifact.reference.representation_id),
            source_leaf_ids=scoped_ids, generation_id=self.generation.generation_id,
        )
        if mappings:
            ref["input_digest"] = canonical_digest({
                "mapping_digest": mapping_digest,
                "source_leaf_ids": scoped_ids,
                "taint_access_scope": artifact.reference.taint_access_scope,
                "source_element_lengths": artifact.source_element_lengths,
                "source_region_ids": artifact.source_region_ids,
                "page_indexes": artifact.page_indexes,
                "upstream_artifact_digests": artifact.upstream_artifact_digests,
            })
        data = artifact.model_dump(mode="json")
        data.update(
            reference=ref, text_mappings=mappings, mapping_digest=mapping_digest,
            child_representation_ids=tuple(representation_id(item) for item in artifact.child_representation_ids),
        )
        for name in ("parent_representation_id", "previous_representation_id", "next_representation_id"):
            original = getattr(artifact, name)
            data[name] = representation_id(original) if original is not None else None
        return RepresentationArtifact.model_validate(data)

    def recover_structural_context(
        self,
        request: StructuralContextRecoveryRequest,
        *,
        policy: StructuralContextRecoveryPolicy,
        admitted_source_leaves: tuple[SourceLeafRef, ...],
        admitted_context: tuple[RepresentationArtifact, ...],
        allowed_document_ids: frozenset[str],
        allowed_access_scope: frozenset[str],
    ) -> tuple[RetrievalObservation, StructuralContextRecoveryRecord]:
        if request.generation_id != self.generation.generation_id:
            raise ValueError("structural recovery is outside the saved-topic question")
        self._project_deadline = self._deadline
        self._check()
        admitted = {item.evidence_id: item.leaf_id for item in admitted_source_leaves}
        if set(request.anchor_evidence_ids) - admitted.keys():
            raise ValueError("structural recovery named evidence that was not admitted")
        if request.publication_context_fields:
            return self.recover_publication_context(
                request, policy=policy, admitted_source_leaves=admitted_source_leaves,
                allowed_document_ids=allowed_document_ids, allowed_access_scope=allowed_access_scope,
            )
        anchor_ids = {admitted[item] for item in request.anchor_evidence_ids}
        available = {item.reference.representation_id for item in admitted_context}
        contexts: dict[str, RepresentationArtifact] = {}
        catalogue: dict[str, RepresentationArtifact] = {}
        local_by_id: dict[str, tuple[str, str]] = {}
        document_by_leaf: dict[str, str] = {}
        direct_passages: dict[str, _Passage] = {}
        direct_anchor_ids: dict[str, str] = {}
        admitted_leaf_ids = set(admitted.values())
        for project_id, index in self._indexes.items():
            if index.hybrid_provider is None:
                continue
            local_parents = dict(index.recent_context)
            for evidence_id in request.anchor_evidence_ids:
                citation = self.citations.get(evidence_id)
                if citation is None or citation.saved_project != index.project:
                    continue
                source = next(item for item in admitted_source_leaves if item.evidence_id == evidence_id)
                if (source.document_id != _scoped_document_id(index.project, citation.document_id)
                        or source.content_digest != citation.content_digest
                        or source.leaf_id != "leaf:" + _scoped_leaf_key(index.project, citation.source_leaf_id)):
                    raise ValueError("structural anchor does not match the pinned citation")
                if allowed_document_ids and source.document_id not in allowed_document_ids:
                    raise ValueError("structural anchor is outside the requested document scope")
                if source.source_modality == "publication_details":
                    continue
                neighbourhood = index.prose_neighbourhood(
                    index.source(citation.source_leaf_id), generation_id=request.generation_id,
                )
                if neighbourhood:
                    for passage, prose_artifact in neighbourhood:
                        scoped_id = prose_artifact.reference.representation_id
                        scoped_leaf_id = prose_artifact.reference.source_leaf_ids[0]
                        direct_passages[scoped_id] = passage
                        catalogue[scoped_id] = prose_artifact
                        document_by_leaf[scoped_leaf_id] = source.document_id
                        if scoped_leaf_id in admitted_leaf_ids:
                            contexts[scoped_id] = prose_artifact
                        if passage.leaf.leaf_id == citation.source_leaf_id:
                            direct_anchor_ids[evidence_id] = scoped_id
                    continue
                for parent_id in index.parent_ids_by_leaf.get(citation.source_leaf_id, ()):
                    parent = index.hybrid_provider.structural_neighbour(parent_id)
                    if parent is not None:
                        local_parents[parent_id] = parent
            for local in local_parents.values():
                if local.child_representation_ids:
                    scoped = self._scope_representation(index, local)
                    if scoped is None or not (
                        scoped.reference.representation_id in available
                        or anchor_ids.intersection(scoped.reference.source_leaf_ids)
                    ):
                        continue
                    contexts[scoped.reference.representation_id] = scoped
                    candidates = [local]
                    if anchor_ids.intersection(scoped.reference.source_leaf_ids):
                        for neighbour in (local.previous_representation_id, local.next_representation_id):
                            if neighbour and (artifact := index.hybrid_provider.structural_neighbour(neighbour)):
                                candidates.append(artifact)
                    for candidate in candidates:
                        self._check()
                        converted = self._scope_representation(index, candidate)
                        if converted is None:
                            continue
                        scoped_id = converted.reference.representation_id
                        catalogue[scoped_id] = converted
                        local_by_id[scoped_id] = (project_id, candidate.reference.representation_id)
                        for original, mapped in zip(
                            candidate.reference.source_leaf_ids, converted.reference.source_leaf_ids, strict=True,
                        ):
                            document_by_leaf[mapped] = _scoped_document_id(index.project, index.leaves[original].document_id)

        anchors = dict(direct_anchor_ids)
        for evidence_id in request.anchor_evidence_ids:
            if evidence_id in anchors:
                continue
            matching = [
                item for item in contexts.values() if admitted[evidence_id] in item.reference.source_leaf_ids
            ]
            if matching:
                best = min(matching, key=lambda item: (
                    len(item.reference.source_leaf_ids), item.reference.representation_id,
                ))
                anchors[evidence_id] = best.reference.representation_id
        remaining = policy.maximum_neighbours - self._structural_selected_count
        if not anchors or remaining <= 0:
            return self._scope_passages((), diagnostics={}), StructuralContextRecoveryRecord(
                record_id="saved-structural:" + canonical_digest(request.model_dump(mode="json")),
                request_id=request.request_id, requirement_id=request.requirement_id,
                generation_id=request.generation_id, policy_id=policy.policy_id, policy_digest=policy.digest,
                wave_number=request.wave_number, anchor_evidence_ids=request.anchor_evidence_ids,
                anchor_representation_ids=(), decisions=(), candidate_representation_ids=(),
                considered_count=0, selected_count=0, duplicate_count=0, omitted_by_limit_count=0,
            )

        bounded = policy.model_copy(update={"maximum_neighbours": remaining})
        selection = resolve_structural_neighbours(
            request=request.model_copy(update={"anchor_evidence_ids": tuple(anchors)}),
            policy=bounded, admitted_evidence_to_source_leaf_id=admitted,
            anchor_representation_id_by_evidence_id=anchors,
            admitted_context=tuple(contexts.values()), representation_catalog=catalogue,
            document_id_by_source_leaf_id=document_by_leaf,
            allowed_document_ids=allowed_document_ids, allowed_access_scope=allowed_access_scope,
        )
        self._structural_selected_count += selection.record.selected_count
        by_project: dict[str, list[str]] = {}
        passages = [
            direct_passages[item] for item in selection.candidate_representation_ids if item in direct_passages
        ]
        for scoped_id in selection.candidate_representation_ids:
            if scoped_id in direct_passages:
                continue
            project_id, local_id = local_by_id[scoped_id]
            by_project.setdefault(project_id, []).append(local_id)
        for project_id, local_ids in by_project.items():
            self._check()
            index = self._indexes[project_id]
            assert index.hybrid_provider is not None
            observation = index.hybrid_provider.retrieve_structural_context(
                tuple(local_ids), generation=index.snapshot.generation,
            )
            passages.extend(index.exact_passages(observation))
        envelopes = build_structural_context_envelopes(selection=selection, representation_catalog=catalogue)
        return self._scope_passages(passages, diagnostics={
            "retrieval_kind": "authenticated_structural_context",
            "retrieval_search_calls": 0,
            "retained_prose_anchor_count": len(direct_anchor_ids),
            "structural_representation_ids": list(selection.candidate_representation_ids),
            "structural_context_envelopes": [item.model_dump(mode="json") for item in envelopes],
            "visual_pixels_inspected": False,
        }), selection.record

    def recover_publication_context(
        self, request: StructuralContextRecoveryRequest, *, policy: StructuralContextRecoveryPolicy,
        admitted_source_leaves: tuple[SourceLeafRef, ...], allowed_document_ids: frozenset[str],
        allowed_access_scope: frozenset[str],
    ) -> tuple[RetrievalObservation, StructuralContextRecoveryRecord]:
        """Read an exact saved record, under the existing bounded context recovery path."""
        plan = self._requirement_plan
        if plan is None or not any(item.requirement_id == request.requirement_id and item.material
                                   for item in plan.requirements):
            raise ValueError("publication context requires a material planned requirement")
        if "public" not in allowed_access_scope:
            raise ValueError("publication context is outside the allowed access scope")
        admitted = {item.evidence_id: item for item in admitted_source_leaves}
        passages = []
        for evidence_id in request.anchor_evidence_ids:
            self._check()
            source = admitted[evidence_id]
            citation = self.citations.get(evidence_id)
            index = next((index for index in self._indexes.values()
                          if citation and citation.saved_project == index.project), None)
            if index is None or citation is None or not citation.current:
                raise ValueError("publication context has no pinned citation owner")
            document = index.documents[citation.document_id]
            if (source.generation_id != request.generation_id
                    or source.document_id != _scoped_document_id(index.project, citation.document_id)
                    or source.content_digest != citation.content_digest
                    or source.leaf_id != "leaf:" + _scoped_leaf_key(index.project, citation.source_leaf_id)
                    or citation.publication != document.publication):
                raise ValueError("publication anchor differs from its exact saved edition")
            if allowed_document_ids and source.document_id not in allowed_document_ids:
                raise ValueError("publication anchor is outside the requested document scope")
            if source.source_modality == "publication_details":
                continue
            leaf = index.source(citation.source_leaf_id)
            if leaf.content_digest != source.content_digest:
                raise ValueError("publication anchor content changed")
            record = document.publication
            if record is None or not any(
                record.publisher if field == "publisher" else record.published_at
                for field in request.publication_context_fields
            ):
                continue
            passages.append(_Passage(index.project, document, leaf,
                                     requirement_ids=(request.requirement_id,)))
        observation = self._scope_passages(
            passages, diagnostics={"retrieval_kind": "authenticated_publication_context",
                                   "retrieval_search_calls": 0},
            publication_requirement_ids=frozenset({request.requirement_id}),
        )
        records = [leaf for leaf in observation.source_leaves if leaf.source_modality == "publication_details"]
        available = [leaf for leaf in records if leaf.evidence_id not in admitted]
        remaining = max(0, policy.maximum_anchors - self._publication_selected_count)
        selected = available[:remaining]
        identities = {leaf.evidence_id for leaf in selected}
        self._publication_selected_count += len(selected)
        observation = replace(
            observation, source_leaves=tuple(selected),
            source_policy_records=tuple(row for row in observation.source_policy_records
                                        if row.evidence_id in identities),
            returned_text_by_evidence_id={key: value for key, value in observation.returned_text_by_evidence_id.items()
                                         if key in identities},
            candidate_source_leaf_ids=tuple(leaf.leaf_id for leaf in selected),
            candidate_representation_id_by_source_leaf_id={}, retrieval_context=(),
        )
        return observation, StructuralContextRecoveryRecord(
            record_id="saved-publication:" + canonical_digest(request.model_dump(mode="json")),
            request_id=request.request_id, requirement_id=request.requirement_id,
            generation_id=request.generation_id, policy_id=policy.policy_id, policy_digest=policy.digest,
            wave_number=request.wave_number, anchor_evidence_ids=request.anchor_evidence_ids,
            anchor_representation_ids=(), decisions=(), candidate_representation_ids=(),
            publication_evidence_ids=tuple(leaf.evidence_id for leaf in selected),
            considered_count=len(records), selected_count=len(selected),
            duplicate_count=len(records) - len(available), omitted_by_limit_count=len(available) - len(selected),
        )

    def _scope_figure_caption(
        self, index: _ProjectIndex, caption: ClaimEvidence,
    ) -> ClaimEvidence | None:
        leaf = index.leaves[caption.source_leaf.leaf_id]
        observation = self._scope_passages(
            (_Passage(index.project, index.documents[leaf.document_id], leaf),), diagnostics={}, pair_prose=False,
        )
        if not observation.source_leaves:
            return None
        source, = observation.source_leaves
        policy, = observation.source_policy_records
        if source.content_digest != caption.source_leaf.content_digest:
            raise ValueError("saved figure caption differs from the exact source")
        return ClaimEvidence(source_leaf=source, source_text=leaf.text, source_policy=policy)

    def _scope_raw_figure_origin(
        self, project: SavedProjectVersion, origin: RawFigureReferenceOrigin,
    ) -> RawFigureReferenceOrigin:
        def representation_id(local: str) -> str:
            return "saved-representation:" + _scoped_leaf_key(project, local)

        return replace(
            origin, representation_id=representation_id(origin.representation_id),
            parent_representation_id=representation_id(origin.parent_representation_id),
            source_leaf_ids=tuple(f"leaf:{_scoped_leaf_key(project, item)}" for item in origin.source_leaf_ids),
            source_leaves=tuple(item.model_copy(update={
                "evidence_id": f"source-leaf:{_scoped_leaf_key(project, item.leaf_id)}",
                "leaf_id": f"leaf:{_scoped_leaf_key(project, item.leaf_id)}",
                "document_id": _scoped_document_id(project, item.document_id),
                "generation_id": self.generation.generation_id,
            }) for item in origin.source_leaves),
        )

    def resolve_referenced_figure_roster(
        self, *,
        authorized_document_raw_digests: frozenset[str],
        allowed_access_classes: frozenset[AccessClass],
        allowed_access_scope: frozenset[str],
    ) -> tuple[RawFigureReferenceResolution, ...]:
        self._project_deadline = self._deadline
        resolved = []
        for index in self._indexes.values():
            if index.hybrid_provider is None or index.corpus is None or index.files is None:
                continue
            self._check()
            for result in index.hybrid_provider.resolve_raw_figure_reference_roster(
                authorized_document_raw_digests=authorized_document_raw_digests,
                allowed_access_classes=allowed_access_classes, allowed_access_scope=allowed_access_scope,
                figure_target_resolver=index.corpus.resolve_marker_figure_target,
                figure_asset_resolver=index.corpus.resolve_marker_figure_asset,
            ):
                generation = self.generation.generation_id
                document = _scoped_document_id(index.project, result.mention.document_id)
                caption = self._scope_figure_caption(index, result.caption) if result.caption else None
                if result.caption is not None and caption is None:
                    continue
                resolved.append(replace(
                    result,
                    mention=replace(
                        result.mention, generation_id=generation, document_id=document,
                        origins=tuple(self._scope_raw_figure_origin(index.project, item)
                                      for item in result.mention.origins),
                    ),
                    authenticated_origins=tuple(self._scope_raw_figure_origin(index.project, item)
                                                for item in result.authenticated_origins),
                    caption=caption,
                    asset=replace(result.asset, generation_id=generation, document_id=document) if result.asset else None,
                ))
            index.files.require_read_files_unchanged()
        return tuple(resolved)

    def resolve_caption_discovery_roster(
        self, *,
        authorized_document_raw_digests: frozenset[str],
        allowed_access_classes: frozenset[AccessClass],
        allowed_access_scope: frozenset[str],
    ) -> tuple[CaptionDiscoveryResolution, ...]:
        self._project_deadline = self._deadline
        resolved = []
        for index in self._indexes.values():
            if index.hybrid_provider is None or index.corpus is None or index.files is None:
                continue
            self._check()
            for result in index.hybrid_provider.resolve_caption_discovery_roster(
                authorized_document_raw_digests=authorized_document_raw_digests,
                allowed_access_classes=allowed_access_classes, allowed_access_scope=allowed_access_scope,
                figure_target_resolver=index.corpus.resolve_marker_figure_target,
                figure_asset_resolver=index.corpus.resolve_marker_figure_asset,
            ):
                generation = self.generation.generation_id
                document = _scoped_document_id(index.project, result.mention.document_id)
                leaf_id = f"leaf:{_scoped_leaf_key(index.project, result.mention.caption_leaf_id)}"

                def scope_origin(
                    origin: CaptionDiscoveryOrigin, *, generation_id: str = generation,
                    document_id: str = document, caption_leaf_id: str = leaf_id,
                ) -> CaptionDiscoveryOrigin:
                    return replace(
                        origin, generation_id=generation_id, document_id=document_id, caption_leaf_id=caption_leaf_id,
                    )

                caption = self._scope_figure_caption(index, result.caption) if result.caption else None
                if result.caption is not None and caption is None:
                    continue
                resolved.append(replace(
                    result,
                    mention=replace(
                        result.mention, generation_id=generation, document_id=document, caption_leaf_id=leaf_id,
                        origins=tuple(scope_origin(item) for item in result.mention.origins),
                    ),
                    authenticated_origin=scope_origin(result.authenticated_origin) if result.authenticated_origin else None,
                    caption=caption,
                    asset=replace(result.asset, generation_id=generation, document_id=document) if result.asset else None,
                ))
            index.files.require_read_files_unchanged()
        return tuple(resolved)

    def record_zero_budget_figure_asset_resolution(self) -> None:
        for index in self._indexes.values():
            if index.hybrid_provider is not None:
                index.hybrid_provider.record_zero_budget_figure_asset_resolution()

    def resolve_marker_figure_asset(
        self, *, generation_id: str, document_id: str, figure_element_id: str,
        authorized_document_raw_digests: frozenset[str],
    ) -> ResolvedFigureAsset | None:
        if generation_id != self.generation.generation_id:
            raise ValueError("requested figure names another saved-topic question")
        self._check()
        for index in self._indexes.values():
            for original in index.documents:
                if document_id != _scoped_document_id(index.project, original):
                    continue
                if index.corpus is None or index.files is None:
                    return None
                asset = index.corpus.resolve_marker_figure_asset(
                    generation_id=index.snapshot.generation.generation_id,
                    document_id=original, figure_element_id=figure_element_id,
                    authorized_document_raw_digests=authorized_document_raw_digests,
                )
                index.files.require_read_files_unchanged()
                return replace(asset, generation_id=generation_id, document_id=document_id) if asset else None
        return None

    def _reference_source(
        self, mention: ReferenceMentionSpan,
    ) -> tuple[_ProjectIndex, LocalLibraryProvider, ReferenceMentionSpan]:
        if mention.generation_id != self.generation.generation_id or len(mention.source_leaf_ids) != 1:
            raise ValueError("reference mention is outside the saved-topic question")
        scoped_leaf = mention.source_leaf_ids[0].removeprefix("leaf:")
        citation = self.citations.get(f"source-leaf:{scoped_leaf}")
        if citation is None or citation.saved_project is None:
            raise ValueError("reference mention is not bound to a saved source")
        self._project_deadline = self._deadline
        self._check()
        index = self._indexes[citation.saved_project.project_id]
        if (
            index.project != citation.saved_project or index.hybrid_provider is None
            or mention.document_id != _scoped_document_id(index.project, citation.document_id)
            or mention.source_text_digest != citation.content_digest
        ):
            raise ValueError("the saved-source reference route is unavailable")
        local = mention.model_copy(update={
            "generation_id": index.snapshot.generation.generation_id,
            "document_id": citation.document_id,
            "source_leaf_ids": (citation.source_leaf_id,),
            "source_representation_id": f"reference-source:{citation.source_leaf_id}",
        })
        return index, index.hybrid_provider, local

    def prepare_reference_resolution(
        self, *, request_id: str, proposal: SemanticReferenceProposal, mention: ReferenceMentionSpan,
    ) -> ReferenceResolutionRequest | ReferenceResolutionDecision | None:
        _index, provider, local = self._reference_source(mention)
        return provider.prepare_reference_resolution(request_id=request_id, proposal=proposal, mention=local)

    def recover_reference_context(
        self, *, request_id: str, query: str, proposal: SemanticReferenceProposal, mention: ReferenceMentionSpan,
        allowed_access_scope: frozenset[str], resolution_decision: ReferenceResolutionDecision | None = None,
    ) -> tuple[RetrievalObservation, ReferenceFollowResult]:
        index, provider, local = self._reference_source(mention)

        def admit_caption(ids: tuple[str, ...]) -> bool:
            if len(ids) > self.reading_limit:
                return False
            for key in ids:
                original = index.leaves.get(key)
                if original is None or original.document_id != local.document_id:
                    return False
                passage = _Passage(index.project, index.documents[local.document_id], original)
                owner = self._publication_owners.get(self._passage_identity(passage), index.project.project_id)
                if owner != index.project.project_id:
                    return False
            return True

        found, traversal = provider.recover_reference_context(
            request_id=request_id, query=query, proposal=proposal, mention=local,
            allowed_access_scope=allowed_access_scope, resolution_decision=resolution_decision,
            admit_caption=admit_caption,
        )
        passages = index.exact_passages(found)
        if traversal.resolution_methods != ("printed_caption",):
            return self._scope_passages(passages, diagnostics=found.diagnostics), traversal
        # One local mapped passage can contain several separately citable originals.
        # Carry their scoped identities through to the reader's attachment.
        attachment, = traversal.attachments
        if tuple(p.leaf.leaf_id for p in passages) != attachment.envelope.target_source_leaf_ids:
            raise ValueError("caption originals changed during scope mapping")
        ids = tuple(f"source-leaf:{_source_key(p)}" for p in passages)
        scoped = attachment.model_copy(update={"selected_evidence_ids": ids})
        diagnostics = {**found.diagnostics, "reference_attachments": [scoped.model_dump(mode="json")]}
        observation = self._scope_passages(passages, diagnostics=diagnostics, caption_views=found.retrieval_context)
        if {s.evidence_id for s in observation.source_leaves} != set(ids):
            raise ValueError("caption mapping did not retain the complete source group")
        return observation, replace(traversal, attachments=(scoped,))

    def statuses(
        self, admitted_ids: set[str], cited_ids: set[str],
    ) -> tuple[ProjectSearchStatus, ...]:
        return tuple(ProjectSearchStatus(
            project_id=project.project_id,
            outcome=self._status.get(project.project_id, ProjectSearchOutcome.not_searched),
            search_count=self._counts.get(project.project_id, 0),
            reading=self.reading_report,
            admitted_evidence_count=sum(
                self.citations[item].saved_project == project
                for item in admitted_ids if item in self.citations
            ),
            cited_evidence_count=sum(
                self.citations[item].saved_project == project
                for item in cited_ids if item in self.citations
            ),
        ) for project in self._projects)


class _SavedProjectFollowUpProposer:
    """Refine a ready, uncovered requirement within the pinned projects."""

    def __init__(self, search: SavedProjectSearch) -> None:
        self._search = search

    def propose(
        self, *, plan: ReasoningPlan, coverage: CoverageReport, round_number: int,
    ) -> FollowUpProposal | None:
        requirements = requirements_from_plan(plan)
        by_hop = {item.hop_id: item.requirement_id for item in requirements}
        states = {item.requirement_id: item.state for item in coverage.requirements}
        for hop in plan.hops:
            requirement = by_hop[hop.hop_id]
            if states.get(requirement) not in {
                RequirementCoverageState.missing, RequirementCoverageState.weak,
            }:
                continue
            if any(states.get(by_hop[dependency]) != RequirementCoverageState.covered
                   for dependency in hop.depends_on_hops):
                continue
            query = self._search.prepare_refinement(hop.question)
            if query is not None:
                identity = canonical_digest([plan.request_id, round_number, requirement, query])
                return FollowUpProposal(
                    proposal_id=f"follow-up-proposal:{identity.removeprefix('sha256:')}",
                    query=query,
                    requirement_ids=(requirement,),
                    document_ids=tuple(hop.source_document_ids),
                )
        return None


def _plan_saved_question(
    request: RunnerRequest,
    provider: SavedProjectSearch,
    semantic_session: SemanticPipelineSession,
    *,
    detail: AnswerDetailPreference,
    progress: QuestionProgressCallback,
    prior_plan: QuestionRequirementPlan | None = None,
    guidance: GuidedQuestion | None = None,
) -> RunnerRequest:
    profile = semantic_session.profile
    planner = create_semantic_question_planner(semantic_session, request.cancellation.event)
    if guidance is not None:
        planner.prepare_proposal = guidance.prepare_plan
    report_question_plan(
        progress, plan=None, status=QuestionProgressStatus.started,
        safe_message="Planning the answer within the selected saved topics.",
    )
    report_question_progress(
        progress, stage=QuestionProgressStage.discovering_structure,
        status=QuestionProgressStatus.started,
        safe_message="Finding relevant titles and headings in the selected saved topics.",
    )
    records, documents = provider.discover_structure(request.user_query)
    planner.publication_records_available = provider.publication_records_available
    report_question_progress(
        progress, stage=QuestionProgressStage.discovering_structure,
        status=QuestionProgressStatus.completed,
        safe_message=f"Found {len(records)} authenticated structure records in the selected topics.",
    )
    try:
        plan = prior_plan or plan_reviewed_question(
            planner, progress=progress,
            user_query=request.user_query,
            request_id=request.request_id,
            structure_records=records,
            corpus_document_ids=tuple(documents),
            corpus_document_names=tuple(documents.values()),
            requested_answer_detail=detail,
        )
        if guidance is not None:
            if planner.last_proposal is None:
                raise ValueError("missing_guidance_plan")
            guidance.accept(planner.last_proposal, request.user_query)
    except QueryClarificationRequiredError as exc:
        kind = TerminalOutcomeKind.clarification_required
        message = ("Please clarify the scope of your question in light of the selected Topic guidance."
                   if guidance is not None else str(exc))
    except SemanticCancellationError:
        kind, message = TerminalOutcomeKind.cancelled, "The question was cancelled during planning."
    except TimeoutError:
        kind, message = TerminalOutcomeKind.timeout, "Question planning timed out."
    except (SemanticInvalidOutputError, SemanticProviderUnavailableError) as exc:
        details = reasoning_failure(exc)
        LOGGER.warning("Saved-topic planner failed: %s", details[0] if details else type(exc).__name__)
        kind = TerminalOutcomeKind.provider_unavailable
        message = details[1] if details else "The answer planner was unavailable."
        if isinstance(exc, SemanticInvalidOutputError):
            message = "Planning validation failed. " + message
    except (QuestionPlanContractError, ValueError):
        kind, message = TerminalOutcomeKind.internal_error, "Question planning could not validate the answer scope."
    else:
        bundle = profile.answer_detail_policy_bundle
        policy = bundle.policy_for(plan.effective_answer_detail or detail) if bundle else None
        if bundle is not None and policy is not None:
            decision = decide_remote_context_disclosure(
                request_id=request.request_id, modes=plan.adaptive_context_modes,
                access_scopes=request.allowed_access_scope,
                requested_characters=policy.maximum_reader_context_characters,
                policy=bundle.remote_context_disclosure,
            )
            if decision.disposition == ContextBudgetDisposition.rejected:
                return replace(
                    request, planning_terminal_kind=TerminalOutcomeKind.security_blocked,
                    planning_terminal_message="The requested reading scope exceeds the source disclosure policy.",
                    planning_terminal_diagnostic=decision.reason_code,
                )
        report_question_progress(
            progress, stage=QuestionProgressStage.reviewing_answer_contract,
            status=QuestionProgressStatus.completed,
            safe_message="The reviewed answer contract is bound to this question and its selected topics.",
        )
        report_question_plan(
            progress, plan=plan, status=QuestionProgressStatus.completed,
        )
        provider.configure_plan(plan, progress)
        return replace(
            request,
            question_requirement_plan=plan,
            passage_evidence_limit=(
                provider.reading_limit if request.passage_evidence_limit is not None else None
            ),
            authenticated_navigation_document_ids=(
                frozenset(plan.adaptive_context_document_ids) & frozenset(documents)
            ),
            navigation_generation_id=request.generation.generation_id,
            maximum_decomposed_scopes=policy.maximum_decomposed_scopes if policy else 1,
        )
    return replace(request, planning_terminal_kind=kind, planning_terminal_message=message)


@dataclass(frozen=True)
class SavedProjectAnswer:
    outcome: TerminalOutcome
    citations: tuple[CitationView, ...]
    searches: tuple[ProjectSearchStatus, ...]
    reviewed_claims: ReviewedAnswerClaims | None = None
    search_limitations: tuple[str, ...] = ()
    plan: QuestionRequirementPlan | None = None
    corrective_searches: int = 0
    evidence_limitations: tuple[str, ...] = ()
    processing_notes: tuple[str, ...] = ()
    answer_shortfalls: tuple[AnswerShortfallView, ...] = ()
    release_checkpoint_digest: str | None = None
    checkpoint_recovery_decision: CheckpointRecoveryDecision | None = None
    final_review_action: str | None = None
    citation_bindings: tuple[QuestionCitationBinding, ...] = ()
    search_calls: tuple[tuple[str, int], ...] = ()
    continuation: PartialAnswerWorkingCheckpoint | None = None
    identity: PartialContinuationIdentity | None = None
    resumed_ids: tuple[str, ...] = ()
    rejection_reasons: tuple[str, ...] = ()
    memory_origins: tuple[str, ...] = ()
    memory_result: WikiMemoryRunResult | None = None
    memory_publication: MemoryPublication | None = None
    passage_diagnostics: dict[str, Any] | None = None
    check_display: Callable[[ChatMessageView, tuple[str, ...], tuple[str, ...]], None] | None = None
    restore_display: Callable[[QuestionAnswerPresentation | None], QuestionAnswerPresentation] | None = None
    guidance_notes: tuple[str, ...] = ()


def _retained_reviewed_claims(
    result: DeterministicRunResult,
    scope: ChatProjectScope,
    citations: tuple[CitationView, ...],
    visible_quotes: dict[str, set[str]],
) -> ReviewedAnswerClaims | None:
    outcome = result.terminal_outcome
    answer = result.semantic_answer
    if answer is None or outcome.kind not in {
        TerminalOutcomeKind.completed, TerminalOutcomeKind.partial_answer,
    }:
        return None

    try:
        return _bind_reviewed_claims(result, scope, citations, visible_quotes)
    except (KeyError, ValueError) as exc:
        LOGGER.warning(
            "Reviewed claims omitted for saved-project answer %s (%s).",
            outcome.request_id, type(exc).__name__,
        )
        return None


def _bind_reviewed_claims(
    result: DeterministicRunResult,
    scope: ChatProjectScope,
    citations: tuple[CitationView, ...],
    visible_quotes: dict[str, set[str]],
) -> ReviewedAnswerClaims:
    outcome, run, answer = result.terminal_outcome, result.canonical_run, result.semantic_answer
    if run is None or answer is None:
        raise ValueError("the released answer lacks its source bindings")

    reviewed_claims = {}
    for claim in released_reviewed_claims(result):
        evidence_ids = tuple(dict.fromkeys(
            result.semantic_evidence_id_by_alias[alias] for alias in claim.evidence_aliases
        ))
        reviewed_claims[claim.claim_alias] = ReviewedClaimBinding(
            claim_alias=claim.claim_alias,
            claim_text=claim.text,
            evidence_ids=evidence_ids,
            displayed_evidence_ids=tuple(
                eid for eid in evidence_ids if claim.exact_quote in visible_quotes.get(eid, set())
            ),
        )

    leaves = {leaf.evidence_id: leaf for leaf in run.evidence.source_leaves}
    citations_by_id = {citation.evidence_id: citation for citation in citations}
    released_ids = set(outcome.evidence_ids)
    cited_ids = dict.fromkeys(
        evidence_id for claim in reviewed_claims.values() for evidence_id in claim.evidence_ids
    )
    citation_digests = {}
    for evidence_id in cited_ids:
        citation = citations_by_id[evidence_id]
        project = citation.saved_project
        leaf = leaves[evidence_id]
        if (
            evidence_id not in released_ids
            or project is None or project not in scope.projects or project.corpus_generation_id is None
            or (citation.page_index is None and leaf.source_modality != "publication_details")
            or leaf.citation_label != _saved_citation_label(citation.document_name, citation.page_index)
            or leaf.content_digest != citation.content_digest
            or leaf.document_id != _scoped_document_id(project, citation.document_id)
        ):
            raise ValueError("reviewed evidence differs from the pinned saved citation")
        key = _scoped_leaf_key(project, citation.source_leaf_id)
        if evidence_id != f"source-leaf:{key}" or leaf.leaf_id != f"leaf:{key}":
            raise ValueError("reviewed evidence names another saved passage")
        citation_digests[evidence_id] = saved_citation_digest(citation)

    return ReviewedAnswerClaims(
        request_id=outcome.request_id,
        answer_digest=text_digest(answer.answer_text),
        claims=tuple(reviewed_claims.values()),
        citation_digests=citation_digests,
    )


def answer_saved_projects(
    store: KnowledgeBodyStore,
    scope: ChatProjectScope,
    *,
    question: str,
    request_id: str,
    profile: LibraryRetrievalProfile,
    top_k: int,
    budget: RequestBudget,
    cancellation: CancellationToken,
    progress: QuestionProgressCallback,
    application: DocumentLibraryApplication | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    fallback_profile: LibraryRetrievalProfile | None = None,
    answer_detail: AnswerDetailPreference = AnswerDetailPreference.standard,
    evidence_lane_profile_id: str | None = None,
    execution_policy: ChatExecutionPolicy | None = None,
    durable_attempt_runner: DurableSemanticAttemptRunner | None = None,
    clarification_question: str | None = None,
    working: WorkingGeneration | None = None,
    single_chat: bool = False,
    history_db: RagiDatabase | None = None,
    guidance: GuidedQuestion | None = None,
    full_text_guidance: Guidance | None = None,
    graph_check: Callable[[], None] | None = None,
) -> SavedProjectAnswer:
    """Run the existing planner and grounded answer pipeline over scoped retrieval."""

    semantic_enabled = application is not None and application.semantic_pipeline_profile is not None
    if execution_policy is None and semantic_enabled:
        assert application is not None
        budget = application.request_budget
    lane = evidence_lane_profile_by_id(evidence_lane_profile_id) if evidence_lane_profile_id else None
    passage_search = bool(execution_policy and execution_policy.passage_informed_search)
    fresh_enabled = lane is None or lane.fresh_retrieval_enabled
    isolated = bool(execution_policy and execution_policy.isolated_study)
    if full_text_guidance and (
        guidance or not execution_policy or not execution_policy.full_text_chat
        or execution_policy.direct_answer != "primary" or not isolated
        or len(scope.projects) != 1 or scope.projects[0].project_id != full_text_guidance.topic
    ):
        raise SelectionChangedError("guidance_scope_changed")
    if isolated:
        from super_rag.retrieval.associative_evidence.policy import reader_digest

        if (not single_chat or application is None or not fresh_enabled or execution_policy is None or graph_check is None
                or reader_digest(application.semantic_pipeline_profile, application.semantic_disclosure_authority,
                                 full_text_chat=execution_policy.full_text_chat)
                != execution_policy.evidence_reader_digest):
            raise ValueError("associative evidence is unavailable for this request")
    presentation = None
    if execution_policy is not None and (execution_policy.evidence_context or execution_policy.direct_answer == "explore"):
        presentation = PassageOrder("source")
    elif (
        single_chat and semantic_enabled and fresh_enabled and execution_policy is not None
        and execution_policy.passage_order != "identifier"
    ):
        presentation = PassageOrder(execution_policy.passage_order)
    with ExitStack() as resources:
        provider = SavedProjectSearch(
            store, scope, profile=profile, top_k=top_k, budget=budget,
            cancellation=cancellation, resources=resources,
            embedding_provider=embedding_provider, fallback_profile=fallback_profile, progress=progress,
            final_evidence_limit=lane.final_evidence_limit if lane else None,
            discovery_limit=(
                min(PASSAGE_LIMIT, lane.max_total_candidates if lane else top_k)
                if semantic_enabled and fresh_enabled and passage_search else 0
            ),
            working=working,
            single_chat=single_chat,
            isolated_study=isolated,
            presentation=presentation,
            surrounding_prose=bool(semantic_enabled and fresh_enabled and execution_policy
                                   and execution_policy.surrounding_prose),
            resolver_profile_digest=(
                application.semantic_pipeline_profile.profile_digest if semantic_enabled
                and application is not None and application.semantic_pipeline_profile is not None else ""
            ),
        )
        provider.guidance = guidance
        provider.full_text_guidance = full_text_guidance
        try:
            request = RunnerRequest(
                request_id=request_id, user_query=question, generation=provider.generation,
                budget=budget, cancellation=cancellation,
                passage_informed_search=passage_search, passage_fresh_enabled=fresh_enabled,
                allow_search_shortcuts=not isolated,
                passage_evidence_limit=lane.final_evidence_limit if lane else None,
                configured_settings=(
                    {"chat_execution_policy": execution_policy.model_dump(mode="json")}
                    if execution_policy else {}
                ),
            )
            if clarification_question is not None:
                request = replace(
                    request, planning_terminal_kind=TerminalOutcomeKind.clarification_required,
                    planning_terminal_message=clarification_question,
                )
            memory = None
            shape = f"source-grounded answer; answer-detail={answer_detail.value}"
            origins: dict[str, ChatMessageView] = {}
            memory_notes: tuple[str, ...] = ()
            if (not isolated and guidance is None and single_chat and application and lane and clarification_question is None
                    and (lane.answer_memory_enabled or lane.graph_routing_enabled)):
                try:
                    gen_id = provider.generation.generation_id
                    epoch = history_db.chat_memory_epoch(gen_id) if history_db else ""
                    memory = ChatMemory(store.root, provider.generation, epoch)
                    origins = history_db.chat_memory_origins(gen_id) if history_db else {}
                    memory.exact_revisions = frozenset(
                        key for key, prior in origins.items()
                        if (prior.resolved_question or prior.question) == question
                        and (prior.requested_answer_detail or AnswerDetailPreference.standard) == answer_detail
                    )
                    provider.load_history_sources(memory.active_sources(origins))
                except (OSError, ValueError, KeyError, sqlite3.DatabaseError):
                    memory = None
                    memory_notes = ("Verified history was unavailable for the selected sources.",)
                request = replace(
                    request,
                    pinned_scope_digest=pinned_request_scope_digest(
                        generation=provider.generation, tenant_scope=request.tenant_scope,
                        allowed_access_scope=request.allowed_access_scope,
                    ),
                    allow_search_shortcuts=bool(memory and memory.exact_revisions)
                    and not (execution_policy and execution_policy.effective_effort == "thorough"),
                )
            if clarification_question is not None or (not memory and lane and not lane.fresh_retrieval_enabled):
                result = DeterministicRequestRunner(providers=(), allow_no_evidence_lane=True).run(request)
                return SavedProjectAnswer(result.terminal_outcome, (), ())
            figures_allowed = (
                application is not None and application.semantic_pipeline_profile is not None
                and profile.learned_index_profile_id is not None
                # Saved Chat admission has no explicit per-question image permission.
                and application.semantic_pipeline_profile.profile_id not in REFERENCED_FIGURE_CAPTION_PROFILES
                and not caption_discovery_enabled_for_profile(profile)
                and SemanticTaskKind.figure_interpretation in application.semantic_pipeline_profile.enabled_tasks
                and bool(application.authorized_figure_document_raw_digests)
            )
            semantic_session = (
                application.question_semantic_session(
                    figure_image_budget=3 if figures_allowed else 0,
                    execution_policy=execution_policy, cancellation=cancellation,
                    durable_attempt_runner=cast("SemanticAttemptRunner | None", durable_attempt_runner),
                )
                if application is not None and not cancellation.cancelled else None
            )
            evidence_session = None
            if isolated and not cancellation.cancelled:
                from super_rag.ragi.associative_evidence import connect

                if semantic_session is None or graph_check is None or figures_allowed or execution_policy is None:
                    raise ValueError("this evidence study requires a verified text reader")
                if execution_policy.evidence_context or execution_policy.direct_answer == "explore":
                    from super_rag.retrieval.evidence_context.lines import Catalogue

                    provider._statement_context = Catalogue()
                evidence_session = connect(
                    provider, request, semantic_session, graph_check, execution_policy.associative_mode,
                    verification=execution_policy.answer_verification, context=provider._statement_context,
                    scientific_synthesis=execution_policy.scientific_synthesis,
                    direct_answer=execution_policy.direct_answer,
                    direct_order=execution_policy.direct_order,
                    full_text_chat=execution_policy.full_text_chat,
                    additional_scientific_review=execution_policy.additional_scientific_review is True,
                )
                provider._evidence_guard = evidence_session.guard
                if evidence_session.direct_answer == "primary":
                    from super_rag.ragi.primary_text import answer

                    if guidance or request.planning_terminal_kind:
                        raise ValueError("direct reading requires one unmodified research question")
                    provider._direct_session = evidence_session
                    return answer(
                        provider, request, evidence_session,
                        semantic_session.profile.answer_detail_policy_bundle,
                    )
                if execution_policy.direct_answer in direct_modes.SOURCE_ORDER | direct_modes.BOUNDED:
                    provider._direct_session = evidence_session
            if guidance:
                if semantic_session is None:
                    raise SemanticProviderUnavailableError("Topic guidance requires a reasoning model")
                guidance.install(
                    semantic_session.runtime, direct=bool(evidence_session and evidence_session.direct_answer != "off"),
                )
            if semantic_session is not None and application is not None:
                semantic_profile = semantic_session.profile
                bundle = semantic_profile.answer_detail_policy_bundle
                answer_slice = application.question_answer_slice(
                    semantic_session, progress=progress, cancellation=cancellation,
                    allow_figures=figures_allowed, scoped_figure_asset_resolver=provider.resolve_marker_figure_asset,
                    focused_review_correction=bool(
                        single_chat and fresh_enabled and execution_policy and execution_policy.focused_review_correction
                    ),
                )
                if evidence_session:
                    answer_slice.associative_evidence = evidence_session
                prior_plan = None
                if memory and lane:
                    try:
                        prior_plan = memory.exact_plan(
                            request, provider, lane, application.now(), shape, answer_detail.value,
                            bundle.policy_for(answer_detail).policy_id if bundle else None,
                            linked_answer_review=answer_slice.linked_answer_review,
                        )
                    except (KeyError, OSError, RuntimeError, ValueError):
                        memory = None
                        memory_notes = ("The earlier answer contract could not be checked.",)
                request = _plan_saved_question(
                    replace(
                        request, minimum_query_term_overlap=0.0,
                        reader_profile_id=semantic_profile.profile_id,
                        semantic_pipeline_profile_id=semantic_profile.profile_id,
                        pinned_scope_digest=request.pinned_scope_digest or provider.generation.manifest_digest,
                        provider_identity_digest=canonical_digest(semantic_profile.execution_identity),
                        context_disclosure_policy_digest=(
                            canonical_digest(bundle.remote_context_disclosure) if bundle else None
                        ),
                        semantic_authoritative=True,
                        allow_qualified_unresolved_answers=semantic_profile.qualified_unresolved_answers_enabled,
                        semantic_concurrency_policy=semantic_profile.concurrency_policy,
                        semantic_concurrency_limit=application.semantic_concurrency_limit,
                    ), provider, semantic_session, detail=answer_detail, progress=progress, prior_plan=prior_plan,
                    guidance=guidance,
                )
                if evidence_session and evidence_session.direct_answer in direct_modes.PAPERS:
                    from super_rag.ragi.paper_reading import prepare

                    provider._paper_groups = prepare(provider, request, bundle)
                follow_up, sufficiency, reference_resolver = application.question_reasoning_services(
                    semantic_session, cancellation,
                )
                if presentation is not None and isinstance(sufficiency, SemanticEvidenceAssessor):
                    sufficiency.presentation = presentation
                    answer_slice.presentation = presentation
                current_sources = cast(RuntimeRetrievalProvider, provider)
                if isolated and lane and (lane.answer_memory_enabled or lane.graph_routing_enabled):
                    from super_rag.wiki.memory import fresh_lane_provider

                    initial_limit = None
                    if evidence_session and evidence_session.direct_answer == "retained" and provider._paper_groups:
                        from super_rag.ragi.paper_reading import retained_limit

                        initial_limit = retained_limit(
                            provider, lane, semantic_profile.workload_limits.maximum_evidence_items,
                            answer_slice.limits.maximum_evidence_items,
                        )
                    current_sources = fresh_lane_provider(
                        current_sources, lane, passage_search=passage_search,
                        initial_reading_limit=initial_limit,
                    )
                runner = DeterministicRequestRunner(
                    providers=(current_sources,),
                    follow_up_proposer=follow_up,
                    semantic_sufficiency_assessor=sufficiency,
                    reader_variant=application.reader_variant,
                    semantic_answer_reviewer=application.semantic_answer_reviewer,
                    answer_repairer=application.answer_repairer,
                    semantic_requirement_grounder=application.semantic_requirement_grounder,
                    semantic_answer_slice=answer_slice,
                    progress=progress,
                    report_retrieval_progress=False,
                    referenced_figure_dispatcher=build_referenced_figure_dispatcher(
                        semantic_session, figure_image_budget=3 if figures_allowed else 0,
                        figure_selection_contract_version="v1" if figures_allowed else "v2",
                        authorized_document_raw_digests=application.authorized_figure_document_raw_digests,
                        resolve_referenced_figure_roster=provider.resolve_referenced_figure_roster,
                        resolve_caption_discovery_roster=provider.resolve_caption_discovery_roster,
                        asset_revalidator=provider.resolve_marker_figure_asset,
                        zero_image_budget_trace=provider.record_zero_budget_figure_asset_resolution,
                    ),
                    structural_recovery_policy=profile.structural_recovery_policy,
                    reference_traversal_policy=profile.reference_traversal_policy,
                    semantic_reference_resolver=reference_resolver,
                )
            else:
                runner = DeterministicRequestRunner(
                    providers=(cast(RuntimeRetrievalProvider, provider),),
                    follow_up_proposer=_SavedProjectFollowUpProposer(provider),
                    progress=progress,
                    report_retrieval_progress=False,
                )
            history = None
            pending = None
            continuation, identity = None, None
            resumed_ids: tuple[str, ...] = ()
            rejections: tuple[str, ...] = ()
            if lane and not lane.fresh_retrieval_enabled and not memory:
                limited = DeterministicRequestRunner(providers=(), allow_no_evidence_lane=True).run(request)
                return SavedProjectAnswer(limited.terminal_outcome, (), (), processing_notes=memory_notes)
            if memory and lane and application:
                if (request.question_requirement_plan and history_db and lane.answer_memory_enabled
                        and lane.fresh_retrieval_enabled and not request.planning_terminal_kind):
                    identity = continuation_identity(application, provider, question, answer_detail,
                                                     lane.profile_id, request.question_requirement_plan)
                    if identity and execution_policy and execution_policy.effective_effort != "thorough":
                        try:
                            continuation, rejections = resume(history_db, provider, identity)
                        except (ValueError, KeyError, OSError):
                            rejections = ("predecessor_corrupt",)
                        if continuation:
                            resumed_ids = tuple(item.evidence_id for item in continuation.evidence_bindings
                                                if item.evidence_id in provider.history_states)
                semantic_digest = semantic_session.profile.profile_digest if semantic_session else None
                history = memory.run(
                    request, provider, runner, lane, application.now, shape, resumed_ids,
                    semantic_digest=semantic_digest,
                )
                result = history.run.model_copy(update={"terminal_outcome": history.released_outcome})
                if history.released_outcome.kind == TerminalOutcomeKind.completed:
                    try:
                        pending = memory.prepare(
                            history, question, shape, application.now(),
                            semantic_digest,
                        )
                    except (ValueError, KeyError, OSError):
                        memory_notes = ("Verified history could not retain this answer.",)
            else:
                result = runner.run(request)
        finally:
            provider.finish()
        outcome = result.terminal_outcome
        citations, visible_quotes = provider.answer_citations(result)
        if history and history.selected_revision and outcome.answer_text:
            original = origins[history.selected_revision.revision_id]
            if (set(outcome.evidence_ids) != set(original.evidence_ids)
                    or any(item.evidence_id not in provider.history_states for item in original.citations)):
                raise SelectionChangedError("exact_memory_source_changed")
            for item in original.citations:
                verified = render_citation(
                    provider.citations[item.evidence_id], provider.history_states[item.evidence_id].source_text,
                    item.excerpt_ranges, reviewed_range=item.reviewed_context_range,
                )
                if saved_citation_digest(verified) != saved_citation_digest(item):
                    raise SelectionChangedError("exact_memory_display_changed")
            citations = original.citations
        statuses = provider.statuses(
            set(result.admitted_evidence_ids), set(outcome.evidence_ids) if outcome.answer_text else set()
        )
        semantic_answer = result.semantic_answer
        bindings = (
            _question_citation_bindings(history) if history else run_citation_bindings(result)
        ) if outcome.answer_text else ()
        check_display = None
        restore_display = None
        if isolated and outcome.answer_text:
            from super_rag.ragi.associative_evidence import check_result

            if evidence_session is None:
                raise SelectionChangedError("missing_graph_session")
            display = check_result(evidence_session, result, provider, citations, bindings)
            check_display = display.review
            if evidence_session.corrections:
                restore_display = display.restore
        claims = None if isolated else _retained_reviewed_claims(result, scope, citations, visible_quotes)
        if pending and pending.admission.revision and semantic_answer is None and outcome.answer_text:
            revision = pending.admission.revision
            try:
                claims = ReviewedAnswerClaims(
                    request_id=outcome.request_id, answer_digest=text_digest(outcome.answer_text),
                    citation_digests={c.evidence_id: saved_citation_digest(c) for c in citations},
                    claims=tuple(ReviewedClaimBinding(
                        claim_alias=f"C{i}", claim_text=item.claim_text,
                        evidence_ids=tuple(item.evidence_ids),
                        displayed_evidence_ids=tuple(c.evidence_id for c in citations
                            if c.evidence_id in item.evidence_ids and c.excerpt_ranges),
                    ) for i, item in enumerate(revision.claim_bindings, 1)),
                )
            except ValueError:
                memory_notes += ("The Wiki could not display the full claim mapping.",)
        qualifications = merge_evidence_limitations(
            history.released_memory_limitations(outcome) if history else (),
            semantic_answer.evidence_limitations if semantic_answer else (),
            maximum_items=500,
        )
        return SavedProjectAnswer(
            outcome, citations, statuses, claims,
            tuple(
                f"{index.project.title}: RAGI used keyword search where semantic search was unavailable."
                for index in provider._indexes.values() if index.dense_fallback
            ),
            plan=result.question_requirement_plan,
            corrective_searches=max(0, result.snapshot.retrieval_rounds - 1),
            evidence_limitations=reconcile_publication_qualifications(
                qualifications, citations, answer_text=outcome.answer_text or "", bindings=bindings,
            ),
            search_calls=tuple(provider.search_calls.items()),
            identity=identity, continuation=continuation, resumed_ids=resumed_ids, rejection_reasons=rejections,
            memory_origins=tuple(origins) if history else (),
            memory_result=history, memory_publication=pending,
            passage_diagnostics=result.provider_diagnostics.get("passage_search"),
            processing_notes=memory_notes + (
                semantic_answer.processing_notes if semantic_answer else
                (outcome.user_message,) if outcome.kind == TerminalOutcomeKind.processing_limited and outcome.user_message else ()
            ),
            answer_shortfalls=tuple(
                AnswerShortfallView.model_validate(item.model_dump(mode="json"))
                for item in semantic_answer.shortfalls
            ) if semantic_answer else (),
            release_checkpoint_digest=semantic_answer.release_checkpoint_digest if semantic_answer else None,
            checkpoint_recovery_decision=semantic_answer.checkpoint_recovery_decision if semantic_answer else None,
            final_review_action=semantic_answer.usefulness_review.action if semantic_answer else None,
            citation_bindings=bindings, check_display=check_display, restore_display=restore_display,
        )
