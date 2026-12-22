"""Safe lifecycle operations for complete knowledge bodies and active Wiki state."""

from __future__ import annotations

import logging
import os
import re
import shutil
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.library.store import DocumentLibraryStore
from super_rag.locking import operating_system_reentrant_lock
from super_rag.ragi.knowledge_body import (
    BODY_ID_PATTERN,
    BODY_INSTANCE_ID_PATTERN,
    BODY_VERSION_ID_PATTERN,
    MAX_KNOWLEDGE_BODY_PACKAGE_LINEAGE,
    NO_TOPIC_WORKSPACE_ID,
    SHA256_PATTERN,
    ActiveKnowledgeBodyPointer,
    AuthenticatedBodyMaterialization,
    KnowledgeBodyClosure,
    KnowledgeBodyFilesystemJournal,
    KnowledgeBodyLineage,
    KnowledgeBodyMaintenanceMode,
    KnowledgeBodyMaintenanceState,
    KnowledgeBodyManifest,
    KnowledgeBodyRootScheme,
    KnowledgeBodyStore,
    KnowledgeBodyTransactionKind,
    KnowledgeBodyTransactionState,
    KnowledgeBodyWorkingState,
    VerifiedKnowledgeBodyManifestMetadata,
    build_active_body_closure,
    build_fresh_only_body_closure,
    build_incremental_active_body_closure,
    build_legacy_manifest_inventory_delta,
    build_merkle_inventory_delta,
    make_active_pointer,
    make_compacted_knowledge_body_manifest,
    make_incremental_knowledge_body_manifest,
    make_knowledge_body_manifest,
    reproject_knowledge_body_closure,
)
from super_rag.ragi.merkle_inventory import MerkleInventoryStore
from super_rag.ragi.recycle_bin import (
    RecycleBinAdapter,
    RecycleBinOutcome,
    RecycleBinReceipt,
)
from super_rag.retrieval.contracts import canonical_digest, canonical_json_bytes
from super_rag.wiki.routing_store import QuestionGraphStore
from super_rag.wiki.store import WikiStore

_SAFE_NAME = re.compile(r"^[^/\\\x00-\x1f\x7f]{1,200}$")
_COPY_PROGRESS_FILE_INTERVAL = 64
_COPY_PROGRESS_BYTE_INTERVAL = 4 * 1024 * 1024
_LOGGER = logging.getLogger(__name__)


def _bounded_copy_progress(
    *,
    total_file_count: int,
    total_byte_count: int,
    persist: Callable[[int, int], None],
) -> Callable[[int, int], None]:
    """Persist bounded copy checkpoints while retaining exact final counts."""
    file_interval = min(_COPY_PROGRESS_FILE_INTERVAL, max(1, (total_file_count + 19) // 20))
    completed_file_count = 0
    completed_byte_count = 0
    persisted_file_count = 0
    persisted_byte_count = 0

    def record(file_delta: int, byte_delta: int) -> None:
        nonlocal completed_file_count, completed_byte_count
        nonlocal persisted_file_count, persisted_byte_count
        completed_file_count += file_delta
        completed_byte_count += byte_delta
        final = (
            completed_file_count == total_file_count and completed_byte_count == total_byte_count
        )
        if (
            final
            or completed_file_count - persisted_file_count >= file_interval
            or completed_byte_count - persisted_byte_count >= _COPY_PROGRESS_BYTE_INTERVAL
        ):
            persist(completed_file_count, completed_byte_count)
            persisted_file_count = completed_file_count
            persisted_byte_count = completed_byte_count

    return record


class _ClosedModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class KnowledgeBodyStartupState(StrEnum):
    current = "current"
    empty_uninitialized = "empty_uninitialized"
    legacy_initialization_required = "legacy_initialization_required"
    recovering = "recovering"
    recovery_required = "recovery_required"


class DirtyBodyDecision(StrEnum):
    save_current = "save_current"
    discard_current = "discard_current"
    cancel = "cancel"


class LifecycleOperation(StrEnum):
    initialize = "initialize"
    save = "save"
    load = "load"
    new_body = "new_body"
    end_modifications = "end_modifications"
    delete_wiki = "delete_wiki"


class LifecycleResultStatus(StrEnum):
    completed = "completed"
    cancelled = "cancelled"
    retained_recovery = "retained_recovery"
    recovery_required = "recovery_required"


class LifecycleProgressStatus(StrEnum):
    pending = "pending"
    running = "running"
    completed = "completed"
    cancelled = "cancelled"
    retained_recovery = "retained_recovery"
    recovery_required = "recovery_required"
    failed = "failed"


class LifecycleProgressStage(StrEnum):
    prepared = "prepared"
    validating = "validating"
    copying = "copying"
    publishing = "publishing"
    switching = "switching"
    recycling = "recycling"
    reopening = "reopening"
    projecting = "projecting"
    completed = "completed"
    rolled_back = "rolled_back"
    recovery_required = "recovery_required"


class WikiDeleteJournalState(StrEnum):
    prepared = "prepared"
    predecessor_moved = "predecessor_moved"
    recycle_started = "recycle_started"
    receipt_recorded = "receipt_recorded"
    pointer_committed = "pointer_committed"
    completed = "completed"
    rolled_back = "rolled_back"
    recovery_required = "recovery_required"


class WikiDeleteFault(StrEnum):
    none = "none"
    after_journal = "after_journal"
    after_predecessor_move = "after_predecessor_move"
    after_recycle_started = "after_recycle_started"
    after_receipt = "after_receipt"
    after_pointer = "after_pointer"


class KnowledgeBodyStartupView(_ClosedModel):
    state: KnowledgeBodyStartupState
    workers_admitted: bool
    reason_code: str
    active_body_id: str | None = Field(default=None, pattern=BODY_ID_PATTERN)
    active_working_instance_id: str | None = Field(
        default=None,
        pattern=BODY_INSTANCE_ID_PATTERN,
    )
    degraded_reasons: tuple[str, ...] = ()
    retained_recovery_relative_paths: tuple[str, ...] = ()


class _FreshOnlyDegradationRecord(_ClosedModel):
    schema_version: Literal["ragi-fresh-only-degradation.v1"] = "ragi-fresh-only-degradation.v1"
    transaction_id: str
    body_id: str = Field(pattern=BODY_ID_PATTERN)
    working_instance_id: str = Field(pattern=BODY_INSTANCE_ID_PATTERN)
    predecessor_pointer_digest: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
    )
    successor_pointer_digest: str = Field(pattern=SHA256_PATTERN)
    successor_wiki_root: str = Field(pattern=SHA256_PATTERN)
    successor_question_graph_root: str = Field(pattern=SHA256_PATTERN)
    retained_recovery_relative_path: str
    reason_code: Literal["invalid_wiki_isolated_for_fresh_only"]
    updated_at: str


class KnowledgeBodyLifecycleCommand(_ClosedModel):
    idempotency_key: str = Field(min_length=1, max_length=300)
    expected_pointer_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    expected_body_id: str | None = Field(default=None, pattern=BODY_ID_PATTERN)
    expected_working_instance_id: str | None = Field(
        default=None,
        pattern=BODY_INSTANCE_ID_PATTERN,
    )
    dirty_decision: DirtyBodyDecision | None = None
    save_current_display_name: str | None = Field(default=None, max_length=200)
    cancellation_token: str | None = Field(default=None, min_length=1, max_length=300)
    confirmation: bool = False


class SavedKnowledgeBodyView(_ClosedModel):
    body_id: str = Field(pattern=BODY_ID_PATTERN)
    version_id: str = Field(pattern=BODY_VERSION_ID_PATTERN)
    display_name: str
    created_at: str
    parent_version_id: str | None = Field(default=None, pattern=BODY_VERSION_ID_PATTERN)
    branch_point_version_id: str | None = Field(
        default=None,
        pattern=BODY_VERSION_ID_PATTERN,
    )
    byte_size: int = Field(ge=0)
    document_count: int = Field(ge=0)
    wiki_entry_count: int = Field(ge=0)
    corpus_generation_id: str | None = None
    wiki_generation_id: str | None = None
    question_graph_generation_id: str | None = None
    manifest_digest: str = Field(pattern=SHA256_PATTERN)


class WikiStateBundle(_ClosedModel):
    relative_path: Literal["wiki-state"] = "wiki-state"
    wiki_generation_id: str | None = None
    question_graph_generation_id: str | None = None
    wiki_entry_count: int = Field(ge=0)
    byte_size: int = Field(ge=0)
    inventory_digest: str = Field(pattern=SHA256_PATTERN)


class KnowledgeBodyLifecycleResult(_ClosedModel):
    operation: LifecycleOperation
    transaction_id: str
    status: LifecycleResultStatus
    reason_code: str
    active_pointer: ActiveKnowledgeBodyPointer | None = None
    saved_version: SavedKnowledgeBodyView | None = None
    recycle_receipt: RecycleBinReceipt | None = None
    retained_recovery_relative_path: str | None = None

    @model_validator(mode="after")
    def _recovery_path_matches_status(self) -> KnowledgeBodyLifecycleResult:
        if (
            self.status == LifecycleResultStatus.retained_recovery
            and self.retained_recovery_relative_path is None
        ):
            raise ValueError("retained recovery results require a confined recovery path")
        return self


class LifecycleTransactionView(_ClosedModel):
    schema_version: Literal["ragi-lifecycle-transaction.v1"] = "ragi-lifecycle-transaction.v1"
    transaction_id: str
    idempotency_key_digest: str = Field(pattern=SHA256_PATTERN)
    request_digest: str = Field(pattern=SHA256_PATTERN)
    operation: LifecycleOperation
    stage: LifecycleProgressStage
    status: LifecycleProgressStatus
    started_at: str
    updated_at: str
    cancellable: bool
    file_count: int = Field(default=0, ge=0)
    completed_file_count: int = Field(default=0, ge=0)
    byte_count: int = Field(default=0, ge=0)
    completed_byte_count: int = Field(default=0, ge=0)
    reason_code: str | None = Field(default=None, max_length=200)
    result: KnowledgeBodyLifecycleResult | None = None

    @model_validator(mode="after")
    def _progress_is_closed(self) -> LifecycleTransactionView:
        if self.completed_file_count > self.file_count:
            raise ValueError("completed lifecycle files exceed the declared total")
        if self.completed_byte_count > self.byte_count:
            raise ValueError("completed lifecycle bytes exceed the declared total")
        if self.status == LifecycleProgressStatus.completed and self.result is None:
            raise ValueError("completed lifecycle progress requires a result")
        return self


class WikiDeleteJournal(_ClosedModel):
    schema_version: Literal["ragi-wiki-delete-journal.v1"] = "ragi-wiki-delete-journal.v1"
    transaction_id: str
    idempotency_key_digest: str = Field(pattern=SHA256_PATTERN)
    request_digest: str = Field(pattern=SHA256_PATTERN)
    state: WikiDeleteJournalState
    predecessor_pointer: ActiveKnowledgeBodyPointer
    intended_pointer: ActiveKnowledgeBodyPointer | None = None
    bundle: WikiStateBundle
    recovery_relative_path: str
    staged_relative_path: str
    updated_at: str
    recycle_receipt: RecycleBinReceipt | None = None
    journal_digest: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _journal_is_authenticated(self) -> WikiDeleteJournal:
        for value in (self.recovery_relative_path, self.staged_relative_path):
            path = Path(value)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Wiki-delete journal path is not confined")
        payload = self.model_dump(mode="json", exclude={"journal_digest"})
        if canonical_digest(payload) != self.journal_digest:
            raise ValueError("Wiki-delete journal digest is invalid")
        return self


class _LifecycleIdempotencyRecord(_ClosedModel):
    schema_version: Literal["ragi-lifecycle-idempotency.v1"] = "ragi-lifecycle-idempotency.v1"
    idempotency_key_digest: str = Field(pattern=SHA256_PATTERN)
    request_digest: str = Field(pattern=SHA256_PATTERN)
    result: KnowledgeBodyLifecycleResult


class KnowledgeBodyOverview(_ClosedModel):
    editing_closed: bool = Field(default=False, exclude_if=lambda value: not value)
    startup: KnowledgeBodyStartupView
    active_pointer: ActiveKnowledgeBodyPointer | None = None
    working_state: KnowledgeBodyWorkingState | None = None
    modified: bool | None = None
    saved_versions: tuple[SavedKnowledgeBodyView, ...] = ()


class InitializeKnowledgeBodySubmission(_ClosedModel):
    command: KnowledgeBodyLifecycleCommand


class SaveKnowledgeBodySubmission(_ClosedModel):
    command: KnowledgeBodyLifecycleCommand
    display_name: str | None = None


class LoadKnowledgeBodySubmission(_ClosedModel):
    command: KnowledgeBodyLifecycleCommand
    body_id: str = Field(pattern=BODY_ID_PATTERN)
    version_id: str = Field(pattern=BODY_VERSION_ID_PATTERN)


class NewKnowledgeBodySubmission(_ClosedModel):
    command: KnowledgeBodyLifecycleCommand


class DeleteWikiStateSubmission(_ClosedModel):
    command: KnowledgeBodyLifecycleCommand
    expected_entry_count: int = Field(ge=0)


class CancelLifecycleSubmission(_ClosedModel):
    cancellation_token: str = Field(min_length=1, max_length=300)


class ActiveBodyResourceController(Protocol):
    def close_for_switch(self, pointer: ActiveKnowledgeBodyPointer | None) -> None: ...

    def reopen_after_switch(self, pointer: ActiveKnowledgeBodyPointer) -> None: ...


class NullActiveBodyResourceController:
    """Resource boundary for processes which do not retain body-backed handles."""

    def close_for_switch(self, pointer: ActiveKnowledgeBodyPointer | None) -> None:
        del pointer

    def reopen_after_switch(self, pointer: ActiveKnowledgeBodyPointer) -> None:
        del pointer


class LifecycleResourceBusyError(RuntimeError):
    """Raised when queued or active body work prevents a safe resource cutover."""


class KnowledgeBodyDisplayNameConflictError(ValueError):
    """A first-save display name is already bound to another logical body."""


class KnowledgeBodyDisplayNameImmutableError(ValueError):
    """A later save attempted to change a logical body's immutable v1 name."""


class LifecycleCancellationRequestedError(RuntimeError):
    """Raised only while a lifecycle transaction is still safe to cancel."""


class KnowledgeBodyLifecycleService:
    """Coordinate generation cutover, save/load/new, and recoverable Wiki deletion."""

    def __init__(
        self,
        store: KnowledgeBodyStore,
        recycle_bin: RecycleBinAdapter,
        *,
        resources: ActiveBodyResourceController | None = None,
        registry_rebuilder: Callable[[str], None] | None = None,
        registry_projector: (
            Callable[
                [
                    Path,
                    KnowledgeBodyManifest | VerifiedKnowledgeBodyManifestMetadata,
                    str,
                ],
                None,
            ]
            | None
        ) = None,
        saved_version_reader: Callable[[], tuple[SavedKnowledgeBodyView, ...]] | None = None,
        saved_version_projector: Callable[[SavedKnowledgeBodyView], None] | None = None,
        operation_guard: Callable[[], AbstractContextManager[object]] | None = None,
    ) -> None:
        self.store = store
        self.recycle_bin = recycle_bin
        self.resources = resources or NullActiveBodyResourceController()
        self.registry_rebuilder = registry_rebuilder
        self.registry_projector = registry_projector
        self.saved_version_reader = saved_version_reader
        self.saved_version_projector = saved_version_projector
        self.operation_guard = operation_guard or nullcontext

    def initialize_clean(
        self,
        command: KnowledgeBodyLifecycleCommand,
        *,
        updated_at: str,
    ) -> KnowledgeBodyLifecycleResult:
        return self._execute_idempotent(
            command,
            operation=LifecycleOperation.initialize,
            arguments={},
            updated_at=updated_at,
            execute=lambda transaction_id, started_at, _key, _request: self._initialize_clean(
                command,
                transaction_id=transaction_id,
                updated_at=started_at,
            ),
        )

    def save(
        self,
        command: KnowledgeBodyLifecycleCommand,
        *,
        display_name: str | None,
        updated_at: str,
        fault: Literal[
            "none",
            "before_manifest",
            "after_manifest",
            "after_publication",
        ] = "none",
    ) -> KnowledgeBodyLifecycleResult:
        return self._execute_idempotent(
            command,
            operation=LifecycleOperation.save,
            arguments={"display_name": display_name},
            updated_at=updated_at,
            execute=lambda transaction_id, started_at, _key, _request: self._save(
                command,
                transaction_id=transaction_id,
                display_name=display_name,
                updated_at=started_at,
                fault=fault,
            ),
        )

    def load(
        self,
        command: KnowledgeBodyLifecycleCommand,
        *,
        body_id: str,
        version_id: str,
        updated_at: str,
    ) -> KnowledgeBodyLifecycleResult:
        return self._execute_idempotent(
            command,
            operation=LifecycleOperation.load,
            arguments={"body_id": body_id, "version_id": version_id},
            updated_at=updated_at,
            execute=lambda transaction_id, started_at, _key, _request: self._load(
                command,
                transaction_id=transaction_id,
                body_id=body_id,
                version_id=version_id,
                updated_at=started_at,
            ),
        )

    def new_body(
        self,
        command: KnowledgeBodyLifecycleCommand,
        *,
        updated_at: str,
        end_modifications: bool = False,
    ) -> KnowledgeBodyLifecycleResult:
        operation = (
            LifecycleOperation.end_modifications if end_modifications else LifecycleOperation.new_body
        )
        return self._execute_idempotent(
            command,
            operation=operation,
            arguments={},
            updated_at=updated_at,
            execute=lambda transaction_id, started_at, _key, _request: self._new_body(
                command,
                transaction_id=transaction_id,
                updated_at=started_at,
                operation=operation,
            ),
        )

    def delete_wiki(
        self,
        command: KnowledgeBodyLifecycleCommand,
        *,
        expected_entry_count: int,
        updated_at: str,
        fault: WikiDeleteFault = WikiDeleteFault.none,
    ) -> KnowledgeBodyLifecycleResult:
        return self._execute_idempotent(
            command,
            operation=LifecycleOperation.delete_wiki,
            arguments={"expected_entry_count": expected_entry_count},
            updated_at=updated_at,
            execute=lambda transaction_id, started_at, key, request: self._delete_wiki(
                command,
                transaction_id=transaction_id,
                idempotency_key_digest=key,
                request_digest=request,
                expected_entry_count=expected_entry_count,
                updated_at=started_at,
                fault=fault,
            ),
        )

    def request_cancellation(self, cancellation_token: str, *, updated_at: str) -> None:
        """Durably request cancellation without exposing body content."""

        root = self._cancellation_root()
        digest = canonical_digest({"cancellation_token": cancellation_token})
        self._atomic_write(
            root / f"{digest.removeprefix('sha256:')}.json",
            canonical_json_bytes(
                {
                    "schema_version": "ragi-lifecycle-cancellation.v1",
                    "cancellation_token_digest": digest,
                    "requested_at": updated_at,
                }
            ),
        )

    def transaction_views(self) -> tuple[LifecycleTransactionView, ...]:
        root = self._transaction_root()
        return tuple(
            LifecycleTransactionView.model_validate_json(path.read_bytes())
            for path in sorted(root.glob("*.json"), key=lambda item: item.name)
        )

    def _maintenance_state(self) -> KnowledgeBodyMaintenanceState | None:
        path = self.store.maintenance_path
        if not path.exists() and not path.is_symlink():
            return None
        if path.is_symlink() or not path.is_file():
            raise ValueError("maintenance state is not a regular file")
        return KnowledgeBodyMaintenanceState.model_validate_json(path.read_bytes())

    def classify_startup(self) -> KnowledgeBodyStartupView:
        reconciled_root_scheme = False
        try:
            state = self._maintenance_state()
        except (OSError, ValueError):
            return KnowledgeBodyStartupView(
                state=KnowledgeBodyStartupState.recovery_required,
                workers_admitted=False,
                reason_code="maintenance_state_unreadable",
            )
        if state is not None:
            if state.mode == KnowledgeBodyMaintenanceMode.recovery_required:
                return KnowledgeBodyStartupView(
                    state=KnowledgeBodyStartupState.recovery_required,
                    workers_admitted=False,
                    reason_code="maintenance_recovery_required",
                )
            if state.mode == KnowledgeBodyMaintenanceMode.switching:
                return KnowledgeBodyStartupView(
                    state=KnowledgeBodyStartupState.recovering,
                    workers_admitted=False,
                    reason_code="incomplete_lifecycle_transaction",
                )
        try:
            pointer = self.store.read_active_pointer()
        except (OSError, ValueError):
            return KnowledgeBodyStartupView(
                state=KnowledgeBodyStartupState.legacy_initialization_required,
                workers_admitted=False,
                reason_code="unsupported_active_pointer",
            )
        if pointer is not None:
            try:
                library = DocumentLibraryStore(self.store.active_body_root)
                closure = build_active_body_closure(
                    self.store.active_body_root,
                    document_store=library,
                    root_scheme=pointer.root_scheme,
                )
            except (OSError, RuntimeError, ValueError):
                if self._unsupported_active_layout():
                    return KnowledgeBodyStartupView(
                        state=KnowledgeBodyStartupState.legacy_initialization_required,
                        workers_admitted=False,
                        reason_code="fresh_initialization_required",
                        active_body_id=pointer.body_id,
                        active_working_instance_id=pointer.working_instance_id,
                    )
                if self._fresh_only_components_match(pointer):
                    return KnowledgeBodyStartupView(
                        state=KnowledgeBodyStartupState.current,
                        workers_admitted=True,
                        reason_code="fresh_only_invalid_wiki",
                        active_body_id=pointer.body_id,
                        active_working_instance_id=pointer.working_instance_id,
                        degraded_reasons=("invalid_wiki_isolated_for_fresh_only",),
                    )
                return KnowledgeBodyStartupView(
                    state=KnowledgeBodyStartupState.recovery_required,
                    workers_admitted=False,
                    reason_code="active_body_authentication_failed",
                    active_body_id=pointer.body_id,
                    active_working_instance_id=pointer.working_instance_id,
                )
            if (
                closure.root_digest != pointer.body_root_digest
                or closure.component_roots != pointer.component_roots
            ):
                pointer_is_mislabeled_canonical = False
                if pointer.root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2:
                    canonical = reproject_knowledge_body_closure(
                        closure,
                        root_scheme=KnowledgeBodyRootScheme.canonical_list_v1,
                    )
                    pointer_is_mislabeled_canonical = (
                        canonical.root_digest == pointer.body_root_digest
                        and canonical.component_roots == pointer.component_roots
                    )
                if not pointer_is_mislabeled_canonical:
                    return KnowledgeBodyStartupView(
                        state=KnowledgeBodyStartupState.recovery_required,
                        workers_admitted=False,
                        reason_code="active_pointer_roots_differ",
                        active_body_id=pointer.body_id,
                        active_working_instance_id=pointer.working_instance_id,
                    )
                successor = make_active_pointer(
                    body_id=pointer.body_id,
                    working_instance_id=pointer.working_instance_id,
                    base_saved_body_version_id=pointer.base_saved_body_version_id,
                    parent_version_id=pointer.parent_version_id,
                    branch_point_version_id=pointer.branch_point_version_id,
                    active_epoch=pointer.active_epoch,
                    mutation_sequence=pointer.mutation_sequence,
                    component_roots=closure.component_roots,
                    body_root_digest=closure.root_digest,
                    base_manifest_digest=pointer.base_manifest_digest,
                    activated_at=pointer.activated_at,
                    root_scheme=KnowledgeBodyRootScheme.merkle_treap_v2,
                )
                with self.store.exclusive_body_transaction(
                    actor="knowledge-body-root-scheme-reconciliation"
                ):
                    current = self.store.read_active_pointer()
                    if current is None or current.pointer_digest != pointer.pointer_digest:
                        return KnowledgeBodyStartupView(
                            state=KnowledgeBodyStartupState.recovery_required,
                            workers_admitted=False,
                            reason_code="active_pointer_changed_during_integrity_check",
                            active_body_id=pointer.body_id,
                            active_working_instance_id=pointer.working_instance_id,
                        )
                    self.store._replace_active_pointer(successor)
                pointer = successor
                reconciled_root_scheme = True
            try:
                if pointer.root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2:
                    persisted_roots = self.store._seed_merkle_inventory(closure)
                    if persisted_roots != pointer.component_roots:
                        raise ValueError(
                            "persisted Merkle roots differ from the authenticated body"
                        )
                    metadata = library.active_generation_metadata()
                    self.store._write_active_merkle_cache(
                        pointer,
                        corpus_generation_id=(
                            metadata.generation.generation_id
                            if metadata is not None
                            else None
                        ),
                        corpus_documents=metadata.documents if metadata is not None else (),
                    )
                else:
                    self.store.cache_active_closure(
                        pointer,
                        closure,
                        document_store=library,
                    )
            except OSError:
                pass
            degradations = self._degradation_records(pointer)
            return KnowledgeBodyStartupView(
                state=KnowledgeBodyStartupState.current,
                workers_admitted=True,
                reason_code=(
                    "fresh_only_invalid_wiki"
                    if degradations
                    else (
                        "active_pointer_root_scheme_reconciled"
                        if reconciled_root_scheme
                        else "current_generation_ready"
                    )
                ),
                active_body_id=pointer.body_id,
                active_working_instance_id=pointer.working_instance_id,
                degraded_reasons=tuple(item.reason_code for item in degradations),
                retained_recovery_relative_paths=tuple(
                    item.retained_recovery_relative_path for item in degradations
                ),
            )
        if self._legacy_components():
            return KnowledgeBodyStartupView(
                state=KnowledgeBodyStartupState.legacy_initialization_required,
                workers_admitted=False,
                reason_code="fresh_initialization_required",
            )
        return KnowledgeBodyStartupView(
            state=KnowledgeBodyStartupState.empty_uninitialized,
            workers_admitted=False,
            reason_code="empty_installation",
        )

    def classify_runtime(self) -> KnowledgeBodyStartupView:
        """Admit normal requests from the authenticated transactional pointer.

        Full body closure authentication remains an explicit integrity-check, recovery,
        save, and load boundary. Rehashing every corpus and learned-index byte during
        ordinary startup or HTTP requests makes application use stall as a body grows.
        Component mutations atomically republish this pointer after their commit
        transaction.
        """

        try:
            state = self._maintenance_state()
            pointer = self.store.read_active_pointer()
        except (OSError, RuntimeError, ValueError):
            return self.classify_startup()
        if (
            state is not None and state.mode != KnowledgeBodyMaintenanceMode.open
        ) or pointer is None:
            return self.classify_startup()
        degradations = self._degradation_records(pointer)
        return KnowledgeBodyStartupView(
            state=KnowledgeBodyStartupState.current,
            workers_admitted=True,
            reason_code=("fresh_only_invalid_wiki" if degradations else "current_generation_ready"),
            active_body_id=pointer.body_id,
            active_working_instance_id=pointer.working_instance_id,
            degraded_reasons=tuple(item.reason_code for item in degradations),
            retained_recovery_relative_paths=tuple(
                item.retained_recovery_relative_path for item in degradations
            ),
        )

    def check_data_integrity(self) -> KnowledgeBodyStartupView:
        """Perform the explicit full active-body authentication requested by the user."""

        return self.classify_startup()

    def reconcile_startup(self, *, updated_at: str) -> KnowledgeBodyStartupView:
        """Resolve durable recovery state without rehashing a clean active body."""

        self.store.initialize_operational()
        retry_fresh_only_isolation = self._recover_fresh_only_isolation(updated_at=updated_at)
        for journal_path in sorted(self._wiki_journal_root().glob("*.json")):
            wiki_journal = WikiDeleteJournal.model_validate_json(journal_path.read_bytes())
            if wiki_journal.state not in {
                WikiDeleteJournalState.completed,
                WikiDeleteJournalState.rolled_back,
                WikiDeleteJournalState.recovery_required,
            }:
                self._recover_wiki_delete(wiki_journal, updated_at=updated_at)
        for journal_path in sorted(self.store.journal_root.glob("*.json")):
            transaction_id = journal_path.stem.replace(
                "knowledge-body-transaction_",
                "knowledge-body-transaction:",
            )
            body_journal = self.store.read_journal(transaction_id)
            progress = self._progress_for_transaction(transaction_id)
            if progress is not None and progress.result is not None:
                continue
            if body_journal.state not in {
                KnowledgeBodyTransactionState.completed,
                KnowledgeBodyTransactionState.rolled_back,
                KnowledgeBodyTransactionState.compensated,
                KnowledgeBodyTransactionState.recovery_required,
            }:
                self.resources.close_for_switch(body_journal.predecessor_pointer)
                body_journal = self.store.recover_switch(
                    transaction_id,
                    updated_at=updated_at,
                )
            self._finish_recovered_body_switch(
                body_journal,
                progress=progress,
                updated_at=updated_at,
            )
        self._reconcile_initializations(updated_at=updated_at)
        self._reconcile_published_saves(updated_at=updated_at)
        self._reconcile_completed_load_projection(updated_at=updated_at)
        startup = self.classify_startup() if retry_fresh_only_isolation else self.classify_runtime()
        if (
            startup.reason_code == "fresh_only_invalid_wiki"
            and not startup.retained_recovery_relative_paths
        ):
            self._isolate_invalid_wiki(updated_at=updated_at)
            startup = self.classify_startup()
        return startup

    def _progress_for_transaction(
        self,
        transaction_id: str,
    ) -> LifecycleTransactionView | None:
        for path in self._transaction_root().glob("*.json"):
            progress = LifecycleTransactionView.model_validate_json(path.read_bytes())
            if progress.transaction_id == transaction_id:
                return progress
        return None

    def _reconcile_initializations(self, *, updated_at: str) -> None:
        for progress in self.transaction_views():
            if progress.operation != LifecycleOperation.initialize or progress.result is not None:
                continue
            transaction_id = progress.transaction_id
            recovery_parent = (
                self.store.recovery_root / f"{transaction_id.replace(':', '_')}_legacy"
            )
            bundle = recovery_parent / "legacy-body-components"
            receipt_path = self._initialization_receipt_path(transaction_id)
            receipt = (
                RecycleBinReceipt.model_validate_json(receipt_path.read_bytes())
                if receipt_path.exists()
                else None
            )
            if receipt is not None and receipt.outcome == RecycleBinOutcome.committed:
                pointer = self.store.read_active_pointer()
                intended_body_id = self._derived_identity(
                    "knowledge-body",
                    transaction_id,
                    "initialized-logical-body",
                )
                if pointer is None:
                    resume_transaction = self._derived_identity(
                        "knowledge-body-transaction",
                        transaction_id,
                        "resume-initialization",
                    )
                    pointer = self._activate_empty_body(
                        transaction_id=resume_transaction,
                        body_id=intended_body_id,
                        updated_at=updated_at,
                        kind=KnowledgeBodyTransactionKind.initialization,
                        key_digest=progress.idempotency_key_digest,
                    )
                if pointer.body_id != intended_body_id:
                    self.store.require_recovery(
                        transaction_id=transaction_id,
                        updated_at=updated_at,
                        reason_code="initialized_body_identity_changed",
                    )
                    continue
                result = KnowledgeBodyLifecycleResult(
                    operation=LifecycleOperation.initialize,
                    transaction_id=transaction_id,
                    status=LifecycleResultStatus.completed,
                    reason_code="clean_body_initialized",
                    active_pointer=pointer,
                    recycle_receipt=receipt,
                )
                self._persist_recovered_result(progress, result, updated_at=updated_at)
                continue
            if receipt is not None and receipt.outcome == RecycleBinOutcome.ambiguous:
                self.store.require_recovery(
                    transaction_id=transaction_id,
                    updated_at=updated_at,
                    reason_code="legacy_recycle_ambiguous",
                )
                result = KnowledgeBodyLifecycleResult(
                    operation=LifecycleOperation.initialize,
                    transaction_id=transaction_id,
                    status=LifecycleResultStatus.recovery_required,
                    reason_code="legacy_recycle_ambiguous",
                    recycle_receipt=receipt,
                )
                self._persist_recovered_result(progress, result, updated_at=updated_at)
                continue
            if bundle.exists():
                if bundle.is_symlink() or not bundle.is_dir():
                    self.store.require_recovery(
                        transaction_id=transaction_id,
                        updated_at=updated_at,
                        reason_code="legacy_recovery_bundle_unsafe",
                    )
                    continue
                if not self._restore_legacy_bundle(bundle):
                    self.store.require_recovery(
                        transaction_id=transaction_id,
                        updated_at=updated_at,
                        reason_code="legacy_recovery_target_conflict",
                    )
                    continue
                self._open_maintenance(updated_at)
                result = KnowledgeBodyLifecycleResult(
                    operation=LifecycleOperation.initialize,
                    transaction_id=transaction_id,
                    status=LifecycleResultStatus.cancelled,
                    reason_code=(
                        f"legacy_recycle_{receipt.outcome.value}"
                        if receipt is not None
                        else "legacy_initialization_recovered_rollback"
                    ),
                    recycle_receipt=receipt,
                )
                self._persist_recovered_result(progress, result, updated_at=updated_at)
                continue
            if self._legacy_components():
                self._open_maintenance(updated_at)
                result = KnowledgeBodyLifecycleResult(
                    operation=LifecycleOperation.initialize,
                    transaction_id=transaction_id,
                    status=LifecycleResultStatus.cancelled,
                    reason_code="legacy_initialization_recovered_before_move",
                    recycle_receipt=receipt,
                )
                self._persist_recovered_result(progress, result, updated_at=updated_at)
                continue
            if receipt is None and not recovery_parent.exists():
                resume_transaction = self._derived_identity(
                    "knowledge-body-transaction",
                    transaction_id,
                    "resume-empty-initialization",
                )
                pointer = self._activate_empty_body(
                    transaction_id=resume_transaction,
                    body_id=self._derived_identity(
                        "knowledge-body",
                        transaction_id,
                        "initialized-logical-body",
                    ),
                    updated_at=updated_at,
                    kind=KnowledgeBodyTransactionKind.initialization,
                    key_digest=progress.idempotency_key_digest,
                )
                result = KnowledgeBodyLifecycleResult(
                    operation=LifecycleOperation.initialize,
                    transaction_id=transaction_id,
                    status=LifecycleResultStatus.completed,
                    reason_code="clean_body_initialized",
                    active_pointer=pointer,
                )
                self._persist_recovered_result(progress, result, updated_at=updated_at)
                continue
            self.store.require_recovery(
                transaction_id=transaction_id,
                updated_at=updated_at,
                reason_code="legacy_recycle_commit_ambiguous_after_restart",
            )

    def _restore_legacy_bundle(self, bundle: Path) -> bool:
        for child in sorted(bundle.iterdir(), key=lambda item: item.name):
            if child.name == "ACTIVE_BODY.json":
                target = self.store.active_pointer_path
            elif child.name == "active":
                target = self.store.active_body_root
            else:
                target = self.store.root / child.name
            if target.exists() or target.is_symlink():
                return False
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(child, target)
        return True

    def _finish_recovered_body_switch(
        self,
        journal: KnowledgeBodyFilesystemJournal,
        *,
        progress: LifecycleTransactionView | None,
        updated_at: str,
    ) -> None:
        if progress is None:
            return
        # The concrete model is intentionally checked by attribute here to
        # keep this helper private to the authenticated store journal API.
        state = journal.state
        if state == KnowledgeBodyTransactionState.recovery_required:
            self._record_recovered_lifecycle_result(
                progress,
                status=LifecycleResultStatus.recovery_required,
                reason_code="body_switch_recovery_required",
                updated_at=updated_at,
            )
            return
        if state in {
            KnowledgeBodyTransactionState.rolled_back,
            KnowledgeBodyTransactionState.compensated,
        }:
            pointer = self.store.read_active_pointer()
            if pointer is not None:
                if progress.operation == LifecycleOperation.load:
                    self._reopen_after_authenticated_recovery(pointer)
                else:
                    self.resources.reopen_after_switch(pointer)
            self._record_recovered_lifecycle_result(
                progress,
                status=LifecycleResultStatus.cancelled,
                reason_code="body_switch_recovered_rollback",
                updated_at=updated_at,
            )
            return
        if state != KnowledgeBodyTransactionState.completed:
            return
        pointer = self.store.read_active_pointer()
        if pointer is None or pointer != journal.intended_pointer:
            self.store.require_recovery(
                transaction_id=journal.transaction_id,
                updated_at=updated_at,
                reason_code="recovered_switch_pointer_invalid",
            )
            return
        if progress.operation == LifecycleOperation.load:
            self._reopen_after_authenticated_recovery(pointer)
        else:
            self.resources.reopen_after_switch(pointer)
        cleanup_status, cleanup_reason, _receipt, retained = self._recycle_predecessor(
            journal.transaction_id,
            updated_at=updated_at,
            key_digest=progress.idempotency_key_digest,
        )
        reason = {
            LifecycleOperation.load: "saved_body_loaded",
            LifecycleOperation.new_body: "new_empty_body_activated",
            LifecycleOperation.end_modifications: "topic_modifications_ended",
            LifecycleOperation.initialize: "clean_body_initialized",
        }.get(progress.operation, cleanup_reason)
        if cleanup_status != LifecycleResultStatus.completed:
            reason = cleanup_reason
        self._record_recovered_lifecycle_result(
            progress,
            status=cleanup_status,
            reason_code=reason,
            updated_at=updated_at,
            retained_recovery_relative_path=retained,
        )

    def _reopen_after_authenticated_recovery(
        self, pointer: ActiveKnowledgeBodyPointer,
    ) -> None:
        """Rebuild disposable inventory state after exceptional load recovery."""

        startup = self.classify_startup()
        if not startup.workers_admitted:
            raise RuntimeError("recovered load body could not be authenticated")
        current = self.store.read_active_pointer()
        if current is None or current.pointer_digest != pointer.pointer_digest:
            raise RuntimeError("recovered load pointer changed during authentication")
        if current.root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2:
            ready = self.store.read_active_merkle_cache(current) is not None
        else:
            ready = self.store.read_active_closure_cache_record(current) is not None
        if not ready:
            raise RuntimeError("recovered load inventory cache is unavailable")
        self.resources.reopen_after_switch(current)

    def _reconcile_published_saves(self, *, updated_at: str) -> None:
        for progress in self.transaction_views():
            switch_before_journal = progress.operation in {
                LifecycleOperation.load,
                LifecycleOperation.new_body,
                LifecycleOperation.end_modifications,
            }
            if progress.result is not None or (
                progress.operation != LifecycleOperation.save and not switch_before_journal
            ):
                continue
            if (
                switch_before_journal
                and progress.reason_code == "lifecycle_switch_interrupted_before_cutover"
                and progress.status == LifecycleProgressStatus.failed
            ):
                continue
            save_transaction_id = progress.transaction_id
            if switch_before_journal:
                journal_path = self.store.journal_root / (
                    f"{progress.transaction_id.replace(':', '_')}.json"
                )
                if journal_path.exists():
                    # Once cutover starts, the switch journal owns recovery.
                    continue
                # Save-current uses the parent's progress record but derives a
                # separate immutable package identity before any switch journal.
                save_transaction_id = self._derived_identity(
                    "knowledge-body-transaction",
                    progress.transaction_id,
                    "save-current-before-switch",
                )
            version_id = self._derived_identity(
                "knowledge-body-version",
                save_transaction_id,
                "saved-version",
            )
            package_was_verified_before_projection = (
                progress.stage == LifecycleProgressStage.projecting
            )
            pointer = self.store.read_active_pointer()
            if pointer is None:
                continue
            package_path = self.store._package_path(pointer.body_id, version_id)
            if not package_path.is_dir() or package_path.is_symlink():
                self._mark_interrupted(
                    progress, updated_at=updated_at, switch_before_journal=switch_before_journal,
                )
                continue
            manifest = (
                self.store.read_verified_package_metadata(package_path)
                if package_was_verified_before_projection
                else self.store.verify_package(package_path)
            )
            if pointer.body_id != manifest.body_id:
                self.store.require_recovery(
                    transaction_id=progress.transaction_id,
                    updated_at=updated_at,
                    reason_code="published_save_active_body_changed",
                )
                continue
            if pointer.base_saved_body_version_id != manifest.version_id:
                if package_was_verified_before_projection:
                    active_body_matches = (
                        pointer.working_instance_id == manifest.source_working_instance_id
                        and pointer.base_saved_body_version_id == manifest.lineage.parent_version_id
                        and pointer.component_roots == manifest.component_roots
                        and pointer.body_root_digest == manifest.body_root_digest
                    )
                    component_roots = pointer.component_roots
                    body_root_digest = pointer.body_root_digest
                else:
                    closure = build_active_body_closure(self.store.active_body_root)
                    active_body_matches = (
                        pointer.working_instance_id == manifest.source_working_instance_id
                        and pointer.base_saved_body_version_id == manifest.lineage.parent_version_id
                        and closure.root_digest == manifest.body_root_digest
                    )
                    component_roots = closure.component_roots
                    body_root_digest = closure.root_digest
                if not active_body_matches:
                    self.store.require_recovery(
                        transaction_id=progress.transaction_id,
                        updated_at=updated_at,
                        reason_code="published_save_no_longer_matches_working_body",
                    )
                    continue
                self._project_registry_package(package_path, manifest, updated_at)
                successor = make_active_pointer(
                    body_id=pointer.body_id,
                    working_instance_id=pointer.working_instance_id,
                    base_saved_body_version_id=manifest.version_id,
                    parent_version_id=manifest.lineage.parent_version_id,
                    branch_point_version_id=manifest.lineage.branch_point_version_id,
                    active_epoch=pointer.active_epoch,
                    mutation_sequence=pointer.mutation_sequence,
                    component_roots=component_roots,
                    body_root_digest=body_root_digest,
                    base_manifest_digest=manifest.digest,
                    activated_at=manifest.created_at,
                    root_scheme=manifest.root_scheme,
                )
                if package_was_verified_before_projection:
                    self.store.replace_verified_metadata_pointer_cas(
                        expected_pointer_digest=pointer.pointer_digest,
                        successor=successor,
                        actor=progress.transaction_id,
                    )
                else:
                    self.store.replace_active_pointer_cas(
                        expected_pointer_digest=pointer.pointer_digest,
                        successor=successor,
                        actor=progress.transaction_id,
                    )
                pointer = successor
            if switch_before_journal:
                # Preserve the completed save and the current working body. The
                # interrupted switch itself has not completed and must not be
                # resumed with an invented dirty-state decision or load target.
                self._mark_interrupted(progress, updated_at=updated_at, switch_before_journal=True)
                continue
            result = KnowledgeBodyLifecycleResult(
                operation=LifecycleOperation.save,
                transaction_id=progress.transaction_id,
                status=LifecycleResultStatus.completed,
                reason_code="saved_body_version_published",
                active_pointer=pointer,
                saved_version=self._saved_view(manifest),
            )
            self._persist_recovered_result(progress, result, updated_at=updated_at)

    def _mark_interrupted(
        self, progress: LifecycleTransactionView, *, updated_at: str,
        switch_before_journal: bool = False,
    ) -> None:
        reason_code = (
            "lifecycle_switch_interrupted_before_cutover"
            if switch_before_journal else "lifecycle_operation_interrupted"
        )
        if (
            progress.status == LifecycleProgressStatus.failed
            and not progress.cancellable and progress.reason_code == reason_code
        ):
            return
        self._write_transaction(
            progress.model_copy(
                update={
                    "status": LifecycleProgressStatus.failed,
                    "updated_at": updated_at,
                    "cancellable": False,
                    "reason_code": reason_code,
                }
            )
        )

    def _reconcile_completed_load_projection(self, *, updated_at: str) -> None:
        """Repair only the selected, durably verified load's local catalogue entry."""

        if self.registry_projector is None or self.saved_version_reader is None:
            return
        pointer = self.store.read_active_pointer()
        if pointer is None:
            return
        for progress in self.transaction_views():
            result = progress.result
            if (
                progress.operation != LifecycleOperation.load
                or progress.status != LifecycleProgressStatus.completed
                or result is None
                or result.operation != LifecycleOperation.load
                or result.status != LifecycleResultStatus.completed
                or result.active_pointer != pointer
                or result.saved_version is None
            ):
                continue
            journal = self.store.read_journal(progress.transaction_id)
            if (
                journal.kind != KnowledgeBodyTransactionKind.load
                or journal.state != KnowledgeBodyTransactionState.completed
                or journal.intended_pointer != pointer
                or result.transaction_id != journal.transaction_id
            ):
                raise ValueError("completed load projection has inconsistent journal identity")
            saved = result.saved_version
            if (
                saved.body_id != pointer.body_id
                or saved.version_id != pointer.base_saved_body_version_id
                or saved.manifest_digest != pointer.base_manifest_digest
            ):
                raise ValueError("completed load projection differs from selected pointer")
            existing = tuple(
                item for item in self.saved_version_reader()
                if item.version_id == saved.version_id
            )
            if existing:
                if existing != (saved,):
                    raise ValueError("completed load conflicts with saved catalogue metadata")
                return
            package = self.store._package_path(saved.body_id, saved.version_id)
            manifest = self.store.read_verified_package_metadata(package)
            if (
                self._saved_view(manifest) != saved
                or manifest.component_roots != pointer.component_roots
                or manifest.body_root_digest != pointer.body_root_digest
                or manifest.root_scheme != pointer.root_scheme
            ):
                raise ValueError("completed load projection manifest differs from verified result")
            self.registry_projector(package, manifest, updated_at)
            return

    def _project_registry_package(
        self,
        package_path: Path,
        manifest: KnowledgeBodyManifest | VerifiedKnowledgeBodyManifestMetadata,
        updated_at: str,
    ) -> None:
        """Project one verified save, retaining the full rebuild as a repair fallback."""

        if self.registry_projector is not None:
            self.registry_projector(package_path, manifest, updated_at)
        elif self.registry_rebuilder is not None:
            self.registry_rebuilder(updated_at)

    def _fresh_only_components_match(
        self,
        pointer: ActiveKnowledgeBodyPointer,
    ) -> bool:
        try:
            closure = build_fresh_only_body_closure(self.store.active_body_root)
        except (OSError, RuntimeError, ValueError):
            return False
        return (
            closure.component_roots.corpus == pointer.component_roots.corpus
            and closure.component_roots.sources == pointer.component_roots.sources
            and closure.component_roots.retrieval_artifacts
            == pointer.component_roots.retrieval_artifacts
        )

    def _degradation_root(self) -> Path:
        root = self.store.state_root / "degradations"
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if root.is_symlink() or not root.is_dir():
            raise ValueError("knowledge-body degradation directory is unsafe")
        return root

    def _degradation_records(
        self,
        pointer: ActiveKnowledgeBodyPointer,
    ) -> tuple[_FreshOnlyDegradationRecord, ...]:
        records: list[_FreshOnlyDegradationRecord] = []
        for path in sorted(self._degradation_root().glob("*.json")):
            record = _FreshOnlyDegradationRecord.model_validate_json(path.read_bytes())
            if (
                record.body_id == pointer.body_id
                and record.working_instance_id == pointer.working_instance_id
                and record.successor_wiki_root == pointer.component_roots.wiki
                and record.successor_question_graph_root == pointer.component_roots.question_graph
            ):
                records.append(record)
        return tuple(records)

    def _recover_fresh_only_isolation(self, *, updated_at: str) -> bool:
        """Complete or roll back an interrupted invalid-Wiki isolation."""

        try:
            maintenance = self._maintenance_state()
        except (OSError, ValueError):
            return False
        if (
            maintenance is None
            or maintenance.mode != KnowledgeBodyMaintenanceMode.switching
            or maintenance.reason_code != "fresh_only_wiki_isolation"
            or maintenance.transaction_id is None
        ):
            return False
        transaction_id = maintenance.transaction_id
        pointer = self.store.read_active_pointer()
        if pointer is None:
            self.store.require_recovery(
                transaction_id=transaction_id,
                updated_at=updated_at,
                reason_code="fresh_only_isolation_pointer_missing",
            )
            return False
        active_wiki = self.store.active_body_root / "wiki-state"
        recovery = (
            self.store.recovery_root / transaction_id.replace(":", "_") / "invalid-wiki-state"
        )
        try:
            closure = build_active_body_closure(self.store.active_body_root)
        except (OSError, RuntimeError, ValueError):
            closure = None
        successor_committed = bool(
            closure is not None
            and closure.root_digest == pointer.body_root_digest
            and closure.component_roots == pointer.component_roots
        )
        if successor_committed:
            if recovery.is_symlink() or not recovery.is_dir():
                self.store.require_recovery(
                    transaction_id=transaction_id,
                    updated_at=updated_at,
                    reason_code="fresh_only_isolation_recovery_missing",
                )
                return False
            record = _FreshOnlyDegradationRecord(
                transaction_id=transaction_id,
                body_id=pointer.body_id,
                working_instance_id=pointer.working_instance_id,
                successor_pointer_digest=pointer.pointer_digest,
                successor_wiki_root=pointer.component_roots.wiki,
                successor_question_graph_root=pointer.component_roots.question_graph,
                retained_recovery_relative_path=recovery.relative_to(self.store.root).as_posix(),
                reason_code="invalid_wiki_isolated_for_fresh_only",
                updated_at=updated_at,
            )
            self._atomic_write(
                self._degradation_root() / f"{transaction_id.replace(':', '_')}.json",
                canonical_json_bytes(record),
            )
            self._open_maintenance(updated_at)
            return False
        if recovery.exists() or recovery.is_symlink():
            if recovery.is_symlink() or not recovery.is_dir():
                self.store.require_recovery(
                    transaction_id=transaction_id,
                    updated_at=updated_at,
                    reason_code="fresh_only_isolation_recovery_unsafe",
                )
                return False
            if active_wiki.exists() or active_wiki.is_symlink():
                if active_wiki.is_symlink() or not active_wiki.is_dir():
                    self.store.require_recovery(
                        transaction_id=transaction_id,
                        updated_at=updated_at,
                        reason_code="fresh_only_isolation_successor_unsafe",
                    )
                    return False
                shutil.rmtree(active_wiki)
            os.replace(recovery, active_wiki)
            self._open_maintenance(updated_at)
            return True
        if (
            active_wiki.is_dir()
            and not active_wiki.is_symlink()
            and (self._fresh_only_components_match(pointer))
        ):
            # Maintenance was durable but the invalid predecessor had not moved.
            self._open_maintenance(updated_at)
            return True
        self.store.require_recovery(
            transaction_id=transaction_id,
            updated_at=updated_at,
            reason_code="fresh_only_isolation_state_ambiguous",
        )
        return False

    def _isolate_invalid_wiki(
        self,
        *,
        updated_at: str,
        fault: Literal[
            "none",
            "after_maintenance",
            "after_predecessor_move",
            "after_pointer",
        ] = "none",
    ) -> None:
        pointer = self.store.read_active_pointer()
        if pointer is None or not self._fresh_only_components_match(pointer):
            return
        transaction_id = self._derived_identity(
            "knowledge-body-transaction",
            pointer.pointer_digest,
            "fresh-only-wiki-isolation",
        )
        recovery = (
            self.store.recovery_root / transaction_id.replace(":", "_") / "invalid-wiki-state"
        )
        active_wiki = self.store.active_body_root / "wiki-state"
        if recovery.exists() or recovery.is_symlink():
            raise RuntimeError("invalid Wiki recovery identity already exists")
        self.store._write_maintenance(
            KnowledgeBodyMaintenanceState(
                mode=KnowledgeBodyMaintenanceMode.switching,
                transaction_id=transaction_id,
                updated_at=updated_at,
                reason_code="fresh_only_wiki_isolation",
            )
        )
        if fault == "after_maintenance":
            raise KeyboardInterrupt("injected process loss after isolation maintenance")
        self.resources.close_for_switch(pointer)
        with self.store.exclusive_body_transaction(actor=transaction_id):
            current = self.store.read_active_pointer()
            if current != pointer or not self._fresh_only_components_match(pointer):
                raise RuntimeError("active body changed before invalid Wiki isolation")
            recovery.parent.mkdir(parents=True, exist_ok=True)
            if recovery.parent.is_symlink() or not recovery.parent.is_dir():
                raise RuntimeError("invalid Wiki recovery parent is unsafe")
            if active_wiki.exists() or active_wiki.is_symlink():
                os.replace(active_wiki, recovery)
            else:
                recovery.mkdir(mode=0o700)
            if fault == "after_predecessor_move":
                raise KeyboardInterrupt("injected process loss after invalid Wiki move")
            try:
                WikiStore(active_wiki / "wiki").initialize()
                QuestionGraphStore(active_wiki / "question-routing").initialize()
                closure = build_active_body_closure(self.store.active_body_root)
                successor = make_active_pointer(
                    body_id=pointer.body_id,
                    working_instance_id=pointer.working_instance_id,
                    base_saved_body_version_id=pointer.base_saved_body_version_id,
                    parent_version_id=pointer.parent_version_id,
                    branch_point_version_id=pointer.branch_point_version_id,
                    active_epoch=pointer.active_epoch,
                    mutation_sequence=pointer.mutation_sequence + 1,
                    component_roots=closure.component_roots,
                    body_root_digest=closure.root_digest,
                    base_manifest_digest=pointer.base_manifest_digest,
                    activated_at=updated_at,
                )
                self.store._replace_active_pointer(successor)
                if fault == "after_pointer":
                    raise KeyboardInterrupt("injected process loss after isolation pointer")
                record = _FreshOnlyDegradationRecord(
                    transaction_id=transaction_id,
                    body_id=pointer.body_id,
                    working_instance_id=pointer.working_instance_id,
                    predecessor_pointer_digest=pointer.pointer_digest,
                    successor_pointer_digest=successor.pointer_digest,
                    successor_wiki_root=successor.component_roots.wiki,
                    successor_question_graph_root=(successor.component_roots.question_graph),
                    retained_recovery_relative_path=recovery.relative_to(
                        self.store.root
                    ).as_posix(),
                    reason_code="invalid_wiki_isolated_for_fresh_only",
                    updated_at=updated_at,
                )
                self._atomic_write(
                    self._degradation_root() / f"{transaction_id.replace(':', '_')}.json",
                    canonical_json_bytes(record),
                )
            except Exception:
                if active_wiki.exists() and not active_wiki.is_symlink():
                    shutil.rmtree(active_wiki)
                if recovery.exists() or recovery.is_symlink():
                    os.replace(recovery, active_wiki)
                self.store._replace_active_pointer(pointer)
                self.store.require_recovery(
                    transaction_id=transaction_id,
                    updated_at=updated_at,
                    reason_code="fresh_only_wiki_isolation_failed",
                )
                raise
            self._open_maintenance(updated_at)
        self.resources.reopen_after_switch(successor)

    def _record_recovered_lifecycle_result(
        self,
        progress: LifecycleTransactionView,
        *,
        status: LifecycleResultStatus,
        reason_code: str,
        updated_at: str,
        retained_recovery_relative_path: str | None = None,
    ) -> None:
        pointer = self.store.read_active_pointer()
        saved: SavedKnowledgeBodyView | None = None
        if (
            progress.operation == LifecycleOperation.load
            and pointer is not None
            and pointer.base_saved_body_version_id is not None
        ):
            package = self.store._package_path(
                pointer.body_id,
                pointer.base_saved_body_version_id,
            )
            if package.is_dir():
                saved = self._saved_view(self.store.verify_package(package))
        result = KnowledgeBodyLifecycleResult(
            operation=progress.operation,
            transaction_id=progress.transaction_id,
            status=status,
            reason_code=reason_code,
            active_pointer=pointer,
            saved_version=saved,
            retained_recovery_relative_path=retained_recovery_relative_path,
        )
        self._persist_recovered_result(progress, result, updated_at=updated_at)

    def _persist_recovered_result(
        self,
        progress: LifecycleTransactionView,
        result: KnowledgeBodyLifecycleResult,
        *,
        updated_at: str,
    ) -> None:
        key_name = progress.idempotency_key_digest.removeprefix("sha256:")
        self._persist_result(
            self.store.state_root / "lifecycle-results" / f"{key_name}.json",
            key_digest=progress.idempotency_key_digest,
            request_digest=progress.request_digest,
            result=result,
        )
        terminal = {
            LifecycleResultStatus.completed: LifecycleProgressStatus.completed,
            LifecycleResultStatus.cancelled: LifecycleProgressStatus.cancelled,
            LifecycleResultStatus.retained_recovery: (LifecycleProgressStatus.retained_recovery),
            LifecycleResultStatus.recovery_required: (LifecycleProgressStatus.recovery_required),
        }[result.status]
        self._write_transaction(
            progress.model_copy(
                update={
                    "stage": (
                        LifecycleProgressStage.recovery_required
                        if result.status == LifecycleResultStatus.recovery_required
                        else LifecycleProgressStage.completed
                    ),
                    "status": terminal,
                    "updated_at": updated_at,
                    "cancellable": False,
                    "reason_code": result.reason_code,
                    "result": result,
                }
            )
        )

    def _recover_wiki_delete(
        self,
        journal: WikiDeleteJournal,
        *,
        updated_at: str,
    ) -> None:
        recovery = self.store.root / journal.recovery_relative_path
        active = self.store.active_body_root / "wiki-state"
        current = self.store.read_active_pointer()
        if journal.state == WikiDeleteJournalState.prepared:
            if recovery.exists():
                journal = self._restore_wiki_predecessor(
                    journal,
                    updated_at=updated_at,
                )
            elif current == journal.predecessor_pointer and active.is_dir():
                journal = self._advance_wiki_journal(
                    journal,
                    WikiDeleteJournalState.rolled_back,
                    updated_at=updated_at,
                )
                self._open_maintenance(updated_at)
            else:
                self._require_wiki_recovery(
                    journal,
                    updated_at=updated_at,
                    reason_code="wiki_delete_prepared_state_ambiguous",
                )
                return
            self._record_recovered_wiki_result(
                journal,
                status=LifecycleResultStatus.cancelled,
                reason_code="wiki_delete_recovered_rollback",
                updated_at=updated_at,
            )
            return
        if journal.state == WikiDeleteJournalState.predecessor_moved or (
            journal.state == WikiDeleteJournalState.recycle_started and recovery.exists()
        ):
            journal = self._restore_wiki_predecessor(journal, updated_at=updated_at)
            if journal.state == WikiDeleteJournalState.rolled_back:
                self._record_recovered_wiki_result(
                    journal,
                    status=LifecycleResultStatus.cancelled,
                    reason_code="wiki_delete_recovered_rollback",
                    updated_at=updated_at,
                )
            return
        if journal.state == WikiDeleteJournalState.recycle_started and not recovery.exists():
            self._require_wiki_recovery(
                journal,
                updated_at=updated_at,
                reason_code="wiki_recycle_commit_ambiguous_after_restart",
            )
            return
        receipt = journal.recycle_receipt
        if journal.state == WikiDeleteJournalState.receipt_recorded:
            if receipt is None:
                self._require_wiki_recovery(
                    journal,
                    updated_at=updated_at,
                    reason_code="wiki_recycle_receipt_missing",
                )
                return
            if receipt.outcome == RecycleBinOutcome.committed:
                intended = journal.intended_pointer
                if intended is None or recovery.exists() or not active.is_dir():
                    self._require_wiki_recovery(
                        journal,
                        updated_at=updated_at,
                        reason_code="committed_wiki_recycle_state_invalid",
                    )
                    return
                closure = build_active_body_closure(self.store.active_body_root)
                if (
                    closure.root_digest != intended.body_root_digest
                    or closure.component_roots != intended.component_roots
                ):
                    self._require_wiki_recovery(
                        journal,
                        updated_at=updated_at,
                        reason_code="empty_wiki_successor_authentication_failed",
                    )
                    return
                if current == journal.predecessor_pointer:
                    self.store._replace_active_pointer(intended)
                elif current != intended:
                    self._require_wiki_recovery(
                        journal,
                        updated_at=updated_at,
                        reason_code="wiki_pointer_is_neither_predecessor_nor_successor",
                    )
                    return
                journal = self._advance_wiki_journal(
                    journal,
                    WikiDeleteJournalState.completed,
                    updated_at=updated_at,
                )
                self._open_maintenance(updated_at)
                self._record_recovered_wiki_result(
                    journal,
                    status=LifecycleResultStatus.completed,
                    reason_code="wiki_state_recycled",
                    updated_at=updated_at,
                )
                return
            if receipt.outcome == RecycleBinOutcome.ambiguous:
                self._require_wiki_recovery(
                    journal,
                    updated_at=updated_at,
                    reason_code="wiki_recycle_ambiguous",
                )
                return
            if recovery.exists():
                journal = self._restore_wiki_predecessor(
                    journal,
                    updated_at=updated_at,
                )
                if journal.state == WikiDeleteJournalState.rolled_back:
                    self._record_recovered_wiki_result(
                        journal,
                        status=LifecycleResultStatus.cancelled,
                        reason_code=f"wiki_recycle_{receipt.outcome.value}",
                        updated_at=updated_at,
                    )
                return
            self._require_wiki_recovery(
                journal,
                updated_at=updated_at,
                reason_code="uncommitted_wiki_recovery_missing",
            )
            return
        if journal.state == WikiDeleteJournalState.pointer_committed:
            intended = journal.intended_pointer
            if intended is None or current != intended:
                self._require_wiki_recovery(
                    journal,
                    updated_at=updated_at,
                    reason_code="committed_wiki_pointer_missing",
                )
                return
            closure = build_active_body_closure(self.store.active_body_root)
            if closure.root_digest != intended.body_root_digest:
                self._require_wiki_recovery(
                    journal,
                    updated_at=updated_at,
                    reason_code="committed_wiki_successor_authentication_failed",
                )
                return
            journal = self._advance_wiki_journal(
                journal,
                WikiDeleteJournalState.completed,
                updated_at=updated_at,
            )
            self._open_maintenance(updated_at)
            self._record_recovered_wiki_result(
                journal,
                status=LifecycleResultStatus.completed,
                reason_code="wiki_state_recycled",
                updated_at=updated_at,
            )

    def _record_recovered_wiki_result(
        self,
        journal: WikiDeleteJournal,
        *,
        status: LifecycleResultStatus,
        reason_code: str,
        updated_at: str,
    ) -> None:
        pointer = self.store.read_active_pointer()
        result = KnowledgeBodyLifecycleResult(
            operation=LifecycleOperation.delete_wiki,
            transaction_id=journal.transaction_id,
            status=status,
            reason_code=reason_code,
            active_pointer=pointer,
            recycle_receipt=journal.recycle_receipt,
        )
        key_name = journal.idempotency_key_digest.removeprefix("sha256:")
        self._persist_result(
            self.store.state_root / "lifecycle-results" / f"{key_name}.json",
            key_digest=journal.idempotency_key_digest,
            request_digest=journal.request_digest,
            result=result,
        )
        transaction_path = self._transaction_root() / f"{key_name}.json"
        if transaction_path.exists():
            progress = LifecycleTransactionView.model_validate_json(transaction_path.read_bytes())
            terminal = (
                LifecycleProgressStatus.completed
                if status == LifecycleResultStatus.completed
                else LifecycleProgressStatus.cancelled
            )
            self._write_transaction(
                progress.model_copy(
                    update={
                        "stage": LifecycleProgressStage.completed,
                        "status": terminal,
                        "updated_at": updated_at,
                        "cancellable": False,
                        "reason_code": reason_code,
                        "result": result,
                    }
                )
            )

    def _initialize_clean(
        self,
        command: KnowledgeBodyLifecycleCommand,
        *,
        transaction_id: str,
        updated_at: str,
    ) -> KnowledgeBodyLifecycleResult:
        key_digest = self._key_digest(command)
        self._update_progress(
            key_digest,
            stage=LifecycleProgressStage.validating,
            updated_at=updated_at,
            cancellable=True,
        )
        state = self.classify_startup()
        if state.state not in {
            KnowledgeBodyStartupState.empty_uninitialized,
            KnowledgeBodyStartupState.legacy_initialization_required,
        }:
            raise RuntimeError("clean initialization is not available in the current state")
        legacy = self._legacy_components()
        if legacy and not command.confirmation:
            raise ValueError("legacy initialization requires explicit recycle confirmation")
        self.store.initialize_operational()
        receipt: RecycleBinReceipt | None = None
        if legacy:
            self._check_cancelled(command)
            try:
                legacy_pointer = self.store.read_active_pointer()
            except (OSError, ValueError):
                legacy_pointer = None
            self.resources.close_for_switch(legacy_pointer)
            recovery_parent = self.store.recovery_root / (
                transaction_id.replace(":", "_") + "_legacy"
            )
            bundle = recovery_parent / "legacy-body-components"
            bundle.mkdir(parents=True, exist_ok=False)
            moved: list[tuple[Path, Path]] = []
            try:
                for source in legacy:
                    target = bundle / source.name
                    os.replace(source, target)
                    moved.append((source, target))
                self._update_progress(
                    key_digest,
                    stage=LifecycleProgressStage.recycling,
                    updated_at=updated_at,
                    cancellable=False,
                    file_count=len(legacy),
                    completed_file_count=len(legacy),
                )
                receipt = self.recycle_bin.submit(
                    bundle,
                    transaction_id=transaction_id,
                    submitted_at=updated_at,
                )
                self._atomic_write(
                    self._initialization_receipt_path(transaction_id),
                    canonical_json_bytes(receipt),
                )
                if receipt.outcome != RecycleBinOutcome.committed:
                    if receipt.outcome == RecycleBinOutcome.ambiguous:
                        self.store.require_recovery(
                            transaction_id=transaction_id,
                            updated_at=updated_at,
                            reason_code="legacy_recycle_ambiguous",
                        )
                        return KnowledgeBodyLifecycleResult(
                            operation=LifecycleOperation.initialize,
                            transaction_id=transaction_id,
                            status=LifecycleResultStatus.recovery_required,
                            reason_code="legacy_recycle_ambiguous",
                            recycle_receipt=receipt,
                        )
                    for source, target in reversed(moved):
                        if target.exists():
                            os.replace(target, source)
                    if legacy_pointer is not None:
                        self.resources.reopen_after_switch(legacy_pointer)
                    return KnowledgeBodyLifecycleResult(
                        operation=LifecycleOperation.initialize,
                        transaction_id=transaction_id,
                        status=LifecycleResultStatus.cancelled,
                        reason_code=f"legacy_recycle_{receipt.outcome.value}",
                        recycle_receipt=receipt,
                    )
                self._update_progress(
                    key_digest,
                    stage=LifecycleProgressStage.switching,
                    updated_at=updated_at,
                    cancellable=False,
                )
            except Exception:
                for source, target in reversed(moved):
                    if target.exists() and not source.exists():
                        os.replace(target, source)
                if legacy_pointer is not None:
                    self.resources.reopen_after_switch(legacy_pointer)
                raise
        pointer = self._activate_empty_body(
            transaction_id=transaction_id,
            body_id=self._derived_identity(
                "knowledge-body",
                transaction_id,
                "initialized-logical-body",
            ),
            updated_at=updated_at,
            kind=KnowledgeBodyTransactionKind.initialization,
            key_digest=self._key_digest(command),
        )
        return KnowledgeBodyLifecycleResult(
            operation=LifecycleOperation.initialize,
            transaction_id=transaction_id,
            status=LifecycleResultStatus.completed,
            reason_code="clean_body_initialized",
            active_pointer=pointer,
            recycle_receipt=receipt,
        )

    def list_saved(self) -> tuple[SavedKnowledgeBodyView, ...]:
        if self.saved_version_reader is not None:
            return self.saved_version_reader()
        manifests = [manifest for _path, manifest in self.store.discover_package_manifests()]
        return tuple(
            self._saved_view(manifest)
            for manifest in sorted(
                manifests,
                key=lambda item: (item.display_name.casefold(), item.created_at, item.version_id),
            )
        )

    def list_complete_saved(self) -> tuple[SavedKnowledgeBodyView, ...]:
        """List only complete packages after verifying their full authenticated closure."""

        manifests = [manifest for _path, manifest in self.store.discover_complete_packages()]
        return tuple(
            self._saved_view(manifest)
            for manifest in sorted(
                manifests,
                key=lambda item: (item.display_name.casefold(), item.created_at, item.version_id),
            )
        )

    def overview(self) -> KnowledgeBodyOverview:
        startup = self.classify_runtime()
        pointer = self.store.read_active_pointer()
        editing_closed = pointer is not None and pointer.body_id == NO_TOPIC_WORKSPACE_ID
        working = self.store.working_state_runtime() if pointer is not None and not editing_closed else None
        return KnowledgeBodyOverview(
            editing_closed=editing_closed,
            startup=startup,
            active_pointer=pointer,
            working_state=working,
            modified=False if editing_closed else (working.modified if working is not None else None),
            saved_versions=self.list_saved(),
        )

    def _save(
        self,
        command: KnowledgeBodyLifecycleCommand,
        *,
        transaction_id: str,
        display_name: str | None,
        updated_at: str,
        fault: Literal[
            "none",
            "before_manifest",
            "after_manifest",
            "after_publication",
        ] = "none",
    ) -> KnowledgeBodyLifecycleResult:
        with self.store.body_mutation_transaction(actor="knowledge-body-save"):
            pointer = self._require_active(command)
            if pointer.body_id == NO_TOPIC_WORKSPACE_ID:
                raise ValueError("topic_not_open_for_editing")
            return self._save_under_barrier(
                command,
                transaction_id=transaction_id,
                display_name=display_name,
                updated_at=updated_at,
                fault=fault,
            )

    def _save_under_barrier(
        self,
        command: KnowledgeBodyLifecycleCommand,
        *,
        transaction_id: str,
        display_name: str | None,
        updated_at: str,
        fault: Literal[
            "none",
            "before_manifest",
            "after_manifest",
            "after_publication",
        ] = "none",
    ) -> KnowledgeBodyLifecycleResult:
        key_digest = self._key_digest(command)
        self._update_progress(
            key_digest,
            stage=LifecycleProgressStage.validating,
            updated_at=updated_at,
            cancellable=True,
        )
        pointer = self._require_active(command)
        existing = list(self.list_saved())
        same_body = [item for item in existing if item.body_id == pointer.body_id]
        if same_body:
            immutable_name = same_body[0].display_name
            if display_name is not None and self._normalized_name(display_name) != immutable_name:
                raise KnowledgeBodyDisplayNameImmutableError(
                    "a saved knowledge body name is immutable"
                )
            name = immutable_name
        else:
            if display_name is None:
                raise ValueError("the first save requires a display name")
            name = self._normalized_name(display_name)
            if any(item.display_name.casefold() == name.casefold() for item in existing):
                raise KnowledgeBodyDisplayNameConflictError(
                    "a saved knowledge body already uses that name"
                )
        base_manifest: KnowledgeBodyManifest | VerifiedKnowledgeBodyManifestMetadata | None = None
        storage_parent_manifest: (
            KnowledgeBodyManifest | VerifiedKnowledgeBodyManifestMetadata | None
        ) = None
        authenticated_parent_component_roots = None
        if pointer.base_saved_body_version_id is not None:
            base_path = self.store._package_path(
                pointer.body_id,
                pointer.base_saved_body_version_id,
            )
            candidate = (
                self.store.read_verified_package_metadata(base_path)
                if pointer.root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2
                else self.store.read_package_manifest(base_path)
            )
            if (
                pointer.base_manifest_digest is None
                or candidate.digest != pointer.base_manifest_digest
            ):
                raise ValueError("active body's base manifest binding is invalid")
            base_manifest = candidate
        corpus_id, wiki_id, graph_id, document_count, entries = self._active_counts()
        lineage = KnowledgeBodyLineage(
            parent_version_id=pointer.base_saved_body_version_id,
            branch_point_version_id=pointer.branch_point_version_id,
        )
        version_id = self._derived_identity(
            "knowledge-body-version",
            transaction_id,
            "saved-version",
        )
        closure = None
        if (
            base_manifest is not None
            and pointer.root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2
        ):
            inventory_store = MerkleInventoryStore(self.store.merkle_inventory_path)
            storage_lineage = self.store.package_storage_lineage_metadata(base_path)
            compact_checkpoint = (
                len(storage_lineage) >= MAX_KNOWLEDGE_BODY_PACKAGE_LINEAGE
            )
            delta_base_path = base_path
            delta_base_manifest = base_manifest
            if compact_checkpoint:
                delta_base_path, delta_base_manifest = storage_lineage[-1]
                storage_parent_manifest = delta_base_manifest
            if delta_base_manifest.root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2:
                delta = build_merkle_inventory_delta(
                    inventory_store=inventory_store,
                    base_component_roots=delta_base_manifest.component_roots,
                    current_component_roots=pointer.component_roots,
                )
            elif isinstance(
                delta_base_manifest,
                VerifiedKnowledgeBodyManifestMetadata,
            ):
                delta = build_legacy_manifest_inventory_delta(
                    inventory_store=inventory_store,
                    manifest_path=delta_base_path / "MANIFEST.json",
                    base_manifest=delta_base_manifest,
                    current_component_roots=pointer.component_roots,
                )
            else:
                raise ValueError("legacy base manifest metadata is unavailable")
            authenticated_parent_component_roots = delta.base_component_roots
            if compact_checkpoint:
                manifest = make_compacted_knowledge_body_manifest(
                    body_id=pointer.body_id,
                    version_id=version_id,
                    source_working_instance_id=pointer.working_instance_id,
                    display_name=name,
                    created_at=updated_at,
                    lineage=lineage,
                    parent_manifest_digest=base_manifest.digest,
                    storage_parent_version_id=delta_base_manifest.version_id,
                    storage_parent_manifest_digest=delta_base_manifest.digest,
                    component_roots=pointer.component_roots,
                    body_root_digest=pointer.body_root_digest,
                    files=delta.files,
                    removed_paths=delta.removed_paths,
                    total_bytes=delta_base_manifest.total_bytes + delta.byte_delta,
                    corpus_generation_id=corpus_id,
                    wiki_generation_id=wiki_id,
                    question_graph_generation_id=graph_id,
                    document_count=document_count,
                    wiki_entry_count=entries,
                )
            else:
                manifest = make_incremental_knowledge_body_manifest(
                    body_id=pointer.body_id,
                    version_id=version_id,
                    source_working_instance_id=pointer.working_instance_id,
                    display_name=name,
                    created_at=updated_at,
                    lineage=lineage,
                    parent_manifest_digest=base_manifest.digest,
                    component_roots=pointer.component_roots,
                    body_root_digest=pointer.body_root_digest,
                    files=delta.files,
                    removed_paths=delta.removed_paths,
                    total_bytes=delta_base_manifest.total_bytes + delta.byte_delta,
                    corpus_generation_id=corpus_id,
                    wiki_generation_id=wiki_id,
                    question_graph_generation_id=graph_id,
                    document_count=document_count,
                    wiki_entry_count=entries,
                )
            stored_files = delta.files
        else:
            if (
                base_manifest is not None
                and not isinstance(base_manifest, KnowledgeBodyManifest)
            ):
                base_manifest = self.store.read_package_manifest(
                    self.store._package_path(
                        pointer.body_id,
                        base_manifest.version_id,
                    )
                )
            expanded_base = (
                base_manifest if isinstance(base_manifest, KnowledgeBodyManifest) else None
            )
            closure = (
                build_incremental_active_body_closure(
                    self.store.active_body_root,
                    base_manifest=expanded_base,
                    expected_component_roots=pointer.component_roots,
                    expected_root_digest=pointer.body_root_digest,
                    root_scheme=pointer.root_scheme,
                )
                if expanded_base is not None
                else build_active_body_closure(
                    self.store.active_body_root,
                    root_scheme=pointer.root_scheme,
                )
            )
            manifest = make_knowledge_body_manifest(
                body_id=pointer.body_id,
                version_id=version_id,
                source_working_instance_id=pointer.working_instance_id,
                display_name=name,
                created_at=updated_at,
                lineage=lineage,
                closure=closure,
                corpus_generation_id=corpus_id,
                wiki_generation_id=wiki_id,
                question_graph_generation_id=graph_id,
                document_count=document_count,
                wiki_entry_count=entries,
            )
            stored_files = self.store.package_files_to_store(
                manifest,
                parent_manifest=expanded_base,
            )
        stored_bytes = sum(item.byte_size for item in stored_files)
        required = stored_bytes + 1_048_576
        if shutil.disk_usage(self.store.package_root.parent).free < required:
            raise RuntimeError("insufficient disk space for saved knowledge body")
        self._check_cancelled(command)

        def package_copy_started() -> None:
            self._update_progress(
                key_digest,
                stage=LifecycleProgressStage.copying,
                updated_at=updated_at,
                cancellable=True,
                file_count=len(stored_files),
                completed_file_count=0,
                byte_count=stored_bytes,
                completed_byte_count=0,
            )

        def persist_copy_progress(completed_files: int, completed_bytes: int) -> None:
            self._update_progress(
                key_digest,
                stage=LifecycleProgressStage.copying,
                updated_at=updated_at,
                cancellable=True,
                file_count=len(stored_files),
                completed_file_count=completed_files,
                byte_count=stored_bytes,
                completed_byte_count=completed_bytes,
            )

        copy_progress = _bounded_copy_progress(
            total_file_count=len(stored_files),
            total_byte_count=stored_bytes,
            persist=persist_copy_progress,
        )

        def package_commit_started() -> None:
            self._update_progress(
                key_digest,
                stage=LifecycleProgressStage.publishing,
                updated_at=updated_at,
                cancellable=False,
                file_count=len(stored_files),
                completed_file_count=len(stored_files),
                byte_count=stored_bytes,
                completed_byte_count=stored_bytes,
            )

        try:
            self.store.publish_package(
                source_body_root=self.store.active_body_root,
                manifest=manifest,
                authenticated_closure=closure,
                authenticated_stored_files=stored_files,
                authenticated_parent_manifest=base_manifest,
                authenticated_storage_parent_manifest=storage_parent_manifest,
                authenticated_parent_component_roots=(
                    authenticated_parent_component_roots
                ),
                progress=copy_progress,
                copy_started_callback=package_copy_started,
                cancellation_check=lambda: self._check_cancelled(command),
                commit_callback=package_commit_started,
                fault=fault,
            )
        except LifecycleCancellationRequestedError:
            stage = self.store.package_staging_root / manifest.version_id.replace(":", "_")
            if stage.is_dir() and not stage.is_symlink():
                shutil.rmtree(stage)
            raise
        if self.registry_projector is not None or self.registry_rebuilder is not None:
            self._update_progress(
                key_digest,
                stage=LifecycleProgressStage.projecting,
                updated_at=updated_at,
                cancellable=False,
            )
            self._project_registry_package(
                self.store._package_path(manifest.body_id, manifest.version_id),
                manifest,
                updated_at,
            )
        successor = make_active_pointer(
            body_id=pointer.body_id,
            working_instance_id=pointer.working_instance_id,
            base_saved_body_version_id=manifest.version_id,
            parent_version_id=manifest.lineage.parent_version_id,
            branch_point_version_id=manifest.lineage.branch_point_version_id,
            active_epoch=pointer.active_epoch,
            mutation_sequence=pointer.mutation_sequence,
            component_roots=manifest.component_roots,
            body_root_digest=manifest.body_root_digest,
            base_manifest_digest=manifest.digest,
            activated_at=updated_at,
            root_scheme=pointer.root_scheme,
        )
        current = self.store.read_active_pointer()
        if current is None or current.pointer_digest != pointer.pointer_digest:
            raise RuntimeError("active knowledge body changed before save publication")
        if (
            successor.body_id != current.body_id
            or successor.working_instance_id != current.working_instance_id
            or successor.active_epoch != current.active_epoch
        ):
            raise RuntimeError("saved metadata pointer would switch the active body")
        merkle_cache = self.store.read_active_merkle_cache(pointer)
        self.store._replace_active_pointer(successor)
        try:
            if successor.root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2:
                metadata = DocumentLibraryStore(
                    self.store.active_body_root
                ).active_generation_metadata()
                self.store._write_active_merkle_cache(
                    successor,
                    corpus_generation_id=(
                        merkle_cache.corpus_generation_id
                        if merkle_cache is not None
                        else metadata.generation.generation_id if metadata is not None else None
                    ),
                    corpus_documents=(
                        merkle_cache.corpus_documents
                        if merkle_cache is not None
                        else metadata.documents if metadata is not None else ()
                    ),
                )
            else:
                assert closure is not None
                self.store.cache_active_closure(
                    successor,
                    closure,
                    document_store=DocumentLibraryStore(self.store.active_body_root),
                )
        except OSError:
            # Cache persistence is an optimisation; the authenticated pointer and
            # published package remain authoritative.
            pass
        saved_view = self._saved_view(manifest)
        if self.saved_version_projector is not None:
            try:
                self.saved_version_projector(saved_view)
            except Exception:
                _LOGGER.exception("saved-body presentation projection failed")
        return KnowledgeBodyLifecycleResult(
            operation=LifecycleOperation.save,
            transaction_id=transaction_id,
            status=LifecycleResultStatus.completed,
            reason_code="saved_body_version_published",
            active_pointer=successor,
            saved_version=saved_view,
        )

    def _load(
        self,
        command: KnowledgeBodyLifecycleCommand,
        *,
        transaction_id: str,
        body_id: str,
        version_id: str,
        updated_at: str,
    ) -> KnowledgeBodyLifecycleResult:
        key_digest = self._key_digest(command)
        self._update_progress(
            key_digest,
            stage=LifecycleProgressStage.validating,
            updated_at=updated_at,
            cancellable=True,
        )
        package = self.store._package_path(body_id, version_id)
        manifest = self.store.read_package_manifest(package)
        required = manifest.total_bytes + 1_048_576
        if shutil.disk_usage(self.store.body_staging_root).free < required:
            raise RuntimeError("insufficient disk space to load saved knowledge body")
        stage = self.store.body_staging_root / transaction_id.replace(":", "_")
        load_progress: Callable[[int, int], None] | None = None
        authenticated_closure: KnowledgeBodyClosure | None = None

        def retain_authenticated_closure(closure: KnowledgeBodyClosure) -> None:
            nonlocal authenticated_closure
            authenticated_closure = closure

        def persist_load_progress(completed_files: int, completed_bytes: int) -> None:
            self._update_progress(
                key_digest,
                stage=LifecycleProgressStage.copying,
                updated_at=updated_at,
                cancellable=True,
                completed_file_count=completed_files,
                byte_count=manifest.total_bytes,
                completed_byte_count=completed_bytes,
            )

        def prepare_load_progress(file_count: int) -> None:
            nonlocal load_progress
            self._update_progress(
                key_digest,
                stage=LifecycleProgressStage.copying,
                updated_at=updated_at,
                cancellable=True,
                file_count=file_count,
                completed_file_count=0,
                byte_count=manifest.total_bytes,
                completed_byte_count=0,
            )
            load_progress = _bounded_copy_progress(
                total_file_count=file_count,
                total_byte_count=manifest.total_bytes,
                persist=persist_load_progress,
            )

        def record_load_progress(file_delta: int, byte_delta: int) -> None:
            if load_progress is None:
                raise RuntimeError("load inventory must be resolved before copying")
            load_progress(file_delta, byte_delta)

        try:
            materialization = self._stage_manifest_body(
                package / "body",
                stage,
                manifest,
                transaction_id=transaction_id,
                progress=record_load_progress,
                inventory_ready=prepare_load_progress,
                authenticated_closure_ready=retain_authenticated_closure,
                cancellation_check=lambda: self._check_cancelled(command),
            )
            if authenticated_closure is None:
                raise RuntimeError("load materialization has no authenticated inventory")
            if manifest.root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2:
                roots = self.store._seed_merkle_inventory(authenticated_closure)
                if roots != manifest.component_roots:
                    raise ValueError("loaded Merkle inventory differs from its manifest")
            predecessor, cancelled = self._prepare_switch(
                command,
                transaction_id=transaction_id,
                updated_at=updated_at,
                operation=LifecycleOperation.load,
            )
            if cancelled is not None:
                shutil.rmtree(stage)
                return cancelled
            newer_same_body = any(
                other.body_id == manifest.body_id
                and other.version_id != manifest.version_id
                and other.created_at > manifest.created_at
                for _path, other in self.store.discover_package_manifests()
            )
            branch_point = (
                manifest.version_id if newer_same_body else manifest.lineage.branch_point_version_id
            )
            intended = make_active_pointer(
                body_id=manifest.body_id,
                working_instance_id=self._derived_identity(
                    "knowledge-body-instance",
                    transaction_id,
                    "loaded-working-copy",
                ),
                base_saved_body_version_id=manifest.version_id,
                parent_version_id=manifest.lineage.parent_version_id,
                branch_point_version_id=branch_point,
                active_epoch=predecessor.active_epoch + 1,
                mutation_sequence=0,
                component_roots=materialization.component_roots,
                body_root_digest=materialization.body_root_digest,
                base_manifest_digest=manifest.digest,
                activated_at=updated_at,
                root_scheme=manifest.root_scheme,
            )
            self._check_cancelled(command)
        except Exception:
            if stage.is_dir() and not stage.is_symlink():
                shutil.rmtree(stage)
            raise
        self._update_progress(
            key_digest,
            stage=LifecycleProgressStage.switching,
            updated_at=updated_at,
            cancellable=False,
        )
        self.resources.close_for_switch(predecessor)
        try:
            self.store.switch_active_body(
                staged_body=stage,
                intended_pointer=intended,
                transaction_id=transaction_id,
                kind=KnowledgeBodyTransactionKind.load,
                updated_at=updated_at,
                expected_pointer_digest=predecessor.pointer_digest,
                authenticated_materialization=materialization,
            )
        except Exception:
            self.store.recover_switch(transaction_id, updated_at=updated_at)
            restored = self.store.read_active_pointer()
            if restored is not None:
                self._reopen_after_authenticated_recovery(restored)
            raise
        try:
            self._update_progress(
                key_digest,
                stage=LifecycleProgressStage.reopening,
                updated_at=updated_at,
                cancellable=False,
            )
            library = DocumentLibraryStore(self.store.active_body_root)
            if intended.root_scheme == KnowledgeBodyRootScheme.merkle_treap_v2:
                metadata = library.active_generation_metadata()
                self.store._write_active_merkle_cache(
                    intended,
                    corpus_generation_id=(metadata.generation.generation_id if metadata else None),
                    corpus_documents=metadata.documents if metadata else (),
                )
            else:
                self.store.cache_active_closure(
                    intended, authenticated_closure, document_store=library,
                )
            self._project_registry_package(package, manifest, updated_at)
            self.resources.reopen_after_switch(intended)
        except Exception:
            self.store.compensate_committed_switch(transaction_id, updated_at=updated_at)
            restored = self.store.read_active_pointer()
            if restored is not None:
                self._reopen_after_authenticated_recovery(restored)
            raise
        cleanup_status, cleanup_reason, receipt, retained = self._recycle_predecessor(
            transaction_id,
            updated_at=updated_at,
            key_digest=self._key_digest(command),
        )
        return KnowledgeBodyLifecycleResult(
            operation=LifecycleOperation.load,
            transaction_id=transaction_id,
            status=cleanup_status,
            reason_code=(
                "saved_body_loaded"
                if cleanup_status == LifecycleResultStatus.completed
                else cleanup_reason
            ),
            active_pointer=intended,
            saved_version=self._saved_view(manifest),
            recycle_receipt=receipt,
            retained_recovery_relative_path=retained,
        )

    def _new_body(
        self,
        command: KnowledgeBodyLifecycleCommand,
        *,
        transaction_id: str,
        updated_at: str,
        operation: LifecycleOperation,
    ) -> KnowledgeBodyLifecycleResult:
        ending = operation == LifecycleOperation.end_modifications
        if ending and self._require_active(command).body_id == NO_TOPIC_WORKSPACE_ID:
            raise ValueError("topic_not_open_for_editing")
        predecessor, cancelled = self._prepare_switch(
            command,
            transaction_id=transaction_id,
            updated_at=updated_at,
            operation=operation,
        )
        if cancelled is not None:
            return cancelled
        pointer = self._activate_empty_body(
            transaction_id=transaction_id,
            body_id=(
                NO_TOPIC_WORKSPACE_ID
                if ending
                else self._derived_identity("knowledge-body", transaction_id, "new-logical-body")
            ),
            updated_at=updated_at,
            kind=KnowledgeBodyTransactionKind.new_body,
            predecessor=predecessor,
            key_digest=self._key_digest(command),
        )
        cleanup_status, cleanup_reason, receipt, retained = self._recycle_predecessor(
            transaction_id,
            updated_at=updated_at,
            key_digest=self._key_digest(command),
        )
        return KnowledgeBodyLifecycleResult(
            operation=operation,
            transaction_id=transaction_id,
            status=cleanup_status,
            reason_code=(
                ("topic_modifications_ended" if ending else "new_empty_body_activated")
                if cleanup_status == LifecycleResultStatus.completed
                else cleanup_reason
            ),
            active_pointer=pointer,
            recycle_receipt=receipt,
            retained_recovery_relative_path=retained,
        )

    def inspect_wiki_bundle(self) -> WikiStateBundle:
        root = self.store.active_body_root / "wiki-state"
        files: list[tuple[str, int]] = []
        if root.exists():
            if root.is_symlink() or not root.is_dir():
                raise ValueError("Wiki state bundle is unsafe")
            for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
                if path.is_symlink():
                    raise ValueError("Wiki state bundle contains a symbolic link")
                if path.is_file():
                    files.append((path.relative_to(root).as_posix(), path.stat().st_size))
        _corpus_id, wiki_id, graph_id, _documents, entries = self._active_counts()
        return WikiStateBundle(
            wiki_generation_id=wiki_id,
            question_graph_generation_id=graph_id,
            wiki_entry_count=entries,
            byte_size=sum(size for _path, size in files),
            inventory_digest=canonical_digest(files),
        )

    def _delete_wiki(
        self,
        command: KnowledgeBodyLifecycleCommand,
        *,
        transaction_id: str,
        idempotency_key_digest: str,
        request_digest: str,
        expected_entry_count: int,
        updated_at: str,
        fault: WikiDeleteFault,
    ) -> KnowledgeBodyLifecycleResult:
        self._update_progress(
            idempotency_key_digest,
            stage=LifecycleProgressStage.validating,
            updated_at=updated_at,
            cancellable=True,
        )
        pointer = self._require_active(command)
        bundle = self.inspect_wiki_bundle()
        if not command.confirmation or bundle.wiki_entry_count != expected_entry_count:
            raise ValueError("Wiki deletion confirmation no longer matches active state")
        if bundle.wiki_generation_id is None and bundle.question_graph_generation_id is None:
            raise ValueError("the active body has no Wiki state to delete")
        transaction_root = self.store.recovery_root / transaction_id.replace(":", "_")
        recovery = transaction_root / "wiki-state"
        staged = transaction_root / "empty-wiki-state"
        transaction_root.mkdir(parents=True, exist_ok=False)
        WikiStore(staged / "wiki").initialize()
        QuestionGraphStore(staged / "question-routing").initialize()
        active_wiki = self.store.active_body_root / "wiki-state"
        journal = self._make_wiki_journal(
            transaction_id=transaction_id,
            idempotency_key_digest=idempotency_key_digest,
            request_digest=request_digest,
            state=WikiDeleteJournalState.prepared,
            predecessor_pointer=pointer,
            bundle=bundle,
            recovery=recovery,
            staged=staged,
            updated_at=updated_at,
        )
        self._write_wiki_journal(journal)
        self.store._write_maintenance(
            KnowledgeBodyMaintenanceState(
                mode=KnowledgeBodyMaintenanceMode.switching,
                transaction_id=transaction_id,
                updated_at=updated_at,
                reason_code="wiki_delete",
            )
        )
        if fault == WikiDeleteFault.after_journal:
            raise RuntimeError("injected failure after Wiki-delete journal")
        self.resources.close_for_switch(pointer)
        receipt: RecycleBinReceipt | None = None
        try:
            with self.store.exclusive_body_transaction(actor=transaction_id):
                current = self._require_active(command)
                if current.pointer_digest != pointer.pointer_digest:
                    raise RuntimeError("active knowledge body changed before Wiki deletion")
                self._check_cancelled(command)
                os.replace(active_wiki, recovery)
                os.replace(staged, active_wiki)
                successor_closure = build_active_body_closure(self.store.active_body_root)
                successor = make_active_pointer(
                    body_id=pointer.body_id,
                    working_instance_id=pointer.working_instance_id,
                    base_saved_body_version_id=pointer.base_saved_body_version_id,
                    parent_version_id=pointer.parent_version_id,
                    branch_point_version_id=pointer.branch_point_version_id,
                    active_epoch=pointer.active_epoch,
                    mutation_sequence=pointer.mutation_sequence + 1,
                    component_roots=successor_closure.component_roots,
                    body_root_digest=successor_closure.root_digest,
                    base_manifest_digest=pointer.base_manifest_digest,
                    activated_at=updated_at,
                )
                journal = self._advance_wiki_journal(
                    journal,
                    WikiDeleteJournalState.predecessor_moved,
                    updated_at=updated_at,
                    intended_pointer=successor,
                )
                if fault == WikiDeleteFault.after_predecessor_move:
                    raise RuntimeError("injected failure after Wiki predecessor move")
                self._check_cancelled(command)
                journal = self._advance_wiki_journal(
                    journal,
                    WikiDeleteJournalState.recycle_started,
                    updated_at=updated_at,
                )
                if fault == WikiDeleteFault.after_recycle_started:
                    raise RuntimeError("injected failure before Wiki recycle submission")
                self._update_progress(
                    idempotency_key_digest,
                    stage=LifecycleProgressStage.recycling,
                    updated_at=updated_at,
                    cancellable=False,
                    file_count=1,
                    completed_file_count=1,
                    byte_count=bundle.byte_size,
                    completed_byte_count=bundle.byte_size,
                )
                receipt = self.recycle_bin.submit(
                    recovery,
                    transaction_id=transaction_id,
                    submitted_at=updated_at,
                )
                journal = self._advance_wiki_journal(
                    journal,
                    WikiDeleteJournalState.receipt_recorded,
                    updated_at=updated_at,
                    recycle_receipt=receipt,
                )
                if fault == WikiDeleteFault.after_receipt:
                    raise RuntimeError("injected failure after Wiki recycle receipt")
                if receipt.outcome != RecycleBinOutcome.committed:
                    if receipt.outcome == RecycleBinOutcome.ambiguous:
                        self._require_wiki_recovery(
                            journal,
                            updated_at=updated_at,
                            reason_code="wiki_recycle_ambiguous",
                        )
                        return KnowledgeBodyLifecycleResult(
                            operation=LifecycleOperation.delete_wiki,
                            transaction_id=transaction_id,
                            status=LifecycleResultStatus.recovery_required,
                            reason_code="wiki_recycle_ambiguous",
                            recycle_receipt=receipt,
                        )
                    self._restore_wiki_predecessor(journal, updated_at=updated_at)
                    self.resources.reopen_after_switch(pointer)
                    return KnowledgeBodyLifecycleResult(
                        operation=LifecycleOperation.delete_wiki,
                        transaction_id=transaction_id,
                        status=LifecycleResultStatus.cancelled,
                        reason_code=f"wiki_recycle_{receipt.outcome.value}",
                        active_pointer=pointer,
                        recycle_receipt=receipt,
                    )
                self.store._replace_active_pointer(successor)
                journal = self._advance_wiki_journal(
                    journal,
                    WikiDeleteJournalState.pointer_committed,
                    updated_at=updated_at,
                )
                if fault == WikiDeleteFault.after_pointer:
                    raise RuntimeError("injected failure after Wiki pointer commit")
                journal = self._advance_wiki_journal(
                    journal,
                    WikiDeleteJournalState.completed,
                    updated_at=updated_at,
                )
                self._open_maintenance(updated_at)
        except LifecycleCancellationRequestedError:
            if journal.state == WikiDeleteJournalState.prepared and not recovery.exists():
                journal = self._advance_wiki_journal(
                    journal,
                    WikiDeleteJournalState.rolled_back,
                    updated_at=updated_at,
                )
                self._open_maintenance(updated_at)
            else:
                journal = self._restore_wiki_predecessor(
                    journal,
                    updated_at=updated_at,
                )
            if journal.state != WikiDeleteJournalState.rolled_back:
                return KnowledgeBodyLifecycleResult(
                    operation=LifecycleOperation.delete_wiki,
                    transaction_id=transaction_id,
                    status=LifecycleResultStatus.recovery_required,
                    reason_code="wiki_cancel_rollback_failed",
                    recycle_receipt=journal.recycle_receipt,
                )
            self.resources.reopen_after_switch(pointer)
            return KnowledgeBodyLifecycleResult(
                operation=LifecycleOperation.delete_wiki,
                transaction_id=transaction_id,
                status=LifecycleResultStatus.cancelled,
                reason_code="wiki_delete_cancelled_before_recycle",
                active_pointer=pointer,
            )
        except Exception:
            # A deliberate process-interruption test leaves the durable journal
            # untouched. Startup reconciliation decides commit or rollback.
            raise
        self.resources.reopen_after_switch(successor)
        return KnowledgeBodyLifecycleResult(
            operation=LifecycleOperation.delete_wiki,
            transaction_id=transaction_id,
            status=LifecycleResultStatus.completed,
            reason_code="wiki_state_recycled",
            active_pointer=successor,
            recycle_receipt=receipt,
        )

    def _wiki_journal_root(self) -> Path:
        root = self.store.state_root / "wiki-delete-journals"
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Wiki-delete journal directory is unsafe")
        return root

    def _wiki_journal_path(self, transaction_id: str) -> Path:
        safe = transaction_id.replace(":", "_")
        return self._wiki_journal_root() / f"{safe}.json"

    def _make_wiki_journal(
        self,
        *,
        transaction_id: str,
        idempotency_key_digest: str,
        request_digest: str,
        state: WikiDeleteJournalState,
        predecessor_pointer: ActiveKnowledgeBodyPointer,
        bundle: WikiStateBundle,
        recovery: Path,
        staged: Path,
        updated_at: str,
        intended_pointer: ActiveKnowledgeBodyPointer | None = None,
        recycle_receipt: RecycleBinReceipt | None = None,
    ) -> WikiDeleteJournal:
        payload = {
            "schema_version": "ragi-wiki-delete-journal.v1",
            "transaction_id": transaction_id,
            "idempotency_key_digest": idempotency_key_digest,
            "request_digest": request_digest,
            "state": state.value,
            "predecessor_pointer": predecessor_pointer.model_dump(mode="json"),
            "intended_pointer": (
                intended_pointer.model_dump(mode="json") if intended_pointer else None
            ),
            "bundle": bundle.model_dump(mode="json"),
            "recovery_relative_path": recovery.relative_to(self.store.root).as_posix(),
            "staged_relative_path": staged.relative_to(self.store.root).as_posix(),
            "updated_at": updated_at,
            "recycle_receipt": (
                recycle_receipt.model_dump(mode="json") if recycle_receipt else None
            ),
        }
        return WikiDeleteJournal.model_validate(
            {**payload, "journal_digest": canonical_digest(payload)}
        )

    def _write_wiki_journal(self, journal: WikiDeleteJournal) -> None:
        self._atomic_write(
            self._wiki_journal_path(journal.transaction_id),
            canonical_json_bytes(journal),
        )

    def _advance_wiki_journal(
        self,
        journal: WikiDeleteJournal,
        state: WikiDeleteJournalState,
        *,
        updated_at: str,
        intended_pointer: ActiveKnowledgeBodyPointer | None = None,
        recycle_receipt: RecycleBinReceipt | None = None,
    ) -> WikiDeleteJournal:
        successor = intended_pointer or journal.intended_pointer
        receipt = recycle_receipt or journal.recycle_receipt
        advanced = self._make_wiki_journal(
            transaction_id=journal.transaction_id,
            idempotency_key_digest=journal.idempotency_key_digest,
            request_digest=journal.request_digest,
            state=state,
            predecessor_pointer=journal.predecessor_pointer,
            intended_pointer=successor,
            bundle=journal.bundle,
            recovery=self.store.root / journal.recovery_relative_path,
            staged=self.store.root / journal.staged_relative_path,
            updated_at=updated_at,
            recycle_receipt=receipt,
        )
        self._write_wiki_journal(advanced)
        return advanced

    def _open_maintenance(self, updated_at: str) -> None:
        self.store._write_maintenance(
            KnowledgeBodyMaintenanceState(
                mode=KnowledgeBodyMaintenanceMode.open,
                updated_at=updated_at,
            )
        )

    def _require_wiki_recovery(
        self,
        journal: WikiDeleteJournal,
        *,
        updated_at: str,
        reason_code: str,
    ) -> WikiDeleteJournal:
        journal = self._advance_wiki_journal(
            journal,
            WikiDeleteJournalState.recovery_required,
            updated_at=updated_at,
        )
        self.store.require_recovery(
            transaction_id=journal.transaction_id,
            updated_at=updated_at,
            reason_code=reason_code,
        )
        return journal

    def _restore_wiki_predecessor(
        self,
        journal: WikiDeleteJournal,
        *,
        updated_at: str,
    ) -> WikiDeleteJournal:
        recovery = self.store.root / journal.recovery_relative_path
        active = self.store.active_body_root / "wiki-state"
        if not recovery.is_dir() or recovery.is_symlink():
            return self._require_wiki_recovery(
                journal,
                updated_at=updated_at,
                reason_code="wiki_predecessor_recovery_missing",
            )
        if active.exists():
            if active.is_symlink() or not active.is_dir():
                return self._require_wiki_recovery(
                    journal,
                    updated_at=updated_at,
                    reason_code="wiki_successor_bundle_unsafe",
                )
            shutil.rmtree(active)
        os.replace(recovery, active)
        restored = self.inspect_wiki_bundle()
        if restored.inventory_digest != journal.bundle.inventory_digest:
            return self._require_wiki_recovery(
                journal,
                updated_at=updated_at,
                reason_code="wiki_predecessor_authentication_failed",
            )
        current = self.store.read_active_pointer()
        if current != journal.predecessor_pointer:
            self.store._replace_active_pointer(journal.predecessor_pointer)
        journal = self._advance_wiki_journal(
            journal,
            WikiDeleteJournalState.rolled_back,
            updated_at=updated_at,
        )
        self._open_maintenance(updated_at)
        return journal

    def _activate_empty_body(
        self,
        *,
        transaction_id: str,
        body_id: str,
        updated_at: str,
        kind: KnowledgeBodyTransactionKind,
        predecessor: ActiveKnowledgeBodyPointer | None = None,
        key_digest: str,
    ) -> ActiveKnowledgeBodyPointer:
        self.store.initialize_operational()
        stage = self.store.body_staging_root / transaction_id.replace(":", "_")
        stage.mkdir(parents=True, exist_ok=False)
        library = DocumentLibraryStore(stage)
        library.initialize()
        closure = build_active_body_closure(stage)
        current = predecessor or self.store.read_active_pointer()
        pointer = make_active_pointer(
            body_id=body_id,
            working_instance_id=self._derived_identity(
                "knowledge-body-instance",
                transaction_id,
                "empty-working-copy",
            ),
            active_epoch=(current.active_epoch + 1 if current else 1),
            mutation_sequence=0,
            component_roots=closure.component_roots,
            body_root_digest=closure.root_digest,
            activated_at=updated_at,
        )
        self._update_progress(
            key_digest,
            stage=LifecycleProgressStage.switching,
            updated_at=updated_at,
            cancellable=False,
        )
        self.resources.close_for_switch(current)
        try:
            self.store.switch_active_body(
                staged_body=stage,
                intended_pointer=pointer,
                transaction_id=transaction_id,
                kind=kind,
                updated_at=updated_at,
                expected_pointer_digest=(current.pointer_digest if current else None),
            )
        except Exception:
            self.store.recover_switch(transaction_id, updated_at=updated_at)
            restored = self.store.read_active_pointer()
            if restored is not None:
                self.resources.reopen_after_switch(restored)
            raise
        try:
            self._update_progress(
                key_digest,
                stage=LifecycleProgressStage.reopening,
                updated_at=updated_at,
                cancellable=False,
            )
            self.store.cache_active_closure(
                pointer,
                closure,
                document_store=DocumentLibraryStore(self.store.active_body_root),
            )
            self.resources.reopen_after_switch(pointer)
        except Exception:
            current_pointer = self.store.read_active_pointer()
            if current is not None and current_pointer is not None:
                self.store.compensate_committed_switch(
                    transaction_id,
                    updated_at=updated_at,
                )
                restored = self.store.read_active_pointer()
                if restored is not None:
                    self._reopen_after_authenticated_recovery(restored)
            else:
                self.store.require_recovery(
                    transaction_id=transaction_id,
                    updated_at=updated_at,
                    reason_code="initial_resource_reopen_failed",
                )
            raise
        return pointer

    def _recycle_predecessor(
        self,
        transaction_id: str,
        *,
        updated_at: str,
        key_digest: str,
    ) -> tuple[
        LifecycleResultStatus,
        str,
        RecycleBinReceipt | None,
        str | None,
    ]:
        journal = self.store.read_journal(transaction_id)
        recovery = self.store.root / journal.recovery_relative_path
        if not recovery.exists():
            return LifecycleResultStatus.completed, "no_predecessor_copy", None, None
        self._update_progress(
            key_digest,
            stage=LifecycleProgressStage.recycling,
            updated_at=updated_at,
            cancellable=False,
        )
        receipt = self.recycle_bin.submit(
            recovery,
            transaction_id=f"{transaction_id}:predecessor",
            submitted_at=updated_at,
        )
        if receipt.outcome == RecycleBinOutcome.committed:
            return LifecycleResultStatus.completed, "predecessor_recycled", receipt, None
        relative = recovery.relative_to(self.store.root).as_posix()
        if receipt.outcome == RecycleBinOutcome.ambiguous:
            self.store.require_recovery(
                transaction_id=transaction_id,
                updated_at=updated_at,
                reason_code="predecessor_recycle_ambiguous",
            )
            return (
                LifecycleResultStatus.recovery_required,
                "predecessor_recycle_ambiguous",
                receipt,
                None,
            )
        return (
            LifecycleResultStatus.retained_recovery,
            f"predecessor_recycle_{receipt.outcome.value}",
            receipt,
            relative,
        )

    def _execute_idempotent(
        self,
        command: KnowledgeBodyLifecycleCommand,
        *,
        operation: LifecycleOperation,
        arguments: dict[str, object],
        updated_at: str,
        execute: Callable[[str, str, str, str], KnowledgeBodyLifecycleResult],
    ) -> KnowledgeBodyLifecycleResult:
        self.store.initialize_operational()
        key_digest = canonical_digest({"idempotency_key": command.idempotency_key})
        request_digest = canonical_digest(
            {
                "operation": operation.value,
                "command": command.model_dump(mode="json"),
                "arguments": arguments,
            }
        )
        key_name = key_digest.removeprefix("sha256:")
        transaction_id = self._derived_identity(
            "knowledge-body-transaction",
            request_digest,
            "lifecycle-request",
        )
        result_root = self.store.state_root / "lifecycle-results"
        lock_root = self.store.state_root / "lifecycle-idempotency-locks"
        result_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        result_path = result_root / f"{key_name}.json"
        with operating_system_reentrant_lock(
            lock_root / f"{key_name}.lock",
            metadata=canonical_json_bytes(
                {"operation": operation.value, "idempotency_key_digest": key_digest}
            ),
            busy_message="another lifecycle request is using this idempotency key",
        ):
            if result_path.exists():
                record = _LifecycleIdempotencyRecord.model_validate_json(result_path.read_bytes())
                if record.request_digest != request_digest:
                    raise ValueError("lifecycle idempotency key was reused for another request")
                return record.result
            transaction_path = self._transaction_root() / f"{key_name}.json"
            if transaction_path.exists():
                progress = LifecycleTransactionView.model_validate_json(
                    transaction_path.read_bytes()
                )
                if progress.request_digest != request_digest:
                    raise ValueError("lifecycle idempotency key was reused for another request")
                if progress.result is not None:
                    self._persist_result(
                        result_path,
                        key_digest=key_digest,
                        request_digest=request_digest,
                        result=progress.result,
                    )
                    return progress.result
                started_at = progress.started_at
            else:
                started_at = updated_at
                progress = LifecycleTransactionView(
                    transaction_id=transaction_id,
                    idempotency_key_digest=key_digest,
                    request_digest=request_digest,
                    operation=operation,
                    stage=LifecycleProgressStage.prepared,
                    status=LifecycleProgressStatus.pending,
                    started_at=started_at,
                    updated_at=started_at,
                    cancellable=True,
                )
                self._write_transaction(progress)
            self._write_transaction(
                progress.model_copy(
                    update={
                        "status": LifecycleProgressStatus.running,
                        "updated_at": updated_at,
                    }
                )
            )
            try:
                with self.operation_guard():
                    self._check_cancelled(command)
                    result = execute(
                        transaction_id,
                        started_at,
                        key_digest,
                        request_digest,
                    )
            except LifecycleCancellationRequestedError:
                result = KnowledgeBodyLifecycleResult(
                    operation=operation,
                    transaction_id=transaction_id,
                    status=LifecycleResultStatus.cancelled,
                    reason_code="lifecycle_cancelled_before_commit",
                    active_pointer=self.store.read_active_pointer(),
                )
            except Exception:
                latest = self._read_transaction(key_digest)
                self._write_transaction(
                    latest.model_copy(
                        update={
                            "status": LifecycleProgressStatus.failed,
                            "updated_at": updated_at,
                            "reason_code": "lifecycle_operation_interrupted",
                        }
                    )
                )
                raise
            record = _LifecycleIdempotencyRecord(
                idempotency_key_digest=key_digest,
                request_digest=request_digest,
                result=result,
            )
            self._atomic_write(result_path, canonical_json_bytes(record))
            terminal_status = {
                LifecycleResultStatus.completed: LifecycleProgressStatus.completed,
                LifecycleResultStatus.cancelled: LifecycleProgressStatus.cancelled,
                LifecycleResultStatus.retained_recovery: (
                    LifecycleProgressStatus.retained_recovery
                ),
                LifecycleResultStatus.recovery_required: (
                    LifecycleProgressStatus.recovery_required
                ),
            }[result.status]
            terminal_stage = (
                LifecycleProgressStage.recovery_required
                if result.status == LifecycleResultStatus.recovery_required
                else LifecycleProgressStage.completed
            )
            latest = self._read_transaction(key_digest)
            self._write_transaction(
                latest.model_copy(
                    update={
                        "stage": terminal_stage,
                        "status": terminal_status,
                        "updated_at": updated_at,
                        "cancellable": False,
                        "reason_code": result.reason_code,
                        "result": result,
                    }
                )
            )
            return result

    def _transaction_root(self) -> Path:
        root = self.store.state_root / "lifecycle-transactions"
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if root.is_symlink() or not root.is_dir():
            raise ValueError("lifecycle transaction directory is unsafe")
        return root

    def _cancellation_root(self) -> Path:
        root = self.store.state_root / "lifecycle-cancellations"
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if root.is_symlink() or not root.is_dir():
            raise ValueError("lifecycle cancellation directory is unsafe")
        return root

    def _initialization_receipt_path(self, transaction_id: str) -> Path:
        root = self.store.state_root / "initialization-recycle-receipts"
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if root.is_symlink() or not root.is_dir():
            raise ValueError("initialization receipt directory is unsafe")
        return root / f"{transaction_id.replace(':', '_')}.json"

    def _read_transaction(self, key_digest: str) -> LifecycleTransactionView:
        name = key_digest.removeprefix("sha256:")
        return LifecycleTransactionView.model_validate_json(
            (self._transaction_root() / f"{name}.json").read_bytes()
        )

    def _write_transaction(self, progress: LifecycleTransactionView) -> None:
        name = progress.idempotency_key_digest.removeprefix("sha256:")
        self._atomic_write(
            self._transaction_root() / f"{name}.json",
            canonical_json_bytes(progress),
        )

    def _update_progress(
        self,
        key_digest: str,
        *,
        stage: LifecycleProgressStage,
        updated_at: str,
        cancellable: bool,
        file_count: int | None = None,
        completed_file_count: int | None = None,
        byte_count: int | None = None,
        completed_byte_count: int | None = None,
        reason_code: str | None = None,
    ) -> None:
        progress = self._read_transaction(key_digest)
        update: dict[str, object] = {
            "stage": stage,
            "status": LifecycleProgressStatus.running,
            "updated_at": updated_at,
            "cancellable": cancellable,
            "reason_code": reason_code,
        }
        for key, value in (
            ("file_count", file_count),
            ("completed_file_count", completed_file_count),
            ("byte_count", byte_count),
            ("completed_byte_count", completed_byte_count),
        ):
            if value is not None:
                update[key] = value
        self._write_transaction(progress.model_copy(update=update))

    def _persist_result(
        self,
        result_path: Path,
        *,
        key_digest: str,
        request_digest: str,
        result: KnowledgeBodyLifecycleResult,
    ) -> None:
        self._atomic_write(
            result_path,
            canonical_json_bytes(
                _LifecycleIdempotencyRecord(
                    idempotency_key_digest=key_digest,
                    request_digest=request_digest,
                    result=result,
                )
            ),
        )

    @staticmethod
    def _atomic_write(path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        if temporary.exists():
            temporary.unlink()
        descriptor = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
        )
        try:
            with os.fdopen(descriptor, "wb", closefd=True) as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        except Exception:
            if temporary.exists():
                temporary.unlink()
            raise
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _derived_identity(prefix: str, transaction_id: str, purpose: str) -> str:
        digest = canonical_digest(
            {"transaction_id": transaction_id, "purpose": purpose}
        ).removeprefix("sha256:")
        return f"{prefix}:{digest[:32]}"

    @staticmethod
    def _key_digest(command: KnowledgeBodyLifecycleCommand) -> str:
        return canonical_digest({"idempotency_key": command.idempotency_key})

    def _require_active(
        self,
        command: KnowledgeBodyLifecycleCommand,
    ) -> ActiveKnowledgeBodyPointer:
        pointer = self.store.read_active_pointer()
        if pointer is None:
            raise RuntimeError("no active knowledge body is selected")
        if (
            command.expected_pointer_digest != pointer.pointer_digest
            or command.expected_body_id != pointer.body_id
            or command.expected_working_instance_id != pointer.working_instance_id
        ):
            raise RuntimeError("active knowledge body changed before lifecycle operation")
        return pointer

    def _prepare_switch(
        self,
        command: KnowledgeBodyLifecycleCommand,
        *,
        transaction_id: str,
        updated_at: str,
        operation: LifecycleOperation,
    ) -> tuple[ActiveKnowledgeBodyPointer, KnowledgeBodyLifecycleResult | None]:
        pointer = self._require_active(command)
        self._check_cancelled(command)
        if pointer.body_id == NO_TOPIC_WORKSPACE_ID:
            return pointer, None
        state = self.store.working_state_runtime()
        if not state.modified:
            return pointer, None
        if command.dirty_decision == DirtyBodyDecision.cancel:
            return pointer, KnowledgeBodyLifecycleResult(
                operation=operation,
                transaction_id=transaction_id,
                status=LifecycleResultStatus.cancelled,
                reason_code="dirty_body_switch_cancelled",
                active_pointer=pointer,
            )
        if command.dirty_decision == DirtyBodyDecision.save_current:
            child_transaction = self._derived_identity(
                "knowledge-body-transaction",
                transaction_id,
                "save-current-before-switch",
            )
            saved = self._save(
                command,
                transaction_id=child_transaction,
                display_name=command.save_current_display_name,
                updated_at=updated_at,
            )
            if saved.active_pointer is None:
                raise RuntimeError("save-current did not publish an active base binding")
            return saved.active_pointer, None
        if command.dirty_decision != DirtyBodyDecision.discard_current:
            raise ValueError("a modified body requires an explicit dirty-state decision")
        return pointer, None

    def _check_cancelled(self, command: KnowledgeBodyLifecycleCommand) -> None:
        token = command.cancellation_token
        if token is None:
            return
        digest = canonical_digest({"cancellation_token": token}).removeprefix("sha256:")
        if (self._cancellation_root() / f"{digest}.json").is_file():
            raise LifecycleCancellationRequestedError(
                "knowledge body lifecycle operation was cancelled before commit"
            )

    def _legacy_components(self) -> tuple[Path, ...]:
        candidates = (
            "filestore",
            "corpus",
            "receipts",
            "wiki",
            "question-routing",
            "sealed-audit",
            "indexes",
        )
        selected = [
            path
            for name in candidates
            if (path := self.store.root / name).exists() or path.is_symlink()
        ]
        try:
            pointer = self.store.read_active_pointer()
        except (OSError, ValueError):
            pointer = None
            selected.append(self.store.active_pointer_path)
            selected.append(self.store.active_body_root)
        else:
            if pointer is not None and self._unsupported_active_layout():
                selected.append(self.store.active_pointer_path)
                selected.append(self.store.active_body_root)
        return tuple(path for path in selected if path.exists() or path.is_symlink())

    def _unsupported_active_layout(self) -> bool:
        root = self.store.active_body_root
        return (
            (root / "wiki").exists()
            or (root / "question-routing").exists()
            or (
                not (root / "wiki-state").exists()
                and any(
                    (root / name).exists()
                    for name in ("corpus", "filestore", "indexes", "receipts")
                )
            )
        )

    @staticmethod
    def _normalized_name(value: str) -> str:
        normalized = " ".join(value.split())
        if not _SAFE_NAME.fullmatch(normalized) or normalized in {".", ".."}:
            raise ValueError("saved knowledge body name is unsafe")
        return normalized

    def _stage_manifest_body(
        self,
        source: Path,
        destination: Path,
        manifest: KnowledgeBodyManifest,
        *,
        transaction_id: str,
        progress: Callable[[int, int], None] | None = None,
        inventory_ready: Callable[[int], None] | None = None,
        authenticated_closure_ready: Callable[[KnowledgeBodyClosure], None] | None = None,
        cancellation_check: Callable[[], None] | None = None,
    ) -> AuthenticatedBodyMaterialization:
        return self.store.materialize_package_body(
            package_path=source.parent,
            destination=destination,
            transaction_id=transaction_id,
            expected_manifest=manifest,
            progress=progress,
            inventory_ready=inventory_ready,
            authenticated_closure_ready=authenticated_closure_ready,
            cancellation_check=cancellation_check,
        )

    def _active_counts(
        self,
    ) -> tuple[str | None, str | None, str | None, int, int]:
        library = DocumentLibraryStore(self.store.active_body_root)
        metadata = library.active_generation_metadata()
        corpus_id = metadata.generation.generation_id if metadata else None
        documents = len(metadata.documents) if metadata else 0
        wiki = WikiStore(library.wiki_root)
        wiki_id = wiki.active_generation_id()
        entries = len(wiki.load_manifest(wiki_id).entry_revision_ids) if wiki_id else 0
        graph_id = QuestionGraphStore(library.question_graph_root).active_generation_id()
        return corpus_id, wiki_id, graph_id, documents, entries

    @staticmethod
    def _saved_view(
        manifest: KnowledgeBodyManifest | VerifiedKnowledgeBodyManifestMetadata,
    ) -> SavedKnowledgeBodyView:
        return SavedKnowledgeBodyView(
            body_id=manifest.body_id,
            version_id=manifest.version_id,
            display_name=manifest.display_name,
            created_at=manifest.created_at,
            parent_version_id=manifest.lineage.parent_version_id,
            branch_point_version_id=manifest.lineage.branch_point_version_id,
            byte_size=manifest.total_bytes,
            document_count=manifest.document_count,
            wiki_entry_count=manifest.wiki_entry_count,
            corpus_generation_id=manifest.corpus_generation_id,
            wiki_generation_id=manifest.wiki_generation_id,
            question_graph_generation_id=manifest.question_graph_generation_id,
            manifest_digest=manifest.digest,
        )


__all__ = [
    "ActiveBodyResourceController",
    "CancelLifecycleSubmission",
    "DeleteWikiStateSubmission",
    "DirtyBodyDecision",
    "InitializeKnowledgeBodySubmission",
    "KnowledgeBodyDisplayNameConflictError",
    "KnowledgeBodyDisplayNameImmutableError",
    "KnowledgeBodyLifecycleCommand",
    "KnowledgeBodyLifecycleResult",
    "KnowledgeBodyLifecycleService",
    "KnowledgeBodyOverview",
    "KnowledgeBodyStartupState",
    "KnowledgeBodyStartupView",
    "LifecycleOperation",
    "LifecycleProgressStage",
    "LifecycleProgressStatus",
    "LifecycleResourceBusyError",
    "LifecycleResultStatus",
    "LifecycleTransactionView",
    "LoadKnowledgeBodySubmission",
    "NewKnowledgeBodySubmission",
    "NullActiveBodyResourceController",
    "SaveKnowledgeBodySubmission",
    "SavedKnowledgeBodyView",
    "WikiDeleteFault",
    "WikiDeleteJournal",
    "WikiDeleteJournalState",
    "WikiStateBundle",
]
