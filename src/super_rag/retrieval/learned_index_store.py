"""Private, generation-bound persistence for exhaustive learned dense indexes."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.library.contracts import CorpusSnapshot
from super_rag.locking import body_application_root, body_component_mutation_lock
from super_rag.retrieval.artifact_io import (
    _digest_component,
    _safe_component,
    _safe_read,
    _write_new,
)
from super_rag.retrieval.contracts import canonical_digest, canonical_json_bytes
from super_rag.retrieval.dense_matrix_validation import validate_normalized_dense_matrix
from super_rag.retrieval.learned_dense import InMemoryLearnedDenseIndex
from super_rag.retrieval.learned_retrieval_contracts import (
    DenseIndexBuildReceipt,
    DenseIndexManifest,
    DenseIndexMatrixProfile,
    DenseIndexProfile,
    DenseIndexRow,
    DenseIndexRowMap,
    EmbeddingBatchItem,
    EmbeddingBatchRequest,
    EmbeddingModelProfile,
    EmbeddingProjectionInput,
    EmbeddingProjectionProfile,
    EmbeddingProvider,
    EmbeddingReadinessState,
    EmbeddingRepresentationKind,
    EmbeddingVector,
    project_embedding_passage,
)
from super_rag.retrieval.paragraph_chunking import ParagraphRepresentationBundle
from super_rag.retrieval.representations import RepresentationArtifact


class DenseIndexBuildStage(StrEnum):
    inventorying = "inventorying"
    embedding = "embedding"
    finalizing = "finalizing"


@dataclass(frozen=True, slots=True)
class DenseIndexBuildProgress:
    stage: DenseIndexBuildStage
    completed_units: int
    total_units: int

    def __post_init__(self) -> None:
        if (
            self.completed_units < 0
            or self.total_units < 1
            or self.completed_units > self.total_units
        ):
            raise ValueError("dense-index progress units are outside their bounds")


DenseIndexProgressCallback = Callable[[DenseIndexBuildProgress], None]


class _VectorCacheRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "ragi-passage-vector-cache.v1"
    cache_key: str
    model_profile_digest: str
    projection_profile_digest: str
    representation_kind: str
    projected_text_digest: str
    dimensions: int = Field(ge=1)
    vector_digest: str
    record_digest: str

    @model_validator(mode="after")
    def _exact(self) -> _VectorCacheRecord:
        expected = canonical_digest(self.model_dump(mode="json", exclude={"record_digest"}))
        if self.record_digest != expected:
            raise ValueError("vector cache record digest differs")
        return self


@dataclass(frozen=True, slots=True)
class DenseIndexStatus:
    state: EmbeddingReadinessState
    generation_id: str
    index_profile_digest: str
    manifest_digest: str | None = None


class PersistentLearnedDenseIndexStore:
    """Build, authenticate, mmap, deactivate, and collect immutable dense indexes."""

    def __init__(
        self, library_root: Path, *, maximum_open_indexes: int = 2,
        read_only_passage_cache: Path | None = None,
    ) -> None:
        if maximum_open_indexes < 1:
            raise ValueError("open-index cache bound must be positive")
        self.root = library_root.expanduser().resolve()
        self.body_application_root = body_application_root(self.root)
        application_root = self.body_application_root or self.root
        self.indexes = self.root / "indexes" / "learned-dense"
        self.vector_cache = (
            application_root / "state" / "knowledge-bodies" / "caches" / "embedding-passages"
            if application_root != self.root
            else self.root / "embedding-cache" / "passages"
        )
        self.read_only_passage_cache = read_only_passage_cache
        self.staging = application_root / ".scratch" / "learned-dense"
        self.mutation_lock_path = (
            application_root
            / "state"
            / "knowledge-bodies"
            / "component-locks"
            / "learned-dense.lock"
            if application_root != self.root
            else self.root / ".learned-dense-mutation.lock"
        )
        self.maximum_open_indexes = maximum_open_indexes
        self._lock = threading.RLock()
        self._build_lock = threading.RLock()
        self._open: OrderedDict[str, InMemoryLearnedDenseIndex] = OrderedDict()
        for directory in (self.indexes, self.vector_cache, self.staging):
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(directory, 0o700)

    @contextmanager
    def _body_mutation(self, *, actor: str) -> Iterator[None]:
        if self.body_application_root is None:
            yield
            return
        with body_component_mutation_lock(
            self.root,
            self.mutation_lock_path,
            actor=actor,
            local_busy_message="another learned dense-index mutation holds the lock",
        ):
            yield

    def manifest_path(self, generation_id: str, index_profile_digest: str) -> Path:
        return (
            self.indexes
            / _safe_component(generation_id)
            / _digest_component(index_profile_digest)
            / "manifest.json"
        )

    def index_relative_path(self, manifest: DenseIndexManifest) -> Path:
        return self.manifest_path(
            manifest.generation_id, manifest.index_profile_digest
        ).parent.relative_to(self.root)

    def status(self, generation_id: str, index_profile_digest: str) -> DenseIndexStatus:
        path = self.manifest_path(generation_id, index_profile_digest)
        if not path.exists():
            return DenseIndexStatus(
                EmbeddingReadinessState.not_ready, generation_id, index_profile_digest
            )
        try:
            manifest = self.load_manifest(generation_id, index_profile_digest)
        except (OSError, ValueError):
            return DenseIndexStatus(
                EmbeddingReadinessState.failed, generation_id, index_profile_digest
            )
        state = (
            EmbeddingReadinessState.deactivated
            if (path.parent / "DEACTIVATED").exists()
            else EmbeddingReadinessState.ready
        )
        return DenseIndexStatus(
            state, generation_id, index_profile_digest, manifest.manifest_digest
        )

    def build(
        self,
        *,
        inputs: tuple[EmbeddingProjectionInput, ...],
        model_profile: EmbeddingModelProfile,
        projection_profile: EmbeddingProjectionProfile,
        matrix_profile: DenseIndexMatrixProfile,
        index_profile: DenseIndexProfile,
        corpus_manifest_digest: str,
        access_domain_digest: str,
        embedding_input_records_digest: str,
        embedding_specification_record_digest: str,
        provider: EmbeddingProvider,
        cancellation: threading.Event,
        progress: DenseIndexProgressCallback | None = None,
    ) -> DenseIndexBuildReceipt:
        with self._build_lock:
            return self._build_locked(
                inputs=inputs,
                model_profile=model_profile,
                projection_profile=projection_profile,
                matrix_profile=matrix_profile,
                index_profile=index_profile,
                corpus_manifest_digest=corpus_manifest_digest,
                access_domain_digest=access_domain_digest,
                embedding_input_records_digest=embedding_input_records_digest,
                embedding_specification_record_digest=embedding_specification_record_digest,
                provider=provider,
                cancellation=cancellation,
                progress=progress,
            )

    def _build_locked(
        self,
        *,
        inputs: tuple[EmbeddingProjectionInput, ...],
        model_profile: EmbeddingModelProfile,
        projection_profile: EmbeddingProjectionProfile,
        matrix_profile: DenseIndexMatrixProfile,
        index_profile: DenseIndexProfile,
        corpus_manifest_digest: str,
        access_domain_digest: str,
        embedding_input_records_digest: str,
        embedding_specification_record_digest: str,
        provider: EmbeddingProvider,
        cancellation: threading.Event,
        progress: DenseIndexProgressCallback | None,
    ) -> DenseIndexBuildReceipt:
        _validate_profiles(model_profile, projection_profile, matrix_profile, index_profile)
        if cancellation.is_set():
            raise RuntimeError("dense index build cancelled")
        if not inputs:
            raise ValueError("dense index build requires inputs")
        generations = {item.generation_id for item in inputs}
        if len(generations) != 1:
            raise ValueError("dense index build mixes corpus generations")
        generation_id = next(iter(generations))
        if len(inputs) > matrix_profile.maximum_rows:
            raise ValueError("dense index exceeds row bound")
        _report_dense_progress(progress, DenseIndexBuildStage.inventorying, 1, 1)
        index_identity = {
            "generation_id": generation_id,
            "corpus_manifest_digest": corpus_manifest_digest,
            "model_profile_digest": model_profile.digest,
            "projection_profile_digest": projection_profile.digest,
            "matrix_profile_digest": matrix_profile.digest,
            "index_profile_digest": index_profile.digest,
            "access_domain_digest": access_domain_digest,
            "embedding_input_records_digest": embedding_input_records_digest,
            "embedding_specification_record_digest": embedding_specification_record_digest,
        }
        index_id = "learned-dense-index:" + canonical_digest(index_identity).removeprefix("sha256:")
        existing_path = self.manifest_path(generation_id, index_profile.digest)
        if existing_path.exists():
            existing = self.load_manifest(generation_id, index_profile.digest)
            self.validate_manifest(
                existing,
                index_profile=index_profile,
                model_profile=model_profile,
                projection_profile=projection_profile,
                matrix_profile=matrix_profile,
                corpus_manifest_digest=corpus_manifest_digest,
                access_domain_digest=access_domain_digest,
            )
            if existing.index_id != index_id:
                raise ValueError("existing dense index has a conflicting identity")
            _report_dense_progress(progress, DenseIndexBuildStage.finalizing, 1, 1)
            return _receipt(existing, reused=existing.row_count, computed=0, batches=0)

        projected = tuple(
            project_embedding_passage(
                source=item, projection_profile=projection_profile, model_profile=model_profile
            )
            for item in inputs
        )
        vectors: list[EmbeddingVector | None] = [None] * len(inputs)
        missing: list[int] = []
        reused = 0
        for position, (source, text) in enumerate(zip(inputs, projected, strict=True)):
            cached = self._load_vector(
                source=source,
                projected_text_digest=text.text_digest,
                model_profile=model_profile,
                projection_profile=projection_profile,
            )
            if cached is None:
                missing.append(position)
            else:
                vectors[position] = cached
                reused += 1
        missing_by_cache_key: dict[str, list[int]] = {}
        for position in missing:
            cache_key = self._vector_key(
                source=inputs[position],
                projected_text_digest=projected[position].text_digest,
                model_profile=model_profile,
                projection_profile=projection_profile,
            )
            missing_by_cache_key.setdefault(cache_key, []).append(position)
        representative_positions = tuple(
            positions[0] for positions in missing_by_cache_key.values()
        )
        _report_dense_progress(
            progress,
            DenseIndexBuildStage.embedding,
            reused,
            len(inputs),
        )
        batch_count = 0
        completed_computed = 0
        for offset in range(
            0, len(representative_positions), index_profile.build_batch_size
        ):
            if cancellation.is_set():
                raise RuntimeError("dense index build cancelled")
            positions = representative_positions[
                offset : offset + index_profile.build_batch_size
            ]
            request = EmbeddingBatchRequest(
                request_id=f"{index_id}:batch:{batch_count + 1}",
                purpose="passage",
                model_profile_digest=model_profile.digest,
                items=tuple(
                    EmbeddingBatchItem(
                        input_id=projected[position].input_id,
                        text=projected[position].text,
                        text_digest=projected[position].text_digest,
                        source_document_ids=tuple(
                            dict.fromkeys(
                                inputs[item].document_id
                                for item in missing_by_cache_key[
                                    self._vector_key(
                                        source=inputs[position],
                                        projected_text_digest=projected[position].text_digest,
                                        model_profile=model_profile,
                                        projection_profile=projection_profile,
                                    )
                                ]
                            )
                        ),
                        source_artifact_ids=tuple(
                            dict.fromkeys(
                                source_artifact_id
                                for item in missing_by_cache_key[
                                    self._vector_key(
                                        source=inputs[position],
                                        projected_text_digest=projected[position].text_digest,
                                        model_profile=model_profile,
                                        projection_profile=projection_profile,
                                    )
                                ]
                                for source_artifact_id in inputs[item].source_leaf_ids
                            )
                        ),
                    )
                    for position in positions
                ),
            )
            result = provider.embed(request, profile=model_profile, cancellation=cancellation)
            if cancellation.is_set():
                raise RuntimeError("dense index build cancelled")
            if (
                result.request_id != request.request_id
                or result.model_profile_digest != model_profile.digest
            ):
                raise ValueError("embedding batch result identity differs")
            by_id = {item.input_id: item for item in result.vectors}
            if tuple(by_id) != tuple(item.input_id for item in request.items):
                raise ValueError("embedding batch result order or membership differs")
            for position in positions:
                vector = by_id[projected[position].input_id]
                self._write_vector(
                    source=inputs[position],
                    projected_text_digest=projected[position].text_digest,
                    model_profile=model_profile,
                    projection_profile=projection_profile,
                    vector=vector,
                )
                cache_key = self._vector_key(
                    source=inputs[position],
                    projected_text_digest=projected[position].text_digest,
                    model_profile=model_profile,
                    projection_profile=projection_profile,
                )
                for grouped_position in missing_by_cache_key[cache_key]:
                    vectors[grouped_position] = vector.model_copy(
                        update={"input_id": projected[grouped_position].input_id}
                    )
            batch_count += 1
            completed_computed += sum(
                len(
                    missing_by_cache_key[
                    self._vector_key(
                        source=inputs[position],
                        projected_text_digest=projected[position].text_digest,
                        model_profile=model_profile,
                        projection_profile=projection_profile,
                    )
                    ]
                )
                for position in positions
            )
            _report_dense_progress(
                progress,
                DenseIndexBuildStage.embedding,
                reused + completed_computed,
                len(inputs),
            )
        if any(item is None for item in vectors):
            raise RuntimeError("dense vector assembly is incomplete")
        typed_vectors = tuple(item for item in vectors if item is not None)
        matrix = np.asarray([item.values for item in typed_vectors], dtype="<f4")
        _validate_matrix(matrix, matrix_profile)
        rows = tuple(
            DenseIndexRow(
                row_index=position,
                index_document_id=source.input_id,
                generation_id=source.generation_id,
                document_id=source.document_id,
                representation_id=source.representation_id,
                representation_kind=source.representation_kind,
                projection_text_digest=projected[position].text_digest,
                source_leaf_ids=source.source_leaf_ids,
                access_scope=source.access_scope,
                source_order=source.source_order,
            )
            for position, source in enumerate(inputs)
        )
        row_map = DenseIndexRowMap(
            generation_id=generation_id, index_profile_digest=index_profile.digest, rows=rows
        )
        matrix_bytes = matrix.tobytes(order="C")
        matrix_digest = _bytes_digest(matrix_bytes)
        created_at = datetime.now(UTC)
        # Construct only long enough to obtain Pydantic's exact JSON-mode defaults and
        # datetime encoding. The public validator then authenticates the final value.
        manifest_seed = DenseIndexManifest.model_construct(
            index_id=index_id,
            generation_id=generation_id,
            corpus_manifest_digest=corpus_manifest_digest,
            model_profile_digest=model_profile.digest,
            projection_profile_digest=projection_profile.digest,
            matrix_profile_digest=matrix_profile.digest,
            index_profile_digest=index_profile.digest,
            access_domain_digest=access_domain_digest,
            embedding_input_records_digest=embedding_input_records_digest,
            embedding_specification_record_digest=embedding_specification_record_digest,
            row_count=len(rows),
            dimensions=matrix_profile.dimensions,
            matrix_byte_count=len(matrix_bytes),
            matrix_digest=matrix_digest,
            row_map_digest=row_map.digest,
            ordered_row_ids_digest=canonical_digest([row.index_document_id for row in rows]),
            created_at=created_at,
            manifest_digest="sha256:" + "0" * 64,
        )
        manifest = DenseIndexManifest.model_validate(
            {
                **manifest_seed.model_dump(mode="python", exclude={"manifest_digest"}),
                "manifest_digest": canonical_digest(
                    manifest_seed.model_dump(mode="json", exclude={"manifest_digest"})
                ),
            }
        )
        receipt = _receipt(
            manifest, reused=reused, computed=len(inputs) - reused, batches=batch_count
        )
        if cancellation.is_set():
            raise RuntimeError("dense index build cancelled")
        _report_dense_progress(progress, DenseIndexBuildStage.finalizing, 0, 1)
        published = self._publish(
            manifest=manifest,
            row_map=row_map,
            matrix_bytes=matrix_bytes,
            receipt=receipt,
            cancellation=cancellation,
        )
        _report_dense_progress(progress, DenseIndexBuildStage.finalizing, 1, 1)
        return published

    def load_manifest(self, generation_id: str, index_profile_digest: str) -> DenseIndexManifest:
        payload = _safe_read(self.manifest_path(generation_id, index_profile_digest), 256 * 1024)
        return DenseIndexManifest.model_validate_json(payload)

    def validate_stored_files(
        self, generation_id: str, index_profile_digest: str
    ) -> DenseIndexManifest:
        """Authenticate a published index using only identities sealed in its manifest."""

        manifest = self.load_manifest(generation_id, index_profile_digest)
        directory = self.root / self.index_relative_path(manifest)
        row_map = DenseIndexRowMap.model_validate_json(
            _safe_read(directory / "rows.json", 512 * 1024 * 1024)
        )
        if (
            row_map.digest != manifest.row_map_digest
            or row_map.generation_id != manifest.generation_id
            or row_map.index_profile_digest != manifest.index_profile_digest
            or len(row_map.rows) != manifest.row_count
        ):
            raise ValueError("stored dense row map identity differs")
        matrix = _safe_mmap(
            directory / "vectors.f32",
            maximum_bytes=manifest.matrix_byte_count,
            expected_bytes=manifest.matrix_byte_count,
            expected_digest=manifest.matrix_digest,
            shape=(manifest.row_count, manifest.dimensions),
        )
        try:
            validate_normalized_dense_matrix(
                matrix,
                dimensions=manifest.dimensions,
                maximum_matrix_bytes=manifest.matrix_byte_count,
                norm_tolerance=1e-3,
            )
        finally:
            _close_matrix(matrix)
        return manifest

    def validate_manifest(
        self,
        manifest: DenseIndexManifest,
        *,
        index_profile: DenseIndexProfile,
        model_profile: EmbeddingModelProfile,
        projection_profile: EmbeddingProjectionProfile,
        matrix_profile: DenseIndexMatrixProfile,
        corpus_manifest_digest: str,
        access_domain_digest: str,
    ) -> None:
        _validate_profiles(model_profile, projection_profile, matrix_profile, index_profile)
        checks = (
            (manifest.index_profile_digest, index_profile.digest, "index profile"),
            (manifest.model_profile_digest, model_profile.digest, "model profile"),
            (manifest.projection_profile_digest, projection_profile.digest, "projection profile"),
            (manifest.matrix_profile_digest, matrix_profile.digest, "matrix profile"),
            (manifest.corpus_manifest_digest, corpus_manifest_digest, "corpus manifest"),
            (manifest.access_domain_digest, access_domain_digest, "access domain"),
        )
        for observed, expected, label in checks:
            if observed != expected:
                raise ValueError(f"dense index {label} identity differs")
        if manifest.dimensions != matrix_profile.dimensions:
            raise ValueError("dense index dimensions differ")

    def open(
        self,
        *,
        generation_id: str,
        index_profile: DenseIndexProfile,
        model_profile: EmbeddingModelProfile,
        projection_profile: EmbeddingProjectionProfile,
        matrix_profile: DenseIndexMatrixProfile,
        corpus_manifest_digest: str,
        access_domain_digest: str,
    ) -> InMemoryLearnedDenseIndex:
        manifest = self.load_manifest(generation_id, index_profile.digest)
        self.validate_manifest(
            manifest,
            index_profile=index_profile,
            model_profile=model_profile,
            projection_profile=projection_profile,
            matrix_profile=matrix_profile,
            corpus_manifest_digest=corpus_manifest_digest,
            access_domain_digest=access_domain_digest,
        )
        if (
            self.manifest_path(generation_id, index_profile.digest).parent / "DEACTIVATED"
        ).exists():
            raise ValueError("dense index is deactivated")
        cache_key = manifest.manifest_digest
        with self._lock:
            cached = self._open.get(cache_key)
            if cached is not None:
                self._open.move_to_end(cache_key)
                return cached
        directory = self.root / self.index_relative_path(manifest)
        row_payload = _safe_read(directory / "rows.json", 512 * 1024 * 1024)
        row_map = DenseIndexRowMap.model_validate_json(row_payload)
        if row_map.digest != manifest.row_map_digest or row_map.generation_id != generation_id:
            raise ValueError("dense row map identity differs")
        matrix = _safe_mmap(
            directory / "vectors.f32",
            maximum_bytes=matrix_profile.maximum_matrix_bytes,
            expected_bytes=manifest.matrix_byte_count,
            expected_digest=manifest.matrix_digest,
            shape=(manifest.row_count, manifest.dimensions),
        )
        _validate_matrix(matrix, matrix_profile)
        opened = InMemoryLearnedDenseIndex(
            index_id=manifest.index_id,
            model_profile=model_profile,
            projection_profile=projection_profile,
            matrix_profile=matrix_profile,
            index_profile=index_profile,
            corpus_manifest_digest=corpus_manifest_digest,
            access_domain_digest=access_domain_digest,
            row_map=row_map,
            matrix=matrix,
        )
        with self._lock:
            self._open[cache_key] = opened
            self._open.move_to_end(cache_key)
            while len(self._open) > self.maximum_open_indexes:
                _, evicted = self._open.popitem(last=False)
                _close_matrix(evicted.matrix)
        return opened

    def deactivate(self, generation_id: str, index_profile_digest: str) -> None:
        with self._body_mutation(actor="learned-dense-deactivate"):
            self._deactivate_unlocked(generation_id, index_profile_digest)

    def _deactivate_unlocked(self, generation_id: str, index_profile_digest: str) -> None:
        manifest = self.load_manifest(generation_id, index_profile_digest)
        with self._lock:
            opened = self._open.pop(manifest.manifest_digest, None)
            if opened is not None:
                _close_matrix(opened.matrix)
        marker = self.manifest_path(generation_id, index_profile_digest).parent / "DEACTIVATED"
        if not marker.exists():
            _write_new(marker, b"deactivated\n")

    def activate(
        self,
        *,
        generation_id: str,
        index_profile: DenseIndexProfile,
        model_profile: EmbeddingModelProfile,
        projection_profile: EmbeddingProjectionProfile,
        matrix_profile: DenseIndexMatrixProfile,
        corpus_manifest_digest: str,
        access_domain_digest: str,
    ) -> None:
        with self._body_mutation(actor="learned-dense-activate"):
            marker = self.manifest_path(
                generation_id, index_profile.digest
            ).parent / "DEACTIVATED"
            if not marker.exists():
                return
            # Authenticate all immutable bytes before restoring eligibility.
            marker.unlink()
            try:
                opened = self.open(
                    generation_id=generation_id,
                    index_profile=index_profile,
                    model_profile=model_profile,
                    projection_profile=projection_profile,
                    matrix_profile=matrix_profile,
                    corpus_manifest_digest=corpus_manifest_digest,
                    access_domain_digest=access_domain_digest,
                )
                _ = opened.index_id
            except Exception:
                _write_new(marker, b"deactivated\n")
                raise

    def remove(self, generation_id: str, index_profile_digest: str) -> None:
        with self._body_mutation(actor="learned-dense-remove"):
            directory = self.manifest_path(generation_id, index_profile_digest).parent
            if not (directory / "DEACTIVATED").exists():
                raise ValueError("dense index must be deactivated before bounded removal")
            self._deactivate_unlocked(generation_id, index_profile_digest)
            shutil.rmtree(directory)

    def garbage_collect(
        self, *, retained_manifest_digests: frozenset[str], maximum_removals: int = 100
    ) -> int:
        """Remove only deactivated indexes that are not retained for rollback/audit."""

        if maximum_removals < 0 or maximum_removals > 10_000:
            raise ValueError("dense index garbage-collection bound is invalid")
        removed = 0
        for path in sorted(self.indexes.glob("*/*/manifest.json")):
            if removed >= maximum_removals:
                break
            manifest = DenseIndexManifest.model_validate_json(_safe_read(path, 256 * 1024))
            if manifest.manifest_digest in retained_manifest_digests:
                continue
            if not (path.parent / "DEACTIVATED").exists():
                continue
            self.remove(manifest.generation_id, manifest.index_profile_digest)
            removed += 1
        return removed

    def garbage_collect_vector_cache(
        self, *, retained_cache_keys: frozenset[str], maximum_removals: int = 1_000
    ) -> int:
        """Remove exact unreferenced passage-vector entries under an explicit bound."""

        if maximum_removals < 0 or maximum_removals > 100_000:
            raise ValueError("vector-cache garbage-collection bound is invalid")
        retained = {_digest_component(item) for item in retained_cache_keys}
        removed = 0
        for directory in sorted(self.vector_cache.iterdir(), key=lambda item: item.name):
            if removed >= maximum_removals:
                break
            if directory.name in retained or directory.is_symlink() or not directory.is_dir():
                continue
            shutil.rmtree(directory)
            removed += 1
        return removed

    def close(self) -> None:
        with self._lock:
            for opened in self._open.values():
                _close_matrix(opened.matrix)
            self._open.clear()

    def _publish(
        self,
        *,
        manifest: DenseIndexManifest,
        row_map: DenseIndexRowMap,
        matrix_bytes: bytes,
        receipt: DenseIndexBuildReceipt,
        cancellation: threading.Event,
    ) -> DenseIndexBuildReceipt:
        final = self.manifest_path(manifest.generation_id, manifest.index_profile_digest).parent
        stage = self.staging / f"build-{uuid4().hex}"
        stage.mkdir(mode=0o700)
        try:
            _write_new(stage / "vectors.f32", matrix_bytes)
            _write_new(stage / "rows.json", canonical_json_bytes(row_map))
            _write_new(stage / "build-receipt.json", canonical_json_bytes(receipt))
            # The manifest is the final file inside the private stage. The complete
            # directory is then published with one atomic rename, so a competing
            # process can never observe a partially populated winner.
            _write_new(stage / "manifest.json", canonical_json_bytes(manifest))
            with self._body_mutation(actor="learned-dense-publish"):
                if cancellation.is_set():
                    raise RuntimeError("dense index build cancelled")
                final.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                try:
                    os.rename(stage, final)
                except OSError as exc:
                    if not final.exists():
                        raise
                    existing = self.load_manifest(
                        manifest.generation_id, manifest.index_profile_digest
                    )
                    if (
                        existing.index_id != manifest.index_id
                        or existing.matrix_digest != manifest.matrix_digest
                        or existing.row_map_digest != manifest.row_map_digest
                        or existing.ordered_row_ids_digest != manifest.ordered_row_ids_digest
                    ):
                        raise ValueError(
                            "concurrent dense index publisher has a conflicting winner"
                        ) from exc
                    self.validate_stored_files(
                        existing.generation_id, existing.index_profile_digest
                    )
                    return _receipt(
                        existing, reused=existing.row_count, computed=0, batches=0
                    )
                return receipt
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def _vector_key(
        self,
        *,
        source: EmbeddingProjectionInput,
        projected_text_digest: str,
        model_profile: EmbeddingModelProfile,
        projection_profile: EmbeddingProjectionProfile,
    ) -> str:
        return canonical_digest(
            {
                "schema_version": "ragi-passage-vector-cache-key.v1",
                "model_profile_digest": model_profile.digest,
                "projection_profile_digest": projection_profile.digest,
                "representation_kind": source.representation_kind.value,
                "projected_text_digest": projected_text_digest,
            }
        )

    def _load_vector(
        self,
        *,
        source: EmbeddingProjectionInput,
        projected_text_digest: str,
        model_profile: EmbeddingModelProfile,
        projection_profile: EmbeddingProjectionProfile,
    ) -> EmbeddingVector | None:
        key = self._vector_key(
            source=source,
            projected_text_digest=projected_text_digest,
            model_profile=model_profile,
            projection_profile=projection_profile,
        )
        directory = self.vector_cache / _digest_component(key)
        if self.read_only_passage_cache is not None and not directory.exists():
            # Only a vector selected by the current document's exact projection,
            # model, and representation key can cross the library boundary.
            directory = self.read_only_passage_cache / _digest_component(key)
        record_path = directory / "record.json"
        if not record_path.exists():
            return None
        record = _VectorCacheRecord.model_validate_json(_safe_read(record_path, 64 * 1024))
        if record.cache_key != key or record.dimensions != model_profile.output_dimensions:
            raise ValueError("vector cache identity differs")
        payload = _safe_read(directory / "vector.f32", model_profile.output_dimensions * 4)
        if _bytes_digest(payload) != record.vector_digest:
            raise ValueError("vector cache digest differs")
        values = tuple(float(value) for value in np.frombuffer(payload, dtype="<f4"))
        return EmbeddingVector(
            input_id=source.input_id,
            values=values,
            dimensions=record.dimensions,
            norm=float(np.linalg.vector_norm(np.asarray(values, dtype=np.float64))),
            normalization=model_profile.normalization,
        )

    def _write_vector(
        self,
        *,
        source: EmbeddingProjectionInput,
        projected_text_digest: str,
        model_profile: EmbeddingModelProfile,
        projection_profile: EmbeddingProjectionProfile,
        vector: EmbeddingVector,
    ) -> None:
        key = self._vector_key(
            source=source,
            projected_text_digest=projected_text_digest,
            model_profile=model_profile,
            projection_profile=projection_profile,
        )
        directory = self.vector_cache / _digest_component(key)
        payload = np.asarray(vector.values, dtype="<f4").tobytes()
        data = {
            "cache_key": key,
            "model_profile_digest": model_profile.digest,
            "projection_profile_digest": projection_profile.digest,
            "representation_kind": source.representation_kind.value,
            "projected_text_digest": projected_text_digest,
            "dimensions": vector.dimensions,
            "vector_digest": _bytes_digest(payload),
        }
        record = _VectorCacheRecord.model_validate(
            {
                **data,
                "record_digest": canonical_digest(
                    {"schema_version": "ragi-passage-vector-cache.v1", **data}
                ),
            }
        )
        stage = self.staging / f"vector-{uuid4().hex}"
        stage.mkdir(mode=0o700)
        try:
            _write_new(stage / "vector.f32", payload)
            _write_new(stage / "record.json", canonical_json_bytes(record))
            try:
                os.rename(stage, directory)
            except OSError as exc:
                if not directory.exists():
                    raise
                existing = self._load_vector(
                    source=source,
                    projected_text_digest=projected_text_digest,
                    model_profile=model_profile,
                    projection_profile=projection_profile,
                )
                if existing is None or not np.array_equal(
                    np.asarray(existing.values, dtype="<f4"),
                    np.asarray(vector.values, dtype="<f4"),
                ):
                    raise ValueError("vector cache winner differs") from exc
        finally:
            shutil.rmtree(stage, ignore_errors=True)


def compile_embedding_projection_inputs(
    *,
    snapshot: CorpusSnapshot,
    paragraph_bundles: tuple[ParagraphRepresentationBundle, ...],
    representation_kinds: tuple[EmbeddingRepresentationKind, ...],
) -> tuple[EmbeddingProjectionInput, ...]:
    """Compile source-closed passage inputs from an already authenticated snapshot."""

    if snapshot.schema_version not in {
        "super-rag-library-corpus.v5",
        "super-rag-library-corpus.v6",
    }:
        raise ValueError("learned dense projection requires a v5 or v6 paragraph snapshot")
    if tuple(bundle.generation_id for bundle in paragraph_bundles) != tuple(
        item.source_generation_id for item in snapshot.paragraph_artifacts
    ):
        raise ValueError("paragraph bundles do not close over the authenticated snapshot")
    documents = {item.document_id: item for item in snapshot.documents}
    leaves = {item.leaf_id: item for item in snapshot.leaves}
    requested = set(representation_kinds)
    artifacts: list[tuple[RepresentationArtifact, EmbeddingRepresentationKind]] = []
    for bundle in paragraph_bundles:
        if EmbeddingRepresentationKind.paragraph_child in requested:
            artifacts.extend(
                (artifact, EmbeddingRepresentationKind.paragraph_child)
                for artifact in bundle.children
            )
        if EmbeddingRepresentationKind.paragraph_parent in requested:
            artifacts.extend(
                (artifact, EmbeddingRepresentationKind.paragraph_parent)
                for artifact in bundle.parents
            )
    if EmbeddingRepresentationKind.child_and_parent in requested:
        artifacts = [
            (artifact, EmbeddingRepresentationKind.child_and_parent)
            for bundle in paragraph_bundles
            for group in (bundle.children, bundle.parents)
            for artifact in group
        ]
    inputs: list[EmbeddingProjectionInput] = []
    for artifact, kind in artifacts:
        if artifact.retrieval_text is None:
            raise ValueError("embedding passage representation has no retrieval text")
        source_leaf_ids = tuple(artifact.reference.source_leaf_ids)
        try:
            source_leaves = tuple(leaves[item] for item in source_leaf_ids)
        except KeyError as exc:
            raise ValueError("embedding representation names an unknown source leaf") from exc
        document_ids = {item.document_id for item in source_leaves}
        if len(document_ids) != 1:
            raise ValueError("embedding representation crosses document boundaries")
        document_id = next(iter(document_ids))
        routing = tuple(
            dict.fromkeys(value for leaf in source_leaves for value in leaf.routing_context)
        )
        inputs.append(
            EmbeddingProjectionInput(
                input_id=f"index-document:{artifact.reference.representation_id}",
                generation_id=snapshot.generation.generation_id,
                document_id=document_id,
                representation_id=artifact.reference.representation_id,
                representation_kind=kind,
                document_title=documents[document_id].original_name,
                heading_path=artifact.section_path,
                routing_context=routing,
                content=artifact.retrieval_text,
                content_digest=artifact.reference.content_digest,
                source_leaf_ids=source_leaf_ids,
                access_scope=tuple(artifact.reference.taint_access_scope),
                source_order=min(item.source_order for item in source_leaves),
            )
        )
    if not inputs:
        raise ValueError("embedding projection produced no passages")
    return tuple(
        sorted(
            inputs,
            key=lambda item: (
                item.source_order,
                item.document_id,
                item.representation_id,
            ),
        )
    )


def _receipt(
    manifest: DenseIndexManifest, *, reused: int, computed: int, batches: int
) -> DenseIndexBuildReceipt:
    data = {
        "build_id": f"dense-build:{manifest.index_id}",
        "index_id": manifest.index_id,
        "generation_id": manifest.generation_id,
        "index_profile_digest": manifest.index_profile_digest,
        "manifest_digest": manifest.manifest_digest,
        "row_count": manifest.row_count,
        "batch_count": batches,
        "reused_vector_count": reused,
        "computed_vector_count": computed,
        "state": "published",
    }
    return DenseIndexBuildReceipt.model_validate(
        {
            **data,
            "receipt_digest": canonical_digest(
                {
                    "schema_version": "ragi-learned-dense-index-build-receipt.v1",
                    **data,
                    "failure": None,
                }
            ),
        }
    )


def _validate_profiles(
    model: EmbeddingModelProfile,
    projection: EmbeddingProjectionProfile,
    matrix: DenseIndexMatrixProfile,
    index: DenseIndexProfile,
) -> None:
    if index.model_profile_digest != model.digest:
        raise ValueError("dense index model profile differs")
    if index.projection_profile_digest != projection.digest:
        raise ValueError("dense index projection profile differs")
    if index.matrix_profile_digest != matrix.digest or matrix.dimensions != model.output_dimensions:
        raise ValueError("dense index matrix profile differs")


def _validate_matrix(matrix: np.ndarray, profile: DenseIndexMatrixProfile) -> None:
    validate_normalized_dense_matrix(
        matrix,
        dimensions=profile.dimensions,
        maximum_matrix_bytes=profile.maximum_matrix_bytes,
        norm_tolerance=profile.norm_tolerance,
    )


def _bytes_digest(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _safe_mmap(
    path: Path,
    *,
    maximum_bytes: int,
    expected_bytes: int,
    expected_digest: str,
    shape: tuple[int, int],
) -> np.memmap:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    stream = None
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_size > maximum_bytes:
            raise ValueError("dense matrix is not a bounded regular file")
        hasher = hashlib.sha256()
        observed = 0
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
            observed += len(chunk)
        after = os.fstat(descriptor)
        if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise ValueError("dense matrix changed while being authenticated")
        if observed != expected_bytes or "sha256:" + hasher.hexdigest() != expected_digest:
            raise ValueError("dense matrix bytes or digest differ")
        os.lseek(descriptor, 0, os.SEEK_SET)
        stream = os.fdopen(descriptor, "rb", closefd=False)
        mapped = np.memmap(stream, dtype="<f4", mode="r", shape=shape, order="C")
        return mapped
    finally:
        if stream is not None:
            stream.close()
        os.close(descriptor)


def _close_matrix(matrix: np.ndarray) -> None:
    owner = getattr(matrix, "_mmap", None)
    if owner is not None:
        owner.close()


def _report_dense_progress(
    callback: DenseIndexProgressCallback | None,
    stage: DenseIndexBuildStage,
    completed_units: int,
    total_units: int,
) -> None:
    if callback is not None:
        callback(DenseIndexBuildProgress(stage, completed_units, total_units))


__all__ = [
    "DenseIndexBuildProgress",
    "DenseIndexBuildStage",
    "DenseIndexProgressCallback",
    "DenseIndexStatus",
    "PersistentLearnedDenseIndexStore",
    "compile_embedding_projection_inputs",
]
