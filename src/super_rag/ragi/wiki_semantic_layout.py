"""Optional two-dimensional projections of learned source embeddings for the wiki."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from collections import defaultdict
from pathlib import Path

import numpy as np

from super_rag.ragi.contracts import GraphPosition
from super_rag.retrieval.contracts import canonical_digest, canonical_json_bytes
from super_rag.retrieval.learned_retrieval_contracts import (
    DenseIndexManifest,
    DenseIndexRowMap,
)

_MAXIMUM_ROW_MAP_BYTES = 512 * 1024 * 1024
_MAXIMUM_CACHE_BYTES = 4 * 1024 * 1024
_MAXIMUM_CACHE_POSITIONS = 10_000
_RANDOM_PROJECTION_DIMENSIONS = 32
_SEMANTIC_LAYOUT_ALGORITHM = "ragi-wiki-semantic-layout.v1"
_SEMANTIC_LAYOUT_CACHE_SCHEMA = "ragi-wiki-semantic-layout-cache.v1"


def semantic_layout_input_digest(
    library_root: Path,
    *,
    corpus_generation_ids: tuple[str, ...],
) -> str:
    """Identify the Wiki projection algorithm and active learned indexes."""

    return canonical_digest(
        {
            "algorithm": _SEMANTIC_LAYOUT_ALGORITHM,
            "corpus_generations": [
                {
                    "generation_id": generation_id,
                    "manifest_digests": sorted(
                        manifest.manifest_digest
                        for manifest, _directory in _index_candidates(
                            library_root, generation_id
                        )
                    ),
                }
                for generation_id in sorted(set(corpus_generation_ids))
            ],
        }
    )


def load_cached_semantic_positions(
    cache_root: Path,
    *,
    wiki_generation_id: str,
    input_digest: str,
) -> dict[str, GraphPosition] | None:
    """Read a bounded authenticated presentation cache, or report a cache miss."""

    path = _semantic_cache_path(cache_root, wiki_generation_id)
    if not path.exists():
        return None
    try:
        payload = json.loads(_bounded_read(path, _MAXIMUM_CACHE_BYTES))
        if not isinstance(payload, dict) or set(payload) != {
            "schema_version",
            "wiki_generation_id",
            "input_digest",
            "positions",
            "cache_digest",
        }:
            return None
        cache_digest = payload["cache_digest"]
        authenticated = {
            key: value for key, value in payload.items() if key != "cache_digest"
        }
        if (
            payload["schema_version"] != _SEMANTIC_LAYOUT_CACHE_SCHEMA
            or payload["wiki_generation_id"] != wiki_generation_id
            or payload["input_digest"] != input_digest
            or not isinstance(cache_digest, str)
            or cache_digest != canonical_digest(authenticated)
            or not isinstance(payload["positions"], dict)
            or len(payload["positions"]) > _MAXIMUM_CACHE_POSITIONS
        ):
            return None
        positions: dict[str, GraphPosition] = {}
        for node_id, point in payload["positions"].items():
            if not isinstance(node_id, str) or not node_id or len(node_id) > 500:
                return None
            positions[node_id] = GraphPosition.model_validate(point)
        return positions
    except (OSError, TypeError, ValueError):
        return None


def store_cached_semantic_positions(
    cache_root: Path,
    *,
    wiki_generation_id: str,
    input_digest: str,
    positions: dict[str, GraphPosition],
) -> None:
    """Atomically persist derived coordinates so they survive application restarts."""

    if len(positions) > _MAXIMUM_CACHE_POSITIONS:
        raise ValueError("semantic layout cache has too many positions")
    authenticated = {
        "schema_version": _SEMANTIC_LAYOUT_CACHE_SCHEMA,
        "wiki_generation_id": wiki_generation_id,
        "input_digest": input_digest,
        "positions": {
            node_id: point.model_dump(mode="json")
            for node_id, point in sorted(positions.items())
        },
    }
    payload = {**authenticated, "cache_digest": canonical_digest(authenticated)}
    encoded = canonical_json_bytes(payload)
    if len(encoded) > _MAXIMUM_CACHE_BYTES:
        raise ValueError("semantic layout cache exceeds its size bound")
    directory = cache_root / "semantic-layout"
    if directory.exists() and directory.is_symlink():
        raise ValueError("semantic layout cache directory cannot be a symbolic link")
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    target = _semantic_cache_path(cache_root, wiki_generation_id)
    temporary = target.with_name(
        f".{target.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    )
    try:
        temporary.write_bytes(encoded)
        temporary.chmod(0o600)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def _semantic_cache_path(cache_root: Path, wiki_generation_id: str) -> Path:
    component = hashlib.sha256(wiki_generation_id.encode("utf-8")).hexdigest()
    return cache_root / "semantic-layout" / f"{component}.json"


def semantic_source_positions(
    library_root: Path,
    *,
    source_leaf_ids_by_generation: dict[str, tuple[str, ...]],
) -> dict[str, GraphPosition]:
    """Project available learned source vectors without making a model call.

    This projection is presentation-only. Missing, inactive, or incompatible learned
    indexes return no coordinates and never affect retrieval or answer authority.
    """

    requested_by_generation = {
        generation_id: frozenset(source_leaf_ids)
        for generation_id, source_leaf_ids in source_leaf_ids_by_generation.items()
        if source_leaf_ids
    }
    if not requested_by_generation:
        return {}
    candidates_by_generation = {
        generation_id: _index_candidates(library_root, generation_id)
        for generation_id in requested_by_generation
    }
    available = {
        generation_id: candidates
        for generation_id, candidates in candidates_by_generation.items()
        if candidates
    }
    if not available:
        return {}
    common_models = set.intersection(
        *(
            {manifest.model_profile_digest for manifest, _directory in candidates}
            for candidates in available.values()
        )
    )
    if common_models:
        selected_model = max(
            common_models,
            key=lambda digest: max(
                manifest.created_at
                for candidates in available.values()
                for manifest, _directory in candidates
                if manifest.model_profile_digest == digest
            ),
        )
    else:
        selected_model = max(
            (
                manifest
                for candidates in available.values()
                for manifest, _directory in candidates
            ),
            key=lambda manifest: manifest.created_at,
        ).model_profile_digest
    collected: dict[str, list[np.ndarray]] = defaultdict(list)
    dimensions: int | None = None
    for generation_id, candidates in available.items():
        compatible = [
            candidate
            for candidate in candidates
            if candidate[0].model_profile_digest == selected_model
        ]
        if not compatible:
            continue
        manifest, directory = max(compatible, key=lambda item: item[0].created_at)
        if dimensions is None:
            dimensions = manifest.dimensions
        if manifest.dimensions != dimensions:
            continue
        loaded = _load_source_vectors(
            manifest,
            directory,
            requested_by_generation[generation_id],
        )
        for source_leaf_id, vector in loaded.items():
            collected[source_leaf_id].append(vector)
    vectors = {}
    for source_leaf_id, values in collected.items():
        vector = np.stack(values).mean(axis=0)
        norm = float(np.linalg.vector_norm(vector))
        if norm > 0 and bool(np.isfinite(vector).all()):
            vectors[source_leaf_id] = vector / norm
    return project_embedding_vectors(vectors)


def _index_candidates(
    library_root: Path, corpus_generation_id: str
) -> list[tuple[DenseIndexManifest, Path]]:
    generation_component = hashlib.sha256(corpus_generation_id.encode("utf-8")).hexdigest()
    generation_root = library_root / "indexes" / "learned-dense" / generation_component
    candidates: list[tuple[DenseIndexManifest, Path]] = []
    for manifest_path in sorted(generation_root.glob("*/manifest.json")):
        if (manifest_path.parent / "DEACTIVATED").exists():
            continue
        manifest = DenseIndexManifest.model_validate_json(
            _bounded_read(manifest_path, 256 * 1024)
        )
        if manifest.generation_id == corpus_generation_id:
            candidates.append((manifest, manifest_path.parent))
    return candidates


def _load_source_vectors(
    manifest: DenseIndexManifest,
    directory: Path,
    requested: frozenset[str],
) -> dict[str, np.ndarray]:
    row_map = DenseIndexRowMap.model_validate_json(
        _bounded_read(directory / "rows.json", _MAXIMUM_ROW_MAP_BYTES)
    )
    if (
        row_map.generation_id != manifest.generation_id
        or row_map.index_profile_digest != manifest.index_profile_digest
        or row_map.digest != manifest.row_map_digest
        or len(row_map.rows) != manifest.row_count
    ):
        raise ValueError("semantic layout dense row map differs from its manifest")
    matrix_path = directory / "vectors.f32"
    if matrix_path.is_symlink() or matrix_path.stat().st_size != manifest.matrix_byte_count:
        raise ValueError("semantic layout dense matrix has an invalid size")
    matrix = np.memmap(
        matrix_path,
        dtype="<f4",
        mode="r",
        shape=(manifest.row_count, manifest.dimensions),
        order="C",
    )
    rows_by_source: dict[str, list[int]] = defaultdict(list)
    try:
        for row in row_map.rows:
            for source_leaf_id in requested.intersection(row.source_leaf_ids):
                rows_by_source[source_leaf_id].append(row.row_index)
        vectors: dict[str, np.ndarray] = {}
        for source_leaf_id, row_indexes in rows_by_source.items():
            vector = np.asarray(matrix[row_indexes], dtype=np.float64).mean(axis=0)
            norm = float(np.linalg.vector_norm(vector))
            if norm > 0 and bool(np.isfinite(vector).all()):
                vectors[source_leaf_id] = vector / norm
        return vectors
    finally:
        mmap = getattr(matrix, "_mmap", None)
        if mmap is not None:
            mmap.close()


def project_embedding_vectors(vectors: dict[str, np.ndarray]) -> dict[str, GraphPosition]:
    """Deterministically reduce compatible normalized embeddings to bounded 2D points."""

    ordered_ids = tuple(sorted(vectors))
    if not ordered_ids:
        return {}
    matrix = np.stack([np.asarray(vectors[item], dtype=np.float64) for item in ordered_ids])
    if matrix.ndim != 2 or not bool(np.isfinite(matrix).all()):
        raise ValueError("semantic layout vectors must be one finite matrix")
    if len(ordered_ids) == 1:
        return {ordered_ids[0]: GraphPosition(x=0.0, y=0.0)}
    projection_dimensions = min(_RANDOM_PROJECTION_DIMENSIONS, matrix.shape[1])
    random = np.random.default_rng(8_217_451)
    projection = random.standard_normal((matrix.shape[1], projection_dimensions))
    reduced = (matrix @ projection) / np.sqrt(projection_dimensions)
    centred = reduced - reduced.mean(axis=0, keepdims=True)
    _left, _singular, right = np.linalg.svd(centred, full_matrices=False)
    component_count = min(2, right.shape[0])
    coordinates = centred @ right[:component_count].T
    if component_count == 1:
        coordinates = np.column_stack((coordinates[:, 0], np.zeros(len(ordered_ids))))
    scale = float(np.max(np.abs(coordinates)))
    if scale > 0:
        coordinates /= scale
    return {
        item: GraphPosition(x=float(coordinates[index, 0]), y=float(coordinates[index, 1]))
        for index, item in enumerate(ordered_ids)
    }


def _bounded_read(path: Path, maximum_bytes: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError("semantic layout artifact is not a regular file")
    size = path.stat().st_size
    if size < 1 or size > maximum_bytes:
        raise ValueError("semantic layout artifact exceeds its read bound")
    return path.read_bytes()
