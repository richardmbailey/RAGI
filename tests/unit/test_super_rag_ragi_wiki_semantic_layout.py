"""Deterministic semantic coordinates used by the optional wiki layout."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from super_rag.ragi.contracts import GraphPosition
from super_rag.ragi.wiki_semantic_layout import (
    load_cached_semantic_positions,
    project_embedding_vectors,
    store_cached_semantic_positions,
)


def test_semantic_projection_keeps_similar_vectors_close_and_is_deterministic() -> None:
    vectors = {
        "near-a": np.asarray([1.0, 0.0, 0.0, 0.0]),
        "near-b": np.asarray([0.999, 0.001, 0.0, 0.0]),
        "far-c": np.asarray([0.0, 0.0, 1.0, 0.0]),
        "far-d": np.asarray([0.0, 0.0, 0.0, 1.0]),
    }

    first = project_embedding_vectors(vectors)
    second = project_embedding_vectors(vectors)

    assert first == second
    assert all(-1 <= point.x <= 1 and -1 <= point.y <= 1 for point in first.values())

    def distance(left: str, right: str) -> float:
        return math.hypot(
            first[left].x - first[right].x,
            first[left].y - first[right].y,
        )

    assert distance("near-a", "near-b") < distance("near-a", "far-c")
    assert distance("near-a", "near-b") < distance("near-a", "far-d")


def test_semantic_projection_handles_no_vectors_and_one_vector() -> None:
    assert project_embedding_vectors({}) == {}
    assert project_embedding_vectors({"only": np.asarray([0.0, 1.0])}) == {
        "only": GraphPosition(x=0.0, y=0.0)
    }


def test_semantic_position_cache_survives_restart_and_rejects_stale_or_corrupt_data(
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "presentation-cache"
    positions = {"source:one": GraphPosition(x=0.25, y=-0.5)}
    store_cached_semantic_positions(
        cache_root,
        wiki_generation_id="wiki-generation:one",
        input_digest="sha256:" + "1" * 64,
        positions=positions,
    )

    assert load_cached_semantic_positions(
        cache_root,
        wiki_generation_id="wiki-generation:one",
        input_digest="sha256:" + "1" * 64,
    ) == positions
    assert load_cached_semantic_positions(
        cache_root,
        wiki_generation_id="wiki-generation:one",
        input_digest="sha256:" + "2" * 64,
    ) is None

    cache_file = next((cache_root / "semantic-layout").glob("*.json"))
    cache_file.write_text("not valid json", encoding="utf-8")
    assert load_cached_semantic_positions(
        cache_root,
        wiki_generation_id="wiki-generation:one",
        input_digest="sha256:" + "1" * 64,
    ) is None
