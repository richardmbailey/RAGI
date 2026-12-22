"""Test helpers for making isolated copies of a synthetic generation."""
import json
import os
import shutil
from pathlib import Path

from super_rag.library.store import DocumentLibraryStore
from super_rag.retrieval.contracts import canonical_digest


def _source_inventory(root: Path) -> dict[str, object]:
    """Record stable path and stat metadata without following symbolic links."""

    entries: list[dict[str, object]] = []
    for directory, directory_names, file_names in os.walk(root, followlinks=False):
        directory_names.sort()
        file_names.sort()
        directory_path = Path(directory)
        for name in (*directory_names, *file_names):
            path = directory_path / name
            file_stat = path.lstat()
            entries.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "mode": file_stat.st_mode,
                    "size": file_stat.st_size,
                    "mtime_ns": file_stat.st_mtime_ns,
                    "ctime_ns": file_stat.st_ctime_ns,
                    "inode": file_stat.st_ino,
                }
            )
    return {"entry_count": len(entries), "digest": canonical_digest(entries)}


def _secure_directory(path: Path, *, root: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    current = path
    while current == root or root in current.parents:
        current.chmod(0o700)
        if current == root:
            break
        current = current.parent


def _copy_active_generation(source_root: Path, scratch_root: Path) -> dict[str, object]:
    if scratch_root.exists():
        raise ValueError("scratch root already exists; use a new empty path")
    source = DocumentLibraryStore(source_root)
    snapshot = source.active_snapshot()
    if snapshot is None:
        raise ValueError("citation profiling requires an active corpus")
    _secure_directory(scratch_root, root=scratch_root)
    snapshot_path = source.corpus_generations / (
        snapshot.generation.generation_id.replace(":", "-") + ".json"
    )
    targets = (
        (source.active_corpus_path, scratch_root / "corpus" / "ACTIVE.json"),
        (
            snapshot_path,
            scratch_root / "corpus" / "generations" / snapshot_path.name,
        ),
        *tuple(
            (
                source.root / relative_path,
                scratch_root / relative_path,
            )
            for reference in snapshot.paragraph_artifacts
            for relative_path in (
                reference.structure_relative_path,
                reference.bundle_relative_path,
            )
        ),
    )
    for origin, target in targets:
        _secure_directory(target.parent, root=scratch_root)
        shutil.copy2(origin, target)
        target.chmod(0o600)
    return {
        "generation_id": snapshot.generation.generation_id,
        "corpus_root_digest": snapshot.generation.corpus_root_digest,
        "corpus_manifest_digest": snapshot.generation.manifest_digest,
        "snapshot_digest": str(
            json.loads(source.active_corpus_path.read_bytes())["snapshot_digest"]
        ),
    }
