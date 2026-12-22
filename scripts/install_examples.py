"""Verify and install the prepared Topics in an independent library on first launch."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import lzma
import os
import re
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, TemporaryFile
from typing import BinaryIO
from zipfile import BadZipFile, ZipFile, ZipInfo

from pydantic import BaseModel, ConfigDict, Field

from super_rag.library.application_profiles import (
    RAGI_V042_APPLICATION_PROFILE_ID,
    application_runtime_profile_by_id,
)
from super_rag.library.provider import (
    RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE,
    library_retrieval_profile_by_id,
)
from super_rag.library.store import DocumentLibraryStore
from super_rag.locking import operating_system_advisory_lock
from super_rag.ragi.contracts import SavedProjectVersion
from super_rag.ragi.database import RagiDatabase
from super_rag.ragi.knowledge_body import (
    NO_TOPIC_WORKSPACE_ID,
    KnowledgeBodyStore,
    _safe_name,
    _sync_directory,
    _sync_tree,
    build_active_body_closure,
    make_active_pointer,
    new_body_instance_id,
)
from super_rag.ragi.saved_project_search import (
    _hybrid_index_directory,
    _saved_index_path,
    _SavedFiles,
    _verified_index_file,
    saved_project_index_missing,
)

if __package__:
    from .check_release import EXAMPLES_DIGEST, example_topics, regular_file
else:
    from check_release import EXAMPLES_DIGEST, example_topics, regular_file

TOPIC_SCHEMA = "ragi-example-topic.v1"
LIBRARY_SCHEMA = "ragi-examples.v1"
RECEIPT = "state/ragi-examples.json"
# The largest prepared Topic lists more than 56,000 verified files.
MAX_RELEASE_INVENTORY_BYTES = 32 * 1024 * 1024


class _TopicFile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    mode: int = Field(ge=0, le=0o777)
    size: int = Field(ge=0)
    source: str | None = None


class _Release(BaseModel):
    schema_id: str = Field(alias="schema")
    topics: list[SavedProjectVersion] = Field(min_length=1, max_length=1)
    files: dict[str, _TopicFile] = Field(min_length=1)


def _release_projects(archive: ZipFile, item: dict) -> _Release:
    members = archive.infolist()
    names = {member.filename for member in members}
    if len(names) != len(members):
        raise ValueError("Topic archive has a repeated member")
    if any(not _is_regular(member) for member in members):
        raise ValueError("Topic archive contains a link, directory entry or special file")
    if "release.json" not in names:
        raise ValueError("missing Topic inventory")
    metadata = archive.getinfo("release.json")
    if metadata.file_size > MAX_RELEASE_INVENTORY_BYTES:
        raise ValueError("Topic inventory exceeds its size limit")
    payload = json.loads(archive.read(metadata), object_pairs_hook=_unique_fields)
    if not isinstance(payload, dict) or payload.get("schema") != TOPIC_SCHEMA:
        raise ValueError("unsupported Topic format")
    release = _Release.model_validate(payload)
    project, = release.topics
    if (project.title, project.project_id, project.version_id) != (
        item["title"], item["project_id"], item["version_id"],
    ) or project.manifest_digest != item["manifest_digest"]:
        raise ValueError("Topic identity differs from its catalogue")
    roster = {(_safe_name(project.project_id), _safe_name(project.version_id))}
    originals: dict[str, str] = {}
    expected_names = {"release.json"}
    for location, entry in release.files.items():
        path = _relative(location)
        match path.parts:
            case ("packages", body, version, "MANIFEST.json") if (body, version) in roster:
                pass
            case ("packages", body, version, "body", _, *_) if (body, version) in roster:
                pass
            case ("search-indexes", key, _, *_) if re.fullmatch(r"[0-9a-f]{64}", key):
                pass
            case _:
                raise ValueError(f"file is outside the package or index roster: {location}")
        is_original = (
            path.parts[0] == "packages" and len(path.parts) == 9
            and path.parts[3:7] == ("body", "filestore", "originals", "accepted")
            and path.suffix.lower() == ".pdf"
        )
        if entry.source is not None:
            if not is_original or entry.source in originals:
                raise ValueError("unexpected or duplicate publication")
            originals[entry.source] = entry.sha256
        else:
            if is_original or path.suffix.lower() == ".pdf":
                raise ValueError("each example PDF must come from the publication collection")
            expected_names.add("files/" + location)
    if names != expected_names or originals != item["originals"]:
        raise ValueError("Topic files or publications differ from their inventory")
    return release


def _unique_fields(fields: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(fields)
    if len(fields) != len(result):
        raise ValueError("Topic metadata repeats a field")
    return result


def _is_regular(member: ZipInfo) -> bool:
    return not member.is_dir() and stat.S_IFMT(member.external_attr >> 16) in {0, stat.S_IFREG}


def _relative(name: str) -> PurePosixPath:
    relative = PurePosixPath(name)
    if (
        not relative.parts or relative.is_absolute() or relative.as_posix() != name
        or ".." in relative.parts or "\\" in name or "\x00" in name
    ):
        raise ValueError(f"unsafe Topic path: {name!r}")
    return relative


def _extract(archive: ZipFile, payload: Path, release: _Release, root: Path) -> None:
    prepared_parents: set[Path] = set()
    for relative, expected in sorted(release.files.items()):
        if expected.mode & 0o133:
            raise ValueError(f"unsafe file mode in Topic: {relative}")
        target = payload / relative
        if target.parent not in prepared_parents:
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            prepared_parents.add(target.parent)
        if expected.source is None:
            member = archive.getinfo("files/" + relative)
            if member.file_size != expected.size:
                raise ValueError(f"unexpected file size in Topic: {relative}")
            stream = archive.open(member)
        else:
            original = regular_file(root, "publications/" + expected.source)
            if original.stat().st_size != expected.size:
                raise ValueError(f"changed publication: {original.name}")
            stream = original.open("rb")
        digest = hashlib.sha256()
        with stream as source, target.open("xb") as output:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
                output.write(block)
            if digest.hexdigest() != expected.sha256 or output.tell() != expected.size:
                raise ValueError(f"file does not match its SHA-256: {expected.source or relative}")
            os.fchmod(output.fileno(), expected.mode)
            output.flush()
            os.fsync(output.fileno())


def _unpack_archive(root: Path, item: dict, output: BinaryIO) -> None:
    """Check each part before decoding it. Bound the one XZ stream to the pinned ZIP size."""
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=128 * 1024**2)
    remaining = item["archive_size"]
    for part in item["parts"]:
        path = regular_file(root, "examples/" + part["file"])
        with path.open("rb") as source:
            data = source.read(part["size"] + 1)
        if len(data) != part["size"] or hashlib.sha256(data).hexdigest() != part["sha256"]:
            raise ValueError(f"changed archive for {item['title']}")
        if decoder.eof:
            raise ValueError("unexpected data after Topic archive")
        while True:
            block = decoder.decompress(data, max_length=min(1024**2, remaining + 1))
            data = b""
            if len(block) > remaining or decoder.unused_data:
                raise ValueError("Topic archive exceeds its declared size")
            output.write(block)
            remaining -= len(block)
            if decoder.eof or decoder.needs_input:
                break
    if not decoder.eof or remaining:
        raise ValueError("incomplete Topic archive")


def _install_topic(root: Path, payload: Path, item: dict) -> SavedProjectVersion:
    with TemporaryFile(dir=payload.parent) as source:
        _unpack_archive(root, item, source)
        source.seek(0)
        with ZipFile(source) as archive:
            release = _release_projects(archive, item)
            _extract(archive, payload, release, root)
    return release.topics[0]


def _verify_packages(store: KnowledgeBodyStore, topics: list[SavedProjectVersion]) -> None:
    packages = store.discover_package_manifests()
    if len(packages) != len(topics):
        raise ValueError("installed package count differs from the Topic catalogue")
    for index, topic in enumerate(topics, start=1):
        print(f"Checking papers and Wiki {index} of {len(topics)}. {topic.title}", flush=True)
        _, manifest = store.verify_saved_package(topic.project_id, topic.version_id)
        if (
            manifest.display_name != topic.title
            or manifest.digest != topic.manifest_digest
            or manifest.corpus_generation_id != topic.corpus_generation_id
            or manifest.document_count < 1
            or not manifest.wiki_entry_count
            or manifest.storage_parent_version_id or manifest.parent_manifest_digest
        ):
            raise ValueError(f"{topic.title}: saved package differs from the Topic catalogue")


def _files_in(directory: Path) -> set[str]:
    return {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file()
    }


def _restamp_hybrid(destination: Path, *, require_references: bool) -> Path:
    pointer = destination / "CURRENT"
    if pointer.stat().st_size > 100:
        raise ValueError("saved search index pointer exceeds its size limit")
    revision = pointer.read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{32}", revision):
        raise ValueError("saved search index pointer is invalid")
    active = destination / revision
    receipt = active / "READY.json"
    if receipt.stat().st_size > 256 * 1024:
        raise ValueError("saved search index receipt exceeds its size limit")
    record = json.loads(receipt.read_bytes(), object_pairs_hook=_unique_fields)
    expected = record.get("files")
    if record.get("subject") != destination.name or not isinstance(expected, dict) or not expected:
        raise ValueError("saved search readiness receipt differs from its search profile")
    named = {"CURRENT", f"{revision}/READY.json", *(f"{revision}/{path}" for path in expected)}
    extra_or_missing = _files_in(destination) ^ named
    if extra_or_missing:
        raise ValueError(
            "saved search files differ from the active readiness receipt: "
            + ", ".join(sorted(extra_or_missing)[:5])
        )
    for relative, old in expected.items():
        path = active / _relative(relative)
        observed = _SavedFiles._identity(path)
        if (
            not isinstance(old, list) or len(old) != len(observed)
            or old[2:4] != list(observed[2:4])
        ):
            raise ValueError("saved search file mode or size differs from the readiness receipt")
        expected[relative] = list(observed)
    with receipt.open("w", encoding="utf-8") as output:
        json.dump(record, output, sort_keys=True)
        output.flush()
        os.fsync(output.fileno())
    return _hybrid_index_directory(destination, require_references=require_references)


def _verify_indexes(store: KnowledgeBodyStore, topics: list[SavedProjectVersion]) -> None:
    application = application_runtime_profile_by_id(RAGI_V042_APPLICATION_PROFILE_ID)
    hybrid = library_retrieval_profile_by_id(application.retrieval_profile_id)
    lexical = RAGI_PARAGRAPH_REQUIREMENT_WAVE_PROFILE
    expected = {
        _saved_index_path(store, topic, profile)
        for topic in topics
        for profile in (hybrid, lexical)
    }
    if set((store.saved_body_root / "search-indexes").iterdir()) != expected:
        raise ValueError("collection contains unexpected or missing search profiles")
    for topic in topics:
        lexical_path = _saved_index_path(store, topic, lexical)
        lexical_file, _ = _verified_index_file(lexical_path, lambda: None)
        if _files_in(lexical_path) != {"manifest.json", lexical_file.name}:
            raise ValueError(f"{topic.title}: unexpected baseline lexical index members")
        hybrid_path = _restamp_hybrid(
            _saved_index_path(store, topic, hybrid),
            require_references=hybrid.reference_traversal_policy is not None,
        )
        _verified_index_file(hybrid_path, lambda: None)
        if any(saved_project_index_missing(store, topic, profile) for profile in (hybrid, lexical)):
            raise ValueError(f"{topic.title}: installed search artifacts are unavailable")


def _initialize_workspace(store: KnowledgeBodyStore, created_at: str) -> None:
    documents = DocumentLibraryStore(store.active_body_root)
    documents.initialize()
    closure = build_active_body_closure(store.active_body_root, document_store=documents)
    store.bootstrap_active_pointer(make_active_pointer(
        body_id=NO_TOPIC_WORKSPACE_ID,
        working_instance_id=new_body_instance_id(),
        active_epoch=1,
        mutation_sequence=0,
        component_roots=closure.component_roots,
        body_root_digest=closure.root_digest,
        activated_at=created_at,
    ))


def _rename_exclusive(source: Path, destination: Path) -> None:
    """Publish the complete directory in one operation without replacing any path."""
    library = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename = library.renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        result = rename(os.fsencode(source), os.fsencode(destination), 0x00000004)
    elif sys.platform == "linux":
        rename = library.renameat2
        rename.argtypes = [
            ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint,
        ]
        result = rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1)
    else:
        raise RuntimeError("atomic installation requires macOS or Linux")
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), destination)


def install(root: Path, destination: Path) -> dict[str, object]:
    root = root.resolve(strict=True)
    destination = destination.expanduser().absolute()
    if (
        destination.parent.resolve(strict=True) != destination.parent
        or destination == destination.parent or destination.is_relative_to(root)
    ):
        raise ValueError("choose a separate library under an existing, real parent directory")
    lock = destination.parent / f".{destination.name}.install.lock"
    with operating_system_advisory_lock(
        lock, shared=False, blocking=False, busy_message="example installation is already running",
    ):
        if destination.exists() or destination.is_symlink():
            receipt = destination / RECEIPT
            if (
                not destination.is_symlink() and receipt.is_file()
                and receipt.resolve(strict=True) == receipt and receipt.stat().st_size <= 4096
            ):
                installed = json.loads(receipt.read_bytes(), object_pairs_hook=_unique_fields)
                if (
                    isinstance(installed, dict) and installed.get("schema") == LIBRARY_SCHEMA
                    and installed.get("catalogue_sha256") == EXAMPLES_DIGEST
                ):
                    return {"state": "already_installed"}
            raise FileExistsError(
                f"RAGI will not replace the existing folder at {destination}. "
                "Use a new application folder or pass --root to open a known library."
            )
        roster = example_topics(root)
        with TemporaryDirectory(prefix=f".{destination.name}-install-", dir=destination.parent) as work:
            stage = Path(work) / "library"
            store = KnowledgeBodyStore(stage)
            clock = datetime.now(UTC).isoformat().replace("+00:00", "Z")
            _initialize_workspace(store, clock)
            topics = []
            for index, item in enumerate(roster, start=1):
                print(f"Installing Topic {index} of {len(roster)}. {item['title']}", flush=True)
                topics.append(_install_topic(root, store.saved_body_root, item))
            _verify_packages(store, topics)
            print("Checking the prepared search indexes.", flush=True)
            _verify_indexes(store, topics)
            database = RagiDatabase(stage)
            database.initialize()
            database.rebuild_knowledge_body_package_projections(store, projected_at=clock)
            ids = tuple(topic.project_id for topic in topics)
            if database.latest_saved_projects(ids) != tuple(topics):
                raise RuntimeError("the saved Topic registry differs from the example collection")
            receipt_data = {
                "schema": LIBRARY_SCHEMA,
                "catalogue_sha256": EXAMPLES_DIGEST,
                "topic_count": len(topics),
                "installed_at": clock,
            }
            with (stage / RECEIPT).open("x", encoding="utf-8") as receipt_output:
                json.dump(receipt_data, receipt_output, sort_keys=True)
                receipt_output.flush()
                os.fsync(receipt_output.fileno())
            _sync_tree(stage)
            _rename_exclusive(stage, destination)
            _sync_directory(destination.parent)
    return {**receipt_data, "state": "installed"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("application", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        result = install(args.application, args.destination)
    except (BadZipFile, KeyError, OSError, RuntimeError, ValueError, lzma.LZMAError) as error:
        sys.exit(f"RAGI could not open the example library. {error}")
    if result["state"] == "installed":
        print(f"Installed {result['topic_count']} example Topics.")
    else:
        print("Opening the existing example library.")


if __name__ == "__main__":
    main()
