"""A prepared example library must never replace work or accept an altered source."""

import hashlib
import io
import json
import lzma
import shutil
import stat
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import pytest

from scripts import install_examples as installer
from scripts.check_release import EXAMPLES, ROOT, example_topics


@pytest.mark.parametrize("name", ["../private", "/absolute", "a/../b", "a//b", r"a\b", "a\x00b"])
def test_reject_noncanonical_archive_names(name: str) -> None:
    with pytest.raises(ValueError):
        installer._relative(name)


def test_reject_duplicate_inventory_fields_and_links() -> None:
    with pytest.raises(ValueError, match="repeats"):
        json.loads('{"source":"one","source":"two"}', object_pairs_hook=installer._unique_fields)
    raw = io.BytesIO()
    with ZipFile(raw, "w") as archive:
        info = ZipInfo("release.json")
        info.external_attr = (stat.S_IFLNK | 0o644) << 16
        archive.writestr(info, "outside")
    with ZipFile(raw) as archive, pytest.raises(ValueError, match="link"):
        installer._release_projects(archive, {})


@pytest.mark.parametrize("linked", [False, True])
def test_refuse_to_change_an_existing_folder(tmp_path: Path, linked: bool) -> None:
    work = tmp_path.resolve() / "work"
    work.mkdir()
    (work / "notes").write_text("user data")
    destination = work
    if linked:
        destination = work.parent / "alias"
        destination.symlink_to(work, target_is_directory=True)
    with pytest.raises(FileExistsError):
        installer.install(ROOT, destination)
    assert [file.name for file in work.iterdir()] == ["notes"]
    assert (work / "notes").read_text() == "user data"


@pytest.mark.parametrize("problem", ["archive", "pdf", "pdf_link", "missing"])
def test_damaged_examples_leave_no_partly_installed_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str,
) -> None:
    app = tmp_path.resolve() / "application"
    destination = app.parent / "sample library"
    # The smallest authentic Topic exercises the same inventory and extraction paths.
    item = min(example_topics(ROOT), key=lambda row: row["archive_size"])
    monkeypatch.setattr(installer, "example_topics", lambda root: [item])
    (app / "examples").mkdir(parents=True)
    for part in item["parts"]:
        archive = Path("examples") / part["file"]
        shutil.copyfile(ROOT / archive, app / archive)
    for relative in item["originals"]:
        name = Path("publications") / relative
        path = app / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if problem == "missing":
            continue
        if problem == "pdf_link":
            path.symlink_to(ROOT / name)
        else:
            shutil.copyfile(ROOT / name, path)
    if problem in {"archive", "pdf"}:
        target = app / archive if problem == "archive" else path
        with target.open("r+b") as stream:
            first = stream.read(1)[0]
            stream.seek(0)
            stream.write(bytes([first ^ 1]))
    with pytest.raises(ValueError, match=r"changed archive|SHA-256|regular file"):
        installer.install(app, destination)
    assert not destination.exists()
    assert not list(destination.parent.glob(".sample library-install-*"))


@pytest.mark.parametrize("issue", [None, "incomplete", "changed", "extra", "oversize", "short"])
def test_unpack_exactly_one_verified_stream(tmp_path: Path, issue: str | None) -> None:
    root = tmp_path.resolve()
    (root / "examples").mkdir()
    raw = b"verified text" * 200_000
    data = lzma.compress(raw)
    if issue == "incomplete":
        data = data[:-1]
    if issue == "extra":
        data += lzma.compress(b"surprise")
    parts = []
    for index, block in enumerate((data[:4], data[4:80], data[80:])):
        name = f"one.zip.xz.{index + 1:03d}"
        (root / "examples" / name).write_bytes(block)
        parts.append(dict(file=name, size=len(block), sha256=hashlib.sha256(block).hexdigest()))
    if issue == "changed":
        parts[1]["sha256"] = "0" * 64
    expected = len(raw) + {"oversize": -1, "short": 1}.get(issue, 0)
    item = dict(parts=parts, title="One", archive_size=expected)
    output = io.BytesIO()
    if issue is None:
        installer._unpack_archive(root, item, output)
        assert output.getvalue() == raw
    else:
        with pytest.raises(ValueError, match="archive"):
            installer._unpack_archive(root, item, output)
        assert output.tell() <= expected


def test_every_public_paper_is_prepared_once() -> None:
    topics = example_topics(ROOT)
    assert len(topics) == 11
    assert sum(len(item["papers"]) for item in topics) == 91
    assert len({key for item in topics for key in item["originals"].values()}) == 91
    assert len({item["manifest_digest"] for item in topics}) == 11
    assert all(item["characters"] > 180_000 for item in topics)
    assert all("example_papers" not in item and item["question"].strip() for item in topics)
    assert any(len(item["parts"]) > 1 for item in topics)


def test_reject_a_different_example_catalogue(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    (root / EXAMPLES).parent.mkdir(parents=True)
    (root / EXAMPLES).write_text("[]")
    with pytest.raises(ValueError, match="Changed example catalogue"):
        example_topics(root)



def test_interrupt_cannot_publish_a_partial_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    destination = tmp_path.resolve() / "examples"

    def interrupt(root: Path, payload: Path, item: dict) -> None:
        payload.mkdir(parents=True, exist_ok=True)
        (payload / "partial").write_bytes(b"staged")
        assert not destination.exists()
        raise KeyboardInterrupt

    monkeypatch.setattr(installer, "example_topics", lambda root: [{"title": "Test Topic"}])
    monkeypatch.setattr(installer, "_install_topic", interrupt)
    with pytest.raises(KeyboardInterrupt):
        installer.install(ROOT, destination)
    assert not destination.exists()
    assert not list(destination.parent.glob(".examples-install-*"))
