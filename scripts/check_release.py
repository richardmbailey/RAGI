"""Check a checkout or unpacked source release without opening a RAGI library."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = "publications/credits.csv"
CATALOGUE_DIGEST = "55d7000c9a4144dd73999a2e994ad59ebad2c10bd57b0915ed7e73b039151dd1"
EXAMPLES = "examples/topics.json"
EXAMPLES_DIGEST = "d328b0834fc9473bf0caa3616479a58100c3a920dcd1d871f42443bbebf54080"
LICENCES = {
    "CC BY 3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC BY 3.0 IGO": "https://creativecommons.org/licenses/by/3.0/igo/",
    "CC BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
}
ROOT_FILES = {
    ".gitattributes", ".gitignore", "LICENSE", "NOTICE", "README.md", "CONTRIBUTING.md",
    "SECURITY.md", "next_issues_to_resolve.md", "pyproject.toml", "uv.lock", "run.sh",
    "setup.sh", "Start-RAGI.command",
}
FIXTURES = {
    "tests/fixtures/ragi/alpha-metric.pdf",
    "tests/fixtures/document_reconstruction/v1/sources/active-content.pdf",
    "tests/fixtures/document_reconstruction/v1/sources/born-digital-simple.pdf",
    *("src/super_rag/ingestion/runtime_manifests/pdf_checks/" + name + ".pdf"
      for name in ("born-digital-simple", "scan-image-only", "rotated-table-formula", "encrypted")),
}
EXTRA_FILES = {
    ".github/workflows/checks.yml", "docs/installation.md", "docs/using-ragi.md",
    "docs/architecture.md", "docs/architecture.html", "docs/answering-process.svg",
    "scripts/check_release.py", "scripts/install_examples.py", "scripts/render_architecture.py", "publications/README.md", EXAMPLES,
    "examples/README.md", "docs/prepared-topics.png",
    "src/super_rag/ragi/static/vendor/CYTOSCAPE-LICENSE.txt",
    "tests/fixtures/document_reconstruction/v1/LICENSE.txt", CATALOGUE,
}
IGNORED = {".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".DS_Store"}


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files(root: Path) -> set[str]:
    if (root / ".git").exists():
        listing = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=root)
        paths = set()
        for line in listing.rstrip(b"\0").split(b"\0"):
            mode, name = line.split(b"\t", 1)
            require(mode.startswith((b"100644 ", b"100755 ")), "Unexpected Git entry type")
            paths.add(name.decode())
        return paths

    def walk(folder: Path) -> set[str]:
        found = set()
        for path in folder.iterdir():
            require(not path.is_symlink(), f"Unexpected symbolic link in {folder.name}")
            if path.name in IGNORED:
                continue
            if path.is_dir():
                found.update(walk(path))
            else:
                found.add(path.relative_to(root).as_posix())
        return found

    return walk(root)


def regular_file(root: Path, name: str) -> Path:
    path = root / name
    require(
        not Path(name).is_absolute() and ".." not in Path(name).parts
        and path.resolve() == path and path.is_file(),
        f"Expected a regular file inside the release at {name}",
    )
    return path


def check_paper(root: Path, row: dict[str, str]) -> str:
    label = row["ID"]
    name = row["PDF"]
    require(re.fullmatch(r"papers/[a-z-]+/[a-z]\d{3}-[a-z0-9-]+\.pdf", name)
            and Path(name).name.startswith(label + "-"), f"Unexpected PDF path for {label}")
    require(LICENCES.get(row["Terms"]) == row["Licence"], f"Check distribution terms for {label}")
    relative = "publications/" + name
    pdf = regular_file(root, relative)
    with pdf.open("rb") as stream:
        require(stream.read(5) == b"%PDF-", f"Invalid PDF header for {label}")
    require(digest(pdf) == row["SHA-256"], f"Changed PDF for {label}")
    return relative


def check_catalogue(root: Path, names: set[str]) -> None:
    catalogue = regular_file(root, CATALOGUE)
    require(digest(catalogue) == CATALOGUE_DIGEST, "Review catalogue changes and update its digest")
    with catalogue.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len({row["ID"] for row in rows}) == 141, "Unexpected topic entries")
    require(len({row["SHA-256"] for row in rows}) == 140, "Unexpected publication count")
    topics = {row["Topic"] for row in rows}
    require(len(topics) == 11, "Unexpected subject count")
    included: set[str] = set()
    subjects: Counter[str] = Counter()
    included_hashes = set()
    guide = (root / "publications/README.md").read_text(encoding="utf-8")
    for row in rows:
        label = row["ID"]
        require(re.fullmatch(r"[a-z]\d{3}", label), "Unexpected catalogue identifier")
        require(re.fullmatch("[0-9a-f]{64}", row["SHA-256"]), f"Invalid digest for {label}")
        require(all(row[key].strip() for key in (
            "Title", "Topic", "Authors or organisation", "Year", "Conditions and credits", "Terms",
        )), f"Incomplete attribution for {label}")
        for field in ("Licence", "Rights evidence", "Original source"):
            url = urlsplit(row[field])
            require(url.scheme == "https" and url.hostname and url.username is None,
                    f"Check {field} for {label}")
        require(guide.count(f"| {label} |") == 1, f"Check catalogue listing for {label}")
        if row["PDF"]:
            included.add(check_paper(root, row))
            included_hashes.add(row["SHA-256"])
            subjects[row["Topic"]] += 1
    require(set(subjects) == topics, "A subject has no example")
    require(len(included) == len(included_hashes) == 91, "Unexpected number of local PDFs")
    require({p for p in names if p.lower().endswith(".pdf")} == included | FIXTURES,
            "Missing or unlisted PDF")
    for folder in ("src/super_rag/ingestion/runtime_manifests/pdf_checks", "tests/fixtures",
                   "publications"):
        for pdf in (root / folder).rglob("*"):
            if pdf.suffix.lower() == ".pdf":
                require(pdf.relative_to(root).as_posix() in names, "Unlisted PDF in release folders")


def example_topics(root: Path) -> list[dict]:
    """Bind each prepared Topic to the reviewed editions before installing any data."""
    raw = regular_file(root, EXAMPLES).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == EXAMPLES_DIGEST, "Changed example catalogue")
    topics = json.loads(raw)
    require(isinstance(topics, list) and all(
        isinstance(item, dict) and set(item) == {
            "title", "project_id", "version_id", "manifest_digest", "papers",
            "parts", "archive_size", "question", "passages", "characters",
        } for item in topics
    ), "Invalid example catalogue format")
    require(len(topics) == len({item["title"] for item in topics}) == 11, "Check example titles")
    for key in ("project_id", "version_id"):
        require(len({item[key] for item in topics}) == len(topics), f"Repeated Topic {key}")
    credits = regular_file(root, CATALOGUE)
    require(digest(credits) == CATALOGUE_DIGEST, "Changed publication credits")
    with credits.open(encoding="utf-8", newline="") as stream:
        papers = {row["ID"]: row for row in csv.DictReader(stream) if row["PDF"]}
    chosen = [code for item in topics for code in item["papers"]]
    require(len(chosen) == len(set(chosen)) == 91 and set(chosen) == papers.keys(),
            "Each public paper must appear in exactly one prepared Topic")
    seen = set()
    for item in topics:
        require({papers[code]["Topic"] for code in item["papers"]} == {item["title"]},
                "Prepared Topic differs from the publication catalogue")
        require(item["parts"] and 0 < item["archive_size"] < 2**31, "Invalid Topic archive size")
        folder = Path(papers[item["papers"][0]]["PDF"]).parent.name
        for number, part in enumerate(item["parts"], 1):
            name = part["file"]
            require(name not in seen and name == f"{folder}.zip.xz.{number:03d}",
                    "Unexpected or missing archive part")
            require(0 < part["size"] <= 48 * 1024 * 1024 and re.fullmatch("[0-9a-f]{64}", part["sha256"]),
                    "Check archive part identity")
            seen.add(name)
        require(item["question"].strip() and item["passages"] > 0 and item["characters"] > 0
                and re.fullmatch("sha256:[0-9a-f]{64}", item["manifest_digest"]),
                "Missing question, extracted text or Topic identity")
        item["originals"] = {papers[code]["PDF"]: papers[code]["SHA-256"] for code in item["papers"]}
    return topics


def check_examples(root: Path) -> set[str]:
    names = set()
    guide = regular_file(root, "examples/README.md").read_text(encoding="utf-8")
    for item in example_topics(root):
        heading = f"## {item['title']}\n"
        require(guide.count(heading) == 1, "Missing or repeated example heading")
        section = guide.split(heading)[1].split("\n## ")[0]
        require(item["question"] in section and all(
            f"](../publications/{source})" in section for source in item["originals"]
        ), f"Check the question and papers for {item['title']}")
        for part in item["parts"]:
            name = "examples/" + part["file"]
            path = regular_file(root, name)
            require(path.stat().st_size == part["size"] and digest(path) == part["sha256"],
                    f"Changed data for {item['title']}")
            names.add(name)
    return names


def check_links(root: Path, names: set[str]) -> None:
    for name in sorted(p for p in names if p.endswith(".md")):
        page = regular_file(root, name)
        text = page.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)\s]+)\)", text):
            url = urlsplit(link)
            if url.scheme:
                require(url.scheme == "https" or url.hostname == "127.0.0.1",
                        f"Unexpected link in {name}")
                continue
            require(not url.netloc and not url.path.startswith("/"), f"External path in {name}")
            path = (page.parent / unquote(url.path)).resolve() if url.path else page
            require(path.is_relative_to(root), f"Link outside the release in {name}")
            relative = path.relative_to(root).as_posix()
            require(relative in names or any(item.startswith(relative + "/") for item in names),
                    f"Broken link in {name} to {link}")
            if url.fragment and path.suffix == ".md":
                linked = path.read_text(encoding="utf-8")
                anchors = set(re.findall(r'<a id="([^"]+)"', linked))
                for header in re.findall(r"(?m)^#+ (.+)$", linked):
                    anchors.add(re.sub(r"[^\w -]", "", header.lower()).replace(" ", "-"))
                require(url.fragment in anchors, f"Unknown heading in {name} for {link}")


def check(root: Path) -> int:
    names = files(root)
    required = ROOT_FILES | EXTRA_FILES | FIXTURES | check_examples(root)
    require(not required - names, f"Missing files {sorted(required - names)}")
    for name in sorted(names):
        path = regular_file(root, name)
        require(path.stat().st_size < 100 * 1024 * 1024, f"Oversized file {name}")
        if name in required or (name.startswith("publications/papers/") and name.endswith(".pdf")):
            continue
        require(
            (name.startswith("src/super_rag/") and path.suffix in {".js", ".css", ".html", ".py"})
            or (name.startswith("tests/") and path.suffix == ".py")
            or (name.startswith("src/super_rag/ingestion/runtime_manifests/") and path.suffix == ".json")
            or (name.startswith("tests/fixtures/") and path.suffix in {".md", ".json"}),
            f"Review unexpected file {name}",
        )
    with (root / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    require(f'RAGI_RELEASE_ID="v{version}"' in (root / "run.sh").read_text(),
            "Launcher and package versions differ")
    check_catalogue(root, names)
    check_links(root, names)
    return len(names)


if __name__ == "__main__":
    try:
        count = check(ROOT)
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Release check failed. {error}")
    print(f"Checked {count} files, 140 catalogued editions, 91 public PDFs and 11 prepared Topics.")
