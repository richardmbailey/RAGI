"""A release contains only reviewed publication copies and local documentation."""

from __future__ import annotations

import hashlib
import re
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import get_args

import pytest

from scripts.check_release import ROOT, check, check_links, check_paper
from scripts.render_architecture import DIAGRAM, EDGE, NODE, render
from super_rag.version import RAGI_RELEASE_ID, RagiReleaseId


def test_reviewed_public_release() -> None:
    assert check(ROOT) > 0


def test_release_label_matches_package_api_and_guides() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    packages = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
    assert [p["version"] for p in packages if p["name"] == project["name"]] == [project["version"]]
    release = f"v{project['version']}"
    assert RAGI_RELEASE_ID == release
    assert get_args(RagiReleaseId) == (release,)
    assert f"RAGI {release} for macOS" in (ROOT / "README.md").read_text(encoding="utf-8")
    guide = (ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    assert guide.splitlines()[2].startswith(f"RAGI {release} · ")
    page = (ROOT / "docs/architecture.html").read_text(encoding="utf-8")
    assert f"<small>{release}</small>" in page and f" · {release}</title>" in page


def _sample(root: Path) -> tuple[Path, dict[str, str]]:
    name = "papers/science/a001-sample.pdf"
    pdf = root / "publications" / name
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(b"%PDF-1.4\n% test-fixture\n%%EOF")
    row = {
        "ID": "a001",
        "PDF": name,
        "Terms": "CC BY 4.0",
        "Licence": "https://creativecommons.org/licenses/by/4.0/",
        "SHA-256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
    }
    assert check_paper(root, row) == "publications/" + name
    return pdf, row


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Licence", "https://creativecommons.org/licenses/by-nc/4.0/"),
        ("Terms", "unknown"),
        ("PDF", "../local/other.pdf"),
        ("ID", "b001"),
        ("SHA-256", "0" * 64),
    ],
)
def test_reject_changed_paper_record(tmp_path: Path, field: str, value: str) -> None:
    _, row = _sample(tmp_path)
    with pytest.raises(ValueError):
        check_paper(tmp_path, {**row, field: value})


def test_reject_changed_pdf_and_link_to_same_bytes(tmp_path: Path) -> None:
    pdf, row = _sample(tmp_path)
    other = pdf.rename(tmp_path / "original.pdf")
    pdf.symlink_to(other)
    with pytest.raises(ValueError, match="regular file"):
        check_paper(tmp_path, row)
    pdf.unlink()
    pdf.write_bytes(other.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Changed PDF"):
        check_paper(tmp_path, row)


@pytest.mark.parametrize("link", ["other.md", "README.md#missing", "../outside", "file:///tmp"])
def test_documentation_cannot_rely_on_local_files(tmp_path: Path, link: str) -> None:
    (tmp_path / "README.md").write_text(f"# Guide\n\n[Example]({link})\n")
    with pytest.raises(ValueError):
        check_links(tmp_path, {"README.md"})


def test_every_stage_in_the_guide_has_the_same_name_and_a_labelled_route() -> None:
    text = (ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    match = re.findall(r"^## ([0-8]\. .+)$", text, re.MULTILINE)
    diagrams = re.findall(r"\x60{3}mermaid\n(.*?)\x60{3}", text, re.DOTALL)
    assert len(match) == len(diagrams) == 9
    for number, title in enumerate(match):
        assert title.startswith(f"{number}. ")
        assert f'<a id="s{number}"></a>' in text
        if number:
            assert f'S{number}["{title}"]' in diagrams[0]
            assert f'subgraph here["{title}"]' in diagrams[number]
            assert f"[{title}](#s{number})" in text
    for block in diagrams:
        assert "-->" in block
        for line in block.splitlines():
            if "-->" in line:
                assert re.fullmatch(r"\s*\w+ -->\|[^|]+\| \w+", line)
        for number, name in re.findall(r'S(\d)\["(.+?)"\]', block):
            assert name == match[int(number)]
    assert diagrams[0] in (ROOT / "docs/using-ragi.md").read_text(encoding="utf-8")


def test_browser_guide_is_self_contained_and_matches_the_markdown() -> None:
    md = (ROOT / "docs/architecture.md").read_bytes()
    digest = hashlib.sha256(md).hexdigest()
    web = (ROOT / "docs/architecture.html").read_text(encoding="utf-8")
    assert f'<meta name="source-sha256" content="{digest}">' in web
    anchors = re.findall(r' id="([^"]+)"', web)
    assert len(anchors) == len(set(anchors))
    for link in re.findall(r'(?:href|src)="([^"]+)"', web):
        assert link.startswith("#") and link[1:] in anchors
    for index, name in enumerate(re.findall(r"^## \d\. (.+)$", md.decode(), re.MULTILINE)):
        assert f'<section id="s{index}"><h2><span>{index}</span>{name}</h2>' in web
        assert f'href="#s{index}"' in web
    assert "How failures are handled" in web


def test_overview_explains_stops_in_a_caption() -> None:
    source = (ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    guide = (ROOT / "docs/using-ragi.md").read_text(encoding="utf-8")
    page = (ROOT / "docs/architecture.html").read_text(encoding="utf-8")
    _, chart, notes = DIAGRAM.split(source, maxsplit=1)
    assert set(dict(NODE.findall(chart))) == {"Q", "D", *(f"S{i}" for i in range(1, 9))}
    caption = notes.strip().split("\n", 1)[0]
    assert caption.startswith("_If RAGI cannot continue") and caption.endswith("_")
    assert f"{chart}\n```\n\n{caption}" in guide
    assert f'<figcaption><a href="#limits">{caption[1:-1]}</a></figcaption>' in page
    assert 'id="s0-X"' not in page


def test_readme_shows_the_same_answering_diagram_and_caption() -> None:
    from scripts.render_architecture import readme_diagram

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    html = (ROOT / "docs/architecture.html").read_text(encoding="utf-8")
    graphic = (ROOT / "docs/answering-process.svg").read_text(encoding="utf-8")
    assert "](docs/answering-process.svg)" in readme
    assert readme_diagram(html) == graphic
    svg = ET.fromstring(graphic)
    assert svg.get("viewBox") == "0 0 1128 946"
    assert {element.tag.rsplit("}", 1)[-1] for element in svg.iter()} <= {
        "svg", "title", "desc", "g", "rect", "circle", "path", "text", "defs", "marker", "style",
    }
    assert not any("href" in key for element in svg.iter() for key in element.attrib)
    assert len(svg.findall(".//*[@data-from]")) == 18
    assert len(svg.findall(".//*[@data-node]")) == 10
    caption = html.split('<figcaption><a href="#limits">')[1].split("</a>")[0]
    assert f"_{caption}_" in readme


def test_every_diagram_has_reachable_steps_and_matching_exits() -> None:
    source = (ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    overview, *stages = DIAGRAM.findall(source)
    names = dict(NODE.findall(overview))
    links = EDGE.findall(overview)
    # Detailed diagrams still identify every step where work can stop.
    names["H"] = "No answer is displayed"
    for i, chart in enumerate(stages, 1):
        nodes = dict(NODE.findall(chart))
        edges = EDGE.findall(chart)
        reachable = {"A0"}
        for _ in nodes:
            reachable.update(end for start, _, end in edges if start in reachable)
        assert reachable == set(nodes), i
        assert {start for start, _, _ in edges} <= set(nodes)
        assert {name: text for name, text in nodes.items() if name in names} == {
            name: names[name] for name in nodes if not name.startswith("A")
        }
        assert "H" in nodes
        exits = {(label, dest) for _, label, dest in edges if dest.startswith("S") or dest == "D"}
        expected = {(label, dest) for start, label, dest in links if start == f"S{i}"}
        if i == 8:
            expected.add(("New question", "S1"))
            assert ("D", "New question", "S1") in edges
        assert exits == expected, i


def test_offline_overview_and_explanations_follow_the_same_route() -> None:
    source = (ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    page = (ROOT / "docs/architecture.html").read_text(encoding="utf-8")
    assert render(source, page) == page, "Run scripts/render_architecture.py"
    chart = DIAGRAM.findall(source)[0]
    # The desktop drawing is hand-positioned. Check visible labels as well as links.
    svg = ET.fromstring(page[page.index("<svg ") : page.index("</svg>") + 6])
    boxes = svg.findall("a")
    names = dict(NODE.findall(chart))
    assert len(boxes) == len(names)
    assert {a.attrib["data-node"]: a.attrib["aria-label"] for a in boxes} == names
    for box in boxes:
        key = box.attrib["data-node"]
        text = " ".join(value.text or "" for value in box.findall("text"))
        if key.startswith("S"):
            assert box.attrib["href"] == "#s" + key[1:]
            assert text.startswith(names[key].replace(". ", " ", 1))
        else:
            assert text == names[key]
    actual = []
    for group in svg.findall("g"):
        path = group.find("path")
        label = group.find("text")
        assert path is not None and path.get("marker-end") and label is not None
        actual.append(
            (group.attrib["data-from"], "".join(label.itertext()), group.attrib["data-to"])
        )
    assert sorted(actual) == sorted(EDGE.findall(chart))
