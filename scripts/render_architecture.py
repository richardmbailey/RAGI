"""Update the offline guide and user guide from the numbered Markdown diagrams.

The HTML file owns its styles, hand-positioned overview and navigation behaviour.
The release tests check the overview's labels against the same Markdown routes.
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
DIAGRAM = re.compile(r"```mermaid\n(.*?)\n```", re.DOTALL)
OVERVIEW = re.compile(DIAGRAM.pattern + r"(?:\n\n_([^\n]+)_)?", re.DOTALL)
NODE = re.compile(r'^\s*(\w+)\(?\["(.*?)"\]\)?$', re.MULTILINE)
EDGE = re.compile(r"^\s*(\w+) -->\|([^|]+)\| (\w+)$", re.MULTILINE)


def inline(text: str) -> str:
    return re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escape(text))


def paragraphs(plain: str) -> str:
    return "\n".join(f"<p>{inline(p)}</p>" for p in plain.strip().split("\n\n"))


def routes(chart: str, stage: int) -> str:
    """List every decision and its labelled destinations, also for small screens."""
    names = dict(NODE.findall(chart))
    edges = EDGE.findall(chart)

    def location(node: str) -> str:
        if node.startswith("S"):
            return "#s" + node[1:]
        if node == "H":
            return "#limits"
        if not stage:
            return "#s8" if node == "D" else "#s1"
        return f"#s{stage}-{node}"

    def label(node: str) -> str:
        return chr(65 + int(node[1:]))

    rows = []
    for start in dict.fromkeys(src for src, _, _ in edges):
        title = escape(names[start])
        if stage and start.startswith("A"):
            title = f"<b>{label(start)}</b> {title}"
        elif not stage:
            title = f'<a href="{location(start)}">{title}</a>'
        links = []
        for src, condition, dest in edges:
            if src != start:
                continue
            text = escape(names[dest])
            if dest.startswith("A"):
                target = f'<a class="step" href="{location(dest)}" aria-label="{label(dest)}. {text}" title="{text}">{label(dest)}</a>'
            else:
                target = f'<a href="{location(dest)}">{text}</a>'
            links.append(f'<li>{escape(condition)} <span aria-hidden="true">→</span> {target}</li>')
        rows.append(
            f'<div id="s{stage}-{start}" class="junction"><div class="op">{title}</div>'
            f"<ul>{''.join(links)}</ul></div>"
        )
    return "\n".join(rows)


def details(notes: str) -> str:
    text, files = notes.split("\n\n**Code** · ")
    paths = re.findall(r"\]\(\.\./([^)]+)\)", files)
    before, instructions = text.rsplit("### Instructions and code\n", 1)
    return (
        explanations(before)
        + "<details><summary>Instructions and code</summary>"
        + paragraphs(instructions)
        + "<ul>"
        + "".join(f"<li><code>{escape(p)}</code></li>" for p in paths)
        + "</ul></details>"
    )


def explanations(notes: str) -> str:
    chunks = []
    for part in notes.strip().split("### "):
        if part:
            title, body = part.split("\n", 1)
            chunks.append(f"<h3>{escape(title)}</h3>\n{paragraphs(body)}")
    return "\n".join(chunks)


def readme_diagram(page: str) -> str:
    """Reuse the guide's drawing and print colours for a self-contained image."""
    drawing = page[page.index("<svg ") : page.index("</svg>") + len("</svg>")]
    svg = ET.fromstring(drawing)
    _, _, width, height = svg.attrib["viewBox"].split()
    svg.attrib.update(
        xmlns="http://www.w3.org/2000/svg",
        width=width,
        height=height,
        role="img",
    )
    svg.set("aria-label", "How RAGI answers a question")
    # Section links are local to the HTML guide. The README links the entire diagram.
    for node in svg.findall("a"):
        node.tag = "g"
        node.attrib.pop("href")
    palette = page.split("@media print{", 1)[1].split(":root{", 1)[1].split("}", 1)[0]
    rules = page[page.index(".node{") : page.index(".atlas a:focus")]
    style = ET.Element("style")
    style.text = (
        ":root{" + palette + "}\n"
        'text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif}\n'
        + rules.replace(";cursor:pointer", "")
    )
    svg.insert(0, style)
    svg.insert(1, ET.Element("rect", width="100%", height="100%", fill="white"))
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


def render(source: str, frame: str) -> str:
    """Keep this guide's small, fixed set of headings, paragraphs and flowcharts."""
    before, _, tail = frame.partition("<body>")
    svg = tail[tail.index("<svg ") : tail.index("</svg>") + len("</svg>")]
    title = escape(source.splitlines()[0][2:])
    release = escape(source.splitlines()[2].removeprefix("RAGI "))
    version, scope = release.split(" · ", 1)
    before = re.sub(r"<title>.*?</title>", f"<title>{title} · {version}</title>", before)
    digest = hashlib.sha256(source.encode()).hexdigest()
    before = re.sub(
        r'(<meta name="source-sha256" content=")[a-f0-9]{64}', rf"\g<1>{digest}", before
    )
    stages, last = source.split('<a id="limits"></a>')
    headings = re.findall(r"^## (\d)\. (.+)$", stages, re.MULTILINE)
    contents = []
    nav = []
    for number, block in enumerate(re.split(r'<a id="s\d"></a>', stages)[1:]):
        index, name = headings[number]
        name = escape(name)
        nav.append(f'<a href="#s{index}"><span>{index}</span>{name}</a>')
        if number == 0:
            intro, chart, caption, notes = OVERVIEW.split(block)
            if not caption:
                raise ValueError("The overview needs an italic caption below the diagram.")
        else:
            intro, chart, notes = DIAGRAM.split(block)
        intro = intro.strip().split("\n\n")
        contents.append(f'<section id="s{index}"><h2><span>{index}</span>{name}</h2>')
        contents.append(f'<p class="lead">{inline(intro[1])}</p>')
        decisions = routes(chart, number)
        if number == 0:
            contents.extend(
                [
                    f'<p class="summary">{inline(intro[2])}</p>',
                    '<div class="key"><span>Usual route</span><span>Evidence and guidance</span>'
                    "<span>Corrections</span><i>Select a stage for details</i></div>",
                    f'<figure><div class="map">{svg}<div class="mobileMap">{decisions}</div></div>',
                    f'<figcaption><a href="#limits">{inline(caption)}</a></figcaption></figure>',
                    f'<div class="intro">{explanations(notes)}</div>',
                ]
            )
        else:
            contents.append(
                f'<div class="split"><div class="trace" aria-label="Decisions in {name}">'
                f'{decisions}</div><div class="notes">{details(notes)}</div></div>'
            )
        contents.append('<a class="top" href="#s0">↑ Return to the overview</a></section>')
    title_limits, notes_limits = last.strip().split("\n\n", 1)
    limits = escape(title_limits.removeprefix("## "))
    contents.append(
        f'<section id="limits"><h2>{limits}</h2>{explanations(notes_limits)}'
        '<a class="top" href="#s0">↑ Return to the overview</a></section>'
    )
    nav.append(f'<a href="#limits"><span>+</span>{limits}</a>')
    links = "\n".join(nav)
    header = (
        f'<header><a href="#s0">RAGI</a><small>{version}</small><span>{scope}</span>'
        f'<details><summary>Sections</summary><nav aria-label="Sections">{links}</nav></details></header>'
        f'<div class="layout"><aside><p>Answering a question</p><nav aria-label="Stages">{links}</nav>'
        f"</aside><main><h1>{title}</h1>"
    )
    return (
        before
        + "<body>\n"
        + header
        + "\n"
        + "\n".join(contents)
        + "\n</main></div>\n"
        + tail[tail.index("<script>") :]
    )


if __name__ == "__main__":
    markdown = (DOCS / "architecture.md").read_text(encoding="utf-8")
    page = DOCS / "architecture.html"
    guide = DOCS / "using-ragi.md"
    match = OVERVIEW.search(markdown)
    if match is None:
        raise ValueError("Missing overview diagram.")
    overview = match.group(0)
    html = render(markdown, page.read_text(encoding="utf-8"))
    updated = OVERVIEW.sub(lambda _: overview, guide.read_text(encoding="utf-8"), count=1)
    (DOCS / "answering-process.svg").write_text(readme_diagram(html), encoding="utf-8")
    page.write_text(html, encoding="utf-8")
    guide.write_text(updated, encoding="utf-8")
