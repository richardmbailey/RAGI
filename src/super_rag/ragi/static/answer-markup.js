function escapeAnswerMarkup(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function answerTableCells(line) {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return trimmed.split("|");
}

function isAnswerTableSeparator(line) {
  const cells = answerTableCells(line);
  return cells.length > 1 && cells.every(cell => /^:?-{3,}:?$/.test(cell.trim()));
}

function answerTableHtml(lines) {
  const header = answerTableCells(lines[0]);
  const body = lines.slice(2).map(line => answerTableCells(line));
  const head = `<thead><tr>${header.map(cell => `<th scope="col">${escapeAnswerMarkup(cell.trim())}</th>`).join("")}</tr></thead>`;
  const rows = body.map(cells => `<tr>${cells.map(cell => `<td>${escapeAnswerMarkup(cell.trim())}</td>`).join("")}</tr>`).join("");
  return `<div class="answer-table-wrap" role="region" aria-label="Answer comparison table" tabindex="0"><table class="answer-table">${head}<tbody>${rows}</tbody></table></div>`;
}

function answerHeading(line) {
  const match = line.match(/^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$/);
  if (!match) return null;
  return {
    level: Math.min(6, Math.max(4, match[1].length + 2)),
    text: match[2],
  };
}

export function answerMarkupHtml(value) {
  const lines = String(value || "").split(/\r?\n/);
  const rendered = [];
  let prose = [];
  const flushProse = () => {
    const text = prose.join("\n").trim();
    if (text) rendered.push(`<p>${escapeAnswerMarkup(text)}</p>`);
    prose = [];
  };
  for (let index = 0; index < lines.length;) {
    const heading = answerHeading(lines[index]);
    if (heading) {
      flushProse();
      rendered.push(`<h${heading.level} class="answer-section-heading">${escapeAnswerMarkup(heading.text)}</h${heading.level}>`);
      index += 1;
      continue;
    }
    if (
      index + 1 < lines.length
      && lines[index].includes("|")
      && isAnswerTableSeparator(lines[index + 1])
    ) {
      flushProse();
      const tableLines = [lines[index], lines[index + 1]];
      index += 2;
      while (index < lines.length && lines[index].includes("|") && lines[index].trim()) {
        tableLines.push(lines[index]);
        index += 1;
      }
      rendered.push(answerTableHtml(tableLines));
      continue;
    }
    prose.push(lines[index]);
    index += 1;
  }
  flushProse();
  return rendered.join("") || "<p></p>";
}
