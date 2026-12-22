import { apiRequest } from "/static/security.js?v=0.1.3";
import { graphStyles, overviewPositions, stableNodeShade } from "/static/wiki-graph-layout.js?v=0.1.0";

const panel = document.querySelector("#selected-wiki");
const status = document.querySelector("#selected-wiki-status");
const layout = document.querySelector("#selected-wiki-layout");
const canvas = document.querySelector("#selected-wiki-graph");
const layoutOptions = layout.querySelector(".wiki-layout-options");
const semanticStatus = document.querySelector("#selected-wiki-semantic-status");
const summary = document.querySelector("#selected-wiki-summary");
const details = document.querySelector("#selected-wiki-details");
const back = document.querySelector("#selected-wiki-back");
const nodePicker = document.querySelector("#selected-wiki-node");
const search = document.querySelector("#selected-wiki-search");
const matches = document.querySelector("#selected-wiki-matches");
const counts = document.querySelector("#selected-wiki-counts");
const pages = document.querySelector("#selected-wiki-pages");
const previous = document.querySelector("#selected-wiki-previous");
const next = document.querySelector("#selected-wiki-next");
const pageNumber = document.querySelector("#selected-wiki-page");
const palette = ["#1675b4", "#217c60", "#7758a6", "#a45722", "#aa456b", "#326b75"];

let topics = [];
let shown = false;
let messageId = null;
let request = null;
let renderer = null;
let graphData = null;
let graphPath = null;
let layoutMode = "rings";
let semanticRequest = null;
let semanticLoaded = false;
let answer = null;
let pageStack = [];
let nextPage = null;
let byId = new Map();

const escapeHtml = value => String(value).replace(/[&<>'"]/g, character => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;"
})[character]);

const wikiState = {
  ready: "",
  empty: "No saved Wiki entries",
  other_page: "Entries on another page",
  unavailable: "Saved Wiki unavailable"
};
const nodeTypeLabels = {
  topic: "Topic", entry: "Wiki entry", revision: "Question",
  claim: "Claim", source_leaf: "Source", answer: "Reviewed answer"
};

function graphPositions() {
  const positions = {};
  const nodes = renderer.nodes();
  const topicNodes = nodes.filter("[nodeType = 'topic']");
  const members = new Map(topicNodes.map(topic => [topic.id(), []]));
  nodes.forEach(node => members.get(node.data("topic_node_id"))?.push(node));
  const roots = nodes.filter(node => node.data("nodeType") !== "topic" && !node.data("topic_node_id"));
  const aspect = Math.max(1, canvas.clientWidth / canvas.clientHeight);
  const columns = Math.min(topicNodes.length, Math.ceil(Math.sqrt(topicNodes.length * aspect))) || 1;
  const columnWidths = Array(columns).fill(0);
  const rowHeights = Array(Math.ceil(topicNodes.length / columns)).fill(0);
  let learned = 0;
  let populated = 0;

  const groups = topicNodes.map((topic, index) => {
    const group = members.get(topic.id());
    const result = overviewPositions(renderer.collection(group), layoutMode);
    if (group.length) populated += 1;
    if (result.usesEmbeddings) learned += 1;
    const points = Object.values(result.positions);
    const left = Math.min(0, ...points.map(point => point.x));
    const right = Math.max(0, ...points.map(point => point.x));
    const top = Math.min(0, ...points.map(point => point.y));
    const bottom = Math.max(0, ...points.map(point => point.y));
    const column = index % columns;
    const row = Math.floor(index / columns);
    columnWidths[column] = Math.max(columnWidths[column], 230, right - left + 70);
    rowHeights[row] = Math.max(rowHeights[row], 85, bottom - top + 85);
    return {topic, points: result.positions, column, row, left, top, right, bottom};
  });
  const gutter = 125;
  const rootRows = Math.ceil(roots.length / 4);
  const offset = (sizes, index) => sizes.slice(0, index).reduce((sum, width) => sum + width + gutter, 0);
  const groupWidth = offset(columnWidths, columns) - gutter;
  groups.forEach(({topic, points, column, row, left, top, right, bottom}) => {
    const x = offset(columnWidths, column) + columnWidths[column] / 2 - groupWidth / 2;
    const y = rootRows * 96 + offset(rowHeights, row) + rowHeights[row] / 2;
    positions[topic.id()] = {x, y};
    Object.entries(points).forEach(([id, point]) => {
      positions[id] = {x: x + point.x - (left + right) / 2, y: y + point.y - (top + bottom) / 2};
    });
  });
  roots.forEach((node, index) => {
    const rowCount = Math.min(4, roots.length - Math.floor(index / 4) * 4);
    positions[node.id()] = {
      x: (index % 4 - (rowCount - 1) / 2) * 180,
      y: Math.floor(index / 4) * 96
    };
  });
  return {positions, learned, populated};
}

function runLayout() {
  if (!renderer) return;
  canvas.dataset.layoutMode = layoutMode;
  renderer.nodes("[nodeType != 'topic'][nodeType != 'answer']").toggleClass("is-semantic-overview", layoutMode === "semantic");
  const {positions, learned, populated} = graphPositions();
  renderer.layout({
    name: "preset", positions: node => positions[node.id()], fit: false
  }).run();
  fitGraph();
  if (layoutMode !== "semantic") {
    delete canvas.dataset.semanticLayoutSource;
    semanticStatus.textContent = "";
    return;
  }
  canvas.dataset.semanticLayoutSource = learned === 0 ? "topology-fallback"
    : learned === populated ? "learned-embeddings" : "mixed";
  semanticStatus.textContent = semanticRequest ? "Loading semantic positions where available…"
    : learned === 0 && populated ? "Showing constellations based on graph links."
    : learned < populated ? `Semantic positions available for ${learned} of ${populated} topic graphs.`
    : "";
}

async function enrichSemanticLayout() {
  if (!renderer || semanticRequest || semanticLoaded) return;
  const controller = new AbortController();
  const path = new URL(graphPath, window.location.origin);
  path.searchParams.set("semantic", "true");
  semanticRequest = controller;
  try {
    const payload = await apiRequest(path.pathname + path.search, {signal: controller.signal});
    if (semanticRequest !== controller) return;
    payload.graph.nodes.forEach(node => {
      if (node.semantic_position) {
        renderer.getElementById(node.node_id).data("semanticPosition", node.semantic_position);
      }
    });
    semanticLoaded = true;
  } catch (_) {
    // The link-based layout is already available while semantic positions are missing.
  } finally {
    if (semanticRequest === controller) {
      semanticRequest = null;
      if (layoutMode === "semantic") runLayout();
    }
  }
}

function updateLayout() {
  if (layoutMode === "semantic") enrichSemanticLayout();
  runLayout();
}

function clearGraph() {
  semanticRequest?.abort();
  semanticRequest = null;
  semanticLoaded = false;
  graphPath = null;
  semanticStatus.textContent = "";
  renderer?.destroy();
  renderer = null;
  graphData = null;
  byId.clear();
  search.value = "";
  counts.replaceChildren();
  nodePicker.replaceChildren(new Option("Choose a graph node", ""));
  nodePicker.disabled = true;
}

function renderGraph(graph, topicOrder, path) {
  clearGraph();
  graphData = graph;
  graphPath = path;
  const colors = new Map(topicOrder.map((id, index) => [id, palette[index % palette.length]]));
  const elements = [
    ...graph.nodes.map(node => ({
      classes: node.claim_alias ? "reviewed-claim" : "",
      data: {
        id: node.node_id,
        topicNumber: String(topicOrder.indexOf(node.node_id) + 1),
        ...node,
        ...(node.topic_node_id ? {parent: node.topic_node_id} : {}),
        nodeType: node.node_type,
        nodeColor: colors.get(node.node_id) || stableNodeShade(node.node_type, node.node_id),
        entryIds: node.entry_ids || [],
        semanticPosition: node.semantic_position
      }
    })),
    ...graph.edges.filter(edge => edge.edge_type !== "contains_entry").map(edge => ({data: {
      id: edge.edge_id, source: edge.source_id, target: edge.target_id, edgeType: edge.edge_type
    }}))
  ];
  renderer = window.cytoscape({
    container: canvas, elements, minZoom: 0.002, maxZoom: 3,
    layout: {name: "preset", fit: false},
    style: [
      ...graphStyles(),
      {selector: "node[node_type = 'topic']", style: {
        label: "data(label)", shape: "round-rectangle", width: 230, height: 62,
        "font-size": 14, color: "#243146", "background-opacity": 0.09, "border-color": "data(nodeColor)", "border-width": 2,
        "font-weight": 700, "text-halign": "center", "text-valign": "center",
        "text-max-width": 220, "text-margin-y": 0
      }},
      {selector: "node:parent", style: {
        padding: 24, "min-width": 185, "min-height": 36,
        "text-valign": "top", "text-margin-y": -9
      }},
      {selector: "node[node_type = 'answer']", style: {
        label: "data(label)", shape: "round-rectangle", width: 87, height: 28,
        "text-valign": "top", "text-margin-y": -9, "font-weight": 700
      }},
      {selector: "node.reviewed-claim", style: {
        label: "data(label)", shape: "diamond", width: 25, height: 25
      }},
      {selector: "node:selected", style: {
        "border-width": 3, "border-color": "#243146", label: "data(label)"
      }},
      {selector: "node.topic-number", style: {
        label: "data(topicNumber)", "font-size": 46, "text-wrap": "none", "text-margin-y": -4
      }},
      {selector: "node:child:selected", style: {
        "text-background-color": "#fff", "text-background-opacity": .94, "text-background-padding": 4,
        "text-max-width": 260, "font-size": 13, "z-index": 9998
      }},
      {selector: "edge[edgeType = 'cites_topic']", style: {
        "line-color": "#51677f", "target-arrow-shape": "none", width: 2
      }}
    ]
  });
  const topicNodes = renderer.nodes("[nodeType = 'topic']");
  let numbered = false;
  renderer.on("zoom", () => {
    const compact = !answer && renderer.zoom() < .6;
    if (compact === numbered) return;
    numbered = compact;
    topicNodes.toggleClass("topic-number", compact);
  });
  renderer.on("tap", "node", event => openNode(event.target.data()));
  const contentNode = "node[nodeType != 'topic'][nodeType != 'answer']";
  renderer.on("mouseover", contentNode, event => event.target.addClass("is-focused"));
  renderer.on("mouseout", contentNode, event => event.target.removeClass("is-focused"));
  byId = new Map(graph.nodes.map(node => [node.node_id, node]));
  const labels = {entry: "entries", revision: "questions", claim: "claims", source_leaf: "sources", answer: "reviewed answers"};
  for (const [type, plural] of Object.entries(labels)) {
    const number = graph.nodes.filter(node => node.node_type === type).length;
    if (number) {
      const item = document.createElement("span");
      item.className = type;
      item.textContent = number + " " + (number === 1 ? nodeTypeLabels[type].toLowerCase() : plural);
      counts.append(item);
    }
  }
  filterNodes();
  updateLayout();
}

function filterNodes() {
  const terms = search.value.toLocaleLowerCase().trim().split(/\s+/);
  const options = [];
  for (const node of byId.values()) {
    const topic = byId.get(node.topic_node_id);
    const label = [nodeTypeLabels[node.node_type], topic?.label, node.label].filter(Boolean).join(" · ");
    const normalized = label.toLocaleLowerCase();
    if (terms.every(term => normalized.includes(term))) options.push(new Option(label, node.node_id));
  }
  matches.textContent = "Graph nodes (" + options.length + ")";
  const prompt = options.length ? "Choose a graph node" : "No matching nodes";
  nodePicker.replaceChildren(new Option(prompt, ""), ...options);
  nodePicker.disabled = options.length === 0;
}

function fitGraph() {
  if (!renderer) return;
  renderer.resize();
  renderer.fit(renderer.elements(), 28);
  if (renderer.zoom() > 1.6) {
    renderer.zoom(1.6);
    renderer.center();
  }
}

function showNodeLabel(node) {
  const topic = byId.get(node.topic_node_id);
  const title = [nodeTypeLabels[node.node_type], topic?.label].filter(Boolean).join(" · ");
  const linked = new Set();
  for (const edge of graphData.edges) {
    if (edge.source_id === node.node_id) linked.add(edge.target_id);
    if (edge.target_id === node.node_id) linked.add(edge.source_id);
  }
  details.innerHTML = '<h3 tabindex="-1">' + escapeHtml(title) + '</h3><p>' + escapeHtml(node.label) + '</p>';
  if (linked.size) {
    const list = document.createElement("div");
    list.className = "entry-list";
    for (const id of linked) {
      const other = byId.get(id);
      const button = document.createElement("button");
      button.type = "button";
      button.className = "entry-button";
      button.dataset.wikiLinked = id;
      button.textContent = nodeTypeLabels[other.node_type] + " · " + other.label;
      list.append(button);
    }
    details.insertAdjacentHTML("beforeend", "<h3>Connected nodes</h3>");
    details.append(list);
  }
  details.querySelector("h3").focus({preventScroll: true});
}

function openNode(node) {
  if (!byId.has(node.node_id)) return;
  nodePicker.value = node.node_id;
  if (!nodePicker.value) {
    search.value = "";
    filterNodes();
    nodePicker.value = node.node_id;
  }
  const target = renderer.getElementById(node.node_id);
  renderer.batch(() => {
    renderer.nodes(":selected").unselect();
    renderer.elements(".is-connected").removeClass("is-connected");
    renderer.elements(".is-focused-connection").removeClass("is-focused-connection");
    target.select();
    target.neighborhood("node").addClass("is-connected");
    target.connectedEdges().addClass("is-focused-connection");
  });
  if (node.node_type === "topic") {
    renderer.fit(target.union(target.children()), 30);
  } else {
    renderer.zoom(Math.max(renderer.zoom(), 1.05));
    renderer.center(target);
  }
  summary.querySelectorAll("[data-wiki-topic]").forEach(item => {
    item.setAttribute("aria-pressed", String(item.dataset.wikiTopic === (node.topic_node_id || node.node_id)));
  });
  if (!answer && node.node_type === "answer") {
    viewSelectedWikiAnswer(node.message_id);
  } else if (answer && node.claim_alias) {
    openClaim(node.claim_alias);
  } else if (answer && node.evidence_id) {
    const alias = summary.querySelector('[data-wiki-claim][aria-pressed="true"]')?.dataset.wikiClaim;
    const supporting = answer.claims.filter(item =>
      (item.displayed_evidence_ids ?? item.evidence_ids).includes(node.evidence_id)
    );
    const claim = supporting.find(item => item.claim_alias === alias) || supporting[0];
    if (claim) openClaim(claim.claim_alias, node.evidence_id);
  } else {
    showNodeLabel(node);
  }
}

function renderOverview(data, path) {
  answer = null;
  nextPage = data.next_page;
  pages.hidden = !pageStack.length && !nextPage;
  previous.disabled = !pageStack.length;
  next.disabled = !nextPage;
  pageNumber.textContent = "Page " + (pageStack.length + 1);
  search.placeholder = pages.hidden ? "Text, type or Topic" : "Search this page";
  const sizes = new Map();
  for (const node of data.graph.nodes) {
    if (node.topic_node_id) sizes.set(node.topic_node_id, (sizes.get(node.topic_node_id) || 0) + 1);
  }
  const topicRows = data.topics.map((topic, index) => {
    const label = wikiState[topic.wiki_state];
    const count = sizes.get(topic.node_id) || 0;
    return `<li><button type="button" data-wiki-topic="${escapeHtml(topic.node_id)}" aria-pressed="false">
      <strong><span class="wiki-topic-number">${index + 1}</span> ${escapeHtml(topic.project.title)}</strong><span>${count}</span></button>${label
      ? `<span class="guidance">${escapeHtml(label)}</span>` : ""}</li>`;
  }).join("");
  const answers = data.graph.nodes.filter(node => node.node_type === "answer");
  const noAnswers = pageStack.length ? "Recent reviewed answers appear on the first page."
    : "No reviewed answers to show for this selection.";
  summary.innerHTML = `<h3>Topics</h3><p class="guidance">Choose a Topic to see its nodes up close. Counts refer to this page.</p><ul class="selected-wiki-topics">${topicRows}</ul>
    <h3>${data.more_answers ? "Recent reviewed answers" : "Reviewed answers"}</h3>${answers.length
      ? `<div class="entry-list">${answers.map(node => `<button type="button" class="entry-button" data-wiki-answer="${escapeHtml(node.message_id)}">${escapeHtml(node.label)}</button>`).join("")}</div>`
      : `<p class="guidance">${noAnswers}</p>`}`;
  details.textContent = "";
  layout.hidden = false;
  renderGraph(data.graph, data.topics.map(topic => topic.node_id), path);
  status.textContent = pages.hidden ? "" : "Browse the pages to see all entries and links. Some nodes repeat to show their connections.";
}

function sourceHtml(source, open, passageForClaim) {
  const page = source.page_index === null ? "Page not recorded" : `Page ${source.page_index + 1}`;
  let warning = "This passage is unavailable in the original saved version.";
  if (!passageForClaim) warning = "Passage-level support is unavailable for this claim from this source.";
  else if (source.passage_unavailable) warning = "Passage-level support is unavailable for this source.";
  return `<details class="citation selected-wiki-source" data-wiki-source="${escapeHtml(source.evidence_id)}"${open ? " open" : ""}>
    <summary>${escapeHtml(source.project.title)} · ${escapeHtml(source.document_name)} · ${escapeHtml(page)}</summary>
    <dl class="chat-metadata">
      <div><dt>Topic</dt><dd>${escapeHtml(source.project.title)}</dd></div>
      <div><dt>Saved version</dt><dd><code>${escapeHtml(source.project.version_id)}</code></dd></div>
      <div><dt>Document</dt><dd>${escapeHtml(source.document_name)}</dd></div>
      <div><dt>Page</dt><dd>${escapeHtml(source.page_index === null ? "Not recorded" : source.page_index + 1)}</dd></div>
    </dl>
    ${passageForClaim && source.available
      ? `<blockquote>${escapeHtml(source.excerpt)}</blockquote>`
      : `<p class="source-warning">${escapeHtml(warning)}</p>`}
    </details>`;
}

function openClaim(alias, evidenceId = null) {
  const claim = answer?.claims.find(item => item.claim_alias === alias);
  if (!claim) return;
  const sources = new Map(answer.sources.map(source => [source.evidence_id, source]));
  const selectedSources = claim.evidence_ids.map(id => sources.get(id)).filter(Boolean);
  const displayedEvidence = new Set(claim.displayed_evidence_ids ?? claim.evidence_ids);
  summary.querySelectorAll("[data-wiki-claim]").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.wikiClaim === alias));
  });
  details.innerHTML = `<h3 tabindex="-1">Sources for this claim</h3>
    <p>${escapeHtml(claim.claim_text)}</p>
    ${selectedSources.map((source, index) => sourceHtml(
      source, evidenceId ? source.evidence_id === evidenceId : index === 0,
      displayedEvidence.has(source.evidence_id)
    )).join("")}`;
  const sourceSummary = evidenceId
    ? [...details.querySelectorAll("[data-wiki-source]")].find(item => item.dataset.wikiSource === evidenceId)
      ?.querySelector("summary")
    : null;
  (sourceSummary || details.querySelector("h3")).focus();
}

function renderAnswer(data, focusHeading, path) {
  answer = data;
  const cited = new Set(data.sources.map(source => source.project.project_id));
  const statuses = new Map(data.project_searches.map(item => [item.project_id, item]));
  const projectRows = data.projects.map(project => {
    const result = statuses.get(project.project_id);
    const outcome = result?.outcome;
    const hasCitation = cited.has(project.project_id) || result?.cited_evidence_count > 0;
    let label = hasCitation ? "Cited in this answer" : "No passages cited";
    if (outcome === "unavailable") label = "Unavailable during search";
    if (outcome === "budget_exhausted") label += " · search limit reached";
    return `<li><strong>${escapeHtml(project.title)}</strong><span class="guidance">${escapeHtml(label)}</span></li>`;
  }).join("");
  summary.innerHTML = `<h3 tabindex="-1">${escapeHtml(data.question)}</h3>
    ${data.outcome === "partial_answer" ? '<p class="guidance">Partial answer</p>' : ""}
    <ul class="selected-wiki-topics">${projectRows}</ul>
    <h3>Reviewed claims</h3>
    <div class="entry-list">${data.claims.map(claim => `<button type="button" class="entry-button" data-wiki-claim="${escapeHtml(claim.claim_alias)}" aria-pressed="false">${escapeHtml(claim.claim_text)}</button>`).join("")}</div>`;
  details.innerHTML = '<p class="guidance">Choose a claim to see its exact sources.</p>';
  layout.hidden = false;
  renderGraph(data.graph, data.graph.nodes.filter(node => node.node_type === "topic").map(node => node.node_id), path);
  status.textContent = "";
  if (focusHeading) summary.querySelector("h3").focus();
}

function cancelRequest() {
  request?.abort();
  request = null;
  panel.setAttribute("aria-busy", "false");
}

async function load(path, loading, render, failure, retry) {
  cancelRequest();
  const controller = new AbortController();
  request = controller;
  back.hidden = messageId === null;
  pages.hidden = true;
  pageNumber.textContent = "";
  search.placeholder = "Text, type or Topic";
  layout.hidden = true;
  clearGraph();
  panel.setAttribute("aria-busy", "true");
  status.textContent = loading;
  try {
    const payload = await apiRequest(path, {signal: controller.signal});
    if (shown && request === controller) render(payload, path);
  } catch (_error) {
    if (!shown || request !== controller) return;
    const changed = _error.message === "selected_wiki_page_changed";
    status.textContent = changed ? "The saved Topics have changed. " : failure + " ";
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = changed ? "Return to first page" : "Try again";
    button.addEventListener("click", changed ? () => loadOverview() : retry);
    status.append(button);
  } finally {
    if (request === controller) {
      request = null;
      panel.setAttribute("aria-busy", "false");
    }
  }
}

function loadOverview(stack = []) {
  pageStack = stack;
  nextPage = null;
  back.hidden = true;
  if (!topics.length) {
    cancelRequest();
    clearGraph();
    layout.hidden = true;
    status.textContent = "Tick topics on the Topics page to see their saved Wikis here. ";
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "Go to Topics";
    button.addEventListener("click", () => {
      const tab = document.querySelector('[data-view="topics"]');
      tab.click();
      tab.focus();
    });
    status.append(button);
    return;
  }
  const parameters = new URLSearchParams();
  if (stack.length) parameters.set("after", stack.at(-1));
  topics.forEach(topic => parameters.append("project_ids", topic.body_id));
  load(`/api/v1/wiki/selected-graph?${parameters}`, "Loading selected topics…",
       renderOverview, "The selected topics could not be loaded.", () => loadOverview(stack));
}

export function setSelectedWikiTopics(newTopics) {
  const signature = values => JSON.stringify(values.map(topic => [topic.body_id, topic.selected_version_id]));
  if (signature(topics) === signature(newTopics)) return;
  topics = newTopics;
  if (shown && messageId === null) loadOverview();
}

export function viewSelectedWikiAnswer(id, focusHeading = true) {
  messageId = id;
  if (!shown) return;
  load(`/api/v1/wiki/selected-answers/${encodeURIComponent(id)}`, "Loading reviewed claims…",
       (data, path) => renderAnswer(data, focusHeading, path), "This saved answer is unavailable.",
       () => viewSelectedWikiAnswer(id, focusHeading));
}

export function showSelectedWiki({overview = false, answerId = null} = {}) {
  shown = true;
  if (answerId !== null) {
    viewSelectedWikiAnswer(answerId);
    return;
  }
  if (overview) messageId = null;
  if (messageId === null) loadOverview();
  else viewSelectedWikiAnswer(messageId, false);
}

export function hideSelectedWiki() {
  shown = false;
  cancelRequest();
  clearGraph();
}

back.addEventListener("click", () => {
  messageId = null;
  loadOverview();
  document.querySelector('[data-wiki-scope="selected"]').focus();
});
document.querySelector("#selected-wiki-fit").addEventListener("click", fitGraph);
layoutOptions.addEventListener("change", event => {
  if (!event.target.checked) return;
  layoutMode = event.target.value;
  updateLayout();
});
summary.addEventListener("click", event => {
  const topicButton = event.target.closest("[data-wiki-topic]");
  if (topicButton) openNode(byId.get(topicButton.dataset.wikiTopic));
  const answerButton = event.target.closest("[data-wiki-answer]");
  const claimButton = event.target.closest("[data-wiki-claim]");
  if (answerButton) viewSelectedWikiAnswer(answerButton.dataset.wikiAnswer);
  if (claimButton) {
    const alias = claimButton.dataset.wikiClaim;
    const node = graphData?.nodes.find(item => item.claim_alias === alias);
    if (node) openNode(node);
  }
});
previous.addEventListener("click", () => loadOverview(pageStack.slice(0, -1)));
next.addEventListener("click", () => loadOverview([...pageStack, nextPage]));
details.addEventListener("click", event => {
  const button = event.target.closest("[data-wiki-linked]");
  if (button) openNode(byId.get(button.dataset.wikiLinked));
});
search.addEventListener("input", filterNodes);
search.addEventListener("keydown", event => {
  if (event.key === "Enter" && !nodePicker.disabled) openNode(byId.get(nodePicker.options[1].value));
});
nodePicker.addEventListener("change", () => {
  const node = graphData?.nodes.find(item => item.node_id === nodePicker.value);
  if (node) openNode(node);
});
