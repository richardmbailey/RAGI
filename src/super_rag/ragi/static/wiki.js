import { apiRequest, userFacingErrorMessage } from "/static/security.js?v=0.1.3";
import { answerMarkupHtml } from "/static/answer-markup.js";
import { graphStyles, overviewPositions, sortedGraphNodes, stableNodeShade } from "/static/wiki-graph-layout.js?v=0.1.0";

import {
  hideSelectedWiki, setSelectedWikiTopics, showSelectedWiki
} from "/static/selected-wiki.js?v=0.1.2";

const wikiScopeSwitch = document.querySelector("#wiki-scope-switch");
const activeScopePanel = document.querySelector("#active-wiki-scope");
const selectedScopePanel = document.querySelector("#selected-wiki");
let wikiScope = "active";

const graphElement = document.querySelector("#wiki-graph");
const listElement = document.querySelector("#wiki-entry-list");
const statusElement = document.querySelector("#wiki-status");
const nodeSelect = document.querySelector("#wiki-node-select");
const drawer = document.querySelector("#wiki-drawer");
const drawerContent = document.querySelector("#drawer-content");
const graphView = document.querySelector("#wiki-graph-view");
const listView = document.querySelector("#wiki-list-view");
const deleteWikiButton = document.querySelector("#delete-wiki");
const wikiDeleteStatus = document.querySelector("#wiki-delete-status");
const wikiSettingsRetry = document.querySelector("#wiki-settings-retry");
let graph = null;
let generationId = null;
let lastTrigger = null;
let wikiLoadGeneration = 0;
let drawerLoadGeneration = 0;
let activeWikiView = window.matchMedia("(max-width: 1000px)").matches ? "list" : "graph";
let focusedEntryId = null;
let focusedNodeId = null;
let overviewLabelZoom = null;
let loadedWikiQuery = null;
let wikiSettingsRequest = null;
let wikiDeletionBusy = false;
let overviewLayoutMode = "rings";
let semanticLayoutRequest = null;
let semanticLayoutRequestId = 0;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const focusTierRadii = {
  entry: 0,
  revision: 95,
  claim: 210,
  source_leaf: 340,
};
const visibleNodeTypeLabels = Object.freeze({
  revision: "Question",
  claim: "Claim",
  source_leaf: "Source",
});

const escapeHtml = value => String(value).replace(/[&<>'"]/g, character => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;"
})[character]);

async function api(path) {
  const response = await fetch(path);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.code || "wiki_request_failed");
  return payload;
}

function hasWikiState(state) {
  return Boolean(state.wiki_generation_id || state.question_graph_generation_id);
}

export async function refreshWikiSettings({report = true} = {}) {
  if (wikiDeletionBusy) return;
  if (report) wikiDeleteStatus.textContent = "Checking the active Wiki…";
  if (!wikiSettingsRequest) {
    deleteWikiButton.disabled = true;
    wikiSettingsRetry.disabled = true;
    wikiSettingsRequest = apiRequest("/api/v1/wiki/state").finally(() => {
      wikiSettingsRequest = null;
      deleteWikiButton.disabled = false;
      wikiSettingsRetry.disabled = false;
    });
  }
  try {
    const state = await wikiSettingsRequest;
    deleteWikiButton.hidden = !hasWikiState(state);
    wikiSettingsRetry.hidden = true;
    if (report) wikiDeleteStatus.textContent = hasWikiState(state) ? "" : "There is no active Wiki or question graph to delete.";
  } catch {
    deleteWikiButton.hidden = true;
    wikiSettingsRetry.hidden = false;
    if (report) wikiDeleteStatus.textContent = "RAGI could not check the active Wiki. Check its status again before deleting it.";
  }
}

function questionNodeLabel(node) {
  const label = String(node.label);
  if (node.node_type !== "revision") return label;
  const withoutPrefix = label.replace(/^\s*Revision\s*[-–—·:]\s*/i, "").trim();
  return withoutPrefix || label;
}

function showNodeLabel(node) {
  node.addClass("is-focused");
  if (!focusedNodeId || !overviewLabelZoom || !graph?.zoom()) return;
  const scale = Math.min(1, overviewLabelZoom / graph.zoom());
  node.style("font-size", 30 * scale);
  node.style("text-max-width", 450 * scale);
}

function hideNodeLabel(node) {
  node.removeClass("is-focused");
  node.removeStyle("font-size text-max-width");
}

function freshnessPresentation(value) {
  if (value === "current") return {label: "Current sources", className: "is-current"};
  if (value === "stale") return {label: "Needs revalidation", className: "is-stale"};
  return {label: "Source check unavailable", className: "is-unavailable"};
}

function expiryText(value) {
  const expires = new Date(value);
  if (Number.isNaN(expires.valueOf())) return "Expiry unavailable";
  const expired = expires.valueOf() < Date.now();
  return `${expired ? "Expired" : "Expires"} ${expires.toLocaleDateString()}`;
}

function wikiAnswerPresentationHtml(entry) {
  const presentation = entry.answer_presentation;
  if (!presentation?.units?.length || !presentation?.references?.length) {
    return answerMarkupHtml(entry.answer_text);
  }
  const citationByEvidence = new Map(
    (entry.citations || []).map(citation => [citation.evidence_id, citation])
  );
  const units = presentation.units.map(unit => {
    const linkedNumbers = unit.reference_numbers.map(number =>
      `<a href="#wiki-reference-${number}" aria-label="Go to reference ${number}">${number}</a>`
    ).join(", ");
    return `<section class="answer-reference-unit">${answerMarkupHtml(unit.text)} <span class="reference-marker" aria-label="References ${escapeHtml(unit.reference_numbers.join(", "))}">[${linkedNumbers}]</span></section>`;
  }).join("");
  const references = presentation.references.map(reference => {
    const sourceDetails = reference.evidence_ids.map(evidenceId => citationByEvidence.get(evidenceId))
      .filter(Boolean)
      .map(citation => `<li><details class="citation"><summary>${escapeHtml(citation.citation_label)} · ${citation.current ? "current" : "source changed"}</summary><dl class="chat-metadata"><div><dt>Document</dt><dd>${escapeHtml(citation.document_id)}</dd></div><div><dt>Source leaf</dt><dd>${escapeHtml(citation.source_leaf_id)}</dd></div><div><dt>Evidence</dt><dd>${escapeHtml(citation.evidence_id)}</dd></div><div><dt>Content digest</dt><dd>${escapeHtml(citation.source_content_digest)}</dd></div></dl>${citation.excerpt ? `<pre>${escapeHtml(citation.excerpt)}</pre>` : ""}</details></li>`)
      .join("");
    return `<li id="wiki-reference-${reference.reference_number}" class="answer-reference-entry"><span><strong>[${reference.reference_number}]</strong> ${escapeHtml(reference.display_text)}</span>${sourceDetails ? `<details><summary>View source bindings</summary><ul>${sourceDetails}</ul></details>` : ""}</li>`;
  }).join("");
  return `<div class="answer-presentation">${units}<section class="answer-references" aria-labelledby="wiki-references-title"><h3 id="wiki-references-title">References</h3><ol>${references}</ol></section></div>`;
}

function wikiLimitationsHtml(limitations) {
  if (!Array.isArray(limitations) || !limitations.length) return "";
  const items = [...new Set(limitations.map(item => String(item || "").trim()).filter(Boolean))];
  if (!items.length) return "";
  return `<section class="answer-limitations" aria-label="Evidence limitations"><h3>What the evidence could not establish</h3><ul>${items.map(item => `<li>${escapeHtml(item)}</li>`).join("")}</ul></section>`;
}

function focusedRingPositions(entryId) {
  const positions = {};
  Object.entries(focusTierRadii).forEach(([nodeType, radius], tierIndex) => {
    const nodes = sortedGraphNodes(graph.nodes(), `[nodeType = '${nodeType}']`).filter(
      node => (node.data("entryIds") || []).includes(entryId)
    );
    nodes.forEach((node, index) => {
      if (radius === 0) {
        positions[node.id()] = {x: 0, y: 0};
        return;
      }
      const angle = (-Math.PI / 2) + (tierIndex * 0.16) + ((Math.PI * 2 * index) / nodes.length);
      positions[node.id()] = {
        x: Math.cos(angle) * radius,
        y: Math.sin(angle) * radius,
      };
    });
  });
  return positions;
}

function focusedNodePositions(nodeId) {
  const positions = {[nodeId]: {x: 0, y: 0}};
  const node = graph?.getElementById(nodeId);
  if (!node?.length) return positions;
  const incoming = node.incomers("node:visible").toArray().sort((left, right) =>
    String(left.id()).localeCompare(String(right.id()))
  );
  const incomingIds = new Set(incoming.map(item => item.id()));
  const outgoing = node.outgoers("node:visible").toArray()
    .filter(item => !incomingIds.has(item.id()))
    .sort((left, right) => String(left.id()).localeCompare(String(right.id())));
  const placeOnArc = (nodes, startAngle, endAngle) => nodes.forEach((item, index) => {
    const angle = nodes.length === 1
      ? (startAngle + endAngle) / 2
      : startAngle + (((endAngle - startAngle) * index) / (nodes.length - 1));
    positions[item.id()] = {x: Math.cos(angle) * 210, y: Math.sin(angle) * 210};
  });
  placeOnArc(incoming, Math.PI * 0.65, Math.PI * 1.35);
  placeOnArc(outgoing, -Math.PI * 0.35, Math.PI * 0.35);
  return positions;
}

function runGraphLayout({animate = true} = {}) {
  if (!graph) return;
  const layoutMode = focusedNodeId ? "node-focus" : focusedEntryId ? "focus" : overviewLayoutMode;
  graphElement.dataset.layoutMode = layoutMode;
  graph.elements().toggleClass("is-semantic-overview", layoutMode === "semantic");
  let positions;
  if (focusedNodeId) positions = focusedNodePositions(focusedNodeId);
  else if (focusedEntryId) positions = focusedRingPositions(focusedEntryId);
  else {
    const overview = overviewPositions(graph.nodes(), layoutMode);
    positions = overview.positions;
    if (layoutMode === "semantic") {
      graphElement.dataset.semanticLayoutSource = overview.usesEmbeddings
        ? "learned-embeddings" : "topology-fallback";
    }
  }
  const shouldAnimate = animate && !reducedMotion.matches;
  graphElement.dataset.layoutAnimating = String(shouldAnimate);
  const layout = graph.elements(":visible").layout({
    name: "preset",
    positions: node => positions[node.id()] || node.position(),
    fit: true,
    padding: 45,
    animate: shouldAnimate,
    animationDuration: shouldAnimate ? 650 : 0,
    animationEasing: "ease-in-out-cubic",
  });
  layout.one("layoutstop", () => {
    graphElement.dataset.layoutAnimating = "false";
    if (!focusedEntryId && !focusedNodeId) overviewLabelZoom = graph.zoom();
  });
  layout.run();
}

function setWikiView(view) {
  activeWikiView = view;
  graphView.hidden = view !== "graph";
  listView.hidden = view !== "list";
  document.querySelectorAll("[data-wiki-view]").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.wikiView === view));
  });
  if (view === "graph" && graph) {
    graph.resize();
    applyGraphVisibility({animate: false});
  }
}

function applyGraphVisibility({relayout = true, animate = true} = {}) {
  if (!graph) return;
  const visibleTypes = new Set(
    [...document.querySelectorAll(".wiki-filters input:checked")].map(input => input.value)
  );
  const focusedNode = focusedNodeId ? graph.getElementById(focusedNodeId) : null;
  const focusedNodeNeighborhood = focusedNode?.length
    ? focusedNode.union(focusedNode.connectedEdges().connectedNodes())
    : null;
  graph.nodes().forEach(node => {
    const belongsToFocus = focusedEntryId
      && (node.data("entryIds") || []).includes(focusedEntryId);
    const belongsToNodeFocus = focusedNodeNeighborhood?.contains(node);
    const visible = focusedNodeId
      ? node.id() === focusedNodeId
        || (belongsToNodeFocus && visibleTypes.has(node.data("nodeType")))
      : visibleTypes.has(node.data("nodeType")) && (!focusedEntryId || belongsToFocus);
    node.style("display", visible ? "element" : "none");
  });
  if (!relayout) return;
  runGraphLayout({animate});
}

async function openEntry(entryId, trigger = null) {
  const requestGeneration = ++drawerLoadGeneration;
  lastTrigger = trigger || document.activeElement;
  drawer.hidden = false;
  drawer.setAttribute("aria-busy", "true");
  drawerContent.innerHTML = '<h2 id="drawer-title">Loading entry…</h2><p>Checking the current source bindings.</p>';
  document.querySelector("#drawer-close").focus();
  let entry;
  try {
    entry = await api(`/api/v1/wiki/entries/${encodeURIComponent(entryId)}`);
  } catch (error) {
    if (requestGeneration !== drawerLoadGeneration) return;
    drawerContent.innerHTML = `<h2 id="drawer-title">Entry unavailable</h2><p>${escapeHtml(userFacingErrorMessage(error.message))}</p><button type="button" data-retry-entry="${escapeHtml(entryId)}">Try again</button>`;
    drawer.setAttribute("aria-busy", "false");
    return;
  }
  if (requestGeneration !== drawerLoadGeneration) return;
  const freshness = freshnessPresentation(entry.source_revalidation);
  const claims = entry.claims.map(claim => `<article class="binding"><strong>${escapeHtml(claim.claim_text)}</strong><p>${claim.source_leaf_ids.length} supporting source ${claim.source_leaf_ids.length === 1 ? "leaf" : "leaves"}</p></article>`).join("");
  const citations = entry.citations.map(citation => `<li>${escapeHtml(citation.citation_label)} · ${citation.current ? "current" : "source changed"}</li>`).join("");
  const answer = wikiAnswerPresentationHtml(entry);
  const limitations = wikiLimitationsHtml(entry.limitations);
  const legacySources = entry.answer_presentation ? "" : `<h3>Sources</h3><ul>${citations}</ul>`;
  drawerContent.innerHTML = `<h2 id="drawer-title">${escapeHtml(entry.title)}</h2>${answer}${limitations}<p><strong>Verified:</strong> ${escapeHtml(new Date(entry.verified_at).toLocaleString())}<br><strong>Expiry:</strong> ${escapeHtml(expiryText(entry.expires_at))}<br><strong>Source status:</strong> <span class="freshness-badge ${freshness.className}">${freshness.label}</span></p>${entry.source_revalidation === "stale" ? '<p class="limitation">This remains a historic verified record, but its sources must be revalidated before current reuse.</p>' : ""}<h3>Verified claims</h3>${claims}${legacySources}<p class="guidance">Revision ${escapeHtml(entry.revision_id)}</p>`;
  drawer.setAttribute("aria-busy", "false");
}

function openNodeSummary(node, trigger = null) {
  drawerLoadGeneration += 1;
  lastTrigger = trigger || document.activeElement;
  const nodeType = visibleNodeTypeLabels[node.data("nodeType")] || "Node";
  drawer.hidden = false;
  drawer.setAttribute("aria-busy", "false");
  drawerContent.innerHTML = `<h2 id="drawer-title">${escapeHtml(nodeType)}</h2><p>${escapeHtml(node.data("label"))}</p>`;
  document.querySelector("#drawer-close").focus();
}

function focusEntryNeighborhood(entryId) {
  focusedEntryId = entryId;
  focusedNodeId = null;
  graph?.elements().removeClass("is-connected is-focused-connection");
  nodeSelect.value = "";
  const entryNode = graph?.nodes(`[nodeType = 'entry']`).filter(
    node => (node.data("entryIds") || []).includes(entryId)
  ).first();
  if (entryNode?.length) {
    graph.$(":selected").unselect();
    entryNode.select();
  }
  applyGraphVisibility();
}

function focusNodeNeighborhood(nodeId) {
  const node = graph?.getElementById(nodeId);
  if (!node?.length) return;
  drawerLoadGeneration += 1;
  drawer.hidden = true;
  lastTrigger = null;
  focusedEntryId = null;
  focusedNodeId = nodeId;
  nodeSelect.value = nodeId;
  if (!overviewLabelZoom) overviewLabelZoom = graph.zoom();
  graph.nodes().forEach(hideNodeLabel);
  graph.$(":selected").unselect();
  graph.elements().removeClass("is-connected is-focused-connection");
  node.select();
  const connections = node.connectedEdges();
  connections.addClass("is-focused-connection");
  connections.connectedNodes()
    .filter(item => item.id() !== nodeId)
    .addClass("is-connected");
  applyGraphVisibility();
}

function hasSemanticPositions() {
  return Boolean(graph?.nodes().some(node => {
    const position = node.data("semanticPosition");
    return Number.isFinite(position?.x) && Number.isFinite(position?.y);
  }));
}

function enrichSemanticLayout(query = "") {
  if (!graph || !generationId || hasSemanticPositions()) return;
  if (semanticLayoutRequest) return;
  const requestId = ++semanticLayoutRequestId;
  const expectedGenerationId = generationId;
  const parameters = new URLSearchParams({semantic: "true"});
  if (query) parameters.set("query", query);
  statusElement.textContent = "Showing a topology constellation while semantic positions are prepared…";
  semanticLayoutRequest = api(`/api/v1/wiki/graph?${parameters.toString()}`)
    .then(payload => {
      if (
        requestId !== semanticLayoutRequestId
        || generationId !== expectedGenerationId
        || payload.generation_id !== expectedGenerationId
        || !graph
      ) return;
      payload.nodes.forEach(node => {
        if (!node.semantic_position) return;
        const existing = graph.getElementById(node.node_id);
        if (existing.length) existing.data("semanticPosition", node.semantic_position);
      });
      if (overviewLayoutMode === "semantic" && !focusedEntryId && !focusedNodeId) {
        applyGraphVisibility();
        statusElement.textContent = hasSemanticPositions()
          ? "Semantic constellation ready."
          : "Semantic positions are unavailable; showing the topology constellation.";
      }
    })
    .catch(() => {
      if (requestId === semanticLayoutRequestId && overviewLayoutMode === "semantic") {
        statusElement.textContent = "Semantic positions are unavailable; showing the topology constellation.";
      }
    })
    .finally(() => {
      if (requestId === semanticLayoutRequestId) semanticLayoutRequest = null;
    });
}

async function loadWiki(query = "") {
  const requestGeneration = ++wikiLoadGeneration;
  const entriesSuffix = query ? `?query=${encodeURIComponent(query)}` : "";
  const graphParameters = new URLSearchParams();
  if (query) graphParameters.set("query", query);
  const graphSuffix = graphParameters.size ? `?${graphParameters.toString()}` : "";
  graphElement.setAttribute("aria-busy", "true");
  listElement.setAttribute("aria-busy", "true");
  statusElement.textContent = query ? "Searching the verified Wiki…" : "Loading the verified Wiki…";
  try {
    const graphPayload = await api(`/api/v1/wiki/graph${graphSuffix}`);
    if (requestGeneration !== wikiLoadGeneration) return;
    generationId = graphPayload.generation_id;
    loadedWikiQuery = query;
    const graphStatus = graphPayload.truncated
      ? "A bounded graph is shown. Search to focus on an entry."
      : "";
    const elements = [
      ...graphPayload.nodes.map(node => ({data: {id: node.node_id, label: questionNodeLabel(node), nodeType: node.node_type, entryIds: node.entry_ids, nodeColor: stableNodeShade(node.node_type, node.node_id), semanticPosition: node.semantic_position}})),
      ...graphPayload.edges.map(edge => ({data: {id: edge.edge_id, source: edge.source_id, target: edge.target_id, edgeType: edge.edge_type}}))
    ];
    if (graph) graph.destroy();
    focusedEntryId = null;
    focusedNodeId = null;
    overviewLabelZoom = null;
    semanticLayoutRequestId += 1;
    semanticLayoutRequest = null;
    graph = window.cytoscape({
      container: graphElement,
      elements,
      style: graphStyles(),
      layout: {
        name: "preset",
      },
      minZoom: 0.2,
      maxZoom: 3
    });
    window.__ragiWikiGraph = graph;
    graph.on("tap", "node", event => {
      hideNodeLabel(event.target);
      if (event.target.data("nodeType") !== "revision") {
        graphElement.focus();
        focusNodeNeighborhood(event.target.id());
        openNodeSummary(event.target, graphElement);
        return;
      }
      const owners = event.target.data("entryIds");
      if (owners.length === 1) {
        graphElement.focus();
        focusEntryNeighborhood(owners[0]);
        openEntry(owners[0], graphElement);
      }
    });
    graph.on("tap", event => {
      if (event.target === graph && (focusedEntryId || focusedNodeId)) {
        const wasNodeFocus = Boolean(focusedNodeId);
        focusedEntryId = null;
        focusedNodeId = null;
        graph.$(":selected").unselect();
        graph.elements().removeClass("is-connected is-focused-connection");
        graph.nodes().forEach(hideNodeLabel);
        nodeSelect.value = "";
        if (wasNodeFocus) {
          drawerLoadGeneration += 1;
          drawer.hidden = true;
          lastTrigger = null;
        }
        applyGraphVisibility();
      }
    });
    graph.on("mouseover focus", "node", event => showNodeLabel(event.target));
    graph.on("mouseout blur", "node", event => hideNodeLabel(event.target));
    graph.on("zoom", () => {
      if (!focusedEntryId && !focusedNodeId) overviewLabelZoom = graph.zoom();
      graph.nodes(".is-focused").forEach(showNodeLabel);
    });
    applyGraphVisibility({animate: false});
    nodeSelect.innerHTML = '<option value="">Choose a graph node</option>' + graphPayload.nodes
      .filter(node => node.node_type !== "entry")
      .map(node => `<option value="${escapeHtml(node.node_id)}">${escapeHtml(visibleNodeTypeLabels[node.node_type] || node.node_type)} · ${escapeHtml(questionNodeLabel(node))}</option>`)
      .join("");
    graphElement.setAttribute("aria-busy", "false");
    statusElement.textContent = graphStatus || "Graph ready. Checking Wiki entry freshness…";
    if (overviewLayoutMode === "semantic" && !hasSemanticPositions()) {
      enrichSemanticLayout(query);
    }

    refreshWikiSettings({report: false});
    const entriesRequest = api(`/api/v1/wiki/entries${entriesSuffix}`).then(
      entries => ({entries, error: null}),
      error => ({entries: null, error}),
    );
    const {entries, error: entriesError} = await entriesRequest;
    if (entriesError) throw entriesError;
    if (requestGeneration !== wikiLoadGeneration) return;
    listElement.innerHTML = entries.items.length ? entries.items.map(entry => {
      const freshness = freshnessPresentation(entry.source_revalidation);
      return `<button type="button" class="entry-button" data-entry="${escapeHtml(entry.entry_id)}"><strong>${escapeHtml(entry.title)}</strong><br><span>Verified ${escapeHtml(new Date(entry.verified_at).toLocaleDateString())} · ${escapeHtml(expiryText(entry.expires_at))}</span><br><span class="freshness-badge ${freshness.className}">${freshness.label}</span></button>`;
    }).join("") : '<p class="guidance">No matching Wiki entries.</p>';
    if (!(overviewLayoutMode === "semantic" && semanticLayoutRequest)) {
      statusElement.textContent = graphStatus;
    }
    if (query) {
      const firstEntry = graph.nodes("[nodeType = 'entry']").first();
      if (firstEntry.length) {
        const owner = (firstEntry.data("entryIds") || [])[0];
        if (owner) focusEntryNeighborhood(owner);
      }
    }
  } catch (error) {
    if (requestGeneration !== wikiLoadGeneration) return;
    if (!graph) {
      generationId = null;
      graphElement.textContent = "";
      listElement.innerHTML = '<p class="guidance">Ask a supported question to create the first verified Wiki entry.</p>';
    }
    const message = userFacingErrorMessage(error.message);
    statusElement.innerHTML = `${escapeHtml(message)} <button type="button" id="wiki-retry">Try again</button>`;
    document.querySelector("#wiki-retry")?.addEventListener("click", () => loadWiki(query));
  } finally {
    if (requestGeneration === wikiLoadGeneration) {
      graphElement.setAttribute("aria-busy", "false");
      listElement.setAttribute("aria-busy", "false");
    }
  }
}

function dismissActiveDrawer({restoreFocus = false} = {}) {
  drawerLoadGeneration += 1;
  drawer.hidden = true;
  if (restoreFocus) lastTrigger?.focus();
  lastTrigger = null;
}

function showWikiScope(scope, options = {}) {
  wikiScope = scope;
  const selected = scope === "selected";
  activeScopePanel.hidden = selected;
  selectedScopePanel.hidden = !selected;
  wikiScopeSwitch.querySelectorAll("[data-wiki-scope]").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.wikiScope === scope));
  });
  if (selected) {
    if (!drawer.hidden) dismissActiveDrawer();
    if (!document.querySelector("#wiki").hidden) showSelectedWiki(options);
    return;
  }
  hideSelectedWiki();
  const query = document.querySelector("#wiki-query").value;
  if (loadedWikiQuery === query && generationId) graph?.resize();
  else if (!document.querySelector("#wiki").hidden) loadWiki(query);
}

export function configureWikiTopics(cards, enabled, selectedIds, editingClosed) {
  const active = wikiScopeSwitch.querySelector('[data-wiki-scope="active"]');
  const hadNoWorkspace = active.disabled;
  active.disabled = enabled && editingClosed;
  wikiScopeSwitch.hidden = !enabled;
  setSelectedWikiTopics(enabled ? cards.filter(card => selectedIds.has(card.body_id)) : []);
  if (active.disabled && wikiScope !== "selected") {
    showWikiScope("selected", {overview: true});
  } else if ((!enabled || hadNoWorkspace && !editingClosed) && wikiScope !== "active") {
    showWikiScope("active");
  }
}

export function leaveWiki() {
  if (wikiScope === "selected") hideSelectedWiki();
  if (!drawer.hidden) dismissActiveDrawer();
}

export function openReviewedAnswerInWiki(messageId) {
  wikiScopeSwitch.hidden = false;
  wikiScopeSwitch.querySelector('[data-wiki-scope="selected"]').focus();
  showWikiScope("selected", {answerId: messageId});
}

export function initializeWiki() {
  document.querySelector('[data-view="wiki"]').addEventListener("click", () => showWikiScope(wikiScope));
  wikiScopeSwitch.addEventListener("click", event => {
    const button = event.target.closest("[data-wiki-scope]");
    if (button && button.dataset.wikiScope !== wikiScope) showWikiScope(button.dataset.wikiScope, {overview: true});
  });
  document.querySelector("#wiki-search").addEventListener("submit", event => {
    event.preventDefault();
    loadWiki(document.querySelector("#wiki-query").value);
  });
  document.querySelector("#wiki-fit").addEventListener("click", () => graph?.fit(graph.elements(":visible"), 45));
  wikiSettingsRetry.addEventListener("click", () => refreshWikiSettings());
  deleteWikiButton.addEventListener("click", async () => {
    if (wikiDeletionBusy || wikiSettingsRequest) return;
    wikiDeletionBusy = true;
    deleteWikiButton.disabled = true;
    wikiDeleteStatus.textContent = "Checking the active topic and Wiki…";
    try {
      const overview = await apiRequest("/api/v1/knowledge-bodies");
      const pointer = overview.active_pointer;
      if (!pointer || overview.editing_closed) {
        wikiDeleteStatus.textContent = "Open a topic for editing in Topics before deleting its Wiki.";
        return;
      }
      if (["recovering", "recovery_required"].includes(overview.startup?.state)) {
        wikiDeleteStatus.textContent = "Topic recovery must finish before Wiki deletion can continue. Check Body of knowledge for its current status.";
        return;
      }
      const state = await apiRequest("/api/v1/wiki/state");
      if (!hasWikiState(state)) {
        deleteWikiButton.hidden = true;
        wikiDeleteStatus.textContent = "There is no active Wiki or question graph to delete.";
        return;
      }
      const saved = overview.saved_versions.find(item => item.body_id === pointer.body_id);
      const confirmed = window.confirm(
        `Send the Wiki for “${saved?.display_name || "Unsaved topic"}” to the Recycle Bin?\n\n` +
        `${state.wiki_entry_count} Wiki entries and the question graph will be removed. ` +
        "Documents and fresh retrieval will remain available. A previously saved version can restore its saved Wiki."
      );
      if (!confirmed) {
        wikiDeleteStatus.textContent = "Wiki deletion cancelled.";
        return;
      }
      wikiDeleteStatus.textContent = "Sending the Wiki and question graph to the Recycle Bin…";
      const result = await apiRequest("/api/v1/wiki/state", {
        method: "DELETE",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          command: {
            idempotency_key: crypto.randomUUID(),
            expected_pointer_digest: pointer.pointer_digest,
            expected_body_id: pointer.body_id,
            expected_working_instance_id: pointer.working_instance_id,
            confirmation: true
          },
          expected_entry_count: state.wiki_entry_count
        })
      });
      if (result.status === "completed") {
        deleteWikiButton.hidden = true;
        wikiDeleteStatus.textContent = "The Wiki and question graph were sent to the Recycle Bin. Documents remain active.";
        window.dispatchEvent(new CustomEvent("ragi:wiki-changed"));
        loadedWikiQuery = null;
        if (wikiScope === "active" && !document.querySelector("#wiki").hidden) {
          await loadWiki(document.querySelector("#wiki-query").value);
        }
      } else if (result.status === "cancelled") {
        wikiDeleteStatus.textContent = "The Wiki is still active. Confirm that this computer’s Recycle Bin is available, then try again.";
      } else {
        deleteWikiButton.hidden = true;
        wikiDeleteStatus.textContent = "RAGI could not confirm Wiki deletion. Check the topic status and recovery information in Body of knowledge.";
        window.dispatchEvent(new CustomEvent("ragi:wiki-changed"));
      }
    } catch (error) {
      wikiDeleteStatus.textContent = error.message === "wiki_delete_confirmation_invalid"
        ? "The active Wiki changed. Choose Delete Wiki again to check the updated state."
        : error.message === "knowledge_body_lifecycle_conflict"
          ? "RAGI could not change the active Wiki. Wait for topic work to finish, then try again."
          : `${userFacingErrorMessage(error.message)} Choose Delete Wiki again to retry.`;
    } finally {
      wikiDeletionBusy = false;
      deleteWikiButton.disabled = false;
    }
  });
  document.querySelectorAll("[data-wiki-view]").forEach(button => button.addEventListener("click", () => setWikiView(button.dataset.wikiView)));
  document.querySelectorAll(".wiki-filters input").forEach(input => input.addEventListener("change", () => {
    applyGraphVisibility();
  }));
  document.querySelectorAll('input[name="wiki-overview-layout"]').forEach(input => input.addEventListener("change", () => {
    if (!input.checked) return;
    overviewLayoutMode = input.value;
    if (!focusedEntryId) applyGraphVisibility();
    if (overviewLayoutMode === "semantic" && !hasSemanticPositions()) {
      enrichSemanticLayout(document.querySelector("#wiki-query").value);
    } else if (
      overviewLayoutMode !== "semantic"
      && /(?:Semantic positions|topology constellation)/.test(statusElement.textContent)
    ) {
      statusElement.textContent = "";
    }
  }));
  listElement.addEventListener("click", event => {
    const button = event.target.closest("button[data-entry]");
    if (button) openEntry(button.dataset.entry, button);
  });
  nodeSelect.addEventListener("change", () => {
    if (nodeSelect.value) focusNodeNeighborhood(nodeSelect.value);
  });
  drawerContent.addEventListener("click", event => {
    const retry = event.target.closest("button[data-retry-entry]");
    if (retry) openEntry(retry.dataset.retryEntry, lastTrigger);
  });
  document.querySelector("#drawer-close").addEventListener("click", () => dismissActiveDrawer({restoreFocus: true}));
  drawer.addEventListener("keydown", event => {
    if (event.key === "Escape") {
      document.querySelector("#drawer-close").click();
      return;
    }
    if (event.key !== "Tab") return;
    const focusable = [...drawer.querySelectorAll('button, a[href], input, select, textarea, [tabindex]:not([tabindex="-1"])')].filter(element => !element.disabled && !element.hidden);
    if (!focusable.length) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  });
  setWikiView(activeWikiView);
}

export async function notePossibleWikiChange() {
  try {
    const summary = await api("/api/v1/repository/summary");
    if (summary.active_wiki_generation_id && summary.active_wiki_generation_id !== generationId) {
      statusElement.innerHTML = 'A newer verified wiki is available. <button id="wiki-refresh" type="button">Refresh wiki</button>';
      document.querySelector("#wiki-refresh").addEventListener("click", () => loadWiki(document.querySelector("#wiki-query").value));
    }
  } catch (_) { /* polling will try again */ }
}
