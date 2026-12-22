const overviewClouds = {
  entry: {x: 80, y: 220},
  revision: {x: 330, y: 120},
  claim: {x: 580, y: 320},
  source_leaf: {x: 830, y: 220},
};
const overviewTierRadii = {
  entry: 72,
  revision: 150,
  claim: 255,
  source_leaf: 365,
};
const nodeTypePalettes = Object.freeze({
  entry: ["#0071e3", "#2997ff", "#64a8ff", "#a8d1ff"],
  revision: ["#5e5ce6", "#7d7aff", "#9b99ff", "#c0bfff"],
  claim: ["#b25000", "#e56600", "#ff9500", "#ffcc66"],
  source_leaf: ["#b80f3d", "#d92d5b", "#ff375f", "#ff8aa3"],
  unknown: ["#48484a", "#6e6e73", "#98989d", "#d2d2d7"],
});

export function stableNodeShade(nodeType, nodeId) {
  const palette = nodeTypePalettes[nodeType] || nodeTypePalettes.unknown;
  let hash = 2166136261;
  for (const character of `${nodeType}:${nodeId}`) {
    hash ^= character.codePointAt(0);
    hash = Math.imul(hash, 16777619);
  }
  return palette[(hash >>> 0) % palette.length];
}

export function graphStyles() {
  return [
    {selector: "node", style: {"label": "", "font-size": 10, "text-wrap": "wrap", "text-max-width": 150, "background-color": "data(nodeColor)", "shape": "ellipse", "width": 24, "height": 24}},
    {selector: "node[nodeType = 'entry']", style: {"width": 46, "height": 46, "color": "#1d1d1f", "font-size": 13}},
    {selector: "node.is-semantic-overview", style: {"width": 10, "height": 10}},
    {selector: "node[nodeType = 'claim'].is-semantic-overview", style: {"width": 15, "height": 15}},
    {selector: "node[nodeType = 'revision'].is-semantic-overview", style: {"width": 24, "height": 24}},
    {selector: "node[nodeType = 'entry'].is-semantic-overview", style: {"width": 30, "height": 30}},
    {selector: "edge", style: {"curve-style": "bezier", "target-arrow-shape": "triangle", "line-color": "#c7c7cc", "target-arrow-color": "#c7c7cc", "width": 1.5, "opacity": 0.58}},
    {selector: "edge[edgeType = 'active_revision']", style: {"line-color": "#64a8ff", "target-arrow-color": "#64a8ff", "width": 2.2}},
    {selector: "edge[edgeType = 'contains_claim']", style: {"line-color": "#8e8cd8", "target-arrow-color": "#8e8cd8"}},
    {selector: "edge[edgeType = 'supported_by']", style: {"line-color": "#d08a49", "target-arrow-color": "#d08a49"}},
    {selector: ":selected", style: {"border-width": 4, "border-color": "#0071e3"}},
    {selector: "node.is-connected", style: {"border-width": 2, "border-color": "#0071e3"}},
    {selector: "edge.is-focused-connection", style: {"width": 4, "opacity": 1, "z-index": 9998}},
    {selector: "node.is-focused", style: {"label": "data(label)", "font-size": 30, "text-max-width": 450, "z-index": 9999, "border-width": 4, "border-color": "#0071e3", "text-background-color": "#ffffff", "text-background-opacity": 0.9, "text-background-padding": 3}}
  ];
}

export function sortedGraphNodes(nodes, selector) {
  return nodes.filter(selector).toArray().sort((left, right) =>
    String(left.id()).localeCompare(String(right.id()))
  );
}

function overviewCloudPositions(nodes) {
  const positions = {};
  let previousRight = -Infinity;
  Object.entries(overviewClouds).forEach(([nodeType, original]) => {
    const tier = sortedGraphNodes(nodes, `[nodeType = '${nodeType}']`);
    const cloudRadius = Math.max(85, (nodeType === "entry" ? 34 : 19) * Math.sqrt(tier.length));
    const centre = {x: Math.max(original.x, previousRight + 50 + cloudRadius), y: original.y};
    previousRight = centre.x + cloudRadius;
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    tier.forEach((node, index) => {
      if (tier.length === 1) {
        positions[node.id()] = {...centre};
        return;
      }
      const radius = cloudRadius * Math.sqrt((index + 0.5) / tier.length);
      const angle = (index * goldenAngle) - (Math.PI / 2);
      positions[node.id()] = {
        x: centre.x + (Math.cos(angle) * radius),
        y: centre.y + (Math.sin(angle) * radius),
      };
    });
  });
  return positions;
}

function overviewRingPositions(nodes) {
  const positions = {};
  // Add rings as a tier fills up, leaving space for each node at any zoom.
  let lastRadius = 0;
  Object.entries(overviewTierRadii).forEach(([nodeType, initial], tierIndex) => {
    const tier = sortedGraphNodes(nodes, `[nodeType = '${nodeType}']`);
    const spacing = nodeType === "entry" ? 56 : 33;
    let radius = Math.max(initial, lastRadius + 58);
    for (let start = 0; start < tier.length; radius += spacing) {
      const count = Math.min(tier.length - start, Math.floor(2 * Math.PI * radius / spacing));
      for (let index = 0; index < count; index++) {
        const angle = (-Math.PI / 2) + (tierIndex * 0.18) + ((Math.PI * 2 * index) / count);
        positions[tier[start + index].id()] = {x: Math.cos(angle) * radius, y: Math.sin(angle) * radius};
      }
      start += count;
      lastRadius = radius;
    }
  });
  return positions;
}

function stableNodeAngle(nodeId) {
  let hash = 2166136261;
  for (const character of String(nodeId)) {
    hash ^= character.codePointAt(0);
    hash = Math.imul(hash, 16777619);
  }
  return (((hash >>> 0) % 3600) / 3600) * Math.PI * 2;
}

function meanNodePosition(nodes, positions) {
  const available = nodes.map(node => positions[node.id()]).filter(Boolean);
  if (!available.length) return null;
  return {
    x: available.reduce((sum, point) => sum + point.x, 0) / available.length,
    y: available.reduce((sum, point) => sum + point.y, 0) / available.length,
  };
}

function topologyConstellationCentres(nodes) {
  const centres = {};
  const entries = sortedGraphNodes(nodes, "[nodeType = 'entry']");
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  entries.forEach((entry, index) => {
    const radius = entries.length === 1 ? 0 : 280 * Math.sqrt(index + 0.5);
    const angle = (index * goldenAngle) - (Math.PI / 2);
    centres[entry.id()] = {x: Math.cos(angle) * radius, y: Math.sin(angle) * radius};
  });
  return centres;
}

function separateConstellationPositions(nodes, positions) {
  const visible = sortedGraphNodes(nodes, ":visible");
  const minimumDistance = node => ({entry: 34, revision: 28, claim: 20, source_leaf: 13})[
    node.data("nodeType")
  ] || 16;
  for (let pass = 0; pass < 8; pass += 1) {
    visible.forEach((left, leftIndex) => {
      for (let rightIndex = leftIndex + 1; rightIndex < visible.length; rightIndex += 1) {
        const right = visible[rightIndex];
        const leftPoint = positions[left.id()];
        const rightPoint = positions[right.id()];
        if (!leftPoint || !rightPoint) continue;
        let dx = rightPoint.x - leftPoint.x;
        let dy = rightPoint.y - leftPoint.y;
        let distance = Math.hypot(dx, dy);
        const required = minimumDistance(left) + minimumDistance(right);
        if (distance >= required) continue;
        if (distance < 0.001) {
          const angle = stableNodeAngle(`${left.id()}:${right.id()}`);
          dx = Math.cos(angle);
          dy = Math.sin(angle);
          distance = 1;
        }
        const shift = (required - distance) / 2;
        const xShift = (dx / distance) * shift;
        const yShift = (dy / distance) * shift;
        leftPoint.x -= xShift;
        leftPoint.y -= yShift;
        rightPoint.x += xShift;
        rightPoint.y += yShift;
      }
    });
  }
  return positions;
}

function semanticConstellationPositions(nodes) {
  const positions = {};
  const entryCentres = topologyConstellationCentres(nodes);
  const embeddedSources = sortedGraphNodes(nodes, "[nodeType = 'source_leaf']").filter(node => {
    const point = node.data("semanticPosition");
    return Number.isFinite(point?.x) && Number.isFinite(point?.y);
  });
  const usesEmbeddings = embeddedSources.length >= 2;
  sortedGraphNodes(nodes, "[nodeType = 'source_leaf']").forEach((node, index) => {
    const semantic = node.data("semanticPosition");
    if (usesEmbeddings && Number.isFinite(semantic?.x) && Number.isFinite(semantic?.y)) {
      positions[node.id()] = {x: semantic.x * 620, y: semantic.y * 520};
      return;
    }
    const owner = (node.data("entryIds") || [])[0];
    const centre = entryCentres[owner] || {x: 0, y: 0};
    const angle = stableNodeAngle(node.id()) + (index * 0.07);
    const radius = 125 + (18 * Math.sqrt(index + 1));
    positions[node.id()] = {
      x: centre.x + (Math.cos(angle) * radius),
      y: centre.y + (Math.sin(angle) * radius),
    };
  });

  sortedGraphNodes(nodes, "[nodeType = 'claim']").forEach(node => {
    const sources = node.outgoers("node[nodeType = 'source_leaf']").toArray();
    const owner = (node.data("entryIds") || [])[0];
    const centre = meanNodePosition(sources, positions) || entryCentres[owner] || {x: 0, y: 0};
    const angle = stableNodeAngle(node.id());
    positions[node.id()] = {
      x: centre.x + (Math.cos(angle) * 34),
      y: centre.y + (Math.sin(angle) * 34),
    };
  });
  sortedGraphNodes(nodes, "[nodeType = 'revision']").forEach(node => {
    const claims = node.outgoers("node[nodeType = 'claim']").toArray();
    const owner = (node.data("entryIds") || [])[0];
    positions[node.id()] = meanNodePosition(claims, positions)
      || entryCentres[owner]
      || {x: 0, y: 0};
  });
  sortedGraphNodes(nodes, "[nodeType = 'entry']").forEach(node => {
    const revisions = node.outgoers("node[nodeType = 'revision']").toArray();
    const centre = meanNodePosition(revisions, positions) || entryCentres[node.id()] || {x: 0, y: 0};
    const angle = stableNodeAngle(node.id());
    positions[node.id()] = {
      x: centre.x + (Math.cos(angle) * 46),
      y: centre.y + (Math.sin(angle) * 46),
    };
  });
  return {positions: separateConstellationPositions(nodes, positions), usesEmbeddings};
}

export function overviewPositions(nodes, mode) {
  if (mode === "semantic") return semanticConstellationPositions(nodes);
  return {positions: mode === "clouds" ? overviewCloudPositions(nodes) : overviewRingPositions(nodes)};
}
