import { apiRequest } from "/static/security.js?v=0.1.3";

const fields = {
  scope: "Subject and scope",
  distinctions: "Important distinctions and common mistakes",
  evidence: "Evidence and interpretation",
  considerations: "Points to consider",
  other: "Additional instructions"
};

const pathFor = key => "/api/v1/topics/" + encodeURIComponent(key) + "/guidance";

export function guidanceText(item) {
  return Object.entries(fields).filter(([key]) => item.sections[key])
    .map(([key, label]) => label + "\n" + item.sections[key]).join("\n\n");
}

export async function editGuidance(key, title, refresh, fullText = false) {
  const path = pathFor(key);
  const [current, history] = await Promise.all([apiRequest(path), apiRequest(path + "/history")]);
  const dialog = document.createElement("dialog");
  dialog.className = "topic-guidance";
  dialog.setAttribute("aria-labelledby", "guidance-title");
  dialog.innerHTML = `<form>
    <h2 id="guidance-title">Topic guidance</h2><strong></strong>
    <p>${fullText
      ? "Tell RAGI what to consider in answers about this Topic. For example, ask it to distinguish observations from model estimates. Your question takes priority. The papers must support the answer."
      : "Help RAGI decide what to look for and explain. Sources must still support the answer."}</p>
    <p>${fullText
      ? "Saving keeps the guidance on this Mac. When you ask a question, the selected model uses enabled guidance to write the answer and check which points it covers. A separate factual review checks the answer against the papers without seeing these instructions. You can skip guidance for any question."
      : "Enabled guidance may be sent to your chosen reasoning provider, including Codex."}</p>
    ${Object.entries(fields).map(([name, label]) => `<label>${label}<textarea rows="2" name="${name}"></textarea></label>`).join("")}
    <label><input type="checkbox" name="enabled"> Apply to questions about this Topic</label>
    <details><summary>Revision history</summary>
      <label>Compare with saved guidance <select></select></label>
      <pre></pre><button type="button" class="secondary-button" data-restore disabled>Use this revision</button>
    </details>
    <p>Clearing removes current instructions when you save. Earlier revisions remain in local history.</p>
    <footer><output aria-live="polite"></output><span role="alert"></span>
      <button type="button" class="secondary-button" data-clear>Clear</button>
      <button type="button" class="secondary-button" data-cancel>Cancel</button>
      <button type="submit">Save guidance</button>
    </footer></form>`;
  const form = dialog.querySelector("form");
  const boxes = Array.from(form.querySelectorAll("textarea"));
  const enabled = form.querySelector("[name=enabled]");
  const error = form.querySelector("[role=alert]");
  const submit = form.querySelector("[type=submit]");
  const select = form.querySelector("select");
  const restore = form.querySelector("[data-restore]");
  form.querySelector("strong").textContent = title;
  function count() {
    const size = boxes.reduce((sum, box) => sum + Array.from(box.value.trim()).length, 0);
    form.querySelector("output").textContent = size + " / 4,000 characters";
    submit.disabled = size > 4000;
  }
  function fill(item) {
    for (const box of boxes) box.value = item.sections[box.name] || "";
    enabled.checked = item.enabled || item.revision === 0;
    count();
  }
  fill(current);
  form.oninput = count;
  form.querySelector("[data-clear]").onclick = () => fill({sections: {}, enabled: false});
  form.querySelector("[data-cancel]").onclick = () => dialog.close();
  select.add(new Option("Choose a revision", ""));
  for (const entry of history) select.add(new Option("Revision " + entry.revision + " · " + new Date(entry.created).toLocaleString(), entry.revision));
  select.onchange = async () => {
    const revision = select.value;
    restore.disabled = true;
    const preview = form.querySelector("pre");
    preview.textContent = "";
    if (!revision) return;
    try {
      const old = await apiRequest(path + "/" + revision);
      if (revision !== select.value) return;
      preview.textContent = (old.enabled ? "Enabled" : "Disabled") + "\n\n" + guidanceText(old);
      restore.onclick = () => fill(old);
      restore.disabled = false;
    } catch { error.textContent = "Could not open this revision."; }
  };
  form.onsubmit = async event => {
    event.preventDefault();
    if (submit.disabled) return;
    submit.disabled = true;
    form.inert = true;
    try {
      await apiRequest(path, {method:"PUT", headers:{"Content-Type":"application/json"},
        body: JSON.stringify({expected_revision:current.revision, enabled:enabled.checked,
          sections:Object.fromEntries(boxes.map(box => [box.name, box.value]))})});
    } catch (err) {
      error.textContent = err.message === "guidance_changed"
        ? "Guidance changed in another window. Copy your edits and reopen before saving."
        : "Could not save. Your edits are still here.";
      form.inert = false;
      count();
      return;
    }
    dialog.close();
    await refresh();
  };
  dialog.onclose = () => dialog.remove();
  document.body.append(dialog);
  dialog.showModal();
}

export async function previewGuidance(details, id, revision) {
  if (!details.open || details.children.length > 1) return;
  const text = document.createElement("p");
  text.className = "guidance-preview";
  details.append(text);
  try {
    text.textContent = guidanceText(await apiRequest(pathFor(id) + "/" + encodeURIComponent(revision)));
  } catch { text.textContent = "Could not open this revision. Check the guidance in Topics."; }
}

let shown = "";
export function renderGuidance(cards) {
  const panel = document.querySelector("#question-guidance");
  const active = cards.filter(c => c.guidance_active);
  const identity = JSON.stringify(active.map(c => [c.body_id, c.guidance_revision, c.guidance_available]));
  if (identity === shown) return;
  shown = identity;
  panel.replaceChildren();
  panel.hidden = !active.length;
  if (!active.length) return;
  const paused = active.some(c => !c.guidance_available);
  const label = document.createElement("label");
  label.innerHTML = '<input id="omit-guidance" type="checkbox"> Disable for this question';
  panel.append(paused ? "Topic guidance paused. " : "Topic guidance active · ", label);
  for (const card of active) {
    const details = document.createElement("details");
    const heading = document.createElement("summary");
    heading.textContent = (paused ? "" : "View guidance · ") + card.title + " · Revision " + card.guidance_revision;
    details.append(heading);
    if (!paused) {
      details.ontoggle = () => previewGuidance(details, card.body_id, card.guidance_revision);
    }
    panel.append(details);
  }
}
