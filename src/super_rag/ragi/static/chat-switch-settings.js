import {apiRequest, userFacingErrorMessage} from "/static/security.js?v=0.1.3";

function chatSwitch(id, {ready, legacy, fallback}) {
  const path = "/api/v1/chat/" + id;
  const code = id.replaceAll("-", "_");
  const control = document.getElementById(id);
  const value = document.getElementById(id + "-value");
  const availability = document.getElementById(id + "-availability");
  const status = document.getElementById(id + "-status");
  const reload = document.getElementById("reload-" + id);
  const hints = new Map([
    ["needs_model", "Choose a reasoning model to use this option. Your preference will be saved."],
    ["unavailable", "The reasoning model is currently unavailable."],
    ["legacy_chat", legacy],
    ["ready", ready],
  ]);
  let saved = null;
  let revision = 0;
  let saving = false;

  function display(data, changed) {
    if (typeof data?.enabled !== "boolean" || !hints.has(data.availability)) {
      throw new Error(code + "_unavailable");
    }
    saved = data.enabled;
    control.checked = saved;
    control.disabled = false;
    value.textContent = saved ? "On" : "Off";
    availability.textContent = hints.get(data.availability);
    status.textContent = changed ? `${value.textContent} for new questions.` : "";
    reload.hidden = true;
  }

  function unavailable(error) {
    control.disabled = true;
    control.checked = false;
    saved = null;
    value.textContent = "Unknown";
    availability.textContent = "";
    if (error.message === code + "_changed") {
      status.textContent = "Another window changed this setting. Reload it before editing.";
    } else if (error.message === code + "_unavailable") {
      status.textContent = "Check access to state/chat-" + id + ".json. " + fallback;
    } else {
      status.textContent = `Could not confirm this setting. ${userFacingErrorMessage(error.message)}`;
    }
    reload.hidden = false;
  }

  async function refresh() {
    if (saving) return;
    const version = ++revision;
    control.disabled = true;
    try {
      const data = await apiRequest(path);
      if (version === revision) display(data, false);
    } catch (error) {
      if (version === revision) unavailable(error);
    }
  }

  reload.addEventListener("click", refresh);
  control.addEventListener("change", async () => {
    if (saving || saved === null) return;
    saving = true;
    ++revision;
    control.disabled = true;
    value.textContent = "Saving…";
    status.textContent = "";
    try {
      const data = await apiRequest(path, {
        method: "PATCH", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({enabled: control.checked, expected_enabled: saved}),
      });
      display(data, true);
    } catch (error) {
      unavailable(error);
    } finally {
      saving = false;
    }
  });
  return refresh;
}

const refreshSearch = chatSwitch("passage-search", {
  ready: "This applies to new questions. Chat can skip the search when it reuses a verified answer or needs the remaining time for review.",
  legacy: "This version of Chat cannot use the extra search.",
  fallback: "If damaged, move the file aside and reload. New questions skip this extra search if the file cannot be read.",
});
const refreshReview = chatSwitch("additional-scientific-review", {
  ready: "Applies to new questions. If time or space is limited, the ordinary review takes priority.",
  legacy: "This option applies to full-text Chat.",
  fallback: "If the file cannot be read, Chat continues with the ordinary scientific review.",
});

export function refreshChatSwitches() {
  refreshSearch();
  refreshReview();
}
