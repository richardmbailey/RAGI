import {apiRequest, codexSignInMessage, userFacingErrorMessage} from "/static/security.js?v=0.1.3";

const panel = document.querySelector("#reasoning-settings");
const provider = document.querySelector("#reasoning-provider");
const model = document.querySelector("#reasoning-model");
const models = document.querySelector("#reasoning-model-list");
const context = document.querySelector("#reasoning-context");
const outputMode = document.querySelector("#reasoning-output-mode");
const endpoint = document.querySelector("#reasoning-endpoint");
const base = document.querySelector("#reasoning-api-base");
const key = document.querySelector("#reasoning-api-key");
const localBase = document.querySelector("#reasoning-local-base");
const openaiBase = document.querySelector("#reasoning-openai-base");
const compatibleOptions = document.querySelector("#reasoning-compatible-options");
const formatOptions = document.querySelector("#reasoning-format-options");
const localOptions = document.querySelector("#reasoning-local-options");
const check = document.querySelector("#reasoning-check");
const apply = document.querySelector("#reasoning-apply");
const refresh = document.querySelector("#reasoning-refresh");
const retrySettings = document.querySelector("#reasoning-retry-settings");
const chatRecheck = document.querySelector("#chat-model-recheck");
const status = document.querySelector("#reasoning-status");
const current = document.querySelector("#reasoning-current");
const privacy = document.querySelector("#reasoning-privacy");
let checkId = null;
let busy = false;
let saved = null;
let savedDigest = null;
let draftChanged = false;
let settingsRequest = null;
let settingsVersion = 0;
let modelListVersion = 0;

function updateProvider() {
  const local = provider.value === "ollama";
  const compatible = provider.value === "openai-compatible";
  compatibleOptions.hidden = !compatible;
  formatOptions.hidden = !local && !compatible;
  localOptions.hidden = !local;
  refresh.hidden = !local;
  privacy.textContent = compatible
    ? "Check model sends a test question and any key to the address above. This may incur a charge. After you apply it, the server receives your question, enabled guidance and selected paper texts, which can include the entire Topic. Only use a server you trust. Even a local server can forward requests."
    : local
    ? "Full-text Chat requires a downloaded model with enough context for the evidence. Ollama receives the question, enabled guidance and paper texts on this Mac. RAGI will not fall back to Codex."
    : "Full-text Chat sends the question, titles and all permitted extracted text of the selected Topic to Codex when it fits. For larger Topics, RAGI searches by meaning and keywords and sends selected texts for writing, review and correction. Codex also receives any Topic guidance you apply. Document storage, OCR and search stay local.";
}

function invalidate() {
  draftChanged = true;
  checkId = null;
  updateButtons();
  status.textContent = "Check the selected model before applying it.";
}

function updateButtons() {
  const unavailable = busy || !saved;
  for (const element of [provider, model, context, outputMode, endpoint, base, key, localBase, openaiBase, check, refresh]) element.disabled = unavailable;
  apply.disabled = unavailable || !checkId;
  retrySettings.disabled = chatRecheck.disabled = busy || Boolean(settingsRequest);
  panel.setAttribute("aria-busy", String(busy || Boolean(settingsRequest)));
}

async function listModels() {
  const version = ++modelListVersion;
  const requestedEndpoint = endpoint.value;
  const isCurrent = () => version === modelListVersion && provider.value === "ollama" && endpoint.value === requestedEndpoint;
  let data;
  try {
    data = await apiRequest(`/api/v1/reasoning-model/models?endpoint=${encodeURIComponent(requestedEndpoint)}`);
  } catch (error) {
    if (isCurrent() && !busy && !checkId) status.textContent = userFacingErrorMessage(error.message);
    return;
  }
  if (!isCurrent()) return;
  models.replaceChildren();
  for (const item of data.models) {
    const option = document.createElement("option");
    option.value = item.name;
    option.label = [item.details?.parameter_size, item.details?.quantization_level].filter(Boolean).join(" · ");
    models.append(option);
  }
  if (!data.models.length && !busy && !checkId) {
    status.textContent = "No downloaded Ollama models were found. Install a reasoning model in Ollama, then refresh this list.";
  }
}

function renderSettings(data, {applied = false} = {}) {
  panel.hidden = !data.supported;
  retrySettings.hidden = !codexSignInMessage(data.failure_code);
  retrySettings.textContent = retrySettings.hidden ? "Reload model settings" : "Recheck sign-in";
  if (!data.supported) return;
  const activeChanged = saved && data.profile_digest !== savedDigest;
  const syncForm = applied || !saved || (activeChanged && !draftChanged);
  saved = data.selection;
  savedDigest = data.profile_digest;
  if (syncForm) {
    ++modelListVersion;
    models.replaceChildren();
    provider.value = saved.provider;
    model.value = saved.model || "";
    endpoint.value = saved.provider === "ollama" ? saved.endpoint : "http://127.0.0.1:11434";
    base.value = saved.provider === "openai-compatible" ? saved.endpoint : "";
    key.value = "";
    if (![...context.options].some(option => option.value === String(saved.context_tokens))) {
      context.add(new Option(`${saved.context_tokens.toLocaleString()} tokens`, String(saved.context_tokens)));
    }
    context.value = String(saved.context_tokens);
    outputMode.value = saved.output_mode || "schema";
    checkId = null;
    draftChanged = false;
    status.textContent = data.ready || codexSignInMessage(data.failure_code)
      ? "" : "Check the active model or select another one.";
    updateProvider();
    if (provider.value === "ollama") listModels();
  } else if (activeChanged) {
    checkId = null;
    status.textContent = "The active model changed in another window. Check your selection again before applying it.";
  }
  if (codexSignInMessage(data.failure_code) && provider.value === "codex-cli" && checkId) {
    checkId = null;
    status.textContent = "Check the selected model again after signing in.";
  }
  const failure = userFacingErrorMessage(data.failure_code || "Model unavailable");
  const access = data.ready ? "Signed in. RAGI checks access to this model when you ask a question." : failure;
  const description = data.local_only ? (data.ready ? "Local model checked." : failure)
    : data.client_compatible ? "Codex client compatible. " + access : failure;
  current.textContent = `Active: ${data.local_only ? "Ollama (local)" : "Codex"} — ${saved.model || "default model"}. ${description}`;
  if (saved.provider === "openai-compatible") {
    const summary = data.ready ? "Last check returned " + saved.reported_model + "." : failure;
    current.textContent = "Active OpenAI-compatible model " + saved.model + " at " + saved.endpoint + ". " + summary;
  }
  window.dispatchEvent(new CustomEvent("ragi:reasoning-access", {detail: data}));
  if (data.local_only) {
    current.textContent += saved.output_mode === "prompt_json"
      ? " JSON instructed in prompt." : " Schema enforced by Ollama.";
  }
}

export function refreshReasoningSettings(event) {
  const fromChat = event?.currentTarget === chatRecheck;
  if (busy || settingsRequest) return settingsRequest;
  retrySettings.disabled = chatRecheck.disabled = true;
  const version = settingsVersion;
  settingsRequest = apiRequest("/api/v1/reasoning-model").then(data => {
    if (!busy && version === settingsVersion) renderSettings(data);
  }).catch(() => {
    if (busy || version !== settingsVersion) return;
    if (fromChat) {
      document.querySelector("#chat-model-message").textContent =
        "RAGI could not recheck sign-in. Your draft is unchanged. Try again.";
    }
    panel.hidden = false;
    retrySettings.textContent = "Reload model settings";
    retrySettings.hidden = false;
    current.textContent = "RAGI could not read the active model. Reload model settings to try again.";
  }).finally(() => {
    settingsRequest = null;
    updateButtons();
  });
  updateButtons();
  return settingsRequest;
}

retrySettings.addEventListener("click", refreshReasoningSettings);
chatRecheck.addEventListener("click", refreshReasoningSettings);
provider.addEventListener("change", async () => {
  ++modelListVersion;
  invalidate();
  models.replaceChildren();
  model.value = provider.value === saved?.provider ? saved.model || "" : "";
  key.value = "";
  outputMode.value = provider.value === saved?.provider ? saved.output_mode : "schema";
  updateProvider();
  if (provider.value === "ollama") await listModels();
});
function resetCredentials() {
  key.value = "";
  invalidate();
}
model.addEventListener("input", resetCredentials);
base.addEventListener("input", resetCredentials);
key.addEventListener("input", invalidate);
localBase.addEventListener("click", () => {
  base.value = "http://127.0.0.1:1234/v1";
  resetCredentials();
  base.focus();
});
openaiBase.addEventListener("click", () => {
  base.value = "https://api.openai.com/v1";
  resetCredentials();
  base.focus();
});
window.addEventListener("pagehide", () => { key.value = ""; });
context.addEventListener("change", invalidate);
outputMode.addEventListener("change", invalidate);
endpoint.addEventListener("input", () => {
  ++modelListVersion;
  models.replaceChildren();
  invalidate();
});
refresh.addEventListener("click", listModels);
function modelCheckError(error) {
  if (!codexSignInMessage(error.message)) {
    status.textContent = userFacingErrorMessage(error.message);
    return;
  }
  checkId = null;
  status.textContent = saved.provider === "codex-cli"
    ? "Check the selected model again after signing in."
    : codexSignInMessage(error.message, "Check model");
}

check.addEventListener("click", async () => {
  invalidate();
  const compatible = provider.value === "openai-compatible";
  if (compatible && (!model.value.trim() || !base.value.trim())) {
    status.textContent = "Enter both the model name and its API base URL.";
    return;
  }
  busy = true;
  updateButtons();
  status.textContent = "Checking the model. Loading a local model may take a few minutes…";
  try {
    const result = await apiRequest("/api/v1/reasoning-model/check", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({provider: provider.value, model: model.value.trim() || null,
        context_tokens: Number(context.value), output_mode: outputMode.value,
        ...(compatible ? {endpoint: base.value.trim(), api_key: key.value || null}
          : provider.value === "ollama" ? {endpoint: endpoint.value.trim()} : {})}),
    });
    checkId = result.check_id;
    status.textContent = result.message;
    if (compatible) {
      status.textContent += " The server reported " + result.selection.reported_model
        + ". Apply only if you recognise this model and address.";
    }
  } catch (error) {
    modelCheckError(error);
  } finally {
    busy = false;
    updateButtons();
    key.value = "";
    // The check tested a proposed configuration. Refresh the active account
    // separately so Chat and Settings agree without applying a model change.
    if (provider.value === "codex-cli" && saved.provider === "codex-cli") refreshReasoningSettings();
  }
});
apply.addEventListener("click", async () => {
  if (busy || !checkId) return;
  // A GET started before applying can return an older active model afterward.
  ++settingsVersion;
  busy = true;
  updateButtons();
  try {
    const result = await apiRequest("/api/v1/reasoning-model", {
      method: "PUT", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({check_id: checkId}),
    });
    renderSettings(result, {applied: true});
    status.textContent = "Model applied. New questions and follow-ups use this model. Saved answers and search indexes are unchanged.";
    window.dispatchEvent(new CustomEvent("ragi:reasoning-model-changed"));
  } catch (error) {
    if (["reasoning_check_required", "reasoning_settings_changed"].includes(error.message)) checkId = null;
    if (error.message === "reasoning_settings_changed") retrySettings.hidden = false;
    modelCheckError(error);
  } finally {
    busy = false;
    updateButtons();
    if (draftChanged && saved.provider === "codex-cli" && !checkId) refreshReasoningSettings();
  }
});
