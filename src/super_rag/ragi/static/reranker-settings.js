import {apiRequest, userFacingErrorMessage} from "/static/security.js?v=0.1.3";

const path = "/api/v1/settings/reranker";
const section = document.querySelector("#reranker-setting");
const toggle = document.querySelector("#use-reranker");
const feedback = document.querySelector("#reranker-feedback");
const consent = document.querySelector("#reranker-consent");
const forget = document.querySelector("#forget-reranker");
const retry = document.querySelector("#retry-reranker");
const errors = {
  reranker_change_busy: "Wait for the current work to finish, then try again.",
  reranker_start_failed: "The local service could not start. Check available memory and the service.log in the library’s models/qwen3-reranker-4b folder.",
  reranker_launcher_required: "Start RAGI from its application folder with the shared launcher, then retry setup.",
  reranker_install_failed: "The download or installation failed. Check disk space, the internet connection and setup.log in the library’s models/qwen3-reranker-4b folder.",
  reranker_download_verification_failed: "The downloaded files failed verification. Retry the download.",
};
let changing = false;
let revision = 0;
let enabled = false;
let poll;

function display(data) {
  section.hidden = !data.supported;
  enabled = Boolean(data.enabled);
  toggle.checked = enabled;
  toggle.disabled = Boolean(data.busy);
  forget.hidden = data.busy || !data.requested || enabled;
  retry.hidden = data.busy || (!data.error && (!enabled || data.ready));
  feedback.textContent = data.busy ? "Setting up the local reranker…"
    : data.error ? errors[data.error] || userFacingErrorMessage(data.error)
    : enabled && !data.ready ? "The local service is unavailable. Retry setup or turn reranking off." : "";
  if (data.busy) poll = setTimeout(refreshReranker, 2000);
}

export async function refreshReranker() {
  if (changing) return;
  clearTimeout(poll);
  const request = ++revision;
  try {
    const data = await apiRequest(path);
    if (request === revision) display(data);
  } catch (error) {
    if (request !== revision) return;
    section.hidden = false;
    toggle.disabled = true;
    feedback.textContent = userFacingErrorMessage(error.message);
  }
}

async function change(next, install = false) {
  if (changing) return;
  changing = true;
  ++revision;
  clearTimeout(poll);
  toggle.checked = enabled;
  consent.hidden = true;
  retry.hidden = true;
  toggle.disabled = true;
  feedback.textContent = install ? "Downloading, verifying and starting the local reranker…" : "Updating passage ranking…";
  try {
    display(await apiRequest(path, {
      method: "PATCH", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({enabled: next, consent_to_install: install}),
    }));
    window.dispatchEvent(new Event("ragi:reranker-changed"));
  } catch (error) {
    if (error.message === "reranker_install_consent_required") {
      consent.hidden = false;
      feedback.textContent = "";
      document.querySelector("#install-reranker").focus();
    } else {
      feedback.textContent = errors[error.message] || userFacingErrorMessage(error.message);
      retry.hidden = !next || error.message === "reranker_change_busy";
    }
  } finally {
    changing = false;
    toggle.disabled = false;
  }
}
forget.addEventListener("click", () => change(false));
toggle.addEventListener("change", () => change(toggle.checked));
document.querySelector("#install-reranker").addEventListener("click", () => change(true, true));
document.querySelector("#cancel-reranker").addEventListener("click", () => {
  consent.hidden = true;
  toggle.focus();
});
retry.addEventListener("click", () => {
  consent.hidden = false;
  retry.hidden = true;
  document.querySelector("#install-reranker").focus();
});
