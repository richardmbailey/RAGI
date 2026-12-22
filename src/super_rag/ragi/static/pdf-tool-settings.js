import {apiRequest, userFacingErrorMessage} from "/static/security.js?v=0.1.3";

const path = "/api/v1/pdf-tools";
const actions = document.querySelector("#pdf-tool-actions");
const current = document.querySelector("#pdf-tool-current");
const messages = document.querySelector("#pdf-tool-messages");
const feedback = document.querySelector("#pdf-tool-feedback");
const check = document.querySelector("#pdf-tool-check");
const sources = document.querySelector("#pdf-tool-source");
const installed = sources.querySelector('[value="installed"]');
const tested = sources.querySelector('[value="tested"]');
const testedAvailability = document.querySelector("#pdf-tested-availability");
const notice = document.querySelector("#pdf-tool-notice");
const noticeMessage = document.querySelector("#pdf-tool-notice-message");
const dismiss = document.querySelector("#pdf-tool-notice-dismiss");
const seenNotices = new Set();
let displayedNotice = null;
let toolStatus = null;
let statusCurrent = false;
let busy = false;
let requestVersion = 0;
let attentionMessage;

const stateLabels = {
  tested: "These versions match the tools tested with RAGI.",
  compatible: "The tools read the expected text and page counts from a text PDF and a scan. You can run the four-sample check below.",
  untested: "Run the sample check below to see whether these tools can read PDFs on this computer.",
  unavailable: "PDF imports need attention. See the details below.",
};

function reportAttention(message) {
  if (message === attentionMessage) return;
  attentionMessage = message;
  window.dispatchEvent(new CustomEvent("ragi:pdf-tools-attention", {detail: {message}}));
}

function showNotice(result) {
  const id = result.notice_id;
  if (id && id === displayedNotice && !notice.hidden) return;
  closePdfToolNotice();
  if (!id || seenNotices.has(id)) return;
  const key = `ragi.pdfToolNotice.v1.${id}`;
  try {
    if (window.localStorage.getItem(key)) return;
    window.localStorage.setItem(key, "shown");
  } catch { /* The notice is still shown once per page when browser storage is unavailable. */ }
  seenNotices.add(id);
  displayedNotice = id;
  const details = result.messages.join(" ") || "RAGI detected a change to the local PDF tools.";
  const recommendation = result.tested_available && !result.use_tested
    ? "Open PDF tool settings to switch to the RAGI-tested tools."
    : "Open PDF tool settings for recovery options.";
  notice.hidden = false;
  noticeMessage.textContent = result.state === "unavailable"
    ? `${details} ${recommendation}`
    : details;
}

export function closePdfToolNotice() {
  notice.hidden = true;
  displayedNotice = null;
}

function renderToolStatus(result) {
  toolStatus = result;
  statusCurrent = true;
  sources.disabled = busy;
  installed.checked = !result.use_tested;
  tested.checked = Boolean(result.use_tested);
  tested.disabled = !result.tested_available;
  testedAvailability.hidden = Boolean(result.tested_available);
  const status = [];
  if (result.state === "tested" && !result.use_tested) {
    status.push("Your installed tools already match RAGI’s tested versions.");
  }
  if (result.full_test_passed) {
    status.push("All four samples gave the expected result with the selected tools.");
  } else if (!status.length) {
    status.push(stateLabels[result.state] || "");
  }
  current.textContent = status.join(" ");
  messages.replaceChildren(...result.messages.map(message => {
    const item = document.createElement("li");
    item.textContent = message;
    return item;
  }));
  messages.hidden = !result.messages.length;
  reportAttention(result.state === "unavailable"
    ? "PDF preparation needs attention. Check PDF tools in Status & Settings." : null);
  showNotice(result);
}

export async function refreshPdfToolSettings() {
  if (busy) return;
  const version = ++requestVersion;
  try {
    const result = await apiRequest(path);
    if (version === requestVersion) renderToolStatus(result);
  } catch {
    if (version === requestVersion) {
      statusCurrent = false;
      sources.disabled = true;
      current.textContent = toolStatus
        ? "The current PDF tool status is unavailable. Details below are from the last successful check. Run the sample check to refresh them."
        : "RAGI could not read the PDF tool status. Run the sample check to try again.";
      reportAttention("RAGI could not read the PDF tool status. Choose Test with sample PDFs in Status & Settings.");
    }
  }
}

function setBusy(value) {
  busy = value;
  check.disabled = value;
  sources.disabled = value || !statusCurrent;
  actions.setAttribute("aria-busy", String(value));
}

async function changeTools(url, options, progressMessage, successMessage, failedMessage) {
  if (busy) return;
  ++requestVersion;
  setBusy(true);
  feedback.textContent = progressMessage;
  try {
    const result = await apiRequest(url, options);
    renderToolStatus(result);
    feedback.textContent = successMessage(result);
    return;
  } catch (error) {
    if (toolStatus) {
      installed.checked = !toolStatus.use_tested;
      tested.checked = Boolean(toolStatus.use_tested);
    }
    feedback.textContent = error.message === "ragi_request_failed"
      ? failedMessage
      : userFacingErrorMessage(error.message);
  } finally {
    setBusy(false);
  }
  await refreshPdfToolSettings();
}

check.addEventListener("click", () => changeTools(
  `${path}/check`, {method: "POST"},
  "Checking the selected tools with sample PDFs…",
  result => result.full_test_passed ? "Sample check complete." : "The tools could not complete the sample check. See the details above.",
  "RAGI could not complete the sample check. Try again.",
));
sources.addEventListener("change", event => {
  if (!statusCurrent) return;
  const useTested = event.target.value === "tested";
  return changeTools(path, {
    method: "PUT",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({use_tested: useTested}),
  }, "Changing the selected PDF tools…", result => result.use_tested
    ? "New PDF imports will use the RAGI-tested versions."
    : "New PDF imports will use the installed versions.",
  "RAGI could not change the PDF tools. Try again.");
});
dismiss.addEventListener("click", () => {
  closePdfToolNotice();
  document.querySelector("#status-panel-open").focus();
});
