import { editGuidance } from "/static/topic-guidance.js?v=2";
import {
  configureWikiTopics, initializeWiki, refreshWikiSettings, leaveWiki, notePossibleWikiChange, openReviewedAnswerInWiki
} from "/static/wiki.js?v=0.1.35";
import {
  configureAnswerDetail, configureProjectSelection, initializeChat, refreshChatFromEvent, setSelectedTopics, startProjectChat, topicSelectionProblem
} from "/static/chat.js?v=0.1.45";
import { apiRequest, requestWithCsrf, userFacingErrorMessage } from "/static/security.js?v=0.1.3";
import { refreshReranker } from "/static/reranker-settings.js?v=1";
import { refreshTimeBudgets } from "/static/time-budget-settings.js?v=1";
import { refreshChatSwitches } from "/static/chat-switch-settings.js?v=1";
import { refreshReasoningSettings } from "/static/reasoning-settings.js?v=8";
import { closePdfToolNotice, refreshPdfToolSettings } from "/static/pdf-tool-settings.js?v=5";

import {
  editingWorkspaceClosed, retryStatus, savedSearchNeedsRetry, savedSearchRunning, showStatusControl, systemStatusRows
} from "/static/system-status.js?v=4";

const MAX_CONCURRENT_UPLOADS = 2;
const TERMINAL_JOB_STATES = new Set(["completed", "retryable_failure", "terminal_failure"]);

const status = document.querySelector("#global-status");
const statusPanelOpen = document.querySelector("#status-panel-open");
const statusDrawer = document.querySelector("#status-drawer");
const statusDrawerClose = document.querySelector("#status-drawer-close");
const statusPanelSummary = document.querySelector("#status-panel-summary");
const statusActionFeedback = document.querySelector("#status-action-feedback");
const primaryNavigation = document.querySelector("#primary-navigation");
const topicLibraryGrid = document.querySelector("#topic-library-grid");
const topicsStatus = document.querySelector("#topics-status");
const topicsHelpAnchor = document.querySelector(".topics-help-anchor");
const topicsHelpButton = document.querySelector("#topics-help-button");
const topicsHelp = document.querySelector("#topics-help");
const topicOperationProgress = document.querySelector("[data-topic-operation-progress]");
const topicProjectSelection = document.querySelector("#topic-project-selection");
const topicProjectCount = document.querySelector("#topic-project-selection-count");
const askSelectedProjects = document.querySelector("#ask-selected-projects");
const selectedTopicProjects = new Set();
const newTopicWork = document.querySelector("#new-topic-work");
const topicSwitchDialog = document.querySelector("#topic-switch-dialog");
const confirmTopicSwitch = document.querySelector("#confirm-topic-switch");
const cancelTopicSwitch = document.querySelector("#cancel-topic-switch");
const summary = document.querySelector("#summary");
const statusSummary = document.querySelector("#status-summary");
const recoveryDialog = document.querySelector("#document-recovery-dialog");
const recoveryList = document.querySelector("#document-recovery-list");
const recoveryStatus = document.querySelector("#document-recovery-status");
const closeRecovery = document.querySelector("#close-document-recovery");
const loadMoreUnprocessed = document.querySelector("#load-more-unprocessed");
const recoveryPdfFile = document.querySelector("#recovery-pdf-file");
let recoveryCursor = null;
let recoveryLoadVersion = 0;
let recoveryLoading = false;
let recoveryBusy = false;
let recoveryReplacement = null;
let recoveryTrigger = null;
let recoveryOpenedFromSettings = false;
const recoveryRequestKeys = new Map();
try {
  const saved = JSON.parse(window.sessionStorage.getItem("ragi.documentRecovery.v1") || "[]");
  for (const [identity, intent] of saved) {
    if (typeof identity === "string" && typeof intent?.key === "string"
        && typeof intent.fileIdentity === "string" && typeof intent.lastAttemptAt === "string") {
      recoveryRequestKeys.set(identity, intent);
    }
  }
} catch { /* An unavailable browser store does not block the recovery list. */ }
function saveRecoveryRequestKeys() {
  try {
    window.sessionStorage.setItem("ragi.documentRecovery.v1", JSON.stringify([...recoveryRequestKeys]));
  } catch { /* Keep the same identity in memory if browser storage is unavailable. */ }
}

const uploadForm = document.querySelector("#upload-form");
const documentEditingStatus = document.querySelector("#document-editing-status");
const pdfFile = document.querySelector("#pdf-file");
const uploadResult = document.querySelector("#upload-result");
const queue = document.querySelector("#queue");
const queueProgressStatus = document.querySelector("#queue-progress-status");
const savedDocumentGroups = document.querySelector("#saved-document-groups");
let displayedTopicVersions = null;
const documentList = document.querySelector("#document-list");
const documentEmpty = document.querySelector("#document-empty");
const loadMoreDocuments = document.querySelector("#load-more-documents");
const resetCorpus = document.querySelector("#reset-corpus");
const resetCorpusGuidance = document.querySelector("#reset-corpus-guidance");
const resetCorpusStatus = document.querySelector("#reset-corpus-status");
const corpusMutationStatus = document.querySelector("#corpus-mutation-status");
const learnedPanel = document.querySelector("#learned-retrieval-panel");
const learnedGuidance = document.querySelector("#learned-retrieval-guidance");
const learnedStatus = document.querySelector("#learned-retrieval-status");
const learnedActions = document.querySelector("#learned-retrieval-actions");
const learnedMessage = document.querySelector("#learned-retrieval-message");
const learnedCommands = document.querySelector("#learned-retrieval-commands");
const learnedDiagnostics = learnedPanel.querySelector(".learned-setup");
const checkLearnedProvider = document.querySelector("#check-learned-provider");
const checkOllamaCompatibility = document.querySelector("#check-ollama-compatibility");
const acceptOllamaCompatibility = document.querySelector("#accept-ollama-compatibility");
const ollamaCompatibilityStatus = document.querySelector("#ollama-compatibility-status");
const ollamaCompatibilityIdentities = document.querySelector("#ollama-compatibility-identities");
const knowledgeBodyStartupGuidance = document.querySelector("#knowledge-body-startup-guidance");
const knowledgeBodyStartupGuidanceMessage = document.querySelector("#knowledge-body-startup-guidance-message");
const openKnowledgeBodyInitialization = document.querySelector("#open-knowledge-body-initialization");
const knowledgeBodyStatus = document.querySelector("#knowledge-body-status");
const activeKnowledgeBody = document.querySelector("#active-knowledge-body");
const knowledgeBodyInitialize = document.querySelector("#knowledge-body-initialize");
const knowledgeBodyControls = document.querySelector("#knowledge-body-controls");
const saveKnowledgeBodyControls = document.querySelector("#save-knowledge-body-controls");
const dirtyBodyControls = document.querySelector("#dirty-body-controls");
const savedTopicVersionControls = document.querySelector("#saved-topic-version-controls");
const knowledgeBodyIntegrity = document.querySelector("#knowledge-body-integrity");
const topicVersionDetails = document.querySelector("#topic-version-details");
const corpusResetControls = document.querySelector("#corpus-reset-controls");
const wikiSettings = document.querySelector("#wiki-settings");
const knowledgeBodyName = document.querySelector("#knowledge-body-name");
const savedKnowledgeBody = document.querySelector("#saved-knowledge-body");
const knowledgeBodyProgress = document.querySelector("#knowledge-body-progress");
const knowledgeBodyProgressBar = document.querySelector("#knowledge-body-progress-bar");
const knowledgeBodyProgressStatus = document.querySelector("#knowledge-body-progress-status");
const cancelKnowledgeBodyOperation = document.querySelector("#cancel-knowledge-body-operation");
const checkKnowledgeBodyIntegrity = document.querySelector("#check-knowledge-body-integrity");
const knowledgeBodyIntegrityStatus = document.querySelector("#knowledge-body-integrity-status");
let knowledgeBodyOverview = null;
let topicLibrary = null;
let initialTopicLibraryLoaded = false;
let activeTopicPreparation = null;
let topicRetryPending = false;
let topicPausePending = false;
let topicSaveRefresh = null;
let importingDocuments = false;
const pendingSavedSearches = new Set();
let pendingTopicAction = null;
let activeLifecycleProgress = null;
let activeLifecycleCancellationToken = null;
let lifecyclePollSequence = 0;
let activeUploadBatches = 0;
let documentCursor = null;
let operationalRefresh = null;
let operationalRefreshRequested = false;
let queueRefresh = null;
let queueRefreshVersion = 0;
let learnedReadiness = null;
let statusPanelTrigger = null;
let systemStatus = null;
let renderedSystemRows = null;
let evidenceStatusIssue = null;
let pdfToolsStatusIssue = null;
let liveUpdatesReconnecting = false;
let lastQueueAnnouncement = null;
let ollamaCompatibilityCandidate = null;
let ollamaCompatibilityIdentity = null;

function acceptLearnedReadiness(candidate) {
  if (!candidate) return false;
  const current = learnedReadiness?.preparation;
  const incoming = candidate.preparation;
  if (current && incoming) {
    if (incoming.revision < current.revision) return false;
    if (incoming.revision === current.revision
      && incoming.generation_id !== current.generation_id) return false;
  }
  const wasPreparing = topicSaveWaitingForSearch();
  learnedReadiness = candidate;
  // Search preparation changes the workspace digest, even when it adds no
  // documents. A queue poll can see completion before the job event arrives.
  if (wasPreparing && current?.generation_id === incoming?.generation_id
      && incoming?.state !== "indexing") refreshTopicBeforeSaving();
  renderTopicPreparation();
  updateTopicSaveControls();
  return true;
}

const escapeHtml = (value) => String(value).replace(/[&<>'"]/g, character => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;"
})[character]);

async function api(path, options = {}) {
  return apiRequest(path, options);
}

function renderOllamaCompatibilityIdentity() {
  const compatibility = ollamaCompatibilityIdentity;
  if (!compatibility) {
    ollamaCompatibilityIdentities.replaceChildren();
    return;
  }
  const candidateVersion = ollamaCompatibilityCandidate?.observed_runtime_version
    || compatibility.candidate_runtime_version;
  const installed = compatibility.installed_runtime_version;
  const accepted = compatibility.accepted_runtime_version;
  const rows = [
    ["Configured", compatibility.configured_runtime_version],
    ["Installed", installed || "Could not detect"],
    ["Accepted", accepted || "No additional release accepted"],
    ["Candidate", candidateVersion || "No compatibility check run"],
  ];
  ollamaCompatibilityIdentities.innerHTML = rows.map(([label, value]) => (
    `<div><dt>${escapeHtml(label)}</dt><dd>${escapeHtml(value)}</dd></div>`
  )).join("");
}

function renderOllamaCompatibilityStatus() {
  if (checkOllamaCompatibility.disabled || acceptOllamaCompatibility.disabled) return;
  const identity = ollamaCompatibilityIdentity;
  const provider = learnedReadiness?.provider;
  if (provider?.reason_code === "runtime_behavior_mismatch") {
    acceptOllamaCompatibility.hidden = true;
    ollamaCompatibilityStatus.textContent = provider.recovery_message
      || "The installed Ollama release produced different embeddings for this model.";
  } else if (ollamaCompatibilityCandidate) {
    return;
  } else if (!identity) {
    ollamaCompatibilityStatus.textContent = "Ollama release information could not be loaded.";
  } else if (!identity.installed_runtime_version) {
    ollamaCompatibilityStatus.textContent = "RAGI could not detect the installed Ollama release.";
  } else if ([identity.configured_runtime_version, identity.accepted_runtime_version].includes(identity.installed_runtime_version)
      || (provider?.state === "ready" && provider.observed_runtime_version === identity.installed_runtime_version)) {
    ollamaCompatibilityStatus.textContent = `Ollama ${identity.installed_runtime_version} is admitted for embeddings.`;
  } else {
    ollamaCompatibilityStatus.textContent = "Check whether the installed Ollama release is compatible with the configured embedding model.";
  }
}

function setStatusPanelState(state, summary) {
  statusPanelOpen.dataset.state = state;
  statusPanelOpen.setAttribute("aria-label", `Status and settings: ${summary}`);
  statusPanelSummary.textContent = summary;
}

function openStatusPanel() {
  if (statusDrawer.open) return;
  statusPanelTrigger = document.activeElement;
  statusDrawer.showModal();
  statusPanelOpen.setAttribute("aria-expanded", "true");
  statusDrawerClose.focus();
  Promise.resolve(refreshReasoningSettings()).then(renderSystemStatus);
  refreshTimeBudgets();
  refreshChatSwitches();
  refreshReranker();
  refreshPdfImportMethod();
  if (!wikiSettings.hidden) refreshWikiSettings();
  refreshPdfToolSettings();
}

function closeStatusPanel() {
  if (statusDrawer.open) statusDrawer.close();
}

statusPanelOpen.addEventListener("click", openStatusPanel);
statusDrawerClose.addEventListener("click", closeStatusPanel);
document.querySelector("#pdf-tool-notice-settings").addEventListener("click", () => {
  closePdfToolNotice();
  statusPanelOpen.focus();
  openStatusPanel();
  document.querySelector("#pdf-tool-title").focus();
});
openKnowledgeBodyInitialization.addEventListener("click", openStatusPanel);
statusDrawer.addEventListener("close", () => {
  statusPanelOpen.setAttribute("aria-expanded", "false");
  if (statusPanelTrigger?.focus) statusPanelTrigger.focus();
  statusPanelTrigger = null;
});
window.addEventListener("ragi:reasoning-access", ({detail}) => {
  if (systemStatus?.health?.semantic_provider_ready !== detail.ready ||
      systemStatus?.health?.semantic_provider_failure_code !== detail.failure_code) {
    scheduleOperationalRefresh().catch(() => {});
  }
});
window.addEventListener("ragi:reasoning-model-changed", () => {
  refreshTimeBudgets();
  refreshChatSwitches();
  scheduleOperationalRefresh().catch(() => {});
});
window.addEventListener("ragi:reranker-changed", () => scheduleOperationalRefresh().catch(() => {}));
window.addEventListener("ragi:wiki-changed", () => scheduleOperationalRefresh().catch(() => {}));
window.addEventListener("ragi:evidence-profile-attention", event => {
  evidenceStatusIssue = event.detail?.message;
  renderSystemStatus();
});
window.addEventListener("ragi:pdf-tools-attention", event => {
  pdfToolsStatusIssue = event.detail?.message;
  renderSystemStatus();
});

async function refresh() {
  const topicRequest = api("/api/v1/topics").catch(error => ({error})).then(library => {
    configureChatTopics(library);
    return library;
  });
  const [health, figures, bodies, topics, lifecycleTransactions, ollamaIdentity] = await Promise.all([
    api("/api/v1/health").catch(error => ({error})),
    api("/api/v1/repository/summary").catch(error => ({error})),
    api("/api/v1/knowledge-bodies").catch(error => ({error})),
    topicRequest,
    api("/api/v1/knowledge-bodies/transactions").catch(() => []),
    api("/api/v1/learned-retrieval/ollama-compatibility/status").catch(() => null),
  ]);
  ollamaCompatibilityIdentity = ollamaIdentity;
  activeLifecycleProgress = [...lifecycleTransactions].reverse().find(
    item => ["pending", "running"].includes(item.status)
  ) || null;
  const topicStateReady = !bodies?.error;
  if (topicStateReady) {
    renderKnowledgeBodies(bodies);
  } else {
    knowledgeBodyOverview = null;
    activeKnowledgeBody.innerHTML = "";
    knowledgeBodyInitialize.hidden = true;
    knowledgeBodyControls.hidden = true;
    knowledgeBodyIntegrity.hidden = true;
    knowledgeBodyStartupGuidance.hidden = true;
    topicVersionDetails.hidden = true;
    knowledgeBodyStatus.textContent = userFacingErrorMessage(bodies.error.message);
  }
  activeTopicPreparation = {
    bodyId: bodies?.active_pointer?.body_id,
    generationId: figures.active_corpus_generation_id,
  };
  renderTopics(topics);
  if (activeLifecycleProgress || !activeLifecycleCancellationToken) renderLifecycleProgress(activeLifecycleProgress);
  if (health?.learned_retrieval) acceptLearnedReadiness(health.learned_retrieval);
  if (ollamaCompatibilityCandidate && (
    ollamaCompatibilityCandidate.observed_runtime_version !== ollamaIdentity?.installed_runtime_version
    || ollamaCompatibilityCandidate.profile_digest !== ollamaIdentity?.profile_digest
    || learnedReadiness?.provider?.reason_code === "runtime_behavior_mismatch"
  )) {
    ollamaCompatibilityCandidate = null;
    acceptOllamaCompatibility.hidden = true;
  }
  renderOllamaCompatibilityIdentity();
  renderOllamaCompatibilityStatus();
  if (!health.error) configureAnswerDetail(health);
  const contextInventoryJob = await currentContextInventoryJob(health, figures, topics);
  systemStatus = {health, figures, bodies, topics, contextInventoryJob};
  const editingClosed = editingWorkspaceClosed(systemStatus);
  const wikiSettingsWereHidden = wikiSettings.hidden;
  wikiSettings.hidden = editingClosed;
  if (wikiSettingsWereHidden && !editingClosed && statusDrawer.open) refreshWikiSettings();
  corpusResetControls.hidden = editingClosed;
  renderSystemStatus();
  renderLearnedReadiness(learnedReadiness);
  renderLibrarySummary(figures, topics, editingClosed);
}

function renderLibrarySummary(figures, topics, editingClosed) {
  const unavailable = '<div class="guidance">Library counts are unavailable.</div>';
  const metrics = [
    [figures.document_count, "Documents"], [figures.source_leaf_count, "Source leaves"],
    [figures.wiki_entry_count, "Wiki entries"], [figures.verified_claim_count, "Verified claims"],
    [figures.waiting_ingestion_count, "Waiting"], [figures.processing_ingestion_count, "Processing"],
    [figures.attention_ingestion_count, "Not processed"]
  ];
  const metricLabel = (label, value) => label === "Not processed"
    ? `<button type="button" class="summary-recovery-link" data-action="show-unprocessed" aria-haspopup="dialog" aria-controls="document-recovery-dialog" aria-label="Not processed documents: ${escapeHtml(value)}">${escapeHtml(label)}</button>`
    : escapeHtml(label);
  summary.innerHTML = figures.error ? unavailable : metrics.map(([value, label]) =>
    `<div class="summary-item"><dt>${metricLabel(label, value)}</dt><dd>${escapeHtml(value)}</dd></div>`
  ).join("");
  document.querySelector("#library-summary-title").textContent = editingClosed
    ? "Saved library summary" : "Editing workspace summary";
  document.querySelector("#library-summary-scope").hidden = !editingClosed || Boolean(topics.error) || !topics.cards.length;
  let drawerMetrics = metrics;
  if (editingClosed && !topics.error) {
    const cards = topics.cards;
    drawerMetrics = [
      [cards.length, "Saved topics"],
      [cards.reduce((total, card) => total + card.counts.document_count, 0), "Documents"],
      [cards.reduce((total, card) => total + card.counts.wiki_entry_count, 0), "Wiki entries"],
    ];
  }
  statusSummary.innerHTML = (editingClosed ? topics.error : figures.error) ? unavailable : drawerMetrics.map(([value, label]) =>
    `<div class="status-summary-item"><dt>${metricLabel(label, value)}</dt><dd>${escapeHtml(value)}</dd></div>`
  ).join("");
}

async function currentContextInventoryJob(health, figures, topics) {
  const reading = health.hierarchical_document_reading;
  const generationId = figures.active_corpus_generation_id;
  if (!generationId || health.editing_closed || topics.editing_closed || topics.active_topic_paused
      || reading?.activation !== "ordinary_guarded" || reading.state !== "not_ready"
      || reading.limitation_code === "hierarchical_document_executor_not_connected") return null;
  const jobs = await api("/api/v1/jobs").catch(() => []);
  return jobs.find(job => job.kind === "context_inventory" && job.generation_id === generationId
    && job.component_profile_digest === reading.accounting_profile_digest) || null;
}

function renderSystemStatus() {
  if (!systemStatus) return;
  const {warnings, activity, details} = systemStatusRows(systemStatus, {
    activeLifecycleProgress, pendingSavedSearches, learned: learnedReadiness,
    reasoningSettingsAvailable: !document.querySelector("#reasoning-settings").hidden,
  });
  if (evidenceStatusIssue && !systemStatus.health.error) {
    warnings.push(["evidence", "Evidence settings", evidenceStatusIssue,
      showStatusControl("Open evidence recovery", "#restore-evidence-profile")]);
  }
  if (pdfToolsStatusIssue && !systemStatus.health.error) {
    warnings.push(["pdf-tools", "PDF tools", pdfToolsStatusIssue,
      showStatusControl("Open PDF tools", "#pdf-tool-check")]);
  }
  if (liveUpdatesReconnecting && !systemStatus.health.error) {
    activity.push(["updates", "Live updates", "Reconnecting automatically.", retryStatus]);
  }

  const renderRow = ([id, label, message, action], state = "") => {
    const card = action?.card;
    const actionLabel = card ? `${action.label} for ${card.title}` : action?.label;
    const actionMarkup = action
      ? `<button class="secondary-button health-action" type="button" data-health-action="${escapeHtml(action.kind)}" data-target="${escapeHtml(action.target || "")}" data-job-id="${escapeHtml(action.jobId || "")}" ${card ? `data-body-id="${escapeHtml(card.body_id)}" data-version-id="${escapeHtml(card.selected_version_id)}"` : ""} aria-label="${escapeHtml(actionLabel)}">${escapeHtml(action.label)}</button>`
      : "";
    return `<div class="health-state ${state}" data-health-row="${escapeHtml(id)}"><strong>${escapeHtml(label)}</strong> <span class="health-detail">${escapeHtml(message)}${actionMarkup}</span></div>`;
  };
  const rows = JSON.stringify([warnings, activity, details]);
  if (rows === renderedSystemRows) return;
  renderedSystemRows = rows;
  const open = status.querySelector(".health-details")?.open;
  const focusedRow = document.activeElement?.closest("[data-health-row]")?.dataset.healthRow;
  const focusedDetails = document.activeElement === status.querySelector(".health-details > summary");
  status.innerHTML = warnings.map(row => renderRow(row, "is-degraded")).join("")
    + activity.map(row => renderRow(row)).join("")
    + (details.length ? `<details class="health-details"${open ? " open" : ""}><summary>Service details</summary>${details.map(row => renderRow(row)).join("")}</details>` : "");
  if (focusedRow) {
    const replacement = status.querySelector(`[data-health-row="${CSS.escape(focusedRow)}"] button`);
    (replacement || statusDrawerClose).focus({preventScroll: true});
  } else if (focusedDetails) {
    status.querySelector(".health-details > summary")?.focus({preventScroll: true});
  }
  const count = warnings.length;
  setStatusPanelState(count ? "degraded" : "ready", count
    ? `${count} ${count === 1 ? "item needs" : "items need"} attention`
    : "No system warnings");
}

status.addEventListener("click", async event => {
  const button = event.target.closest("button[data-health-action]");
  if (!button || button.disabled) return;
  const {healthAction, target} = button.dataset;
  statusActionFeedback.textContent = "";
  if (healthAction === "show-control") {
    const control = document.querySelector(target);
    if (!control) return;
    for (let element = control; element; element = element.parentElement) {
      if (element.tagName === "DETAILS") element.open = true;
    }
    const focusTarget = !control.disabled && !control.closest("[hidden]") ? control
      : control.closest("details")?.querySelector("summary") || control.closest("section")?.querySelector("h3");
    if (!focusTarget) return;
    if (focusTarget.tagName === "H3") focusTarget.tabIndex = -1;
    focusTarget.scrollIntoView({block: "nearest"});
    focusTarget.focus({preventScroll: true});
  } else if (healthAction === "open-topics") {
    const topicsTab = document.querySelector("#topics-tab");
    statusPanelTrigger = topicsTab;
    closeStatusPanel();
    topicsTab.click();
  } else if (healthAction === "open-document-recovery") {
    await openDocumentRecovery(statusPanelOpen);
  } else {
    button.disabled = true;
    try {
      if (healthAction === "prepare-saved-search") {
        statusActionFeedback.textContent = "Requesting saved search preparation…";
        statusActionFeedback.textContent = await prepareTopicSavedSearch(button);
      } else if (healthAction === "retry-job") {
        await api(`/api/v1/jobs/${encodeURIComponent(button.dataset.jobId)}/retry`, {method: "POST"});
        await scheduleOperationalRefresh();
        statusActionFeedback.textContent = "Preparation queued.";
      } else {
        statusActionFeedback.textContent = "Checking system status…";
        await scheduleOperationalRefresh();
        statusActionFeedback.textContent = systemStatus?.health.error || systemStatus?.health.api_ready === false
          ? "RAGI is still unreachable. Check the Terminal window running RAGI."
          : "System status updated.";
      }
    } catch (error) {
      statusActionFeedback.textContent = userFacingErrorMessage(error.message);
    } finally {
      button.disabled = false;
    }
  }
});

function renderKnowledgeBodies(overview) {
  const scopeChanged = knowledgeBodyOverview?.editing_closed !== overview.editing_closed;
  knowledgeBodyOverview = overview;
  const pointer = overview.active_pointer;
  const startup = overview.startup.state;
  const initializationRequired = ["empty_uninitialized", "legacy_initialization_required"].includes(startup);
  knowledgeBodyInitialize.hidden = !initializationRequired;
  knowledgeBodyControls.hidden = !pointer;
  saveKnowledgeBodyControls.hidden = Boolean(overview.editing_closed);
  dirtyBodyControls.hidden = Boolean(overview.editing_closed);
  if (scopeChanged) savedTopicVersionControls.open = !overview.editing_closed;
  savedTopicVersionControls.hidden = Boolean(overview.editing_closed && !overview.saved_versions.length);
  knowledgeBodyIntegrity.hidden = !((pointer && !overview.editing_closed)
    || ["recovery_required", "recovering"].includes(startup) || overview.startup.degraded_reasons?.length);
  topicVersionDetails.hidden = !pointer || overview.editing_closed;
  knowledgeBodyStartupGuidance.hidden = !initializationRequired;
  updateLibraryControls();
  if (startup === "legacy_initialization_required") {
    knowledgeBodyStartupGuidanceMessage.textContent = "RAGI needs a clean body before it can process documents or questions. Open Status & Settings and choose Initialize clean body. RAGI will ask for confirmation before moving the existing development corpus, Wiki, and question graph to the Recycle Bin.";
  } else if (startup === "empty_uninitialized") {
    knowledgeBodyStartupGuidanceMessage.textContent = "RAGI needs a clean body before it can process documents or questions. Open Status & Settings and choose Initialize clean body to start this new library.";
  } else {
    knowledgeBodyStartupGuidanceMessage.textContent = "";
  }
  if (!pointer) {
    activeKnowledgeBody.innerHTML = "";
    knowledgeBodyStatus.textContent = startup === "legacy_initialization_required"
      ? "Existing development data must be sent to the Recycle Bin before a clean body can start."
      : "No body of knowledge is active yet.";
    return;
  }
  const selectedVersion = savedKnowledgeBody.value;
  savedKnowledgeBody.innerHTML = '<option value="">Choose a saved body</option>' + overview.saved_versions.map(item => `<option value="${escapeHtml(`${item.body_id}|${item.version_id}`)}">${escapeHtml(item.display_name)} · ${escapeHtml(new Date(item.created_at).toLocaleString())} · ${item.document_count} documents · ${item.wiki_entry_count} Wiki entries</option>`).join("");
  savedKnowledgeBody.value = selectedVersion;
  updateLibraryControls();
  if (overview.editing_closed) {
    activeKnowledgeBody.innerHTML = "";
    knowledgeBodyStatus.textContent = "In Topics, choose Modify topic or New topic to open an editing workspace.";
    knowledgeBodyName.disabled = true;
    knowledgeBodyName.value = "";
    return;
  }
  const currentSaved = overview.saved_versions.find(item => item.version_id === pointer.base_saved_body_version_id);
  const modified = overview.modified ?? true;
  const degradation = overview.startup.degraded_reasons?.length
    ? " Its previous Wiki was invalid, so RAGI retained it for recovery and is using fresh retrieval with an empty Wiki."
    : "";
  knowledgeBodyStatus.textContent = `${currentSaved?.display_name || "Unsaved body"} is active${modified ? " with unsaved changes" : " and matches its saved version"}.${degradation}`;
  const retained = overview.startup.retained_recovery_relative_paths?.length
    ? `<div><dt>Retained recovery</dt><dd>${escapeHtml(overview.startup.retained_recovery_relative_paths.join(", "))}</dd></div>`
    : "";
  activeKnowledgeBody.innerHTML = `<div><dt>Name</dt><dd>${escapeHtml(currentSaved?.display_name || "Not saved yet")}</dd></div><div><dt>Body</dt><dd>${escapeHtml(pointer.body_id)}</dd></div><div><dt>Working instance</dt><dd>${escapeHtml(pointer.working_instance_id)}</dd></div><div><dt>Version</dt><dd>${escapeHtml(pointer.base_saved_body_version_id || "Unsaved")}</dd></div><div><dt>Parent version</dt><dd>${escapeHtml(pointer.parent_version_id || "None")}</dd></div><div><dt>Branch point</dt><dd>${escapeHtml(pointer.branch_point_version_id || "None")}</dd></div><div><dt>State</dt><dd>${modified ? "Modified" : "Saved"}</dd></div>${retained}`;
  knowledgeBodyName.disabled = Boolean(currentSaved);
  knowledgeBodyName.value = currentSaved?.display_name || knowledgeBodyName.value;
}

function topicCountsMarkup(counts, label = "") {
  const labelMarkup = label ? `<p class="topic-counts-label">${escapeHtml(label)}</p>` : "";
  return `${labelMarkup}<dl class="topic-counts"><div><dt>${counts.document_count === 1 ? "Document" : "Documents"}</dt><dd>${escapeHtml(counts.document_count)}</dd></div><div><dt>${counts.wiki_entry_count === 1 ? "Wiki entry" : "Wiki entries"}</dt><dd>${escapeHtml(counts.wiki_entry_count)}</dd></div></dl>`;
}

function topicPreviewMarkup(preview, title) {
  if (preview?.state === "ready" && preview.resource_path) {
    return `<img class="topic-preview" src="${escapeHtml(preview.resource_path)}" alt="" loading="lazy">`;
  }
  const fallback = preview?.state === "failed"
    ? "Graph preview needs attention"
    : preview?.state === "stale"
    ? "Graph preview will be refreshed"
    : "Graph preview not available yet";
  return `<div class="topic-preview topic-preview-fallback" role="img" aria-label="${escapeHtml(fallback)} for ${escapeHtml(title)}"><span aria-hidden="true">○ · ○ · ○</span><small>${escapeHtml(fallback)}</small></div>`;
}

function topicPauseMarkup(bodyId, paused) {
  const id = escapeHtml(bodyId);
  const noteId = `topic-pause-note-${id}`;
  const note = "Frees memory used for search and pauses background work on this topic. Unsaved edits stay in place. Chat can still search ticked saved topics.";
  return `<div class="topic-pause-control">
    <button type="button" class="secondary-button pill-button" data-topic-pause="${id}" aria-describedby="${noteId}">${paused ? "Resume modifications" : "Pause modifications"}</button>
    <button type="button" class="topics-help-button" data-topic-pause-help="${id}" aria-label="Help with pausing" aria-describedby="${noteId}" aria-controls="${noteId}" aria-expanded="false"><span aria-hidden="true">i</span></button>
    <p id="${noteId}" class="topics-help topic-pause-note" role="tooltip" hidden>${note}</p>
  </div>`;
}

function refreshTopicBeforeSaving() {
  if (topicSaveRefresh) return;
  topicSaveRefresh = scheduleOperationalRefresh().catch(error => {
    topicsStatus.textContent = userFacingErrorMessage(error.message);
  }).finally(() => {
    topicSaveRefresh = null;
    updateTopicSaveControls();
  });
}

function topicSaveWaitingForSearch() {
  const preparation = learnedReadiness?.preparation;
  return Boolean(!topicLibrary?.active_topic_paused
    && activeTopicPreparation?.bodyId
    && activeTopicPreparation.bodyId === knowledgeBodyOverview?.active_pointer?.body_id
    && activeTopicPreparation.generationId
    && activeTopicPreparation.generationId === preparation?.generation_id
    && preparation.state === "indexing"
    && preparation.components.some(component =>
      ["queued", "leased", "running"].includes(component.active_job?.state)
    ));
}

function updateTopicSaveControls() {
  const preparingFiles = Boolean(activeUploadBatches || importingDocuments);
  const waiting = Boolean(preparingFiles || topicSaveRefresh || topicSaveWaitingForSearch());
  document.querySelector("#topic-import-note").hidden = !preparingFiles;
  const busy = Boolean(activeLifecycleCancellationToken || activeLifecycleProgress || topicPausePending);
  topicLibraryGrid.querySelectorAll('[data-topic-action="save-active"], [data-topic-action="save-unsaved"]')
    .forEach(button => { button.disabled = busy || waiting; });
  document.querySelector("#save-knowledge-body").disabled =
    busy || waiting || Boolean(knowledgeBodyOverview?.editing_closed);
  document.querySelector("#save-preparation-note").hidden = !waiting;
}

function renderTopicLifecycleProgress(view) {
  activeLifecycleProgress = view;
  const topicOperation = ["save", "load", "new_body", "end_modifications"].includes(view?.operation);
  const runningTopicOperation = topicOperation && ["pending", "running"].includes(view.status);
  const controlsBusy = runningTopicOperation || topicPausePending;
  const paused = Boolean(topicLibrary?.active_topic_paused);
  topicLibraryGrid.querySelectorAll("button[data-topic-action]").forEach(button => {
    const {topicAction, versionId} = button.dataset;
    const preparingSavedSearch = topicAction === "prepare-saved-search" && pendingSavedSearches.has(versionId);
    const needsEditing = !["end", "save-active", "save-unsaved", "prepare-saved-search"].includes(topicAction);
    button.disabled = controlsBusy || (paused && needsEditing)
      || preparingSavedSearch || (topicAction === "retry-preparation" && topicRetryPending);
    if (topicAction === "prepare-saved-search") {
      const label = preparingSavedSearch ? "Preparing saved search…" : button.dataset.readyLabel;
      if (button.textContent !== label) button.textContent = label;
    }
  });
  updateTopicSaveControls();
  newTopicWork.disabled = controlsBusy || paused;
  topicLibraryGrid.querySelectorAll("button[data-topic-pause]").forEach(button => {
    button.disabled = runningTopicOperation;
    button.setAttribute("aria-disabled", String(controlsBusy));
  });
  topicOperationProgress.hidden = !runningTopicOperation;
  if (!runningTopicOperation) return;

  const byteCount = Number(view.byte_count || 0);
  const completedBytes = Number(view.completed_byte_count || 0);
  const fileCount = Number(view.file_count || 0);
  const completedFiles = Number(view.completed_file_count || 0);
  const stage = String(view.stage || "starting");
  const measuredTotal = stage === "copying"
    ? (byteCount > 0 ? byteCount : fileCount)
    : 0;
  const measuredCompleted = byteCount > 0 ? completedBytes : completedFiles;
  const percent = measuredTotal > 0
    ? Math.min(100, Math.round((measuredCompleted / measuredTotal) * 100))
    : null;
  const operationLabel = {
    save: "Saving topic",
    load: "Loading topic",
    new_body: "Starting new topic",
    end_modifications: "Ending modifications",
  }[view.operation];
  const stageLabel = {
    starting: "Starting",
    validating: "Checking the topic files",
    copying: view.operation === "load" ? "Restoring topic files" : "Copying topic files",
    publishing: "Publishing the saved topic",
    projecting: "Creating the graph preview",
    switching: "Finalizing the topic switch",
    reopening: "Opening the selected topic",
    recycling: "Cleaning up the previous working copy",
  }[stage] || stage.replaceAll("_", " ");
  topicOperationProgress.querySelector("[data-topic-progress-summary]").textContent = `${operationLabel} · ${stageLabel}${percent === null ? "" : ` · ${percent}%`}`;
  const bar = topicOperationProgress.querySelector("[data-topic-progress-bar]");
  if (measuredTotal > 0) {
    bar.max = measuredTotal;
    bar.value = measuredCompleted;
  } else {
    bar.removeAttribute("max");
    bar.removeAttribute("value");
  }
  const fileDetail = fileCount > 0
    ? `${completedFiles.toLocaleString()} of ${fileCount.toLocaleString()} files`
    : {
        save: "Preparing the saved topic package",
        load: "Preparing the selected topic",
        new_body: "Preparing a new empty topic",
      }[view.operation];
  const byteDetail = byteCount > 0
    ? ` · ${formatBytes(completedBytes)} of ${formatBytes(byteCount)}`
    : "";
  const startedAt = Date.parse(view.started_at || "");
  const elapsedSeconds = Number.isFinite(startedAt)
    ? Math.max(0, Math.floor((Date.now() - startedAt) / 1000))
    : null;
  const elapsedDetail = elapsedSeconds === null ? "" : ` · Elapsed ${elapsedSeconds < 60
    ? `${elapsedSeconds}s`
    : `${Math.floor(elapsedSeconds / 60)}m ${elapsedSeconds % 60}s`}`;
  topicOperationProgress.querySelector("[data-topic-progress-detail]").textContent = `${fileDetail}${byteDetail}${elapsedDetail}`;
}

let topicsHelpPinned = false;
function setTopicsHelpOpen(open) {
  topicsHelp.hidden = !open;
  topicsHelpButton.setAttribute("aria-expanded", String(open));
}
function closeTopicsHelp() {
  topicsHelpPinned = false;
  setTopicsHelpOpen(false);
}
topicsHelpButton.addEventListener("pointerenter", event => {
  if (event.pointerType === "mouse") setTopicsHelpOpen(true);
});
topicsHelpAnchor.addEventListener("pointerleave", () => {
  if (!topicsHelpPinned && !topicsHelpButton.matches(":focus-visible")) closeTopicsHelp();
});
topicsHelpButton.addEventListener("focus", () => {
  if (topicsHelpButton.matches(":focus-visible")) setTopicsHelpOpen(true);
});
topicsHelpButton.addEventListener("blur", closeTopicsHelp);
topicsHelpButton.addEventListener("click", () => {
  topicsHelpPinned = !topicsHelpPinned;
  setTopicsHelpOpen(topicsHelpPinned);
});
document.addEventListener("pointerdown", event => {
  if (!topicsHelp.hidden && !topicsHelpAnchor.contains(event.target)) closeTopicsHelp();
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !topicsHelp.hidden) closeTopicsHelp();
});

let openTopicPauseHelp = null;
let topicPauseHelpPinned = false;

function closeTopicPauseHelp() {
  if (!openTopicPauseHelp) return;
  openTopicPauseHelp.querySelector(".topic-pause-note").hidden = true;
  openTopicPauseHelp.querySelector("[data-topic-pause-help]").setAttribute("aria-expanded", "false");
  openTopicPauseHelp = null;
  topicPauseHelpPinned = false;
}

function showTopicPauseHelp(control) {
  if (openTopicPauseHelp === control) return;
  closeTopicPauseHelp();
  openTopicPauseHelp = control;
  control.querySelector(".topic-pause-note").hidden = false;
  control.querySelector("[data-topic-pause-help]").setAttribute("aria-expanded", "true");
}

topicLibraryGrid.addEventListener("pointerover", event => {
  const control = event.target.closest(".topic-pause-control");
  if (event.pointerType === "mouse" && control && !control.contains(event.relatedTarget)) {
    showTopicPauseHelp(control);
  }
});
topicLibraryGrid.addEventListener("pointerout", event => {
  if (!openTopicPauseHelp || topicPauseHelpPinned || event.pointerType !== "mouse") return;
  if (openTopicPauseHelp.contains(event.target) && !openTopicPauseHelp.contains(event.relatedTarget)
      && !openTopicPauseHelp.querySelector(":focus-visible")) closeTopicPauseHelp();
});
topicLibraryGrid.addEventListener("focusin", event => {
  const control = event.target.closest(".topic-pause-control");
  if (control && event.target.matches(":focus-visible")) showTopicPauseHelp(control);
});
topicLibraryGrid.addEventListener("focusout", event => {
  if (openTopicPauseHelp?.contains(event.target) && !openTopicPauseHelp.contains(event.relatedTarget)) {
    closeTopicPauseHelp();
  }
});
document.addEventListener("pointerdown", event => {
  if (openTopicPauseHelp && !openTopicPauseHelp.contains(event.target)) closeTopicPauseHelp();
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape") closeTopicPauseHelp();
});

async function loadSavedDocumentList(card, content) {
  content.textContent = "Loading documents…";
  try {
    const path = `/api/v1/topics/${encodeURIComponent(card.body_id)}/${encodeURIComponent(card.selected_version_id)}/documents`;
    const names = await api(path);
    if (!content.isConnected) return;
    if (!names.length) {
      content.textContent = "No documents in this saved version.";
      return;
    }
    const list = document.createElement("ul");
    for (const name of names) {
      const item = document.createElement("li");
      item.textContent = name;
      list.append(item);
    }
    content.replaceChildren(list);
  } catch {
    if (!content.isConnected) return;
    content.textContent = "Could not read the saved document list. ";
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "secondary-button";
    retry.textContent = "Retry";
    retry.addEventListener("click", () => loadSavedDocumentList(card, content));
    content.append(retry);
  }
}

async function showSelectedDocuments() {
  if (primaryNavigation.dataset.activeView !== "documents") return;
  const available = topicLibrary?.selected_wiki_enabled ?? topicLibrary?.project_selection_enabled;
  const saved = available ? topicLibrary.cards : [];
  const browsing = selectedTopicProjects.size === 0;
  const cards = browsing ? saved : saved.filter(card => selectedTopicProjects.has(card.body_id));
  const key = JSON.stringify([browsing, cards.map(card => [card.body_id, card.selected_version_id])]);
  if (key === displayedTopicVersions) return;
  displayedTopicVersions = key;
  savedDocumentGroups.replaceChildren();
  savedDocumentGroups.closest("section").hidden = cards.length === 0;
  document.querySelector("#selected-documents-title").textContent = browsing
    ? "Documents in saved topics" : "Documents in selected topics";
  for (const card of cards) {
    const group = document.createElement(browsing ? "details" : "section");
    const heading = document.createElement(browsing ? "summary" : "h4");
    heading.textContent = `${card.title} (${card.counts.document_count})`;
    const content = document.createElement("div");
    group.append(heading, content);
    savedDocumentGroups.append(group);
    if (browsing) {
      group.addEventListener("toggle", () => {
        if (group.open && !content.hasChildNodes()) loadSavedDocumentList(card, content);
      });
    } else {
      await loadSavedDocumentList(card, content);
      if (displayedTopicVersions !== key || !group.isConnected) return;
    }
  }
}

function updateTopicProjectSelection() {
  showSelectedDocuments();
  const count = selectedTopicProjects.size;
  topicProjectCount.textContent = `${count} ${count === 1 ? "topic" : "topics"} selected`;
  if (topicLibrary?.editing_closed) {
    documentEditingStatus.textContent = "Choose Modify topic or New topic in Topics to add documents.";
  }
  const chatEnabled = Boolean(topicLibrary?.project_selection_enabled);
  const damaged = topicLibrary?.cards?.find(c => c.guidance_damaged && selectedTopicProjects.has(c.body_id));
  if (damaged) topicProjectCount.textContent += `. Deselect “${damaged.title}” to ask about other Topics.`;
  const problem = count && !damaged && topicLibrary?.full_text_chat ? topicSelectionProblem() : "";
  if (problem) topicProjectCount.textContent += ". " + problem;
  askSelectedProjects.disabled = count === 0 || !chatEnabled || Boolean(damaged || problem);
  askSelectedProjects.hidden = !chatEnabled;
  configureWikiTopics(topicLibrary?.cards || [], Boolean(
    topicLibrary?.selected_wiki_enabled ?? topicLibrary?.project_selection_enabled
  ), selectedTopicProjects, Boolean(topicLibrary?.editing_closed));
}

function topicPreparationMarkup(bodyId) {
  return `<div class="topic-card-preparation" data-topic-preparation="${escapeHtml(bodyId)}" role="status" hidden><strong></strong><span data-topic-preparation-summary></span><div class="topic-card-preparation-progress" aria-live="off" hidden><span></span><progress aria-label="Search preparation"></progress></div><button type="button" class="secondary-button pill-button" data-topic-action="retry-preparation" hidden>Retry preparation</button></div>`;
}

function renderTopicPreparation() {
  const notice = topicLibraryGrid.querySelector("[data-topic-preparation]");
  if (!notice) return;
  const preparation = learnedReadiness?.preparation;
  const state = preparation?.state;
  notice.hidden = topicLibrary.active_topic_paused
    || notice.dataset.topicPreparation !== activeTopicPreparation?.bodyId
    || preparation?.generation_id !== activeTopicPreparation?.generationId
    || !["indexing", "failed", "blocked"].includes(state);
  if (notice.hidden) return;

  const running = preparation.components.filter(component =>
    ["leased", "running"].includes(component.active_job?.state)
  );
  const [label, explanation] = state === "failed"
    ? ["Preparation failed", "A search build stopped. Open Status & Settings for details."]
    : state === "blocked"
      ? ["Preparation blocked", "Open Status & Settings to check what search preparation needs."]
      : [running.length ? "Work underway" : "Work queued", "Regular Chat is waiting for this working copy to be ready for search."];
  const title = notice.querySelector("strong");
  if (title.textContent !== label) title.textContent = label;
  const summary = notice.querySelector("[data-topic-preparation-summary]");
  const message = topicSaveWaitingForSearch()
    ? "You can save when search preparation finishes. " + explanation
    : explanation;
  if (summary.textContent !== message) summary.textContent = message;
  const retry = notice.querySelector('[data-topic-action="retry-preparation"]');
  retry.hidden = state !== "failed" || !preparation.components.some(component => component.retryable_job);

  const progress = running.find(component => component.kind === "dense" && component.progress)?.progress
    || running.find(component => component.progress)?.progress;
  const details = notice.querySelector(".topic-card-preparation-progress");
  details.hidden = !progress;
  if (!progress) return;

  const stage = preparationStageLabels[progress.stage] || "Preparing search";
  const completed = progress.completed_units.toLocaleString();
  const count = progress.total_units == null
    ? completed
    : `${completed} of ${progress.total_units.toLocaleString()}`;
  const caption = `${stage} · ${count} ${progress.unit}`;
  const progressLabel = details.querySelector("span");
  if (progressLabel.textContent !== caption) progressLabel.textContent = caption;

  const bar = details.querySelector("progress");
  bar.setAttribute("aria-label", stage);
  if (progress.total_units == null) {
    bar.removeAttribute("value");
  } else {
    bar.max = progress.total_units;
    bar.value = progress.completed_units;
  }
}

function topicEditingActions(bodyId, paused, saveAction = "") {
  return `<button type="button" class="secondary-button pill-button" data-topic-action="end">End modifications</button><div class="topic-editing-controls">${topicPauseMarkup(bodyId, paused)}${saveAction}</div>`;
}

function configureChatTopics(library) {
  const cards = library?.cards ?? null;
  const activeId = cards?.find(card => card.is_active)?.body_id ?? null;
  configureProjectSelection(cards, Boolean(library?.project_selection_enabled),
    activeId, Boolean(library?.active_topic_paused), Boolean(library?.single_chat_enabled), Boolean(library?.full_text_chat));
}

function renderTopics(library) {
  topicLibraryGrid.setAttribute("aria-busy", "false");
  closeTopicPauseHelp();
  if (library?.error) {
    topicLibrary = null;
    showSelectedDocuments();
    configureChatTopics(library);
    topicLibraryGrid.innerHTML = "";
    topicProjectSelection.hidden = true;
    topicsStatus.textContent = userFacingErrorMessage(library.error.message);
    return;
  }
  topicLibrary = library;
  const paused = Boolean(library.active_topic_paused);
  const editingClosed = Boolean(library.editing_closed);
  if (!initialTopicLibraryLoaded) {
    initialTopicLibraryLoaded = true;
    if (editingClosed && library.cards.length && !window.sessionStorage.getItem("ragi.activeView.v1")) {
      activatePrimaryView(document.querySelector("#topics-tab"));
    }
  }
  topicsStatus.textContent = editingClosed ? "No topic open for editing." : paused ? "Modifications paused." : "";
  uploadForm.hidden = paused || editingClosed;
  documentList.closest("section").hidden = editingClosed;
  queue.closest("section").hidden = editingClosed;
  documentEditingStatus.hidden = !uploadForm.hidden;
  documentEditingStatus.textContent = editingClosed
    ? "Choose Modify topic or New topic in Topics to add documents."
    : "Resume modifications in Topics to add documents.";
  const focusAttribute = ["data-topic-project", "data-topic-pause", "data-topic-pause-help"]
    .find(attribute => document.activeElement?.hasAttribute(attribute));
  const focusId = focusAttribute ? document.activeElement.getAttribute(focusAttribute) : null;
  const scopedEnabled = Boolean(library.selected_wiki_enabled ?? library.project_selection_enabled);
  topicProjectSelection.hidden = !scopedEnabled || !library.cards.length;
  configureChatTopics(library);
  const cards = [];
  if (library.unsaved_work) {
    const unsaved = library.unsaved_work;
    cards.push(`<article class="topic-card is-active is-modified" aria-labelledby="unsaved-topic-title"><div class="topic-card-state">${paused ? '<span class="topic-paused-badge">Paused</span>' : "<span>Active</span>"}<span>Unsaved</span></div>${topicPreviewMarkup(unsaved.preview, unsaved.title)}<div class="topic-card-body"><h3 id="unsaved-topic-title">Unsaved work</h3>${topicPreparationMarkup(unsaved.body_id)}${topicCountsMarkup(unsaved.counts)}<label for="topic-first-save-name">Topic title</label><input id="topic-first-save-name" type="text" maxlength="200" autocomplete="off" value="${escapeHtml(knowledgeBodyName.value)}"><div class="topic-card-actions">${topicEditingActions(unsaved.body_id, paused, '<button type="button" class="pill-button" data-topic-action="save-unsaved">Save as topic</button>')}</div></div></article>`);
  }
  library.cards.forEach(card => {
    const latestVersionActive = card.is_active && card.active_version_id === card.selected_version_id;
    const cardPaused = card.is_active && paused;
    const states = [
      card.is_active && !cardPaused ? (latestVersionActive ? "Active" : "Earlier version active") : "",
      card.is_modified ? "Modified" : "",
    ].filter(Boolean);
    const showCurrentCounts = card.is_active && card.current_counts && (card.is_modified || !latestVersionActive);
    const counts = showCurrentCounts
      ? `${topicCountsMarkup(card.current_counts, "Current working version")}${topicCountsMarkup(card.counts, "Last saved version")}`
      : topicCountsMarkup(card.counts);
    const modify = latestVersionActive ? "" : `<button type="button" class="pill-button" data-topic-action="load" data-body-id="${escapeHtml(card.body_id)}" data-version-id="${escapeHtml(card.selected_version_id)}">${card.is_active ? "Modify latest version" : "Modify topic"}</button>`;
    const save = card.is_modified ? '<button type="button" class="pill-button" data-topic-action="save-active">Save</button>' : "";
    const guidance = card.guidance_damaged
      ? '<p role="alert">Guidance could not be verified. Deselect this Topic and check the library backup before recovery.</p>'
      : card.guidance_available
      ? `<button type="button" class="secondary-button pill-button" data-topic-action="guidance" data-body-id="${escapeHtml(card.body_id)}" data-title="${escapeHtml(card.title)}">Guidance${card.guidance_active ? " · On" : card.guidance_revision ? " · Off" : ""}</button>` : "";
    const actions = (card.is_active ? topicEditingActions(card.body_id, cardPaused, save) + modify : modify) + guidance;
    const savedSearchFailed = savedSearchNeedsRetry(card);
    const savedSearchTitle = card.saved_search_preparation === "completed" ? "Saved search index missing"
      : savedSearchFailed ? "Saved search preparation failed" : "Saved search setup needed";
    const savedSearch = card.saved_search_missing
      ? savedSearchRunning(card)
        ? '<div class="topic-card-preparation" role="status"><strong>Preparing saved search</strong><span>RAGI is preparing the keyword and semantic indexes for this version.</span></div>'
        : `<div class="topic-card-preparation"><strong>${savedSearchTitle}</strong><span>Prepare this saved version for Ask selected topics.</span><button type="button" class="secondary-button pill-button" data-topic-action="prepare-saved-search" data-ready-label="${savedSearchFailed ? "Retry saved search preparation" : "Prepare saved search"}" data-body-id="${escapeHtml(card.body_id)}" data-version-id="${escapeHtml(card.selected_version_id)}">${savedSearchFailed ? "Retry saved search preparation" : "Prepare saved search"}</button></div>`
      : "";
    const title = escapeHtml(card.title);
    const titleContent = scopedEnabled
      ? `<label class="topic-card-selector"><input type="checkbox" data-topic-project="${escapeHtml(card.body_id)}" ${selectedTopicProjects.has(card.body_id) ? "checked" : ""}><span>${title}</span></label>`
      : title;
    cards.push(`<article class="topic-card${card.is_active ? " is-active" : ""}${card.is_modified ? " is-modified" : ""}"><div class="topic-card-state">${cardPaused ? '<span class="topic-paused-badge">Paused</span>' : ""}${states.map(state => `<span>${escapeHtml(state)}</span>`).join("")}</div>${topicPreviewMarkup(card.preview, card.title)}<div class="topic-card-body"><h3>${titleContent}</h3>${card.is_active ? topicPreparationMarkup(card.body_id) : ""}<p class="topic-saved-time">Saved ${escapeHtml(new Date(card.saved_at).toLocaleString())}</p>${savedSearch}${counts}${card.is_modified ? '<p class="topic-modified-note">The preview shows the last saved version.</p>' : ""}<div class="topic-card-actions">${actions}</div></div></article>`);
  });
  const emptyMessage = editingClosed
    ? "No saved topics yet. Choose New topic to add documents."
    : "No saved topics yet. Add documents, then save the active work as a topic.";
  topicLibraryGrid.innerHTML = cards.join("") || `<p class="guidance topic-library-empty">${emptyMessage}</p>`;
  renderTopicPreparation();
  renderTopicLifecycleProgress(activeLifecycleProgress);
  if (focusId) {
    topicLibraryGrid.querySelector(`[${focusAttribute}="${CSS.escape(focusId)}"]`)?.focus({preventScroll: true});
  }
}

topicLibraryGrid.addEventListener("change", event => {
  const id = event.target.dataset.topicProject;
  if (!id) return;
  if (event.target.checked) selectedTopicProjects.add(id);
  else selectedTopicProjects.delete(id);
  setSelectedTopics([...selectedTopicProjects]);
});
askSelectedProjects.addEventListener("click", async () => {
  if (!topicLibrary?.project_selection_enabled || !selectedTopicProjects.size) return;
  const problem = await startProjectChat([...selectedTopicProjects]);
  if (problem) topicsStatus.textContent = problem;
  else document.querySelector('[data-view="chat"]').click();
});

function lifecycleCommand({confirmation = false, cancellationToken = null, dirtyDecision = null} = {}) {
  const pointer = knowledgeBodyOverview?.active_pointer;
  return {
    idempotency_key: crypto.randomUUID(),
    expected_pointer_digest: pointer?.pointer_digest || null,
    expected_body_id: pointer?.body_id || null,
    expected_working_instance_id: pointer?.working_instance_id || null,
    dirty_decision: dirtyDecision || document.querySelector("#dirty-body-decision").value,
    save_current_display_name: knowledgeBodyName.value || null,
    cancellation_token: cancellationToken,
    confirmation
  };
}

function updateLibraryControls() {
  const busy = Boolean(activeLifecycleCancellationToken || activeLifecycleProgress);
  document.querySelector("#initialize-knowledge-body").disabled = busy;
  updateTopicSaveControls();
  document.querySelector("#load-knowledge-body").disabled = busy || !savedKnowledgeBody.value;
  document.querySelector("#new-knowledge-body").disabled = busy;
}
savedKnowledgeBody.addEventListener("change", updateLibraryControls);

function renderLifecycleProgress(view) {
  updateLibraryControls();
  knowledgeBodyProgress.hidden = !view;
  if (!view) return;
  if (view.byte_count > 0) {
    knowledgeBodyProgressBar.max = view.byte_count;
    knowledgeBodyProgressBar.value = view.completed_byte_count;
  } else {
    knowledgeBodyProgressBar.removeAttribute("value");
  }
  knowledgeBodyProgressStatus.textContent = `${view.operation.replaceAll("_", " ")} · ${view.stage.replaceAll("_", " ")}`;
  cancelKnowledgeBodyOperation.hidden = !activeLifecycleCancellationToken || !view.cancellable;
}

async function pollLifecycleProgress() {
  const sequence = ++lifecyclePollSequence;
  try {
    const views = await api("/api/v1/knowledge-bodies/transactions");
    if (sequence !== lifecyclePollSequence) return;
    const live = [...views].reverse().find(item => ["pending", "running"].includes(item.status));
    renderTopicLifecycleProgress(live || null);
    renderLifecycleProgress(live || null);
  } catch (_error) {
    // The main lifecycle request remains authoritative if a progress poll fails.
  }
}

async function runLifecycle(path, payloadFactory) {
  if (activeLifecycleCancellationToken) throw new Error("A topic operation is already in progress.");
  const token = crypto.randomUUID();
  activeLifecycleCancellationToken = token;
  updateLibraryControls();
  knowledgeBodyProgress.hidden = false;
  knowledgeBodyProgressStatus.textContent = "Starting the topic operation…";
  knowledgeBodyProgressBar.removeAttribute("value");
  cancelKnowledgeBodyOperation.hidden = false;
  const timer = window.setInterval(pollLifecycleProgress, 300);
  try {
    return await api(path, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payloadFactory(token)),
    });
  } finally {
    window.clearInterval(timer);
    ++lifecyclePollSequence;
    activeLifecycleCancellationToken = null;
    cancelKnowledgeBodyOperation.hidden = true;
    renderTopicLifecycleProgress(null);
    renderLifecycleProgress(null);
  }
}

cancelKnowledgeBodyOperation.addEventListener("click", async () => {
  if (!activeLifecycleCancellationToken) return;
  cancelKnowledgeBodyOperation.disabled = true;
  try {
    await api("/api/v1/knowledge-bodies/cancel", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({cancellation_token: activeLifecycleCancellationToken}),
    });
    knowledgeBodyProgressStatus.textContent = "Cancellation requested. The operation will stop if it has not committed.";
  } catch (error) {
    knowledgeBodyProgressStatus.textContent = userFacingErrorMessage(error.message);
  } finally {
    cancelKnowledgeBodyOperation.disabled = false;
  }
});

function clearPredecessorChatSelection() {
  window.localStorage.removeItem("ragi.activeChatSession.v1");
  window.sessionStorage.removeItem("ragi.pendingChatAttempt.v1");
}

async function refreshKnowledgeBodyAndTopics() {
  const [bodies, topics] = await Promise.all([
    api("/api/v1/knowledge-bodies"),
    api("/api/v1/topics"),
  ]);
  renderKnowledgeBodies(bodies);
  renderTopics(topics);
  if (systemStatus) {
    systemStatus = {...systemStatus, bodies, topics};
    renderSystemStatus();
  }
}

async function saveTopic(displayName) {
  topicsStatus.textContent = "Saving the topic and its complete Wiki graph…";
  renderTopicLifecycleProgress({
    operation: "save",
    stage: "starting",
    status: "running",
    file_count: 0,
    completed_file_count: 0,
    byte_count: 0,
    completed_byte_count: 0,
  });
  const result = await runLifecycle(
    "/api/v1/knowledge-bodies/save",
    token => ({
      command: lifecycleCommand({cancellationToken: token}),
      display_name: displayName,
    }),
  );
  await refreshKnowledgeBodyAndTopics();
  if (result.saved_version) topicsStatus.textContent = `${result.saved_version.display_name} was saved.`;
}

async function performTopicAction(action, dirtyDecision) {
  if (
    dirtyDecision === "save_current"
    && !knowledgeBodyOverview?.active_pointer?.base_saved_body_version_id
    && !knowledgeBodyName.value.trim()
  ) {
    topicsStatus.textContent = "Give the current work a topic title before saving and switching.";
    document.querySelector("#topic-first-save-name")?.focus();
    return;
  }
  if (action.kind === "load") {
    const target = topicLibrary?.cards.find(card => card.body_id === action.bodyId);
    topicsStatus.textContent = target ? `Loading ${target.title}…` : "Loading the selected topic…";
  } else {
    topicsStatus.textContent = action.kind === "end" ? "Ending modifications…" : "Starting new topic work…";
  }
  renderTopicLifecycleProgress({
    operation: {load: "load", end: "end_modifications", new: "new_body"}[action.kind],
    stage: "starting",
    status: "running",
    file_count: 0,
    completed_file_count: 0,
    byte_count: 0,
    completed_byte_count: 0,
  });
  const path = `/api/v1/knowledge-bodies/${action.kind === "end" ? "end-modifications" : action.kind}`;
  const payload = token => ({
    command: lifecycleCommand({cancellationToken: token, dirtyDecision}),
    ...(action.kind === "load"
      ? {body_id: action.bodyId, version_id: action.versionId}
      : {}),
  });
  const result = await runLifecycle(path, payload);
  if (result.status === "cancelled" || !result.active_pointer) {
    await refreshKnowledgeBodyAndTopics();
    topicsStatus.textContent = "The topic remains open.";
    if (action.kind === "end" && result.reason_code === "dirty_body_switch_cancelled") showDirtyTopicDecision(action);
    return;
  }
  if (action.kind === "load" && result.active_pointer.body_id === action.bodyId
      && result.active_pointer.base_saved_body_version_id === action.versionId) {
    setSelectedTopics([...selectedTopicProjects, action.bodyId], {saved: false});
  }
  clearPredecessorChatSelection();
  window.sessionStorage.setItem("ragi.activeView.v1", "topics");
  window.location.reload();
}

function showDirtyTopicDecision(action) {
  const ending = action.kind === "end";
  pendingTopicAction = action;
  topicSwitchDialog.querySelector("#topic-switch-title").textContent = ending ? "End modifications?" : "Switch topic?";
  topicSwitchDialog.querySelector("#topic-switch-note").textContent = ending
    ? "This topic has unsaved changes. Choose what to do before closing it."
    : "The current topic has unsaved changes. Choose what RAGI should do before switching.";
  topicSwitchDialog.querySelector("#topic-switch-save-label").textContent = ending
    ? "Save and end modifications" : "Save changes, then switch";
  topicSwitchDialog.querySelector('[value="save_current"]').checked = true;
  topicSwitchDialog.showModal();
}

function showTopicActionError(error) {
  topicsStatus.textContent = error.message === "topic_modifications_busy"
    ? "Wait for the current work to finish before ending modifications."
    : userFacingErrorMessage(error.message);
}

function requestTopicAction(action) {
  if (knowledgeBodyOverview?.modified) {
    showDirtyTopicDecision(action);
    return;
  }
  // End only without confirmation if the server also finds a clean working copy.
  performTopicAction(action, action.kind === "end" ? "cancel" : "discard_current").catch(showTopicActionError);
}

cancelTopicSwitch.addEventListener("click", () => {
  pendingTopicAction = null;
  topicSwitchDialog.close();
  topicsStatus.textContent = "The current topic remains active.";
});

confirmTopicSwitch.addEventListener("click", () => {
  const action = pendingTopicAction;
  const dirtyDecision = document.querySelector('input[name="topic-dirty-decision"]:checked').value;
  pendingTopicAction = null;
  topicSwitchDialog.close();
  if (!action || dirtyDecision === "cancel") {
    topicsStatus.textContent = "The topic remains open.";
    return;
  }
  performTopicAction(action, dirtyDecision).catch(showTopicActionError);
});

topicLibraryGrid.addEventListener("input", event => {
  if (event.target.id === "topic-first-save-name") knowledgeBodyName.value = event.target.value;
});

async function prepareTopicSavedSearch(button) {
  const {bodyId, versionId} = button.dataset;
  if (pendingSavedSearches.has(versionId)) return "Saved search preparation is already being requested.";
  pendingSavedSearches.add(versionId);
  renderTopicLifecycleProgress(activeLifecycleProgress);
  renderSystemStatus();
  try {
    await api(`/api/v1/topics/${encodeURIComponent(bodyId)}/${encodeURIComponent(versionId)}/prepare-search`, {method: "POST"});
    const topics = await api("/api/v1/topics");
    renderTopics(topics);
    if (systemStatus) systemStatus = {...systemStatus, topics};
    const selected = topics.cards.find(card => card.body_id === bodyId);
    if (selected?.selected_version_id !== versionId) {
      return "The saved version changed. Check search preparation for the new version.";
    }
    if (!selected.saved_search_missing) return "The saved topic is ready for search.";
    if (savedSearchRunning(selected)) return "Saved search preparation queued.";
    return "The saved search index is still missing. Check the warning before trying again.";
  } finally {
    pendingSavedSearches.delete(versionId);
    renderTopicLifecycleProgress(activeLifecycleProgress);
    renderSystemStatus();
  }
}

async function retryTopicPreparation() {
  const jobs = learnedReadiness.preparation.components
    .map(component => component.retryable_job?.job_id).filter(Boolean);
  topicRetryPending = true;
  renderTopicLifecycleProgress(activeLifecycleProgress);
  try {
    const results = await Promise.allSettled(jobs.map(id =>
      api(`/api/v1/jobs/${encodeURIComponent(id)}/retry`, {method: "POST"})
    ));
    await scheduleOperationalRefresh();
    const failure = results.find(result => result.status === "rejected");
    if (failure) throw failure.reason;
    topicsStatus.textContent = "Search preparation queued.";
  } finally {
    topicRetryPending = false;
    renderTopicLifecycleProgress(activeLifecycleProgress);
  }
}

topicLibraryGrid.addEventListener("click", event => {
  const pauseHelp = event.target.closest("[data-topic-pause-help]");
  if (pauseHelp) {
    const control = pauseHelp.closest(".topic-pause-control");
    if (openTopicPauseHelp === control && topicPauseHelpPinned) {
      closeTopicPauseHelp();
    } else {
      showTopicPauseHelp(control);
      topicPauseHelpPinned = true;
    }
    return;
  }
  const pause = event.target.closest("button[data-topic-pause]");
  if (pause && !pause.disabled) {
    toggleTopicPause(pause);
    return;
  }
  const button = event.target.closest("button[data-topic-action]");
  if (!button || button.disabled) return;
  if (button.dataset.topicAction === "guidance") {
    editGuidance(button.dataset.bodyId, button.dataset.title, refreshKnowledgeBodyAndTopics, topicLibrary?.full_text_chat)
      .catch(() => { topicsStatus.textContent = "Could not load Topic guidance."; });
  } else if (button.dataset.topicAction === "prepare-saved-search") {
    prepareTopicSavedSearch(button).then(message => {
      topicsStatus.textContent = message;
    }).catch(error => {
      topicsStatus.textContent = userFacingErrorMessage(error.message);
    });
  } else if (button.dataset.topicAction === "retry-preparation") {
    retryTopicPreparation().catch(error => {
      topicsStatus.textContent = userFacingErrorMessage(error.message);
    });
  } else if (button.dataset.topicAction === "save-unsaved") {
    const title = document.querySelector("#topic-first-save-name")?.value.trim();
    if (!title) {
      topicsStatus.textContent = "Enter a unique topic title before saving.";
      document.querySelector("#topic-first-save-name")?.focus();
      return;
    }
    knowledgeBodyName.value = title;
    saveTopic(title).catch(error => {
      topicsStatus.textContent = userFacingErrorMessage(error.message);
    });
  } else if (button.dataset.topicAction === "save-active") {
    saveTopic(null).catch(error => {
      topicsStatus.textContent = userFacingErrorMessage(error.message);
    });
  } else if (button.dataset.topicAction === "end") {
    requestTopicAction({kind: "end"});
  } else if (button.dataset.topicAction === "load") {
    requestTopicAction({
      kind: "load",
      bodyId: button.dataset.bodyId,
      versionId: button.dataset.versionId,
    });
  }
});

newTopicWork.addEventListener("click", () => requestTopicAction({kind: "new"}));

async function toggleTopicPause(button) {
  if (!topicLibrary || topicPausePending) return;
  const bodyId = button.dataset.topicPause;
  const restoreFocus = document.activeElement === button;
  topicPausePending = true;
  renderTopicLifecycleProgress(activeLifecycleProgress);
  try {
    const result = await api("/api/v1/knowledge-bodies/pause", {
      method: "PUT",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({paused: !topicLibrary.active_topic_paused, expected_body_id: bodyId}),
    });
    if (topicLibrary) renderTopics({...topicLibrary, active_topic_paused: result.paused});
    scheduleOperationalRefresh().catch(() => {});
    if (!result.paused) topicsStatus.textContent = "Modifications resumed.";
  } catch (error) {
    if (error.message === "active_topic_changed") {
      const latest = await api("/api/v1/topics").catch(() => null);
      if (latest) renderTopics(latest);
      topicsStatus.textContent = "The loaded topic changed. Use the controls on the current topic.";
    } else {
      topicsStatus.textContent = error.message === "active_topic_pause_busy"
        ? "Wait for the current work to finish before pausing."
        : userFacingErrorMessage(error.message);
    }
  } finally {
    topicPausePending = false;
    renderTopicLifecycleProgress(activeLifecycleProgress);
    if (restoreFocus && document.activeElement === document.body) {
      topicLibraryGrid.querySelector(`[data-topic-pause="${CSS.escape(bodyId)}"]`)?.focus({preventScroll: true});
    }
  }
}

document.querySelector("#initialize-knowledge-body").addEventListener("click", async () => {
  const legacy = knowledgeBodyOverview?.startup.state === "legacy_initialization_required";
  if (legacy && !window.confirm("Send the existing development corpus, Wiki and question graph to the Recycle Bin, then initialize a clean body? Operational history and settings will remain.")) return;
  knowledgeBodyStatus.textContent = "Initializing a clean body of knowledge…";
  try {
    const result = await runLifecycle("/api/v1/knowledge-bodies/initialize", token => ({command: lifecycleCommand({confirmation: legacy, cancellationToken: token})}));
    if (!completedLibrarySwitch(result)) return;
    clearPredecessorChatSelection();
    window.location.reload();
  } catch (error) { knowledgeBodyStatus.textContent = userFacingErrorMessage(error.message); }
});

document.querySelector("#save-knowledge-body").addEventListener("click", async () => {
  knowledgeBodyStatus.textContent = "Saving a complete body version…";
  try {
    const displayName = knowledgeBodyName.value || null;
    renderKnowledgeBodies(await api("/api/v1/knowledge-bodies"));
    knowledgeBodyStatus.textContent = "Saving a complete body version…";
    const result = await runLifecycle("/api/v1/knowledge-bodies/save", token => ({command: lifecycleCommand({cancellationToken: token}), display_name: displayName}));
    if (!result.saved_version) {
      knowledgeBodyStatus.textContent = userFacingErrorMessage(result.reason_code);
      return;
    }
    knowledgeBodyStatus.textContent = `${result.saved_version.display_name} was saved.`;
    renderKnowledgeBodies(await api("/api/v1/knowledge-bodies"));
  } catch (error) { knowledgeBodyStatus.textContent = userFacingErrorMessage(error.message); }
});

checkKnowledgeBodyIntegrity.addEventListener("click", async () => {
  checkKnowledgeBodyIntegrity.disabled = true;
  knowledgeBodyIntegrityStatus.textContent = "Checking all active local data. This can take several minutes…";
  try {
    const result = await api("/api/v1/knowledge-bodies/integrity-check", {method: "POST"});
    if (result.state === "current" && result.reason_code === "current_generation_ready") {
      knowledgeBodyIntegrityStatus.textContent = "Data integrity check passed. All active local data matched its authenticated record.";
    } else if (result.state === "current" && result.reason_code === "active_pointer_root_scheme_reconciled") {
      knowledgeBodyIntegrityStatus.textContent = "Data integrity check passed. RAGI corrected the authenticated root format recorded for this body; document and Wiki content were unchanged.";
    } else {
      knowledgeBodyIntegrityStatus.textContent = result.state === "recovering"
        ? "A library change is in progress. Wait for it to finish, then check integrity again."
        : `Library integrity needs attention (${result.reason_code}). Keep the files in place and review the recovery message in the Terminal running RAGI.`;
    }
  } catch (error) {
    knowledgeBodyIntegrityStatus.textContent = userFacingErrorMessage(error.message);
  } finally {
    checkKnowledgeBodyIntegrity.disabled = false;
  }
});

const topicSwitchNotice = window.sessionStorage.getItem("ragi.topicSwitchNotice");
if (topicSwitchNotice) {
  window.sessionStorage.removeItem("ragi.topicSwitchNotice");
  statusActionFeedback.textContent = topicSwitchNotice;
  openStatusPanel();
}

function completedLibrarySwitch(result) {
  if (result.active_pointer && ["retained_recovery", "recovery_required"].includes(result.status)) {
    const message = result.retained_recovery_relative_path
      ? `The topic changed. The previous workspace was kept for recovery at ${result.retained_recovery_relative_path}.`
      : "The topic changed, but cleanup needs attention. Review Library recovery in System status.";
    window.sessionStorage.setItem("ragi.topicSwitchNotice", message);
    return true;
  }
  if (result.status === "completed" && result.active_pointer) return true;
  if (result.status === "cancelled") {
    knowledgeBodyStatus.textContent = result.operation === "initialize" ? "Initialization cancelled."
      : "Switch cancelled. To switch topics with unsaved changes, choose how to handle them above.";
  } else {
    knowledgeBodyStatus.textContent = userFacingErrorMessage(result.reason_code);
  }
  return false;
}

document.querySelector("#load-knowledge-body").addEventListener("click", async () => {
  if (!savedKnowledgeBody.value) return;
  const [bodyId, versionId] = savedKnowledgeBody.value.split("|");
  knowledgeBodyStatus.textContent = "Loading the selected body…";
  try {
    const result = await runLifecycle("/api/v1/knowledge-bodies/load", token => ({command: lifecycleCommand({cancellationToken: token}), body_id: bodyId, version_id: versionId}));
    if (!completedLibrarySwitch(result)) return;
    if (result.active_pointer.body_id === bodyId && result.active_pointer.base_saved_body_version_id === versionId) {
      setSelectedTopics([...selectedTopicProjects, bodyId], {saved: false});
    }
    clearPredecessorChatSelection();
    window.location.reload();
  } catch (error) { knowledgeBodyStatus.textContent = userFacingErrorMessage(error.message); }
});

document.querySelector("#new-knowledge-body").addEventListener("click", async () => {
  knowledgeBodyStatus.textContent = "Creating a new empty body…";
  try {
    const result = await runLifecycle("/api/v1/knowledge-bodies/new", token => ({command: lifecycleCommand({cancellationToken: token})}));
    if (!completedLibrarySwitch(result)) return;
    clearPredecessorChatSelection();
    window.location.reload();
  } catch (error) { knowledgeBodyStatus.textContent = userFacingErrorMessage(error.message); }
});

function learnedStateLabel(state) {
  return ({
    disabled: "Not selected",
    corpus_not_ready: "Waiting for a corpus",
    not_ready: "Not ready",
    indexing: "Building",
    ready: "Ready",
    deactivated: "Deactivated",
    failed: "Needs attention",
    unchecked: "Not checked",
  })[state] || state;
}

function learnedComponentItem(label, component, {kind = component.kind, detail = "", details = ""} = {}) {
  const progress = component.active_job
    ? `${component.active_job.state} · attempt ${component.active_job.attempt_count}`
    : component.retryable_job
    ? `Retry available · attempt ${component.retryable_job.attempt_count}`
    : component.terminal_job
    ? `Build stopped · attempt ${component.terminal_job.attempt_count}`
    : "";
  const supportingText = [detail, progress].filter(Boolean).map(escapeHtml).join(" · ");
  return `<li class="learned-readiness-item" data-learned-component="${escapeHtml(kind)}" data-state="${escapeHtml(component.state)}"><span class="readiness-indicator" aria-hidden="true"></span><div class="readiness-copy"><div class="readiness-heading"><strong>${escapeHtml(label)}</strong><span>${escapeHtml(learnedStateLabel(component.state))}</span></div>${supportingText ? `<p>${supportingText}</p>` : ""}${details}</div></li>`;
}

function learnedActionButtons(component) {
  if (!component.required || component.state === "corpus_not_ready") return "";
  if (component.active_job) {
    const activeLabel = component.kind === "dense" ? "index build" : "reference build";
    return `<button type="button" class="secondary-button" data-learned-cancel="${escapeHtml(component.active_job.job_id)}">Cancel ${escapeHtml(activeLabel)}</button>`;
  }
  if (component.retryable_job) {
    const retryLabel = component.kind === "dense" ? "index build" : "reference build";
    return `<button type="button" data-learned-retry="${escapeHtml(component.retryable_job.job_id)}">Retry ${escapeHtml(retryLabel)}</button>`;
  }
  const label = component.kind === "dense" ? "learned index" : "reference map";
  const build = ["not_ready", "deactivated"].includes(component.state)
    ? `<button type="button" data-learned-action="build" data-learned-kind="${escapeHtml(component.kind)}">Build ${escapeHtml(label)}</button>`
    : "";
  const validate = component.state === "ready"
    ? `<button type="button" class="secondary-button" data-learned-action="validate" data-learned-kind="${escapeHtml(component.kind)}">Validate ${escapeHtml(label)}</button>`
    : "";
  const rebuild = ["ready", "failed"].includes(component.state)
    ? `<button type="button" class="secondary-button" data-learned-action="rebuild" data-learned-kind="${escapeHtml(component.kind)}">Rebuild ${escapeHtml(label)}</button>`
    : "";
  const deactivate = component.state === "ready"
    ? `<button type="button" class="danger-button" data-learned-action="deactivate" data-learned-kind="${escapeHtml(component.kind)}">Deactivate ${escapeHtml(label)}</button>`
    : "";
  return build + validate + rebuild + deactivate;
}

function renderLearnedReadiness(readiness) {
  const editingClosed = systemStatus && editingWorkspaceClosed(systemStatus);
  const healthUnavailable = systemStatus?.health.error || systemStatus?.health.api_ready === false;
  const hardening = readiness?.document_routing_hardening || null;
  learnedPanel.hidden = !readiness?.selected && (!hardening || editingClosed);
  if (learnedPanel.hidden) return;
  learnedStatus.hidden = Boolean(healthUnavailable);
  learnedDiagnostics.hidden = Boolean(healthUnavailable);
  if (healthUnavailable) {
    learnedGuidance.textContent = "";
    learnedMessage.textContent = "Local search model status could not be loaded.";
    return;
  }
  learnedGuidance.textContent = editingClosed
    ? "Saved topics have their own search indexes. Semantic search also uses the configured local models."
    : "RAGI automatically checks the configured local models and prepares document search.";
  const items = readiness.selected ? [
    learnedComponentItem("Local embedding model", readiness.provider, {
      kind: "provider",
      detail: `${readiness.provider.install_name || "Not configured"}${readiness.provider.output_dimensions ? ` · ${readiness.provider.output_dimensions} dimensions` : ""}`,
    }),
    ...(readiness.reranker_provider.required ? [learnedComponentItem("Local reranker", readiness.reranker_provider, {
      kind: "reranker-provider",
      detail: readiness.reranker_provider.install_name,
      details: readiness.reranker_provider.state === "not_ready"
        ? `<p>${escapeHtml(readiness.reranker_provider.recovery_message || "Check that the local reranker service is running with the model selected for this search profile.")}</p><a href="/static/reranker-setup.html" target="_blank" rel="noopener noreferrer">Local reranker setup instructions</a>`
        : "",
    })] : []),
    ...(!editingClosed ? [
      ...(readiness.lexical_index?.required ? [learnedComponentItem("Keyword search index", readiness.lexical_index)] : []),
      learnedComponentItem("Learned passage index", readiness.dense_index),
      learnedComponentItem("Internal-reference map", readiness.internal_references),
    ] : []),
  ] : [];
  if (hardening && !editingClosed) {
    const limitation = hardening.limitation_code
      ? `<p>Limitation: <code>${escapeHtml(hardening.limitation_code)}</code></p>`
      : "<p>No routing limitation is active.</p>";
    const measurement = hardening.measurement;
    const measurementDetails = measurement
      ? `<p>Index ${formatBytes(measurement.index_byte_size)} · matrix ${formatBytes(measurement.dense_matrix_byte_size)} · peak traced memory ${formatBytes(measurement.peak_traced_memory_bytes)}</p><p>Index ${measurement.indexing_duration_ms.toFixed(1)} ms · route ${measurement.route_duration_ms.toFixed(1)} ms · local ${measurement.local_query_duration_ms.toFixed(1)} ms · recovery ${measurement.recovery_duration_ms.toFixed(1)} ms</p><p>Query-vector dispatch ${measurement.query_vector_dispatch_count} · reuse ${measurement.query_vector_reuse_count} · added service calls ${measurement.added_service_semantic_call_count}</p><p>Route candidates ${measurement.route_fused_candidate_count} · local work ${measurement.phase4_local_candidate_work_count} · selected ${measurement.pre_assessment_candidate_count}</p><p>Evidence ${measurement.evidence_count} · claims ${measurement.claim_count} · fallbacks ${measurement.fallback_count}/${measurement.measured_request_count}</p>`
      : "<p>No verified measurement is attached.</p>";
    const rollback = hardening.rollback;
    const rollbackDetails = rollback
      ? `<p>Rollback retains index ${rollback.retained_index ? "yes" : "no"} · observations ${rollback.retained_observations ? "yes" : "no"} · ordinary profile unchanged ${rollback.ordinary_profile_unchanged ? "yes" : "no"}</p>`
      : "";
    const details = `<details class="readiness-details"><summary>Technical details</summary>${limitation}<p>Generation <code>${escapeHtml(hardening.generation_id)}</code></p>${measurementDetails}${rollbackDetails}</details>`;
    items.push(learnedComponentItem(
      "Document routing and local recovery",
      {kind: "document-routing-hardening", state: hardening.overall_state},
      {
        detail: `Route ${hardening.route_state} · local retrieval ${hardening.local_retrieval_state} · one-wave recovery ${hardening.recovery_state}`,
        details,
      },
    ));
  }
  learnedStatus.innerHTML = items.join("");
  learnedActions.innerHTML = readiness.selected && !editingClosed && !systemStatus?.topics.active_topic_paused ? [
    learnedActionButtons(readiness.dense_index),
    learnedActionButtons(readiness.internal_references),
  ].join("") : "";
  learnedCommands.innerHTML = readiness.selected
    ? `<div><dt>Install model</dt><dd><code>${escapeHtml(readiness.setup_command || "No model command required")}</code></dd></div><div><dt>Return to BM25</dt><dd><code>${escapeHtml(readiness.rollback_command)}</code></dd></div>`
    : hardening
      ? `<div><dt>Rollback record</dt><dd><code>${escapeHtml(hardening.rollback_record_id)}</code></dd></div>`
      : "";
  const requiredFailure = [readiness.lexical_index, readiness.dense_index, readiness.internal_references, readiness.reranker_provider]
    .some(component => component?.required && component.state === "failed");
  if (editingClosed) {
    const providers = [readiness.provider, readiness.reranker_provider].filter(provider => provider?.required);
    learnedMessage.textContent = providers.some(provider => provider.state === "not_ready")
      ? "A configured local model is unavailable. Open Recovery and diagnostics to recheck it."
      : providers.some(provider => provider.state === "unchecked")
        ? "RAGI has yet to check the configured local models."
        : "";
  } else if (readiness.overall_state === "ready") {
    learnedMessage.textContent = "Documents are prepared and ready for questions.";
  } else if (readiness.overall_state === "indexing") {
    learnedMessage.textContent = "RAGI is preparing the documents for semantic search. This continues automatically in the background.";
  } else if (readiness.overall_state === "corpus_not_ready") {
    learnedMessage.textContent = "Add a PDF and RAGI will prepare it for search automatically.";
  } else if (requiredFailure || readiness.provider.state === "not_ready" || (readiness.reranker_provider.required && readiness.reranker_provider.state === "not_ready")) {
    learnedMessage.textContent = "Automatic preparation needs attention. Open Recovery and diagnostics for the exact component status.";
  } else {
    learnedMessage.textContent = "RAGI is checking what preparation the active corpus needs.";
  }
  if (hardening && !editingClosed) {
    learnedMessage.textContent = hardening.overall_state === "ready"
      ? "Document routing, document-local retrieval, and one bounded recovery wave are ready for explicit development use."
      : "The explicit document-routing route is limited at the first reported layer. The ordinary question route is unchanged.";
  }

}

const formatBytes = value => value < 1024 * 1024
  ? `${Math.max(1, Math.round(value / 1024))} KB`
  : `${(value / (1024 * 1024)).toFixed(1)} MB`;

const preparationStageLabels = {
  starting_marker: "Starting local Marker OCR",
  extracting_document: "Extracting document with Marker",
  checking_document: "Checking document",
  reading_pages: "Reading pages",
  validating_document: "Validating extracted content",
  publishing_corpus: "Writing corpus files",
  saving_original: "Saving original document",
  recording_ingestion: "Recording ingestion result",
  finalizing_ingestion: "Finalizing document",
  adding_to_corpus: "Adding to corpus",
  inventorying_passages: "Checking passages",
  embedding_passages: "Indexing passages",
  finalizing_dense_index: "Finalizing passage index",
  mapping_references: "Mapping references",
  finalizing_reference_map: "Finalizing reference map",
};

const progressUpdateAge = value => {
  if (!value) return "recently";
  const elapsedSeconds = Math.max(0, Math.floor((Date.now() - new Date(value).getTime()) / 1000));
  if (!Number.isFinite(elapsedSeconds) || elapsedSeconds < 10) return "just now";
  if (elapsedSeconds < 60) return `${elapsedSeconds} seconds ago`;
  const minutes = Math.floor(elapsedSeconds / 60);
  return `${minutes} minute${minutes === 1 ? "" : "s"} ago`;
};

const preparationProgressMarkup = progress => {
  const stage = preparationStageLabels[progress.stage] || "Preparing corpus";
  const amount = progress.total_units == null
    ? `${progress.completed_units} ${progress.unit}`
    : `${progress.completed_units} of ${progress.total_units} ${progress.unit}`;
  const percent = progress.percent == null ? "" : ` · ${progress.percent}%`;
  const bar = progress.percent == null
    ? `<progress aria-label="${escapeHtml(stage)}"></progress>`
    : `<progress max="100" value="${progress.percent}" aria-label="${escapeHtml(stage)}: ${progress.percent}%"></progress>`;
  const activity = `App connected · stage updated ${progressUpdateAge(progress.updated_at)}`;
  return `<p>${escapeHtml(stage)}${percent} · ${escapeHtml(amount)} · attempt ${progress.attempt_number}</p>${bar}<p class="progress-explanation">${escapeHtml(activity)}</p>`;
};

const corpusPreparationCard = (preparation, {waitingForIngestion = false} = {}) => {
  if (!preparation || preparation.state === "ready") return "";
  const waitingForDocument = waitingForIngestion && !preparation.active_stage;
  const stage = waitingForDocument
    ? "Waiting for document finalization"
    : preparation.active_stage
    ? preparationStageLabels[preparation.active_stage] || "Preparing documents for search"
    : preparation.state === "blocked"
      ? "Waiting for the local embedding model"
      : preparation.state === "failed"
        ? "Preparation needs attention"
        : "Preparing documents for search";
  const visiblePercent = waitingForDocument ? null : preparation.percent;
  const percent = visiblePercent == null ? "" : ` · ${visiblePercent}%`;
  const bar = visiblePercent == null
    ? `<progress aria-label="${escapeHtml(stage)}"></progress>`
    : `<progress max="100" value="${visiblePercent}" aria-label="${escapeHtml(stage)}: ${visiblePercent}%"></progress>`;
  const components = preparation.components.map(component => {
    const progress = component.progress;
    const units = waitingForDocument
      ? "Waiting"
      : progress
      ? progress.total_units == null
        ? `${progress.completed_units} ${progress.unit}`
        : `${progress.completed_units} of ${progress.total_units} ${progress.unit}`
      : learnedStateLabel(component.state);
    const label = component.kind === "dense" ? "Passage index" : "Reference map";
    return `<li><span>${escapeHtml(label)}</span><span>${escapeHtml(units)}</span></li>`;
  }).join("");
  const explanation = waitingForDocument
    ? "Indexing starts after the document has been finalized."
    : preparation.explanation;
  return `<article class="queue-card preparation-card" data-progress-status="${escapeHtml(preparation.state)}" data-corpus-generation="${escapeHtml(preparation.generation_id)}"><strong>Preparing documents for search</strong><p>${escapeHtml(stage)}${percent}</p>${bar}<ul class="preparation-components">${components}</ul><p class="progress-explanation">${escapeHtml(explanation)}</p></article>`;
};

function announceQueueProgress(items, preparation, {waitingForIngestion = false} = {}) {
  let next = null;
  if (preparation && preparation.state !== "ready" && !waitingForIngestion) {
    const stage = preparation.active_stage
      ? preparationStageLabels[preparation.active_stage] || "Preparing documents for search"
      : preparation.state === "blocked"
        ? "Waiting for the local embedding model"
        : preparation.state === "failed"
          ? "Preparation needs attention"
          : "Preparing documents for search";
    next = {
      key: `corpus:${preparation.generation_id}`,
      stage,
      percent: preparation.percent,
      text: `${stage}${preparation.percent == null ? "" : `, ${preparation.percent}%`}`,
    };
  } else {
    const item = items.find(candidate => candidate.progress);
    if (item) {
      const progress = item.progress;
      const stage = preparationStageLabels[progress.stage] || "Preparing document";
      next = {
        key: item.job.job_id,
        stage,
        percent: progress.percent,
        text: `${item.upload.original_name}: ${stage}${progress.percent == null ? "" : `, ${progress.percent}%`}`,
      };
    }
  }
  if (!next) {
    if (lastQueueAnnouncement) queueProgressStatus.textContent = "Documents are ready for questions";
    lastQueueAnnouncement = null;
    return;
  }
  const changedStage = !lastQueueAnnouncement
    || next.key !== lastQueueAnnouncement.key
    || next.stage !== lastQueueAnnouncement.stage;
  const movedMeaningfully = next.percent != null && (
    lastQueueAnnouncement?.percent == null
    || Math.abs(next.percent - lastQueueAnnouncement.percent) >= 5
  );
  if (changedStage || movedMeaningfully) {
    queueProgressStatus.textContent = next.text;
    lastQueueAnnouncement = next;
  }
}

async function refreshQueue({readinessOverride = null} = {}) {
  const refreshVersion = ++queueRefreshVersion;
  const preparation = await api("/api/v1/preparation").catch(async () => ({
    documents: await api("/api/v1/ingestion-queue").catch(() => []),
    corpus: null,
  }));
  const readiness = readinessOverride || learnedReadiness;
  if (refreshVersion !== queueRefreshVersion) return;
  const candidate = readiness && preparation.corpus
    ? {...readiness, preparation: preparation.corpus}
    : readiness;
  if (candidate) acceptLearnedReadiness(candidate);
  const activePreparation = learnedReadiness?.preparation ?? preparation.corpus;
  const items = preparation.documents;
  const visibleItems = items.filter(
    item => !item.acknowledged
      && !item.superseded_by_active_document
      && item.job.state !== "completed"
  );
  const ingestionInProgress = visibleItems.some(item =>
    ["queued", "leased", "running"].includes(item.job.state)
  );
  if (ingestionInProgress !== importingDocuments) {
    importingDocuments = ingestionInProgress;
    if (!importingDocuments) refreshTopicBeforeSaving();
    updateTopicSaveControls();
  }
  const preparationCards = [
    corpusPreparationCard(activePreparation, {waitingForIngestion: ingestionInProgress}),
  ].filter(Boolean);
  announceQueueProgress(
    visibleItems,
    activePreparation,
    {waitingForIngestion: ingestionInProgress},
  );
  if (!visibleItems.length && !preparationCards.length) {
    queue.innerHTML = '<p class="guidance">No active processing jobs.</p>';
    return;
  }
  const ingestionCards = visibleItems.map(item => {
    const outcome = item.job.ingestion_outcome ? ` · ${item.job.ingestion_outcome}` : "";
    const reason = item.reason ? `<p class="queue-reason">${escapeHtml(item.reason)}</p>` : "";
    const cancel = ["queued", "leased", "running"].includes(item.job.state) ? `<button data-action="cancel" data-job="${escapeHtml(item.job.job_id)}">Cancel processing</button>` : "";
    const retry = item.job.state === "retryable_failure"
      ? `<div class="queue-actions"><button data-action="retry" data-job="${escapeHtml(item.job.job_id)}">Retry</button></div>`
      : "";
    const progress = item.progress
      ? `<div class="document-preparation-progress" data-progress-status="${escapeHtml(item.progress.status)}">${preparationProgressMarkup(item.progress)}</div>`
      : "";
    return `<article class="queue-card"><strong>${escapeHtml(item.upload.original_name)}</strong><p>${formatBytes(item.upload.byte_size)} · ${escapeHtml(item.job.state)}${escapeHtml(outcome)} · ${item.upload.preparation?.extractor === "marker" ? "Marker (local OCR)" : "Text and scan reader"} · attempt ${item.job.attempt_count}</p>${progress}${reason}${retry}${cancel}</article>`;
  });
  queue.innerHTML = [...ingestionCards, ...preparationCards].join("");
}

function scheduleQueueRefresh(options = {}) {
  if (!queueRefresh) {
    queueRefresh = refreshQueue(options).finally(() => {
      queueRefresh = null;
    });
  }
  return queueRefresh;
}

async function loadDocuments({append = false} = {}) {
  const path = `/api/v1/documents?limit=25${append && documentCursor ? `&cursor=${encodeURIComponent(documentCursor)}` : ""}`;
  try {
    const page = await api(path);
    if (!append) documentList.innerHTML = "";
    page.items.forEach(item => {
      documentList.insertAdjacentHTML("beforeend", `<tr><td data-label="Name">${escapeHtml(item.original_name)}</td><td data-label="Source leaves">${item.source_leaf_count}</td><td data-label="Ingested">${escapeHtml(new Date(item.ingested_at).toLocaleString())}</td><td data-label="Actions" class="document-actions"><button type="button" class="danger-button icon-button" data-action="remove-document" data-document-id="${escapeHtml(item.document_id)}" data-document-name="${escapeHtml(item.original_name)}" aria-label="Remove ${escapeHtml(item.original_name)} from the active corpus" title="Remove ${escapeHtml(item.original_name)}"><svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M4 7h16M9 7V4h6v3m3 0-1 13H7L6 7m4 4v5m4-5v5"/></svg></button></td></tr>`);
    });
    documentCursor = page.next_cursor;
    loadMoreDocuments.hidden = !documentCursor;
    resetCorpus.hidden = documentList.children.length === 0;
    resetCorpusGuidance.hidden = resetCorpus.hidden;
    documentEmpty.textContent = page.items.length || append ? "" : "Add a PDF to create the first active corpus.";
  } catch (error) {
    if (!append) documentList.innerHTML = "";
    documentCursor = null;
    loadMoreDocuments.hidden = true;
    resetCorpus.hidden = true;
    resetCorpusGuidance.hidden = true;
    documentEmpty.textContent = error.message === "active_corpus_unavailable"
      ? "Add a PDF to create the first active corpus."
      : error.message === "fresh_initialization_required"
        ? "Open Status & Settings and choose Initialize clean body."
        : userFacingErrorMessage(error.message);
  }
}

async function refreshOperational() {
  await Promise.all([refresh(), scheduleQueueRefresh(), loadDocuments(), refreshPdfToolSettings()]);
  if (recoveryDialog.open && !recoveryBusy && !recoveryLoading) {
    await loadUnprocessed();
  }
}

function scheduleOperationalRefresh() {
  operationalRefreshRequested = true;
  if (!operationalRefresh) {
    operationalRefresh = (async () => {
      do {
        operationalRefreshRequested = false;
        await refreshOperational();
      } while (operationalRefreshRequested);
    })().finally(() => {
      operationalRefresh = null;
      if (operationalRefreshRequested) {
        scheduleOperationalRefresh().catch(() => {});
      }
    });
  }
  return operationalRefresh;
}

function activatePrimaryView(button) {
  if (primaryNavigation.dataset.activeView === "wiki" && button.dataset.view !== "wiki") leaveWiki();
  primaryNavigation.dataset.activeView = button.dataset.view;
  if (button.dataset.view === "documents") showSelectedDocuments();
  document.querySelectorAll(".nav-button").forEach(item => {
    const selected = item === button;
    item.classList.toggle("active", selected);
    item.setAttribute("aria-selected", String(selected));
  });
  document.querySelectorAll(".view").forEach(view => {
    const selected = view.id === button.dataset.view;
    view.hidden = !selected;
    view.classList.toggle("active", selected);
  });
}

document.querySelectorAll(".nav-button").forEach(button => button.addEventListener("click", () => {
  activatePrimaryView(button);
  window.sessionStorage.setItem("ragi.activeView.v1", button.dataset.view);
}));
const rememberedView = window.sessionStorage.getItem("ragi.activeView.v1");
const rememberedTab = ["topics", "documents", "wiki", "chat"].includes(rememberedView)
  ? document.querySelector(`.nav-button[data-view="${rememberedView}"]`)
  : null;
if (rememberedTab) activatePrimaryView(rememberedTab);

pdfFile.addEventListener("change", event => {
  uploadFiles([...event.target.files]).catch(showUploadError);
});
uploadForm.addEventListener("dragover", event => { event.preventDefault(); uploadForm.classList.add("dragging"); });
uploadForm.addEventListener("dragleave", () => uploadForm.classList.remove("dragging"));
uploadForm.addEventListener("drop", event => {
  event.preventDefault();
  uploadForm.classList.remove("dragging");
  const droppedFiles = [...event.dataTransfer.files].filter(
    file => file.name.toLowerCase().endsWith(".pdf")
  );
  uploadFiles(droppedFiles).catch(showUploadError);
});

function showUploadError(error) {
  const message = document.createElement("p");
  message.setAttribute("role", "status");
  message.textContent = userFacingErrorMessage(error.message);
  uploadResult.append(message);
}

async function uploadOne(file, extractor) {
  const cardId = `upload-${crypto.randomUUID()}`;
  uploadResult.insertAdjacentHTML("beforeend", `<article class="upload-card" id="${cardId}"><strong>${escapeHtml(file.name)}</strong><progress max="100" value="0"></progress><span>Starting…</span></article>`);
  const card = document.getElementById(cardId);
  const indicator = card.querySelector("progress");
  const statusText = card.querySelector("span");
  const idempotencyKey = crypto.randomUUID();
  try {
    const {status, payload} = await requestWithCsrf(token => new Promise((resolve, reject) => {
      const request = new XMLHttpRequest();
      request.open("POST", "/api/v1/uploads");
      request.responseType = "json";
      request.setRequestHeader("Idempotency-Key", idempotencyKey);
      request.setRequestHeader("X-CSRF-Token", token);
      indicator.value = 0;
      statusText.textContent = "Starting…";
      request.upload.addEventListener("progress", progress => {
        if (!progress.lengthComputable) return;
        const percent = Math.round(progress.loaded / progress.total * 100);
        indicator.value = percent;
        statusText.textContent = String(percent) + "% uploaded";
      });
      request.addEventListener("load", () => resolve({status: request.status, payload: request.response}));
      request.addEventListener("error", () => reject(new Error("Local upload connection failed")));
      const body = new FormData();
      body.append("file", file);
      body.append("extractor", extractor);
      request.send(body);
    }));
    if (status < 200 || status >= 300 || !payload) {
      const message = payload?.code === "csrf_invalid"
        ? userFacingErrorMessage(payload.code)
        : payload?.message || (payload?.code
          ? userFacingErrorMessage(payload.code)
          : "RAGI could not confirm the upload. Check Documents before retrying.");
      throw new Error(message);
    }
    indicator.value = 100;
    statusText.textContent = "Uploaded. RAGI will extract and prepare it for search automatically.";
    return payload;
  } catch (error) {
    statusText.textContent = userFacingErrorMessage(error.message);
    throw error;
  }
}

async function uploadFiles(files) {
  if (!files.length) return;
  if (!pdfExtractorChanged) {
    const ready = await pdfExtractorSettingsReady;
    if (!ready && !pdfExtractorChanged && !uploadMethod.value) throw new Error("PDF preparation settings could not be loaded. Choose an extractor explicitly or reload the page.");
  }
  const extractor = document.querySelector("#pdf-extractor").value;
  if (!["original", "marker"].includes(extractor)) throw new Error("Choose a PDF preparation method before uploading.");
  if (activeUploadBatches === 0) uploadResult.innerHTML = "";
  activeUploadBatches += 1;
  updateTopicSaveControls();
  uploadForm.setAttribute("aria-busy", "true");
  try {
    let nextFileIndex = 0;
    const uploadNext = async () => {
      while (nextFileIndex < files.length) {
        const file = files[nextFileIndex];
        nextFileIndex += 1;
        await uploadOne(file, extractor).catch(() => undefined);
      }
    };
    const workerCount = Math.min(MAX_CONCURRENT_UPLOADS, files.length);
    await Promise.all(Array.from({length: workerCount}, uploadNext));
    await scheduleOperationalRefresh();
  } finally {
    activeUploadBatches -= 1;
    updateTopicSaveControls();
    if (activeUploadBatches === 0) {
      uploadForm.setAttribute("aria-busy", "false");
      pdfFile.value = "";
    }
  }
}

function setRecoveryBusy(busy) {
  recoveryBusy = busy;
  recoveryList.querySelectorAll("button[data-recovery-action]").forEach(button => {
    button.disabled = busy || recoveryLoading || button.dataset.pending === "true";
  });
  loadMoreUnprocessed.disabled = busy;
}

async function loadUnprocessed({append = false} = {}) {
  const version = ++recoveryLoadVersion;
  recoveryLoading = true;
  recoveryList.setAttribute("aria-busy", "true");
  setRecoveryBusy(recoveryBusy);
  loadMoreUnprocessed.disabled = true;
  try {
    const suffix = append && recoveryCursor ? `&cursor=${encodeURIComponent(recoveryCursor)}` : "";
    const page = await api(`/api/v1/documents/unprocessed?limit=50${suffix}`);
    if (version !== recoveryLoadVersion || !recoveryDialog.open) return;
    const cards = page.items.map(item => {
      for (const action of ["retry", "replacement"]) {
        const identity = `${item.upload_id}:${action}`;
        const previous = recoveryRequestKeys.get(identity);
        if (previous && !item.action_pending && item.last_attempt_at !== previous.lastAttemptAt) {
          recoveryRequestKeys.delete(identity);
          saveRecoveryRequestKeys();
        }
      }
      const disabled = item.action_pending || recoveryBusy ? " disabled" : "";
      const attributes = `data-upload-id="${escapeHtml(item.upload_id)}" data-last-attempt="${escapeHtml(item.last_attempt_at)}" data-pending="${Boolean(item.action_pending)}"`;
      const retry = item.retry_available
        ? `<button type="button" class="secondary-button" data-recovery-action="retry" ${attributes}${disabled}>Retry processing</button>`
        : "";
      const pending = item.action_pending
        ? '<p class="guidance">A recovery attempt is already queued or processing. This file remains unavailable until processing succeeds.</p>'
        : "";
      return `<article class="document-recovery-card"><h3>${escapeHtml(item.original_name)}</h3><p class="recovery-reason"><strong>Recorded reason:</strong> ${escapeHtml(item.reason)}</p>${pending}<div class="button-row">${retry}<button type="button" class="secondary-button" data-recovery-action="replacement" ${attributes}${disabled}>Upload replacement PDF</button></div></article>`;
    }).join("");
    if (append) recoveryList.insertAdjacentHTML("beforeend", cards);
    else recoveryList.innerHTML = cards || '<p class="guidance">No unprocessed files remain in this collection.</p>';
    recoveryCursor = page.next_cursor || null;
    loadMoreUnprocessed.hidden = !recoveryCursor;
  } catch (error) {
    if (version === recoveryLoadVersion) {
      recoveryStatus.textContent = `Could not load the recovery list. ${userFacingErrorMessage(error.message)}`;
    }
  } finally {
    if (version === recoveryLoadVersion) {
      recoveryLoading = false;
      recoveryList.setAttribute("aria-busy", "false");
      setRecoveryBusy(recoveryBusy);
    }
  }
}

async function openDocumentRecovery(trigger) {
  if (recoveryDialog.open) return;
  recoveryOpenedFromSettings = statusDrawer.open;
  if (recoveryOpenedFromSettings) closeStatusPanel();
  recoveryTrigger = trigger;
  recoveryStatus.textContent = "";
  recoveryList.innerHTML = '<p class="guidance">Loading files…</p>';
  recoveryDialog.showModal();
  closeRecovery.focus();
  await loadUnprocessed();
}

for (const container of [summary, statusSummary]) {
  container.addEventListener("click", event => {
    const trigger = event.target.closest("[data-action='show-unprocessed']");
    if (trigger) openDocumentRecovery(trigger);
  });
}
closeRecovery.addEventListener("click", () => recoveryDialog.close());
recoveryDialog.addEventListener("close", () => {
  recoveryLoadVersion += 1;
  recoveryLoading = false;
  if (recoveryOpenedFromSettings) {
    statusPanelOpen.focus();
    openStatusPanel();
  }
  const container = recoveryOpenedFromSettings ? statusSummary : summary;
  recoveryOpenedFromSettings = false;
  const trigger = recoveryTrigger?.isConnected ? recoveryTrigger
    : container.querySelector("[data-action='show-unprocessed']");
  trigger?.focus();
  recoveryTrigger = null;
});
loadMoreUnprocessed.addEventListener("click", () => loadUnprocessed({append: true}));

async function submitDocumentRecovery(uploadId, action, file = null) {
  if (recoveryBusy) return;
  const requestIdentity = `${uploadId}:${action}`;
  const fileIdentity = file ? JSON.stringify([file.name, file.size, file.lastModified]) : "retry";
  const previous = recoveryRequestKeys.get(requestIdentity);
  if (previous && previous.fileIdentity !== fileIdentity) {
    recoveryStatus.textContent = "The earlier upload has not been confirmed. Reopen this list to check its status before choosing a different replacement.";
    return;
  }
  if (!previous) {
    const current = Array.from(recoveryList.querySelectorAll("[data-upload-id]"))
      .find(button => button.dataset.uploadId === uploadId);
    recoveryRequestKeys.set(requestIdentity, {
      key: `document-recovery:${crypto.randomUUID()}`,
      fileIdentity,
      lastAttemptAt: current?.dataset.lastAttempt || "",
    });
    saveRecoveryRequestKeys();
  }
  recoveryLoadVersion += 1;
  recoveryLoading = false;
  setRecoveryBusy(true);
  recoveryStatus.textContent = action === "retry" ? "Queuing another processing attempt…" : "Uploading the replacement PDF…";
  const options = {method: "POST", headers: {"Idempotency-Key": recoveryRequestKeys.get(requestIdentity).key}};
  if (file) {
    const body = new FormData();
    body.append("file", file);
    options.body = body;
  }
  try {
    await api(`/api/v1/documents/unprocessed/${encodeURIComponent(uploadId)}/${action}`, options);
    recoveryList.querySelectorAll("[data-upload-id]").forEach(button => {
      if (button.dataset.uploadId === uploadId) button.dataset.pending = "true";
    });
    recoveryStatus.textContent = action === "retry"
      ? "Another processing attempt is queued. The original file is preserved and all normal checks still apply."
      : "Replacement uploaded. The original is preserved; this item clears only after the replacement passes processing and joins the active collection.";
    await scheduleOperationalRefresh();
  } catch (error) {
    recoveryList.querySelectorAll("[data-upload-id]").forEach(button => {
      if (button.dataset.uploadId === uploadId) button.dataset.pending = "true";
    });
    recoveryStatus.textContent = `The recovery attempt was not confirmed. ${userFacingErrorMessage(error.message)} You can refresh the list to check its status.`;
  } finally {
    setRecoveryBusy(false);
    await loadUnprocessed();
    recoveryPdfFile.value = "";
  }
}

recoveryList.addEventListener("click", event => {
  const button = event.target.closest("button[data-recovery-action]");
  if (!button || button.disabled || recoveryBusy || recoveryLoading) return;
  if (button.dataset.recoveryAction === "retry") {
    submitDocumentRecovery(button.dataset.uploadId, "retry");
  } else {
    recoveryReplacement = button.dataset.uploadId;
    recoveryPdfFile.value = "";
    recoveryPdfFile.click();
  }
});
recoveryPdfFile.addEventListener("change", () => {
  const file = recoveryPdfFile.files?.[0];
  const uploadId = recoveryReplacement;
  recoveryReplacement = null;
  if (file && uploadId) submitDocumentRecovery(uploadId, "replacement", file);
});

uploadForm.addEventListener("submit", event => event.preventDefault());

queue.addEventListener("click", async event => {
  const button = event.target.closest("button[data-action]");
  if (!button) return;
  button.disabled = true;
  try {
    await api(`/api/v1/jobs/${encodeURIComponent(button.dataset.job)}/${button.dataset.action}`, {method: "POST"});
    await scheduleOperationalRefresh();
  } catch (error) {
    queueProgressStatus.textContent = userFacingErrorMessage(error.message);
    button.disabled = false;
  }
});
loadMoreDocuments.addEventListener("click", () => loadDocuments({append: true}));

documentList.addEventListener("click", async event => {
  const button = event.target.closest("button[data-action='remove-document']");
  if (!button) return;
  const documentName = button.dataset.documentName;
  const confirmed = window.confirm(
    `Remove “${documentName}” from the active corpus?\n\nRAGI will stop searching this document and will clear derived Wiki knowledge that may cite it. Immutable history is retained for recovery.`
  );
  if (!confirmed) return;
  button.disabled = true;
  corpusMutationStatus.textContent = `Removing ${documentName}…`;
  try {
    await api(`/api/v1/documents/${encodeURIComponent(button.dataset.documentId)}`, {method: "DELETE"});
    corpusMutationStatus.textContent = `${documentName} was removed from the active corpus.`;
    await scheduleOperationalRefresh();
    await notePossibleWikiChange();
  } catch (error) {
    corpusMutationStatus.textContent = userFacingErrorMessage(error.message);
    button.disabled = false;
  }
});

resetCorpus.addEventListener("click", async () => {
  const confirmed = window.confirm(
    "Reset the active corpus to fully empty?\n\nEvery document will stop being searched, and all active Wiki and question-graph knowledge will be cleared. Immutable history is retained for recovery."
  );
  if (!confirmed) return;
  resetCorpus.disabled = true;
  resetCorpusStatus.textContent = "Resetting the active corpus…";
  try {
    await api("/api/v1/corpus", {method: "DELETE"});
    resetCorpusStatus.textContent = "The active corpus is now empty.";
    await scheduleOperationalRefresh();
    await notePossibleWikiChange();
  } catch (error) {
    resetCorpusStatus.textContent = userFacingErrorMessage(error.message);
  } finally {
    resetCorpus.disabled = false;
  }
});

checkLearnedProvider.addEventListener("click", async () => {
  checkLearnedProvider.disabled = true;
  learnedStatus.setAttribute("aria-busy", "true");
  learnedMessage.textContent = "Checking the configured local retrieval providers…";
  try {
    const candidate = await api("/api/v1/learned-retrieval/preflight", {method: "POST"});
    acceptLearnedReadiness(candidate);
    renderLearnedReadiness(learnedReadiness);
    renderOllamaCompatibilityStatus();
    const rerankerReady = !learnedReadiness.reranker_provider.required || learnedReadiness.reranker_provider.state === "ready";
    learnedMessage.textContent = learnedReadiness.provider.state === "ready" && rerankerReady
      ? learnedReadiness.overall_state === "indexing"
        ? "The local models are ready. RAGI is preparing the documents for semantic search."
        : "The selected local retrieval providers are ready."
      : `A selected local provider is not ready: ${learnedReadiness.provider.reason_code || learnedReadiness.reranker_provider.reason_code || "check the setup commands below"}.`;
  } catch (error) {
    learnedMessage.textContent = userFacingErrorMessage(error.message);
  } finally {
    learnedStatus.setAttribute("aria-busy", "false");
    checkLearnedProvider.disabled = false;
    renderSystemStatus();
  }
});

checkOllamaCompatibility.addEventListener("click", async () => {
  checkOllamaCompatibility.disabled = true;
  acceptOllamaCompatibility.hidden = true;
  ollamaCompatibilityStatus.textContent = "Checking the installed Ollama release and comparing deterministic embedding probes…";
  try {
    const candidate = await api(
      "/api/v1/learned-retrieval/ollama-compatibility/check",
      {method: "POST"},
    );
    ollamaCompatibilityCandidate = candidate;
    ollamaCompatibilityIdentity = {
      ...ollamaCompatibilityIdentity,
      configured_runtime_version: candidate.configured_runtime_version,
      installed_runtime_version: candidate.observed_runtime_version,
      profile_digest: candidate.profile_digest,
    };
    renderOllamaCompatibilityIdentity();
    if (candidate.state === "compatible") {
      ollamaCompatibilityStatus.textContent = `Ollama ${candidate.observed_runtime_version} produced exactly the admitted embeddings. You can accept this release for the current model.`;
      acceptOllamaCompatibility.hidden = false;
    } else if (candidate.state === "admitted") {
      ollamaCompatibilityStatus.textContent = `Ollama ${candidate.observed_runtime_version} is already accepted and ready.`;
    } else if (candidate.state === "incompatible") {
      ollamaCompatibilityStatus.textContent = `Ollama ${candidate.observed_runtime_version} changed embedding behaviour. RAGI will not accept it automatically; the model profile and search index need a reviewed update.`;
    } else {
      ollamaCompatibilityStatus.textContent = "RAGI has no admitted baseline fingerprint for this model profile, so this Ollama release cannot be accepted here.";
    }
  } catch (error) {
    ollamaCompatibilityCandidate = null;
    renderOllamaCompatibilityIdentity();
    ollamaCompatibilityStatus.textContent = userFacingErrorMessage(error.message);
  } finally {
    checkOllamaCompatibility.disabled = false;
  }
});

acceptOllamaCompatibility.addEventListener("click", async () => {
  const candidate = ollamaCompatibilityCandidate;
  if (!candidate || candidate.state !== "compatible") return;
  const accepted = window.confirm(
    `Accept Ollama ${candidate.observed_runtime_version} for this exact local embedding model?\n\nRAGI has verified that its deterministic probe vectors exactly match the admitted baseline. A later Ollama release will require a new check.`,
  );
  if (!accepted) return;
  acceptOllamaCompatibility.disabled = true;
  checkOllamaCompatibility.disabled = true;
  ollamaCompatibilityStatus.textContent = "Rechecking and recording the verified Ollama release…";
  try {
    const result = await api(
      "/api/v1/learned-retrieval/ollama-compatibility/accept",
      {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          confirmation: `accept Ollama ${candidate.observed_runtime_version} ${candidate.profile_digest}`,
        }),
      },
    );
    ollamaCompatibilityCandidate = result.candidate;
    ollamaCompatibilityIdentity = {
      ...ollamaCompatibilityIdentity,
      configured_runtime_version: result.candidate.configured_runtime_version,
      installed_runtime_version: result.candidate.observed_runtime_version,
      accepted_runtime_version: result.receipt.runtime_version,
      candidate_runtime_version: result.candidate.observed_runtime_version,
    };
    renderOllamaCompatibilityIdentity();
    acceptOllamaCompatibility.hidden = true;
    acceptLearnedReadiness(result.readiness);
    renderLearnedReadiness(learnedReadiness);
    ollamaCompatibilityStatus.textContent = `Ollama ${result.receipt.runtime_version} is accepted for this model and will be rechecked on startup.`;
    await scheduleQueueRefresh({readinessOverride: learnedReadiness});
  } catch (error) {
    ollamaCompatibilityStatus.textContent = userFacingErrorMessage(error.message);
  } finally {
    acceptOllamaCompatibility.disabled = false;
    checkOllamaCompatibility.disabled = false;
    renderSystemStatus();
  }
});

learnedActions.addEventListener("click", async event => {
  const cancel = event.target.closest("button[data-learned-cancel]");
  const retry = event.target.closest("button[data-learned-retry]");
  const actionButton = event.target.closest("button[data-learned-action]");
  if (!cancel && !retry && !actionButton) return;
  const button = cancel || retry || actionButton;
  if (learnedActions.inert) return;
  learnedActions.inert = true;
  button.disabled = true;
  learnedStatus.setAttribute("aria-busy", "true");
  try {
    if (cancel) {
      learnedMessage.textContent = "Cancelling learned retrieval work…";
      await api(`/api/v1/jobs/${encodeURIComponent(cancel.dataset.learnedCancel)}/cancel`, {method: "POST"});
    } else if (retry) {
      learnedMessage.textContent = "Retrying learned retrieval work…";
      await api(`/api/v1/jobs/${encodeURIComponent(retry.dataset.learnedRetry)}/retry`, {method: "POST"});
    } else {
      const kind = actionButton.dataset.learnedKind;
      const action = actionButton.dataset.learnedAction;
      const component = kind === "dense"
        ? learnedReadiness.dense_index
        : learnedReadiness.internal_references;
      let confirmation = null;
      if (["rebuild", "deactivate"].includes(action)) {
        const accepted = window.confirm(
          `${action === "rebuild" ? "Rebuild" : "Deactivate"} the ${kind === "dense" ? "learned passage index" : "internal-reference map"} for the current corpus?\n\nThe document corpus and retained originals will not be changed.`
        );
        if (!accepted) return;
        confirmation = `${action} ${kind} ${component.generation_id} ${component.component_profile_digest}`;
      }
      learnedMessage.textContent = `${action[0].toUpperCase()}${action.slice(1)} requested…`;
      const result = await api("/api/v1/learned-retrieval/actions", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({kind, action, confirmation}),
      });
      if (result.readiness) {
        acceptLearnedReadiness(result.readiness);
        renderLearnedReadiness(learnedReadiness);
        await scheduleQueueRefresh({readinessOverride: learnedReadiness});
      }
    }
    learnedMessage.textContent = "Learned retrieval status has been updated.";
    scheduleOperationalRefresh().catch(() => {});
  } catch (error) {
    learnedMessage.textContent = userFacingErrorMessage(error.message);
  } finally {
    learnedStatus.setAttribute("aria-busy", "false");
    learnedActions.inert = false;
    button.disabled = false;
  }
});

async function initializeEventStream() {
  let after = 0;
  try {
    const snapshot = await api("/api/v1/events?after=2147483647&limit=1");
    after = snapshot.latest_event_id;
  } catch (_error) {
    after = 0;
  }
  const eventStream = new EventSource(`/api/v1/events?after=${encodeURIComponent(after)}`);
  eventStream.addEventListener("open", () => {
    if (!liveUpdatesReconnecting) return;
    liveUpdatesReconnecting = false;
    renderSystemStatus();
    scheduleOperationalRefresh().catch(() => {});
  });
  eventStream.addEventListener("job", event => {
    window.__ragiLastEventId = event.lastEventId;
    document.documentElement.dataset.eventId = event.lastEventId;
    let jobEvent = null;
    try { jobEvent = JSON.parse(event.data); } catch (_error) { jobEvent = null; }
    if (
      jobEvent
      && !jobEvent.progress_stage
      && TERMINAL_JOB_STATES.has(jobEvent.state)
    ) {
      scheduleOperationalRefresh().catch(() => {});
      notePossibleWikiChange();
    }
    refreshChatFromEvent(jobEvent);
  });
  eventStream.addEventListener("error", () => {
    if (liveUpdatesReconnecting) return;
    liveUpdatesReconnecting = true;
    renderSystemStatus();
    scheduleOperationalRefresh().catch(() => {});
  });
}
setInterval(() => {
  // The working queue alone cannot report completion for a saved version.
  const preparingSelection = topicLibrary?.full_text_chat && topicLibrary.cards.some(
    card => selectedTopicProjects.has(card.body_id) && card.saved_search_missing && savedSearchRunning(card)
  );
  const refreshStatus = preparingSelection ? scheduleOperationalRefresh : scheduleQueueRefresh;
  refreshStatus().catch(() => {});
}, 5000);
scheduleOperationalRefresh().catch(error => { statusActionFeedback.textContent = userFacingErrorMessage(error.message); });
initializeEventStream().catch(() => {
  liveUpdatesReconnecting = true;
  renderSystemStatus();
});
initializeWiki();
initializeChat({
  onCheckedTopicsChanged: ids => {
    selectedTopicProjects.clear();
    ids.forEach(id => selectedTopicProjects.add(id));
    topicLibraryGrid.querySelectorAll("[data-topic-project]").forEach(checkbox => {
      checkbox.checked = selectedTopicProjects.has(checkbox.dataset.topicProject);
    });
    updateTopicProjectSelection();
  },
  onOpenReviewedAnswer: messageId => {
    activatePrimaryView(document.querySelector('[data-view="wiki"]'));
    window.sessionStorage.setItem("ragi.activeView.v1", "wiki");
    openReviewedAnswerInWiki(messageId);
  },
  onKnowledgeChanged: async () => {
    await scheduleOperationalRefresh();
    await notePossibleWikiChange();
  }
});

const uploadMethod = document.querySelector("#pdf-extractor");
const methods = document.querySelector("#pdf-methods");
const methodFeedback = document.querySelector("#pdf-method-feedback");
const markerAvailability = document.querySelector("#pdf-marker-availability");
let pdfExtractorChanged = false;
let savedMethod = null;
let savingMethod = false;
let methodRequest = 0;
uploadMethod.addEventListener("change", () => { pdfExtractorChanged = true; });

function showPdfImportMethod(settings) {
  if (!["original", "marker"].includes(settings.default_extractor)) throw new Error("Unknown PDF import method");
  savedMethod = settings.default_extractor;
  if (!pdfExtractorChanged) uploadMethod.value = savedMethod;
  for (const input of methods.querySelectorAll("input")) {
    input.checked = input.value === settings.default_extractor;
    input.disabled = input.value === "marker" && settings.marker_available === false;
  }
  markerAvailability.hidden = settings.marker_available !== false;
  methods.disabled = false;
  methodFeedback.textContent = settings.preference_warning || "";
}

async function refreshPdfImportMethod() {
  if (savingMethod) return false;
  const version = ++methodRequest;
  try {
    const settings = await api("/api/v1/ingestion-settings");
    if (version === methodRequest) showPdfImportMethod(settings);
    return true;
  } catch {
    if (version === methodRequest) {
      methods.disabled = true;
      methodFeedback.textContent = "Could not read the default import method. Reopen Settings to try again.";
    }
    return false;
  }
}

methods.addEventListener("change", async event => {
  const choice = event.target.value;
  savingMethod = true;
  ++methodRequest;
  methods.disabled = true;
  methodFeedback.textContent = "Saving the default import method…";
  try {
    const settings = await api("/api/v1/ingestion-settings", {
      method: "PUT", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({default_extractor: choice}),
    });
    pdfExtractorChanged = false;
    showPdfImportMethod(settings);
    methodFeedback.textContent = "Saved for new PDF imports.";
  } catch (error) {
    savingMethod = false;
    for (const input of methods.querySelectorAll("input")) input.checked = input.value === savedMethod;
    if (await refreshPdfImportMethod()) {
      methodFeedback.textContent = `Could not save this import method. ${userFacingErrorMessage(error.message)}`;
    }
  } finally {
    savingMethod = false;
  }
});
const pdfExtractorSettingsReady = refreshPdfImportMethod();
