import { createFollowUps, followUpRequest } from "/static/partial-follow-up.js?v=1";
import { previewGuidance, renderGuidance } from "/static/topic-guidance.js?v=2";
import { apiRequest, codexSignInMessage, userFacingErrorMessage } from "/static/security.js?v=0.1.3";
import { initializeChatSessions } from "/static/chat-sessions.js?v=0.1.1";
import { answerMarkupHtml } from "/static/answer-markup.js";

const storageKey = "ragi.activeChatSession.v1";
const topicSelectionKey = "ragi.topicSelection.v1";
const pendingStorageKey = "ragi.pendingChatAttempt.v1";
const answerDetailStorageKey = "ragi.answerDetail.v1";
const effortStorageKey = "ragi.chatEffort.v1";
const preferenceMigrationKey = "ragi.chatPreferencesMigrated.v1";
const answerDetailConfigurationTimeoutMs = 2500;
const historyElement = document.querySelector("#chat-history");
const statusElement = document.querySelector("#chat-session-status");
const form = document.querySelector("#chat-form");
const questionElement = document.querySelector("#question");
const submitButton = form.querySelector('button[type="submit"]');
const cancelButton = document.querySelector("#cancel-chat-job");
const extensionForm = document.querySelector("#extend-chat-time");
const extraMinutes = document.querySelector("#extra-chat-minutes");
const extensionFeedback = document.querySelector("#time-extension-feedback");
const workHeading = document.querySelector("#chat-work-heading");
const activeChatControls = document.querySelector("#active-chat-controls");
const activeChatMessage = document.querySelector("#active-chat-message");
const newSessionButton = document.querySelector("#new-chat-session");
const answerMemoryToggle = document.querySelector("#answer-memory-enabled");
const graphRoutingToggle = document.querySelector("#graph-routing-enabled");
const freshRetrievalToggle = document.querySelector("#fresh-retrieval-enabled");
const exactShortcutToggle = document.querySelector("#exact-memory-shortcut-enabled");
const profileStatus = document.querySelector("#evidence-profile-status");
const profileLockStatus = document.querySelector("#evidence-profile-lock-status");
const profileControls = document.querySelector("#evidence-lane-controls");
const restoreProfileButton = document.querySelector("#restore-evidence-profile");
const chatProfileGuidance = document.querySelector("#chat-profile-guidance");
const answerDetailControls = document.querySelector("#answer-detail-controls");
const answerDetailSelect = document.querySelector("#answer-detail");
const effortSelect = document.querySelector("#chat-effort");
const answerDetailStatus = document.querySelector("#answer-detail-status");
const linkedSession = /^#chat\/(session:[a-f0-9]{32})$/.exec(window.location.hash);
let sessionId = linkedSession?.[1] ?? window.localStorage.getItem(storageKey);
if (linkedSession) {
  window.sessionStorage.setItem("ragi.activeView.v1", "chat");
  window.history.replaceState(null, "", window.location.pathname + window.location.search);
}
let activeMessageId = null;
let activeJobId = null;
let answerDetailSupported = false;
let supportedAnswerDetailModes = new Set(["standard"]);
let resolveAnswerDetailConfiguration;
const answerDetailConfigurationReady = new Promise(resolve => {
  resolveAnswerDetailConfiguration = resolve;
});
let sharedPreferences = null;
let chatCapabilitiesKnown = false;
let signInProblem = "";
let reasoningDigest = null;
let preferenceRequest = Promise.resolve();
let preferenceRevision = 0;
let preferenceReady = false;
let chatRollback = false;
let legacyPreferences = {};
let polling = false;
let knowledgeChanged = async () => {};
let evidenceProfiles = [];
let selectedEvidenceProfileId = null;
let defaultEvidenceProfileId = "ragi-evidence-lanes-production.v1";
const progressEventsByJobId = new Map();
const messagesByJobId = new Map();
let pendingSubmissionInFlight = false;
let preparingQuestion = false;
let sessionTransitionPromise = null;
let sessionOperationGeneration = 0;
let savedChats = null;
let loadedSession = null;
let projectCards = [];
let scopedProjectsEnabled = false;
let projectSelectionConfigured = false;
let activeTopicId = null;
let activeTopicPaused = false;
let topicSelection = readTopicSelection();
// A response about an older chat can arrive after a choice on the Topics page.
let topicChoiceRevision = 0;
let singleChat = false;
let fullTextChat = false;
let editPointer = null;

function editableTopic() {
  return singleChat && !activeTopicPaused && projectCards.find(card =>
    card.body_id === activeTopicId && card.is_modified && card.working_pointer_digest);
}
let onTopicSelectionChanged = () => {};
let draftProjectIds = null;
const projectSelection = document.querySelector("#chat-project-selection");
const projectSummary = document.querySelector("#chat-project-selection-summary");
const projectSelectionGuidance = document.querySelector("#chat-topic-selection-guidance");
const projectSelectionDescription = document.querySelector("#chat-topic-selection-description");
const projectOptions = document.querySelector("#chat-project-options");
const projectCheckboxes = document.querySelector("#chat-project-checkboxes");

const projectDraftKey = id => `ragi.chatProjectDraft.v1:${id}`;

function setProjectDraft(ids) {
  draftProjectIds = ids;
  if (ids === null) window.sessionStorage.removeItem(projectDraftKey(sessionId));
  else window.sessionStorage.setItem(projectDraftKey(sessionId), JSON.stringify(ids));
}

function readProjectDraft(id) {
  try {
    const ids = JSON.parse(window.sessionStorage.getItem(projectDraftKey(id)) || "null");
    return Array.isArray(ids) && ids.every(value => typeof value === "string") ? ids : null;
  } catch {
    return null;
  }
}

function readTopicSelection() {
  try {
    const selection = JSON.parse(window.sessionStorage.getItem(topicSelectionKey) || "null");
    return Array.isArray(selection?.ids) && selection.ids.every(id => typeof id === "string")
      ? {ids: selection.ids, saved: Boolean(selection.saved)} : null;
  } catch {
    return null;
  }
}

function checkedTopicIds() {
  const available = new Set(projectCards.map(card => card.body_id));
  return (topicSelection?.ids || []).filter(id => available.has(id));
}

export function setSelectedTopics(ids, {saved = topicSelection?.saved ?? false} = {}) {
  topicChoiceRevision += 1;
  applyTopicSelection(ids, saved);
}

function applyTopicSelection(ids, saved) {
  if (!ids.includes(activeTopicId)) editPointer = null;
  topicSelection = {ids: [...new Set(ids)], saved: singleChat ? false : saved};
  window.sessionStorage.setItem(topicSelectionKey, JSON.stringify(topicSelection));
  onTopicSelectionChanged(checkedTopicIds());
  restoreChatInputState();
}

function nextProjectIds() {
  if (!scopedProjectsEnabled) return draftProjectIds ?? loadedSession?.selected_project_ids ?? null;
  const ids = checkedTopicIds();
  if (singleChat) return ids;
  const useWorkingCopy = !activeTopicPaused && ids.length === 1 && ids[0] === activeTopicId
    && !topicSelection?.saved && loadedSession?.selected_project_ids == null;
  return useWorkingCopy ? null : ids;
}

export function topicSelectionProblem() {
  if (!projectSelectionConfigured) return "RAGI is waiting for the topic list.";
  if (activeTopicPaused && !scopedProjectsEnabled) return "Resume modifications in Topics before asking a question.";
  if (!scopedProjectsEnabled && nextProjectIds() !== null) {
    return "Topic selection is paused. Start a new chat to ask about the active topic.";
  }
  if (singleChat && topicSelection && topicSelection.ids.length !== checkedTopicIds().length) {
    return "A selected topic is no longer available. Choose the topics again before asking.";
  }
  if (scopedProjectsEnabled && !checkedTopicIds().length) {
    return "Tick at least one topic to ask a question. You can choose topics on the Topics page.";
  }
  if (fullTextChat && checkedTopicIds().length > 1) {
    return "Open Wiki → Selected topics to view them together. For Chat, select one Topic.";
  }
  if (fullTextChat) {
    const selected = projectCards.find(card => card.body_id === checkedTopicIds()[0]);
    if (selected?.saved_search_missing && !(selected.body_id === activeTopicId && editPointer)) {
      return ["queued", "leased", "running"].includes(selected.saved_search_preparation)
        ? "RAGI is preparing this saved Topic. Check progress in Topics before asking."
        : "This saved Topic is not ready. Open Topics and prepare or retry the saved search.";
    }
  }
  const damaged = projectCards.find(c => c.guidance_damaged && checkedTopicIds().includes(c.body_id));
  if (scopedProjectsEnabled && damaged) {
    return `Guidance could not be verified. Deselect “${damaged.title}” and check the library backup before recovery.`;
  }
  return "";
}

function questionGuidance() {
  if (!scopedProjectsEnabled) return {};
  const ids = checkedTopicIds();
  const cards = projectCards.filter(c => ids.includes(c.body_id) && c.guidance_revision != null);
  if (!cards.length) return {};
  return {guidance_revisions: Object.fromEntries(cards.map(c => [c.body_id, c.guidance_revision])),
    disable_guidance: Boolean(document.querySelector("#omit-guidance")?.checked)};
}

function questionTopicScope() {
  const ids = nextProjectIds();
  if (singleChat && ids !== null) {
    const topics = ids.map(project_id => {
      const card = projectCards.find(item => item.body_id === project_id);
      const choice = {project_id, version_id: card.selected_version_id};
      if (project_id === activeTopicId && editPointer) choice.working_pointer_digest = editPointer;
      return choice;
    });
    return {selection: {version: 2, topics}};
  }
  if (ids !== null) return {project_ids: ids};
  return scopedProjectsEnabled ? {working_topic_id: activeTopicId} : {};
}

function renderProjectSelection() {
  const ids = checkedTopicIds();
  projectSelection.hidden = !projectSelectionConfigured || !scopedProjectsEnabled
    || Boolean(loadedSession?.read_only);
  renderGuidance(projectSelection.hidden ? [] : projectCards.filter(c => ids.includes(c.body_id)));
  if (projectSelection.hidden) return;
  const labels = new Map(projectCards.map(card => [card.body_id, card.title]));
  const usesWorkingCopy = nextProjectIds() === null;
  projectSummary.textContent = ids.length
    ? `— ${ids.map(id => labels.get(id)).join(", ")}${usesWorkingCopy ? " (working copy)" : ""}`
    : "— no topics selected";
  projectSelectionDescription.textContent = usesWorkingCopy
    ? "RAGI will use the loaded working copy, including unsaved changes."
    : "RAGI uses the latest saved version of each selected topic.";
  if (singleChat) {
    projectSelectionDescription.textContent = editPointer
      ? "Your edits replace the open topic’s saved version for this question."
      : "RAGI will use the saved versions shown below.";
    if (editPointer) projectSummary.textContent += " (including my edits)";
    else if (ids.includes(activeTopicId) && projectCards.some(c => c.is_active && c.is_modified)) {
      projectSummary.textContent += " · Unsaved edits excluded";
    }
  }
  const options = projectCards.map(card =>
    `<label><input type="checkbox" data-chat-project="${escapeHtml(card.body_id)}" ${ids.includes(card.body_id) ? "checked" : ""}> ${escapeHtml(card.title)}</label>
     ${singleChat ? `<small>Saved ${escapeHtml(card.saved_at)} · ${escapeHtml(card.selected_version_id.slice(-8))}</small>` : ""}
     ${card === editableTopic() && ids.includes(card.body_id) ?
       `<label><input type="checkbox" data-include-edits ${editPointer ? "checked" : ""}> Include my edits</label>` : ""}`
  ).join("");
  if (projectCheckboxes.innerHTML !== options) {
    const focused = document.activeElement?.dataset.chatProject;
    const editsFocused = document.activeElement?.hasAttribute("data-include-edits");
    projectCheckboxes.innerHTML = options;
    if (editsFocused) projectCheckboxes.querySelector("[data-include-edits]")?.focus();
    if (focused) projectCheckboxes.querySelector(`[data-chat-project="${CSS.escape(focused)}"]`)?.focus();
  }
  projectOptions.disabled = chatNavigationBusy();
}

export function configureProjectSelection(cards, enabled, activeId = null, paused = false, versioned = false, fullText = false) {
  singleChat = versioned;
  fullTextChat = fullText;
  const notice = document.querySelector("#full-text-chat-notice");
  if (notice) notice.hidden = !fullTextChat;
  projectCards = cards || [];
  projectSelectionConfigured = cards !== null;
  scopedProjectsEnabled = enabled;
  activeTopicId = activeId;
  activeTopicPaused = paused;
  if (editPointer && editableTopic()?.working_pointer_digest !== editPointer) {
    editPointer = null;
    statusElement.textContent = "Your working copy changed. Check the selection before asking again.";
  }
  if (singleChat && topicSelection === null && activeId) {
    applyTopicSelection(loadedSession?.selected_project_ids ?? [activeId], false);
  }
  onTopicSelectionChanged(checkedTopicIds());
  restoreChatInputState();
}

export async function startProjectChat(ids) {
  if (!scopedProjectsEnabled || !ids.length) return "Select a Topic before starting Chat.";
  if (chatNavigationBusy()) return "Wait for the current Chat operation to finish.";
  const selectionAtRequest = topicChoiceRevision;
  if (!await startNewChat()) return sessionNotice.textContent || "Chat could not start.";
  if (selectionAtRequest !== topicChoiceRevision) {
    return "Topic selection changed. Check your selection before starting Chat.";
  }
  editPointer = null;
  setProjectDraft([...ids]);
  setSelectedTopics(ids, {saved: true});
  projectSelection.open = false;
  return "";
}
let earlierMessagesCursor = null;
let earlierLoading = false;
const earlierMessagesButton = document.querySelector("#load-earlier-chat-messages");
const sessionNotice = document.querySelector("#chat-session-notice");
const draftKey = id => `ragi.chatDraft.v1:${id || "new"}`;
const readOnlyAttemptKey = id => `ragi.readOnlyChatAttempt.v1:${id}`;

function chatNavigationBusy() {
  const pending = readPendingAttempt();
  return Boolean(activeMessageId || preparingQuestion || pendingSubmissionInFlight || sessionTransitionPromise
    || earlierLoading || pending);
}

function currentFollowUp(message) {
  if (loadedSession?.session_id !== message.session_id || loadedSession.read_only ||
      !loadedSession.messages.some(item => item.follow_up_offer?.reference.digest === message.follow_up_offer.reference.digest)) {
    return {problem: "Reopen the original answer before asking this follow-up."};
  }
  return followUpRequest(message, {
    cards: projectCards, ids: checkedTopicIds(), single: singleChat, edits: editPointer,
    inherited: loadedSession.selected_project_ids, usingWorking: nextProjectIds() === null,
    active: activeTopicPaused ? null : activeTopicId, guidance: questionGuidance(),
    problem: signInProblem || topicSelectionProblem() || (!selectedEvidenceProfileId ? "Check your search settings before asking." : ""),
    settings: {profile_id: selectedEvidenceProfileId, answer_detail: selectedAnswerDetail(), effort: effortSelect.value},
  });
}

async function askFollowUp(message, question, reviewed) {
  if (chatNavigationBusy() || !question) return;
  preparingQuestion = true;
  restoreChatInputState();
  savedChats?.updateBusy();
  try {
    await waitForChatPreferences();
    const next = currentFollowUp(message);
    if (next.problem) return next.problem;
    if (JSON.stringify(next.request) !== JSON.stringify(reviewed) || sessionId !== message.session_id
      || activeMessageId || readPendingAttempt()) return "Your settings changed. Edit and review the question again.";
    saveCurrentDraft();
    const attempt = {
      ...reviewed, session_id: sessionId, question, interactive_time_budget: true,
      idempotency_key: crypto.randomUUID(), reasoning_digest: reasoningDigest, status: "sending",
    };
    savePendingAttempt(attempt);
    renderPendingAttempt(attempt);
    await admitPendingAttempt(attempt);
  } catch (error) {
    return userFacingErrorMessage(error.message);
  } finally {
    preparingQuestion = false;
    restoreChatInputState();
    savedChats?.updateBusy();
  }
}

const followUps = createFollowUps({current: currentFollowUp, busy: chatNavigationBusy, submit: askFollowUp});

function showSignInProblem(code) {
  const login = codexSignInMessage(code);
  const problem = code === "compatible_key_required" ? userFacingErrorMessage(code) : login;
  document.querySelector("#chat-model-recheck").hidden = !login;
  const message = document.querySelector("#chat-model-message");
  if (problem === signInProblem && message.textContent === problem) return;
  signInProblem = problem;
  message.textContent = problem;
  document.querySelector("#chat-model-notice").hidden = !problem;
  restoreChatInputState();
}

function displayReader(provider, model, endpoint, digest) {
  reasoningDigest = digest || null;
  const destination = document.querySelector("#chat-model-destination");
  const name = {"codex-cli": "Codex", "ollama": "Ollama", "openai-compatible": "OpenAI-compatible API"}[provider];
  destination.textContent = name && model ? name + " · " + model + (endpoint ? " · " + endpoint : "") : "";
}
window.addEventListener("ragi:reasoning-access", ({detail}) => {
  const selection = detail.selection;
  displayReader(selection.provider, selection.model,
    selection.provider === "codex-cli" ? null : selection.endpoint, detail.profile_digest);
  showSignInProblem(detail.failure_code);
});

function restoreChatInputState() {
  const ids = nextProjectIds();
  const problem = topicSelectionProblem();
  const selectionPaused = ids !== null && !scopedProjectsEnabled;
  questionElement.disabled = Boolean(sessionTransitionPromise || loadedSession?.read_only || problem);
  historyElement.dataset.questionTopicBlocked = String(Boolean(problem));
  historyElement.dataset.usesSavedTopics = String(ids !== null);
  projectSelectionGuidance.hidden = Boolean(!problem || loadedSession?.read_only);
  projectSelectionGuidance.textContent = problem;
  submitButton.disabled = Boolean(chatNavigationBusy() || loadedSession?.read_only || !selectedEvidenceProfileId || problem || signInProblem);
  newSessionButton.disabled = chatNavigationBusy() || Boolean(problem && !selectionPaused);
  renderProjectSelection();
  followUps.refresh();
}

function saveCurrentDraft() {
  window.sessionStorage.setItem(draftKey(sessionId), questionElement.value);
}

async function selectSavedSession(id) {
  if (chatNavigationBusy()) return false;
  saveCurrentDraft();
  const generation = ++sessionOperationGeneration;
  const selectionAtRequest = topicChoiceRevision;
  const operation = api(`/api/v1/chat/sessions/${encodeURIComponent(id)}`).then(session => {
    if (generation !== sessionOperationGeneration) return false;
    renderSession(session, {preserveEarlier:false, selectionAtRequest});
    if (activeMessageId) pollActiveMessage();
    else if (!session.read_only) questionElement.focus();
    return true;
  }).catch(error => {
    if (generation === sessionOperationGeneration) {
      sessionNotice.textContent = error.message === "session_not_found"
        ? "That chat is unavailable. Your current conversation is unchanged."
        : "Could not open that chat. Your current conversation is unchanged.";
    }
    return false;
  });
  sessionTransitionPromise = operation;
  restoreChatInputState();
  savedChats?.updateBusy();
  try { return await operation; }
  finally {
    if (sessionTransitionPromise === operation) sessionTransitionPromise = null;
    restoreChatInputState();
    savedChats?.updateBusy();
  }
}

async function startNewChat() {
  if (chatNavigationBusy()) return false;
  const problem = topicSelectionProblem();
  if (problem && (scopedProjectsEnabled || !projectSelectionConfigured || activeTopicPaused)) {
    sessionNotice.textContent = problem;
    return false;
  }
  saveCurrentDraft();
  try {
    await createSession({forceNew: true});
    editPointer = null;
    renderProjectSelection();
    return true;
  }
  catch (error) { sessionNotice.textContent = "Could not start a new chat. Your current conversation is unchanged."; return false; }
}

function removeDeletedSession(id) {
  window.sessionStorage.removeItem(draftKey(id));
  window.sessionStorage.removeItem(projectDraftKey(id));
  window.sessionStorage.removeItem(readOnlyAttemptKey(id));
  if (readPendingAttempt()?.session_id === id) clearPendingAttempt();
  if (id !== sessionId) return;
  ++sessionOperationGeneration;
  sessionId = null;
  loadedSession = null;
  draftProjectIds = null;
  earlierMessagesCursor = null;
  earlierMessagesButton.hidden = true;
  window.localStorage.removeItem(storageKey);
  historyElement.innerHTML = "";
  messagesByJobId.clear();
  questionElement.value = "";
  questionElement.disabled = false;
  sessionNotice.textContent = "Chat removed from history. You can start a new conversation.";
  savedChats?.setSelected(null);
  synchronizeQuestionComposer();
}

async function loadEarlierMessages() {
  if (!earlierMessagesCursor || earlierLoading || sessionTransitionPromise) return;
  const requestedId = sessionId;
  const generation = sessionOperationGeneration;
  const previousScroll = document.querySelector("#chat").scrollHeight - document.querySelector("#chat").scrollTop;
  earlierLoading = true;
  earlierMessagesButton.disabled = true;
  savedChats?.updateBusy();
  try {
    const page = await api(`/api/v1/chat/sessions/${encodeURIComponent(requestedId)}/messages?cursor=${encodeURIComponent(earlierMessagesCursor)}`);
    if (sessionId !== requestedId || generation !== sessionOperationGeneration) return;
    renderSession({...loadedSession, messages:[...page.items, ...loadedSession.messages], earlier_messages_cursor:page.next_cursor}, {preserveEarlier:false});
    const view = document.querySelector("#chat");
    view.scrollTop = view.scrollHeight - previousScroll;
  } catch (error) {
    if (sessionId === requestedId) sessionNotice.textContent = "Could not load earlier messages. Try again; the visible messages are unchanged.";
  } finally {
    earlierLoading = false;
    earlierMessagesButton.disabled = false;
    restoreChatInputState();
    savedChats?.updateBusy();
  }
}

const terminalStates = new Set(["completed", "terminal_failure"]);
const answerOutcomes = new Set(["completed", "partial_answer"]);
const retryableQuestionOutcomes = new Set(["timeout", "provider_unavailable"]);
const knownAnswerDetailModes = ["brief", "standard", "expanded"];
const answerDetailLabels = {brief: "Brief", standard: "Standard", expanded: "Expanded"};
const progressNodes = [
  {id: "question", label: "Question", x: 30, y: 55},
  {id: "understanding_question", label: "Bind question", labelLines: ["Bind", "question"], x: 105, y: 55},
  {id: "checking_exact_answer", label: "Check exact answer", labelLines: ["Check exact", "answer"], x: 185, y: 55},
  {id: "planning_requirements", label: "Plan answer", labelLines: ["Plan", "answer"], x: 265, y: 55},
  {id: "discovering_structure", label: "Find sections", labelLines: ["Find", "sections"], labelX: -4, x: 340, y: 55},
  {id: "reviewing_answer_contract", label: "Review answer scope", labelLines: ["Review", "answer scope"], labelX: 4, x: 415, y: 55},
  {id: "checking_memory", label: "Reuse prior evidence", x: 500, y: 25, labelY: -18},
  {id: "exploring_graph", label: "Explore knowledge graph", x: 500, y: 95},
  {id: "searching_documents", label: "Search corpus", x: 595, y: 25, labelY: -18, additionalStages: ["embedding_queries", "searching_dense_index", "choosing_reading_strategy"]},
  {id: "searching_requirements", label: "Search requirements", x: 595, y: 95, labelY: -18},
  {id: "validating_sources", label: "Fuse and admit sources", x: 700, y: 58, labelY: -18, additionalStages: ["fusing_retrieval", "reranking_evidence", "reading_document_scopes"]},
  {id: "checking_evidence", label: "Match and assess evidence", x: 700, y: 175, labelY: -18, additionalStages: ["assessing_relevance"]},
  {id: "checking_coverage", label: "Check coverage", labelLines: ["Check", "coverage"], x: 600, y: 175, labelY: -18},
  {id: "recovering_structural_context", label: "Follow related context", x: 600, y: 245, additionalStages: ["following_document_references"]},
  {id: "corrective_retrieval", label: "Fill evidence gaps", x: 700, y: 245},
  {id: "assembling_evidence_pack", label: "Assemble context", x: 500, y: 175, additionalStages: ["consolidating_findings", "interpreting_figure"]},
  {id: "extracting_claims", label: "Extract claims", x: 400, y: 175, labelY: -18},
  {id: "producing_answer", label: "Draft answer", x: 300, y: 175, labelY: -18, additionalStages: ["composing_answer"]},
  {id: "checking_factual_support", label: "Verify factual support", x: 200, y: 175},
  {id: "checking_usefulness", label: "Review usefulness", x: 100, y: 175},
  {id: "revising_answer", label: "Revise answer", x: 150, y: 110},
  {id: "release_checks", label: "Release checks", x: 100, y: 295, primaryStage: "final_checks", additionalStages: ["checking_answer", "verifying_quality"]},
  {id: "publishing_memory", label: "Update memory", x: 300, y: 295},
  {id: "providing_response", label: "Provide response", x: 500, y: 295}
];
const progressEdges = [
  ["question", "understanding_question"],
  ["understanding_question", "checking_exact_answer"],
  ["checking_exact_answer", "planning_requirements"],
  ["planning_requirements", "discovering_structure"],
  ["discovering_structure", "reviewing_answer_contract"],
  ["reviewing_answer_contract", "checking_memory"], ["reviewing_answer_contract", "exploring_graph"],
  ["checking_memory", "searching_documents"], ["exploring_graph", "searching_documents"],
  ["exploring_graph", "searching_requirements"], ["searching_documents", "validating_sources"],
  ["searching_requirements", "validating_sources"],
  ["validating_sources", "checking_evidence"], ["checking_evidence", "checking_coverage"],
  ["checking_coverage", "assembling_evidence_pack"], ["assembling_evidence_pack", "extracting_claims"],
  ["extracting_claims", "producing_answer"], ["producing_answer", "checking_factual_support"],
  ["checking_factual_support", "checking_usefulness"], ["checking_usefulness", "release_checks"],
  ["release_checks", "publishing_memory"], ["publishing_memory", "providing_response"],
  ["checking_coverage", "recovering_structural_context", "conditional"],
  ["recovering_structural_context", "checking_evidence", "conditional"],
  ["checking_coverage", "corrective_retrieval", "conditional"],
  ["corrective_retrieval", "validating_sources", "conditional", "right-bypass"],
  ["checking_factual_support", "revising_answer", "conditional"],
  ["checking_usefulness", "revising_answer", "conditional"],
  ["revising_answer", "checking_factual_support", "conditional"]
];

const escapeHtml = value => String(value).replace(/[&<>'"]/g, character => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;"
})[character]);

function supportedAnswerDetail(preferred) {
  if (supportedAnswerDetailModes.has(preferred)) return preferred;
  if (supportedAnswerDetailModes.has("standard")) return "standard";
  return knownAnswerDetailModes.find(mode => supportedAnswerDetailModes.has(mode)) || "standard";
}

function setAttributeIfChanged(element, name, value) {
  if (element.getAttribute(name) !== value) element.setAttribute(name, value);
}

function setTextIfChanged(element, value) {
  if (element.textContent !== value) element.textContent = value;
}

function toggleClassIfChanged(element, name, enabled) {
  if (element.classList.contains(name) !== enabled) element.classList.toggle(name, enabled);
}

async function waitForAnswerDetailConfiguration() {
  let timeoutId;
  const timeout = new Promise((_, reject) => {
    timeoutId = window.setTimeout(() => {
      reject(new Error(
        "Answer detail options could not be confirmed. Check the application status and try again."
      ));
    }, answerDetailConfigurationTimeoutMs);
  });
  try {
    await Promise.race([answerDetailConfigurationReady, timeout]);
  } finally {
    window.clearTimeout(timeoutId);
  }
}

function updateAnswerDetailSelection(preferred) {
  const selected = supportedAnswerDetail(preferred);
  if (answerDetailSelect.value !== selected) answerDetailSelect.value = selected;
  if (window.localStorage.getItem(answerDetailStorageKey) !== selected) {
    window.localStorage.setItem(answerDetailStorageKey, selected);
  }
  return selected;
}

function showSharedPreferences() {
  if (!sharedPreferences) return;
  if (chatCapabilitiesKnown) {
    updateAnswerDetailSelection(sharedPreferences.answer_detail);
  } else {
    answerDetailSelect.value = sharedPreferences.answer_detail;
  }
  effortSelect.value = chatRollback ? "standard" : sharedPreferences.effort;
  const disabled = !preferenceReady || !chatCapabilitiesKnown;
  if (effortSelect.disabled !== disabled) effortSelect.disabled = disabled;
  if (answerDetailSelect.disabled !== disabled) answerDetailSelect.disabled = disabled;
  followUps.refresh();
}

function updateSharedPreferences(changes = null) {
  const revision = ++preferenceRevision;
  async function synchronize() {
    const path = "/api/v1/chat/preferences";
    const save = values => api(path, {
      method: "PATCH", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(values), signal: AbortSignal.timeout(5000)
    });
    let result;
    if (changes) {
      result = await save(changes);
    } else {
      result = await api(path, {signal: AbortSignal.timeout(5000)});
      if (!result.configured && Object.keys(legacyPreferences).length) {
        result = await save({...legacyPreferences, initialize_only: true});
      }
      legacyPreferences = {};
      window.localStorage.setItem(preferenceMigrationKey, "true");
    }
    if (revision === preferenceRevision) {
      sharedPreferences = result;
      preferenceReady = true;
      showSharedPreferences();
    }
  }
  preferenceRequest = preferenceRequest.catch(() => {}).then(synchronize);
  preferenceRequest.catch(error => {
    if (revision !== preferenceRevision) return;
    preferenceReady = false;
    effortSelect.disabled = true;
    answerDetailSelect.disabled = true;
    statusElement.textContent = "Chat preferences could not be synchronized. Reopen Chat to retry. " +
      userFacingErrorMessage(error.message);
  });
  return preferenceRequest;
}

async function waitForChatPreferences() {
  await waitForAnswerDetailConfiguration();
  // Another client can change the saved settings while this tab stays open.
  await preferenceRequest;
  updateSharedPreferences();
  let pending;
  do {
    pending = preferenceRequest;
    await pending;
  } while (pending !== preferenceRequest);
  if (!preferenceReady) throw new Error("Chat preferences could not be confirmed. Reopen Chat to retry.");
}

function selectedAnswerDetail() {
  return updateAnswerDetailSelection(answerDetailSelect.value || "standard");
}

function expansionAnswerDetail(current, hasEvidenceLimitations = false) {
  const normalizedCurrent = knownAnswerDetailModes.includes(current) ? current : "standard";
  const currentIndex = knownAnswerDetailModes.indexOf(normalizedCurrent);
  const next = knownAnswerDetailModes.find(
    (mode, index) => index > currentIndex && supportedAnswerDetailModes.has(mode)
  );
  if (next) return next;
  return hasEvidenceLimitations
    && normalizedCurrent !== "expanded"
    && supportedAnswerDetailModes.has(normalizedCurrent)
    ? normalizedCurrent
    : null;
}

async function api(path, options = {}) {
  return apiRequest(path, options);
}

function citationHtml(citation, expanded = false) {
  const page = citation.page_index === null ? (citation.publication ? "publication details" : "page not recorded") : `page ${citation.page_index + 1}`;
  const warning = citation.current ? "" : '<p class="source-warning">This source is unavailable for current use. The saved citation includes its original source details.</p>';
  const project = citation.saved_project
    ? `<div><dt>Project</dt><dd>${escapeHtml(citation.saved_project.title)}</dd></div><div><dt>Saved version</dt><dd>${escapeHtml(citation.saved_project.version_id)}</dd></div>`
    : "";
  const publication = citation.publication;
  const details = [
    ["Publisher", publication?.publisher],
    ["Publication date or time", publication?.published_at?.value],
    ["Source URL", publication?.source_url],
  ].filter(([, value]) => value).map(([label, value]) =>
    `<div><dt>${label}</dt><dd>${escapeHtml(value)}</dd></div>`
  ).join("");
  const positions = citation.excerpt_ranges?.length
    ? `<div><dt>Character positions in source leaf</dt><dd>${escapeHtml(citation.excerpt_ranges.map(
      ([start, end]) => start + 1 === end ? `${end}` : `${start + 1}–${end}`
    ).join(", "))}</dd></div>`
    : "";
  const passage = citation.passage_unavailable
    ? `<p class="source-warning">${escapeHtml(citation.excerpt)}</p>`
    : `<pre>${escapeHtml(citation.excerpt)}</pre>`;
  const context = citation.reviewed_context && citation.reviewed_context !== citation.excerpt
    ? `<p>Source context used for this answer</p><pre>${escapeHtml(citation.reviewed_context)}</pre>`
    : "";
  const preview = citation.passage_unavailable && context
    ? '<p>No separate quotation was selected from this source. Its reviewed context is shown below.</p>'
    : passage;
  return `<details class="citation"${expanded ? " open" : ""}><summary>${escapeHtml(citation.document_name)} · ${escapeHtml(page)}</summary>${warning}<dl class="chat-metadata">${project}${details}<div><dt>Document</dt><dd>${escapeHtml(citation.document_id)}</dd></div><div><dt>Source leaf</dt><dd>${escapeHtml(citation.source_leaf_id)}</dd></div><div><dt>Evidence</dt><dd>${escapeHtml(citation.evidence_id)}</dd></div><div><dt>Content digest</dt><dd>${escapeHtml(citation.content_digest)}</dd></div>${positions}</dl>${preview}${context}</details>`;
}

function sourceLocation(citation) {
  const page = citation.page_index === null ? (citation.publication ? "Publication details" : "Page not recorded") : `Page ${citation.page_index + 1}`;
  const project = citation.saved_project ? `${citation.saved_project.title} · ` : "";
  return `${project}${citation.document_name} · ${page}`;
}

function readingPages(pages) {
  const parts = [];
  for (let i = 0; i < pages.length; i++) {
    const start = pages[i];
    while (pages[i + 1] === pages[i] + 1) i++;
    parts.push(start === pages[i] ? start : `${start}–${pages[i]}`);
  }
  return parts.join(", ");
}

function readingScopeHtml(message, project, reading) {
  const cited = new Set((message.citations || []).map(c => c.document_id));
  const count = reading.indexed_documents.toLocaleString("en-GB");
  const omitted = reading.eligible_documents - reading.indexed_documents;
  const warning = omitted > 0
    ? `<p>${escapeHtml(omitted)} permitted ${omitted === 1 ? "document had" : "documents had"} no searchable paragraphs.</p>` : "";
  const papers = reading.papers.map(p => {
    const scope = p.included === p.available ? "All extracted text" : "Selected passages";
    const pages = p.pages.length === 1 ? "Page" : "Pages";
    return `<li><strong>${escapeHtml(p.name)}</strong>${cited.has(p.document_id) ? "<b>Cited</b>" : ""}<span>${scope} · ${pages} ${escapeHtml(readingPages(p.pages))}</span></li>`;
  }).join("");
  const summary = `Searched ${count} ${reading.indexed_documents === 1 ? "document" : "documents"} · Selected text from ${reading.papers.length} · Cited ${cited.size}`;
  const total = reading.indexed_paragraphs.toLocaleString("en-GB");
  const characters = reading.source_characters.toLocaleString("en-GB");
  const followUps = (reading.follow_ups || []).map(search => {
    const who = {reader: "Before drafting, RAGI", writer: "The writer", reviewer: "The reviewer"}[search.by];
    const paper = reading.papers.find(p => p.document_id === search.document_id);
    const where = paper ? "within " + paper.name : "across the permitted Topic";
    const lines = search.added_lines;
    const result = lines ? "added " + lines.toLocaleString("en-GB") + (lines === 1 ? " source line" : " source lines") : "added no new lines";
    return "<p>" + escapeHtml(who + " searched " + where + " and " + result + ".") + "</p>";
  }).join("");
  return `<details class="message-disclosure project-sources reading-scope" data-disclosure="projects">
    <summary>${escapeHtml(summary)}</summary>
    <p>RAGI searched ${escapeHtml(total)} indexed paragraphs in <strong>${escapeHtml(project.title)}</strong> by meaning and keywords on this Mac. The selection contained ${escapeHtml(characters)} characters including titles. Relevant evidence may have been missed.</p>
    ${followUps ? '<section class="reading-follow-ups"><strong>Follow-up searches</strong>' + followUps + '</section>' : ""}
    ${warning}<ul>${papers}</ul><p class="guidance">Topic version <code>${escapeHtml(project.version_id)}</code></p>
  </details>`;
}

function savedProjectSourcesHtml(message) {
  const projects = message.project_scope?.projects || [];
  if (!projects.length) return "";
  const searches = terminalStates.has(message.job.state) ? (message.project_searches || []) : [];
  const statuses = new Map(searches.map(item => [item.project_id, item]));
  const reading = projects.length === 1 && statuses.get(projects[0].project_id)?.reading;
  if (reading?.method === "semantic_and_keyword.v1") {
    return readingScopeHtml(message, projects[0], reading);
  }
  const used = projects.filter(project => statuses.get(project.project_id)?.cited_evidence_count > 0);
  const labels = {
    searched: "Searched, no passages cited",
    no_evidence: "No relevant evidence found",
    unavailable: "Unavailable",
    budget_exhausted: "Search budget exhausted",
    not_searched: "Not searched"
  };
  const contribution = message.wiki_contribution;
  const usedMemory = contribution?.answer_memory_surviving_evidence_ids?.some(
    id => contribution.final_used_evidence_ids.includes(id)
  );
  const reuse = message.exact_memory_shortcut_used ? "Rechecked the earlier answer against its sources."
    : usedMemory || contribution?.routed_only_final_count || contribution?.shared_final_count
      ? "Earlier research contributed evidence to this answer." : "";
  const title = used.length ? `Projects used: ${used.map(project => project.title).join(", ")}` : "Selected Topics";
  const rows = projects.map(project => {
    const result = statuses.get(project.project_id);
    const label = result?.cited_evidence_count
      ? (result.outcome === "searched" ? "Cited in this answer" : `Cited in this answer · ${labels[result.outcome]}`)
      : labels[result?.outcome];
    const searchSummary = label ? `<span>${escapeHtml(label)}</span>` : "";
    return `<li><strong>${escapeHtml(project.title)}</strong>${searchSummary}<code>${escapeHtml(project.version_id)}</code></li>`;
  }).join("");
  return `<details class="message-disclosure project-sources" data-disclosure="projects"><summary>${escapeHtml(title)}</summary><ul>${rows}</ul>${reuse ? `<p>${reuse}</p>` : ""}</details>`;
}

function sourceGroupHtml(citations) {
  const groups = new Map();
  citations.forEach(citation => {
    const location = sourceLocation(citation);
    if (!groups.has(location)) groups.set(location, []);
    groups.get(location).push(citation);
  });
  return [...groups.entries()].map(([location, items]) =>
    `<section class="source-group"><h4>${escapeHtml(location)}</h4><p class="source-count">${items.length} evidence ${items.length === 1 ? "passage" : "passages"}</p>${items.map(citation => citationHtml(citation)).join("")}</section>`
  ).join("");
}

const clearInternalReferenceEvidenceNote = "One cross-reference in the document could not be checked. This answer is based on the source passages listed above, but may omit relevant context from that referenced section.";
const legacyInternalReferenceEvidenceNotes = new Set([
  "RAGI could not safely resolve or follow one material internal document reference. This answer therefore uses only the source evidence that was already admitted.",
  "RAGI could not finish following one material internal document reference within the request limit. This answer therefore uses only the source evidence that was already admitted.",
  "RAGI could not safely complete one material internal document reference check. This answer therefore uses only the source evidence that was already admitted."
]);

function evidenceLimitationDisplayText(value) {
  const text = String(value || "").trim();
  return legacyInternalReferenceEvidenceNotes.has(text)
    ? clearInternalReferenceEvidenceNote
    : text;
}

function answerNoteHtml(evidenceLimitations, processingNotes) {
  const items = [...new Set([
    ...evidenceLimitations.map(evidenceLimitationDisplayText),
    ...processingNotes.map(item => String(item || "").trim())
  ].filter(Boolean))];
  if (!items.length) return "";
  return `<p class="reference-evidence-note"><span class="visually-hidden">Answer note: </span>[${items.map(escapeHtml).join(" ")}]</p>`;
}

function sourcesHtml(citations, forInspection) {
  if (!citations.length) return "";
  const locations = new Set(citations.map(sourceLocation)).size;
  const heading = forInspection ? "Passages for inspection" : "Sources";
  const notice = forInspection
    ? '<p class="guidance">These passages may refer to a different subject. RAGI did not verify an answer from them.</p>'
    : "";
  return `<details class="message-disclosure sources" data-disclosure="sources"><summary>${heading} (${locations} ${locations === 1 ? "location" : "locations"})</summary><div class="disclosure-body">${notice}${sourceGroupHtml(citations)}</div></details>`;
}

function answerPresentationHtml(message) {
  const presentation = message.answer_presentation;
  if (!presentation?.units?.length || !presentation?.references?.length) return null;
  const anchorToken = String(message.message_id).replace(/[^A-Za-z0-9_-]/g, "-");
  const citationsByEvidence = new Map(
    (message.citations || []).map(citation => [citation.evidence_id, citation])
  );
  const units = presentation.units.map(unit => {
    const linkedNumbers = unit.reference_numbers.map(number =>
      `<a href="#reference-${anchorToken}-${number}" aria-label="Go to reference ${number}">${number}</a>`
    ).join(", ");
    return `<section class="answer-reference-unit" data-answer-unit="${unit.unit_index}">${answerMarkupHtml(unit.text)} <span class="reference-marker" aria-label="References ${escapeHtml(unit.reference_numbers.join(", "))}">[${linkedNumbers}]</span></section>`;
  }).join("");
  const references = presentation.references.map(reference => {
    const sourceDetails = reference.evidence_ids
      .map(evidenceId => citationsByEvidence.get(evidenceId))
      .filter(Boolean)
      .map(citation => citationHtml(citation, true))
      .join("");
    return `<li id="reference-${anchorToken}-${reference.reference_number}" class="answer-reference" tabindex="-1"><span class="reference-label">[${reference.reference_number}]</span> ${escapeHtml(reference.display_text)}${sourceDetails ? `<div class="reference-sources">${sourceDetails}</div>` : ""}</li>`;
  }).join("");
  return `${units}<details class="answer-references" data-disclosure="references"><summary id="references-${anchorToken}">References</summary><ol>${references}</ol></details>`;
}

const isMeasured = value => value !== null && value !== undefined;
const measured = (value, formatter = String) => isMeasured(value) ? formatter(value) : "Not measured";
const milliseconds = value => measured(value, item => `${Number(item).toFixed(2)} ms`);
const count = value => measured(value, item => String(item));

function bytes(value) {
  if (!isMeasured(value)) return "Not measured";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let amount = Number(value);
  let unit = 0;
  while (amount >= 1024 && unit < units.length - 1) {
    amount /= 1024;
    unit += 1;
  }
  return `${unit === 0 ? amount.toFixed(0) : amount.toFixed(2)} ${units[unit]}`;
}

function telemetryList(values, formatter = String, emptyLabel = "Not measured") {
  const entries = Object.entries(values || {}).sort(([left], [right]) => left.localeCompare(right));
  if (!entries.length) return escapeHtml(emptyLabel);
  return `<ul class="telemetry-list">${entries.map(([key, value]) =>
    `<li><strong>${escapeHtml(key)}</strong>: ${escapeHtml(measured(value, formatter))}</li>`
  ).join("")}</ul>`;
}

function telemetryRow(label, value) {
  return `<div><dt>${escapeHtml(label)}</dt><dd>${value}</dd></div>`;
}

function performanceHtml(performance) {
  if (!performance) return "";
  const cache = measured(performance.index_cache_hit, item => item ? "Hit" : "Miss");
  const denseIndex = measured(performance.dense_index_built, item => item ? "Built" : "Not built");
  const rows = [
    telemetryRow(
      "Application profile",
      escapeHtml(measured(performance.application_runtime_profile_id))
    ),
    telemetryRow(
      "Application profile digest",
      escapeHtml(measured(performance.application_runtime_profile_digest))
    ),
    telemetryRow("Integrated profile", escapeHtml(measured(performance.integrated_profile_id))),
    telemetryRow(
      "Integrated profile digest",
      escapeHtml(measured(performance.integrated_profile_digest))
    ),
    telemetryRow("Component profiles", telemetryList(performance.component_profile_ids)),
    telemetryRow("Reader variant", escapeHtml(measured(performance.reader_variant))),
    telemetryRow("Efficiency profile", escapeHtml(performance.efficiency_profile_id)),
    telemetryRow("Total query time", escapeHtml(milliseconds(performance.total_latency_ms))),
    telemetryRow("Queue time", escapeHtml(milliseconds(performance.queue_latency_ms))),
    telemetryRow(
      "First evidence",
      escapeHtml(milliseconds(performance.time_to_first_evidence_ms))
    ),
    telemetryRow("First token", escapeHtml(milliseconds(performance.time_to_first_token_ms))),
    telemetryRow(
      "Stage latency semantics",
      escapeHtml(measured(performance.stage_latency_semantics))
    ),
    telemetryRow(
      "Stage breakdown",
      telemetryList(performance.stage_latency_ms, item => `${Number(item).toFixed(2)} ms`)
    ),
    telemetryRow("Fresh retrieval calls", escapeHtml(count(performance.retrieval_calls))),
    telemetryRow(
      "Retrieval planner calls",
      escapeHtml(count(performance.retrieval_planner_calls))
    ),
    telemetryRow("Model calls", escapeHtml(count(performance.model_calls))),
    telemetryRow("Model-call breakdown", telemetryList(performance.model_call_breakdown)),
    telemetryRow(
      "Semantic model attempts",
      escapeHtml(count(performance.semantic_model_attempts))
    ),
    telemetryRow(
      "Failed semantic attempts",
      escapeHtml(count(performance.semantic_failed_attempts))
    ),
    telemetryRow(
      "Semantic failure codes",
      telemetryList(performance.semantic_failure_codes, String, "None")
    ),
    telemetryRow("Context characters", escapeHtml(count(performance.context_chars))),
    telemetryRow("Adaptive context path", escapeHtml(measured(performance.adaptive_scope_path))),
    telemetryRow("Scope readers", escapeHtml(count(performance.scope_reader_count))),
    telemetryRow("Scope parallel width", escapeHtml(count(performance.scope_parallel_width))),
    telemetryRow("Scope elapsed", escapeHtml(milliseconds(performance.scope_elapsed_ms))),
    telemetryRow("Scope provider work", escapeHtml(milliseconds(performance.scope_summed_branch_ms))),
    telemetryRow("Scope overlap", escapeHtml(milliseconds(performance.scope_overlap_ms))),
    telemetryRow("Scope maximum active", escapeHtml(count(performance.scope_maximum_active_branches))),
    telemetryRow(
      "Scope contention limited",
      escapeHtml(measured(performance.scope_contention_limited, item => item ? "Yes" : "No"))
    ),
    telemetryRow(
      "Scope branch status",
      telemetryList(performance.scope_branch_status_counts, String, "None")
    ),
    telemetryRow("Scope budget lease", escapeHtml(measured(performance.scope_budget_lease_status))),
    telemetryRow("Scope join", escapeHtml(measured(performance.scope_join_digest))),
    telemetryRow("Input tokens", escapeHtml(count(performance.input_tokens))),
    telemetryRow("Output tokens", escapeHtml(count(performance.output_tokens))),
    telemetryRow("Peak RSS", escapeHtml(bytes(performance.peak_rss_bytes))),
    telemetryRow("Index cache", escapeHtml(cache)),
    telemetryRow("Index build", escapeHtml(milliseconds(performance.index_build_ms))),
    telemetryRow("Dense index", escapeHtml(denseIndex)),
    telemetryRow(
      "Retrieval methods",
      escapeHtml(performance.retrieval_methods?.length
        ? performance.retrieval_methods.join(", ")
        : "BM25 only")
    ),
    telemetryRow("Learned index", escapeHtml(measured(performance.learned_index_id))),
    telemetryRow(
      "Learned model profile",
      escapeHtml(measured(performance.learned_model_profile_digest))
    ),
    telemetryRow("Dense query lanes", escapeHtml(count(performance.learned_dense_lane_count))),
    telemetryRow("Fusion profile", escapeHtml(measured(performance.fusion_profile_id))),
    telemetryRow("Fusion profile digest", escapeHtml(measured(performance.fusion_profile_digest))),
    telemetryRow("Fused results", escapeHtml(count(performance.fused_result_count))),
    telemetryRow(
      "Fused results with BM25 support",
      escapeHtml(count(performance.fused_bm25_result_count))
    ),
    telemetryRow(
      "Fused results with dense support",
      escapeHtml(count(performance.fused_dense_result_count))
    ),
  ];
  return rows.join("");
}

function structuralRecoveryHtml(observation) {
  if (!observation) return "";
  const records = Array.isArray(observation.records) ? observation.records : [];
  const anchors = new Set(records.flatMap(record => record.anchor_evidence_ids || []));
  const policies = [...new Set(records.map(record => record.policy_id).filter(Boolean))];
  return [
    telemetryRow("Structural recovery", escapeHtml(observation.status)),
    telemetryRow("Structural anchors", escapeHtml(count(anchors.size))),
    telemetryRow("Structural passages considered", escapeHtml(count(observation.considered_count))),
    telemetryRow("Structural passages admitted", escapeHtml(count(observation.admitted_count))),
    telemetryRow("Structural passages rejected", escapeHtml(count(observation.rejected_count))),
    telemetryRow("Structural duplicates", escapeHtml(count(observation.duplicate_count))),
    telemetryRow("Structural limit omissions", escapeHtml(count(observation.omitted_by_limit_count))),
    telemetryRow("Structural reassessment", observation.reassessment_performed ? "Completed" : "Not performed"),
    telemetryRow("Repeated recovery requests ignored", escapeHtml(count(observation.second_adjacent_requests_ignored))),
    telemetryRow("Structural policy", escapeHtml(policies.length ? policies.join(", ") : "Not recorded")),
    telemetryRow("Document references requested", escapeHtml(count(observation.reference_request_count))),
    telemetryRow("Document references followed", escapeHtml(count(observation.reference_followed_count))),
    telemetryRow("Reference target kinds", escapeHtml(observation.reference_target_kinds?.length ? observation.reference_target_kinds.join(", ") : "None")),
    telemetryRow("Reference directions", escapeHtml(observation.reference_directions?.length ? observation.reference_directions.join(", ") : "None")),
    telemetryRow("Reference outcomes", escapeHtml(observation.reference_dispositions?.length ? observation.reference_dispositions.join(", ") : "None")),
    telemetryRow("Reference resolution", escapeHtml(observation.reference_resolution_methods?.length ? observation.reference_resolution_methods.join(", ") : "Not used")),
    telemetryRow("Related source labels", escapeHtml(observation.reference_relation_labels?.length ? observation.reference_relation_labels.join("; ") : "None")),
    telemetryRow("Unresolved reference reasons", escapeHtml(observation.reference_limitation_reasons?.length ? observation.reference_limitation_reasons.join(", ") : "None")),
  ].join("");
}

function hierarchicalDocumentReadingHtml(details) {
  if (!details) return "";
  return [
    telemetryRow("Document reading outcome", escapeHtml(details.disposition)),
    telemetryRow("Document reading reason", escapeHtml(details.reason_code)),
    telemetryRow("Input scope complete", details.input_scope_complete ? "Yes" : "No"),
    telemetryRow("Context accounting", escapeHtml(details.accounting_disposition)),
    telemetryRow("Documents read", escapeHtml(count(details.document_count))),
    telemetryRow("Serial reading scopes", escapeHtml(count(details.scope_count))),
    telemetryRow("Expected reading scopes", escapeHtml(count(details.expected_scope_count ?? details.scope_count ?? 0))),
    telemetryRow("Validated reading scopes", escapeHtml(count(details.successful_scope_count ?? details.checkpoint_count ?? 0))),
    telemetryRow("Failed reading scopes", escapeHtml(count(details.failed_scope_count ?? 0))),
    telemetryRow("Failed scope positions", escapeHtml(details.failed_scope_ordinals?.length ? details.failed_scope_ordinals.join(", ") : "None")),
    telemetryRow("Scope failure codes", escapeHtml(details.failed_scope_codes?.length ? details.failed_scope_codes.join(", ") : "None")),
    telemetryRow("Disclosed source units", escapeHtml(count(details.source_unit_count))),
    telemetryRow("Admitted input tokens", escapeHtml(count(details.admitted_input_tokens))),
    telemetryRow("Disclosed source characters", escapeHtml(count(details.disclosed_source_characters))),
    telemetryRow("Dossier checkpoints", escapeHtml(count(details.checkpoint_count))),
    telemetryRow("Consolidated findings", escapeHtml(count(details.finding_count))),
    telemetryRow("Validated source findings", escapeHtml(count(details.validated_finding_count ?? details.finding_count ?? 0))),
    telemetryRow("Rejected source findings", escapeHtml(count(details.rejected_finding_count ?? 0))),
    telemetryRow("Reduced-confidence findings", escapeHtml(count(details.reduced_confidence_finding_count ?? 0))),
    telemetryRow("Finding reduction level", escapeHtml(measured(details.reduction_level))),
    telemetryRow("Document reading trace", escapeHtml(details.execution_trace_digest)),
  ].join("");
}

function jobProgressEvents(jobId) {
  return progressEventsByJobId.get(jobId) || [];
}

function cancellationRequested(jobId) {
  return jobProgressEvents(jobId).some(
    event => event.event_type === "cancellation_requested"
  );
}

function presentationState(message) {
  if (!terminalStates.has(message.job.state) && cancellationRequested(message.job.job_id)) {
    return "cancellation_requested";
  }
  return message.job.chat_outcome || message.job.error_code || message.job.state;
}

function mergeProgressEvents(jobId, items) {
  const merged = new Map(jobProgressEvents(jobId).map(item => [item.event_id, item]));
  items.forEach(item => merged.set(item.event_id, item));
  progressEventsByJobId.set(
    jobId,
    [...merged.values()].sort((left, right) => left.event_id - right.event_id)
  );
}

function progressStateByStage(events) {
  const states = new Map();
  events.filter(item => item.progress_stage && item.progress_status)
    .forEach(item => states.set(item.progress_stage, item.progress_status));
  return states;
}

function nodeStageIds(node) {
  return [node.primaryStage || node.id, ...(node.additionalStages || [])];
}

function nodeStatus(node, states, isTerminal) {
  if (node.id === "question") {
    if (isTerminal || states.size) return "complete";
    return "active";
  }
  const stageIds = nodeStageIds(node);
  const primaryStatus = states.get(stageIds[0]);
  const statuses = stageIds.map(stage => states.get(stage)).filter(Boolean);
  if (!isTerminal && statuses.includes("started")) return "active";
  if (primaryStatus === "completed") return "complete";
  if (["skipped", "failed", "cancelled"].includes(primaryStatus)) return "skipped";
  // A completed nested task must not make an unfinished umbrella stage look
  // complete after the job has stopped unexpectedly.
  if (isTerminal && primaryStatus === "started") return "pending";
  if (statuses.includes("completed")) return "complete";
  return "pending";
}

function wrapProgressLabel(label) {
  if (label.length <= 16) return [label];
  const words = label.split(" ");
  let bestIndex = 1;
  let bestDifference = Infinity;
  for (let index = 1; index < words.length; index += 1) {
    const difference = Math.abs(
      words.slice(0, index).join(" ").length
      - words.slice(index).join(" ").length
    );
    if (difference < bestDifference) {
      bestDifference = difference;
      bestIndex = index;
    }
  }
  return [words.slice(0, bestIndex).join(" "), words.slice(bestIndex).join(" ")];
}

function progressLabelHtml(node) {
  const labelX = node.labelX ?? 0;
  const labelY = node.labelY ?? 25;
  const lines = node.labelLines ?? wrapProgressLabel(node.label);
  const verticalOffset = lines.length === 1
    ? 0
    : (labelY < 0 ? -14 : (labelY <= 8 ? -7 : 0));
  const tspans = lines.map((line, index) =>
    `<tspan x="${labelX}" y="${labelY + verticalOffset + index * 14}">${escapeHtml(line)}</tspan>`
  ).join("");
  return `<text x="${labelX}" text-anchor="${node.labelAnchor ?? "middle"}">${tspans}</text>`;
}

function shortenedProgressEdge(source, target) {
  const dx = target.x - source.x;
  const dy = target.y - source.y;
  const distance = Math.hypot(dx, dy) || 1;
  const ux = dx / distance;
  const uy = dy / distance;
  return {
    x1: source.x + ux * 12,
    y1: source.y + uy * 12,
    x2: target.x - ux * 14,
    y2: target.y - uy * 14,
  };
}

function progressEdgeHtml(source, target, edgeClass, marker, route) {
  const edgeId = escapeHtml(`${source.id}:${target.id}`);
  if (route === "right-bypass") {
    const outerX = Math.min(748, Math.max(source.x, target.x) + 48);
    const sourceEdgeX = source.x + 14;
    const targetEdgeX = target.x + 14;
    return `<path class="${edgeClass}" data-progress-edge="${edgeId}" d="M ${sourceEdgeX} ${source.y} C ${outerX} ${source.y}, ${outerX} ${target.y}, ${targetEdgeX} ${target.y}" marker-end="url(#${marker})" />`;
  }
  const coordinates = shortenedProgressEdge(source, target);
  return `<line class="${edgeClass}" data-progress-edge="${edgeId}" x1="${coordinates.x1}" y1="${coordinates.y1}" x2="${coordinates.x2}" y2="${coordinates.y2}" marker-end="url(#${marker})" />`;
}

function evidenceNetworkHtml(events, isTerminal, jobId) {
  const states = progressStateByStage(events);
  const nodes = new Map(progressNodes.map(node => [node.id, node]));
  const markerSuffix = String(jobId).replace(/[^A-Za-z0-9_-]/g, "-");
  const normalMarkerId = `evidence-arrow-${markerSuffix}`;
  const conditionalMarkerId = `evidence-conditional-arrow-${markerSuffix}`;
  const edges = progressEdges.map(([sourceId, targetId, kind, route]) => {
    const source = nodes.get(sourceId);
    const target = nodes.get(targetId);
    const targetStatus = nodeStatus(target, states, isTerminal);
    const routeClass = kind === "conditional" ? " is-conditional" : "";
    const edgeClass = `evidence-edge is-${targetStatus}${routeClass}`;
    const marker = kind === "conditional" ? conditionalMarkerId : normalMarkerId;
    return progressEdgeHtml(source, target, edgeClass, marker, route);
  }).join("");
  const nodeMarkup = progressNodes.map(node => {
    const status = nodeStatus(node, states, isTerminal);
    const activeTask = status === "active"
      ? '<circle class="evidence-firefly" r="2"></circle>'
      : "";
    return `<g class="evidence-node is-${status}" data-progress-node="${escapeHtml(node.id)}" transform="translate(${node.x} ${node.y})"><circle r="10.5"></circle>${progressLabelHtml(node)}${activeTask}</g>`;
  }).join("");
  const activeTaskCount = progressNodes.filter(
    node => nodeStatus(node, states, isTerminal) === "active"
  ).length;
  const markers = `<defs><marker id="${normalMarkerId}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path class="evidence-arrow-head" d="M 0 0 L 8 4 L 0 8 z"></path></marker><marker id="${conditionalMarkerId}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path class="evidence-conditional-arrow-head" d="M 0 0 L 8 4 L 0 8 z"></path></marker></defs>`;
  const waiting = !isTerminal && states.get("waiting_for_time_extension") === "started";
  const pauseNotice = waiting ? "<p>Waiting for your decision to continue.</p>" : "";
  return `<div class="evidence-network">${pauseNotice}<svg viewBox="0 0 760 360" data-active-task-count="${activeTaskCount}" role="img" aria-hidden="true" focusable="false">${markers}<g class="evidence-edges">${edges}</g>${nodeMarkup}</svg></div>`;
}

const textStages = new Map([
  ["validating_sources", "Open Topic"],
  ["searching_dense_index", "Semantic search"],
  ["searching_documents", "Keyword search"],
  ["assembling_evidence_pack", "Select texts"],
  ["reading_document_scopes", "Read texts"],
  ["checking_coverage", "Check gaps"],
  ["searching_requirements", "Follow-up"],
  ["producing_answer", "Draft"],
  ["planning_requirements", "Prepare questions"],
  ["checking_answer", "Fix references"],
  ["corrective_retrieval", "Reread texts"],
  ["checking_factual_support", "Review"],
  ["revising_answer", "Revise"],
  ["checking_usefulness", "Guidance"],
  ["final_checks", "Final checks"],
  ["providing_response", "Response"],
]);

function fullTextSteps(message, events, isTerminal) {
  // Preserve each visit. A second review must follow its correction on the graph.
  const steps = [{id: "question", status: isTerminal || events.some(e => e.progress_stage) ? "complete" : "active"}];
  for (const {progress_stage: id, progress_status: state} of events) {
    if (!textStages.has(id)) continue;
    const last = steps.at(-1);
    const status = {started: "active", completed: "complete", failed: "failed"}[state] || "skipped";
    // An attempted repair can return normally and then fail the local reference check.
    if (last.id === id && (last.status === "active" || state === "failed") && state !== "started") last.status = status;
    else steps.push({id, status});
  }
  if (!isTerminal) {
    const expected = ["reading_document_scopes", "producing_answer", "checking_factual_support"];
    if (message.guidance_applied && Object.keys(message.guidance_applied).length) expected.push("checking_usefulness");
    expected.push("final_checks", "providing_response");
    for (const id of expected) {
      const last = steps.findLastIndex(step => step.id === id);
      const needsReview = id === "checking_factual_support" &&
        last < steps.findLastIndex(step => step.id === "revising_answer" || step.id === "searching_requirements");
      if (last < 0 || needsReview) steps.push({id, status: "pending"});
    }
  }
  const counts = new Map();
  return steps.map(({id, status}) => {
    const count = (counts.get(id) || 0) + 1;
    counts.set(id, count);
    const label = id === "question" ? "Question" : textStages.get(id);
    if (isTerminal && id === "providing_response" && !message.answer_text) {
      return {id, label: "No answer", status: "skipped"};
    }
    if (isTerminal && status === "active") status = "skipped";
    return {id, label: count > 1 ? label + " " + count : label, status};
  });
}

function textGraphColumns() {
  return Math.max(2, Math.min(7, Math.floor(((historyElement.clientWidth || window.innerWidth) - 74) / 135)));
}

let previousColumns;
new ResizeObserver(() => {
  const columns = textGraphColumns();
  if (previousColumns === columns) return;
  previousColumns = columns;
  historyElement.querySelectorAll("[data-progress-job]").forEach(graph => {
    if (graph.querySelector(".full-text-network")) updateEvidenceExplorer(graph.dataset.progressJob);
  });
}).observe(historyElement);

function fullTextNetworkHtml(message, events, isTerminal) {
  const steps = fullTextSteps(message, events, isTerminal);
  const cols = Math.min(steps.length, textGraphColumns());
  const rows = Math.ceil(steps.length / cols);
  const marker = "text-arrow-" + String(message.job.job_id).replace(/[^A-Za-z0-9_-]/g, "-");
  const names = {complete: "Done", active: "In progress", skipped: "Stopped", pending: "Pending", failed: "Failed"};
  const description = steps.map(s => s.label + " · " + names[s.status]).join(", ");
  let x, y;
  const diagram = steps.map(({id, label, status}, index) => {
    const row = Math.floor(index / cols);
    const column = row % 2 === 0 ? index % cols : cols - 1 - index % cols;
    const prevX = x, prevY = y;
    x = column * 156 + 78;
    y = row * 88 + 44;
    const dx = Math.sign(x - prevX);
    const dy = Math.sign(y - prevY);
    const line = index ? `<line class="evidence-edge is-${status}" x1="${prevX+64*dx}" y1="${prevY+28*dy}" x2="${x-70*dx}" y2="${y-34*dy}" marker-end="url(#${marker})"/>` : "";
    // Keep the search number legible inside the box at every graph width.
    const wrap = label.length >= 14 && label.includes(" ");
    const [first, ...rest] = label.split(" ");
    const title = wrap
      ? `<tspan x="0" y="-11">${escapeHtml(first)}</tspan> <tspan x="0" y="4">${escapeHtml(rest.join(" "))}</tspan>`
      : escapeHtml(label);
    return line + `<g class="text-step is-${status}" data-progress-node="${id}" transform="translate(${x} ${y})">
      <rect x="-64" y="-28" width="128" height="56" rx="11"/>
      <text text-anchor="middle" y="-3">${title}</text>
      <text class="text-step-state" text-anchor="middle" y="${wrap ? 20 : 16}">${names[status]}</text>
    </g>`;
  }).join("");
  const active = steps.filter(step => step.status === "active").length;
  return `<div class="evidence-network full-text-network">
    <svg viewBox="0 0 ${cols * 156} ${rows * 88}" width="${cols * 156}" data-active-task-count="${active}" role="img" aria-label="${escapeHtml(description)}">
      <defs><marker id="${marker}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 0 L 8 4 L 0 8 z" fill="currentColor"/></marker></defs>
      ${diagram}
    </svg></div>`;
}

function progressFeedHtml(message, events) {
  const progress = events.filter(item => item.progress_stage && item.safe_message);
  if (message.full_text_chat) progress.reverse();
  if (message.full_text_chat && !progress.length && terminalStates.has(message.job.state)) {
    return '<p class="guidance">No activity details are available yet.</p>';
  }
  const entries = progress.length ? progress : [{
    event_id: 0,
    occurred_at: message.job.updated_at,
    progress_status: message.job.state,
    safe_message: message.job.state === "queued"
      ? "Question admitted to the local processing queue."
      : message.full_text_chat ? "Preparing the selected texts." : "Preparing the evidence search."
  }];
  return `<ol class="progress-feed" aria-live="polite" aria-label="Live RAGI activity">${entries.map(item => {
    const timestamp = new Date(item.occurred_at);
    const time = Number.isNaN(timestamp.valueOf()) ? "" : timestamp.toLocaleTimeString([], {
      hour: "2-digit", minute: "2-digit", second: "2-digit",
      ...(message.full_text_chat ? {hourCycle: "h23"} : {})
    });
    return `<li class="is-${escapeHtml(item.progress_status || "started")}"><time>${escapeHtml(time)}</time><span>${escapeHtml(item.safe_message)}</span></li>`;
  }).join("")}</ol>`;
}

function workingContextHtml(message, events) {
  if (message.full_text_chat) {
    const guided = Object.keys(message.guidance_applied || {}).length > 0;
    const preferences = guided
      ? "The writer uses the Topic guidance. After factual approval, RAGI can check which parts the answer addresses."
      : "No Topic guidance applies to this question.";
    return `<aside class="evidence-working-context"><h4>Full-text reading</h4><p>RAGI reads the permitted text when it fits. For larger Topics it first searches locally by meaning and keywords. The writer and the scientific reviewer receive the same source texts. The reviewer checks the answer and its citations without seeing the guidance notes.</p><p>${preferences}</p><p>Each revision needs another review.</p></aside>`;
  }
  const context = [...events].reverse().find(item => item.working_context)?.working_context;
  if (!context) {
    const planningSettled = events.some(item =>
      item.progress_stage === "planning_requirements"
      && ["completed", "skipped"].includes(item.progress_status)
    );
    const reviewRecorded = events.some(item =>
      item.progress_stage === "reviewing_answer_contract" && item.progress_status === "completed"
    );
    const placeholder = reviewRecorded
      ? "RAGI reviewed the answer scope. The details were not saved for this run."
      : planningSettled || terminalStates.has(message.job.state)
        ? "A reviewed answer scope is not available to display for this run."
        : "RAGI is reviewing the question. Its answer scope and research components will appear here when the reviewed plan is ready.";
    return `<aside class="evidence-working-context" aria-live="polite" aria-label="Question working context"><h4>Working understanding</h4><p class="working-context-placeholder">${placeholder}</p></aside>`;
  }
  const scope = context.scope_and_depth
    ? `<div><dt>Scope and depth</dt><dd>${escapeHtml(context.scope_and_depth)}</dd></div>`
    : "";
  const components = Array.isArray(context.research_components)
    ? context.research_components
    : [];
  const research = components.length
    ? `<ol class="research-components">${components.map(item => `<li><strong>${escapeHtml(item.label)}</strong>${item.evidence_needed ? `<span>${escapeHtml(item.evidence_needed)}</span>` : ""}</li>`).join("")}</ol>`
    : '<p class="working-context-placeholder">No separate research components were needed for this answer.</p>';
  const retrievalComponents = Array.isArray(context.retrieval_components)
    ? context.retrieval_components
    : [];
  const searches = retrievalComponents.length
    ? `<ol class="research-components retrieval-components">${retrievalComponents.map(item => `<li><strong>${escapeHtml(item.label)}</strong>${item.evidence_needed ? `<span>${escapeHtml(item.evidence_needed)}</span>` : ""}</li>`).join("")}</ol>`
    : "";
  const searchSection = searches ? `<h4>Evidence searches</h4>${searches}` : "";
  return `<aside class="evidence-working-context" aria-live="polite" aria-label="Question working context"><h4>Working understanding</h4><p class="working-goal">${escapeHtml(context.user_goal)}</p><dl><div><dt>Answer shape</dt><dd>${escapeHtml(context.answer_shape)}</dd></div>${scope}</dl><h4>Researching for this answer</h4>${research}${searchSection}</aside>`;
}

function evidenceExplorerHtml(message) {
  const events = jobProgressEvents(message.job.job_id);
  const isTerminal = terminalStates.has(message.job.state);
  const heading = isTerminal ? "Recorded activity" : message.full_text_chat ? "Latest activity" : "RAGI is exploring";
  const activity = `<div class="evidence-activity"><h4>${heading}</h4>${progressFeedHtml(message, events)}</div>`;
  const network = message.full_text_chat ? fullTextNetworkHtml(message, events, isTerminal)
    : evidenceNetworkHtml(events, isTerminal, message.job.job_id);
  const body = `<div class="evidence-explorer-body">${network}<div class="evidence-details-grid">${activity}${workingContextHtml(message, events)}</div></div>`;
  if (isTerminal) {
    const summary = message.full_text_chat && !message.answer_text ? "How RAGI handled this question" : "How RAGI built this answer";
    return `<details class="evidence-explorer evidence-explorer-summary" data-progress-job="${escapeHtml(message.job.job_id)}"><summary>${summary}</summary>${body}</details>`;
  }
  return `<section class="evidence-explorer" data-progress-job="${escapeHtml(message.job.job_id)}" aria-label="Evidence Explorer"><div class="evidence-explorer-heading"><h3>Evidence Explorer</h3><span class="working-indicator"><i aria-hidden="true"></i>RAGI is working</span></div>${body}</section>`;
}

function answerNotes(message, notice) {
  const limitations = Array.isArray(message.limitations) ? message.limitations : [];
  const evidence = Array.isArray(message.evidence_limitations) && message.evidence_limitations.length
    ? message.evidence_limitations : null;
  const notes = Array.isArray(message.processing_notes) ? message.processing_notes : [];
  if (!notice) return [evidence || limitations, notes];

  // Saved-project failures append the search gaps to the stop message. Match
  // that exact composition, keeping separate evidence qualifications intact.
  const gaps = evidence ? limitations.filter(item => !evidence.includes(item)) : limitations;
  const suffix = gaps.join(" ").trim();
  const repeated = note => [String(note).trim(), suffix].filter(Boolean).join(" ") === notice;
  const projectSuffix = message.project_searches?.length && notice.endsWith(" " + suffix);
  const gapsShown = suffix && (suffix === notice || notes.some(repeated) || projectSuffix);
  return [
    evidence || (gapsShown ? [] : limitations),
    notes.filter(note => String(note).trim() !== notice && !repeated(note))
  ];
}

function messageHtml(message) {
  const canContinue = !loadedSession?.read_only && message.active_body_context !== false;
  const state = presentationState(message);
  const isTerminal = terminalStates.has(message.job.state);
  const hasAnswer = answerOutcomes.has(message.job.chat_outcome);
  const shownNotice = !hasAnswer && isTerminal ? String(message.user_message || "").trim() : "";
  const [evidenceLimitations, processingNotes] = answerNotes(message, shownNotice);
  const terminalMessage = state === "cancelled"
    ? "This question was cancelled before processing completed."
    : "The worker could not complete this question.";
  const showInlineLimitation = Boolean(
    message.user_message
    && !(message.job.chat_outcome === "partial_answer" && evidenceLimitations.length)
  );
  const answerPresentation = answerPresentationHtml(message);
  const showEvidenceBeforeAnswer = message.job.chat_outcome === "partial_answer";
  const openingEvidenceNote = showEvidenceBeforeAnswer
    ? answerNoteHtml(evidenceLimitations, [])
    : "";
  const answerNote = answerNoteHtml(
    showEvidenceBeforeAnswer ? [] : evidenceLimitations,
    showEvidenceBeforeAnswer
      ? processingNotes.filter(note => !evidenceLimitations.includes(note))
      : processingNotes
  );
  const response = hasAnswer
    ? `${openingEvidenceNote}${answerPresentation || answerMarkupHtml(message.answer_text)}${showInlineLimitation ? `<p class="limitation"><strong>Limitation:</strong> ${escapeHtml(message.user_message)}</p>` : ""}`
    : message.user_message || isTerminal
      ? `<p>${escapeHtml(message.user_message || terminalMessage)}</p>`
      : "";
  const continuationRoute = message.conversation_reuse_route
    || message.partial_continuation_route
    || "not_checked";
  const asksSelectedProjects = nextProjectIds() !== null;
  const retryDescription = message.follow_up_to
    ? "Review this follow-up against the original sources before trying again."
    : asksSelectedProjects
    ? "RAGI will ask the same question using your current project selection."
    : "This starts a new independently grounded run using the same question.";
  const retryLabel = message.follow_up_to ? "Review follow-up again"
    : asksSelectedProjects ? "Ask again with current projects" : "Try this question again";
  const alreadyAnswered = message.follow_up_to && loadedSession.messages.some(item =>
    item.follow_up_to?.digest === message.follow_up_to.digest && item.answer_text);
  const retryAction = canContinue && isTerminal && !alreadyAnswered && retryableQuestionOutcomes.has(state)
    ? `<div class="pending-actions retry-question"><p>${retryDescription}</p><button type="button" data-chat-action="retry-question" data-message-id="${escapeHtml(message.message_id)}">${retryLabel}</button></div>`
    : "";
  const historicalDetail = !message.answer_detail_policy_id && !message.effective_answer_detail;
  if (historicalDetail) {
    message = {
      ...message,
      requested_answer_detail: "Legacy profile setting",
      effective_answer_detail: "Legacy profile setting"
    };
  }
  const effectiveDetail = historicalDetail ? "legacy" : message.effective_answer_detail;
  const requestedDetail = message.requested_answer_detail || "standard";
  const deliveredDetail = message.effective_answer_detail || "standard";
  const applied = Object.entries(message.guidance_applied || {}).map(([id, rev]) => {
    const topic = message.project_scope?.projects.find(p => p.project_id === id);
    return escapeHtml(topic?.title || projectCards.find(c => c.body_id === id)?.title || id) + " · Revision " + rev;
  });
  const previews = Object.entries(message.guidance_applied || {}).map(([id, rev], i) =>
    projectCards.some(c => c.body_id === id && c.guidance_available)
      ? `<details data-guidance-id="${escapeHtml(id)}" data-revision="${rev}"><summary>View guidance · ${applied[i]}</summary></details>` : ""
  ).join("");
  const guidanceInfo = applied.length ? `<details data-disclosure="topic-guidance"><summary>Topic guidance · ${applied.join(", ")}</summary>
    ${(message.guidance_notes || []).map(n => `<p>${escapeHtml(n)}</p>`).join("")}${previews}</details>`
    : message.guidance_skipped ? "<p>Guidance disabled for this question</p>" : "";
  const detailResolutionReason = message.answer_detail_resolution_reason || "";
  const detailResolution = isTerminal && (
    requestedDetail !== deliveredDetail || detailResolutionReason
  )
    ? `<aside class="answer-detail-resolution"><strong>Answer detail</strong><span>Requested ${escapeHtml(answerDetailLabels[requestedDetail] || requestedDetail)}; delivered ${escapeHtml(answerDetailLabels[deliveredDetail] || deliveredDetail)}.</span>${detailResolutionReason ? `<span> ${escapeHtml(detailResolutionReason)}</span>` : ""}</aside>`
    : "";
  const expansionDetail = expansionAnswerDetail(
    historicalDetail ? effectiveDetail : requestedDetail,
    Boolean(evidenceLimitations.length)
  );
  const followUp = canContinue && isTerminal && hasAnswer && message.follow_up_offer
    ? '<section class="partial-follow-up" aria-label="Optional follow-up" hidden></section>' : "";
  const canExpand = canContinue && sameAnswerScope(message) && answerDetailSupported && expansionDetail && isTerminal && hasAnswer;
  const expandAction = canExpand
    ? `<div class="pending-actions expand-answer"><p>Start a new source-checked run with a fuller answer contract.</p><button type="button" data-chat-action="expand-answer" data-message-id="${escapeHtml(message.message_id)}">Expand answer</button></div>`
    : "";
  const citations = answerPresentation ? "" : sourcesHtml(message.citations, isTerminal && !hasAnswer);
  const fullCorpusStatus = !message.candidate_lanes_ran.length
    ? "Not started"
    : (message.full_corpus_search_avoided ? "Avoided" : "Performed");
  const wikiContribution = message.wiki_contribution;
  const wikiContributionHtml = wikiContribution
    ? `<div><dt>Wiki candidates assessed</dt><dd>${escapeHtml(wikiContribution.candidates?.length || 0)}</dd></div><div><dt>Earlier questions matched</dt><dd>${escapeHtml(wikiContribution.matched_question_ids?.length || 0)}</dd></div><div><dt>Related answers checked</dt><dd>${escapeHtml(wikiContribution.answer_memory_candidate_revision_ids?.length || 0)}</dd></div><div><dt>Related-answer source candidates</dt><dd>${escapeHtml(wikiContribution.answer_memory_candidate_evidence_ids?.length || 0)}</dd></div><div><dt>Related-answer sources retained</dt><dd>${escapeHtml(wikiContribution.answer_memory_surviving_evidence_ids?.length || 0)}</dd></div><div><dt>Related-answer source bindings rejected</dt><dd>${escapeHtml(wikiContribution.answer_memory_binding_rejections?.length || 0)}</dd></div><div><dt>Answer-memory provenance records</dt><dd>${escapeHtml(wikiContribution.answer_memory_origins?.length || 0)}</dd></div><div><dt>Answer-memory lane policy</dt><dd>${escapeHtml(wikiContribution.answer_memory_lane_policy_digest || "Not recorded")}</dd></div><div><dt>Evidence fusion policy</dt><dd>${escapeHtml(wikiContribution.lane_fusion_policy_version || "Not recorded")}</dd></div><div><dt>Final evidence by route</dt><dd>${escapeHtml(`${wikiContribution.routed_only_final_count} Wiki only, ${wikiContribution.fresh_only_final_count} fresh only, ${wikiContribution.shared_final_count} both, ${wikiContribution.unattributed_final_count} unattributed`)}</dd></div>`
    : `<div><dt>Detailed Wiki attribution</dt><dd>Not recorded for this historical run</dd></div>`;
  const answerCompatibility = message.answer_semantics_compatibility;
  const exactCandidate = message.exact_answer_candidate_decision;
  const routingSafety = message.routing_safety_scope;
  const checkpointRecovery = message.checkpoint_recovery_decision;
  const compatibilityHtml = `<div><dt>Answer compatibility</dt><dd>${escapeHtml(answerCompatibility?.policy_version || "Not recorded")}</dd></div><div><dt>Routing safety</dt><dd>${escapeHtml(routingSafety?.policy_version || "Not recorded")}</dd></div>`;
  const exactCandidateHtml = exactCandidate
    ? `<div><dt>Early exact-answer decision</dt><dd>${escapeHtml(exactCandidate.reason_code)}</dd></div><div><dt>Exact-answer policy</dt><dd>${escapeHtml(exactCandidate.policy_version)}</dd></div><div><dt>Wiki revisions inspected</dt><dd>${escapeHtml(exactCandidate.inspected_revision_count)}</dd></div>`
    : `<div><dt>Early exact-answer decision</dt><dd>Not recorded for this historical run</dd></div>`;
  const recoveryHtml = checkpointRecovery
    ? `<div><dt>Checkpoint recovery</dt><dd>${escapeHtml(`${checkpointRecovery.action}: ${checkpointRecovery.failure_category} at ${checkpointRecovery.failing_stage}`)}</dd></div>`
    : `<div><dt>Checkpoint recovery</dt><dd>Not used</dd></div>`;
  const longFormMetadata = message.long_form_architecture_digest
    ? `<div><dt>Expanded disposition</dt><dd>${escapeHtml(message.long_form_disposition || "Not available")}</dd></div><div><dt>Architecture</dt><dd>${escapeHtml(message.long_form_architecture_digest)}</dd></div><div><dt>Planned movements</dt><dd>${escapeHtml(message.long_form_movement_count || 0)}</dd></div>`
    : "";
  const answerSizeMetadata = `<div><dt>Answer size</dt><dd>${escapeHtml(`${message.answer_word_count || 0} words; ${message.answer_character_count || 0} characters; ${message.answer_paragraph_count || 0} paragraphs; ${message.answer_heading_count || 0} headings; ${message.answer_citation_count || 0} citations`)}</dd></div>`;
  const metadata = isTerminal ? `<details class="message-disclosure technical-details" data-disclosure="technical"><summary>Technical details</summary><div class="disclosure-body"><dl class="chat-metadata"><div><dt>Search effort</dt><dd data-chat-effort-receipt>Loading…</dd></div>${message.full_text_chat ? '<div><dt>Additional scientific review setting</dt><dd data-review-setting>Loading…</dd></div>' : ""}<div><dt>Resolved question</dt><dd>${escapeHtml(message.resolved_question || "Standalone question")}</dd></div><div><dt>Conversation relationship</dt><dd>${escapeHtml(message.conversation_relationship || "None")}</dd></div><div><dt>Referenced earlier messages</dt><dd>${escapeHtml(message.conversation_referenced_message_count || 0)}</dd></div><div><dt>Conversation resolution</dt><dd>${escapeHtml(message.conversation_resolution_digest || "Not used")}</dd></div><div><dt>Requested detail</dt><dd>${escapeHtml(message.requested_answer_detail || "standard")}</dd></div><div><dt>Effective detail</dt><dd>${escapeHtml(message.effective_answer_detail || "standard")}</dd></div><div><dt>Detail policy</dt><dd>${escapeHtml(message.answer_detail_policy_id || "Legacy profile")}</dd></div><div><dt>Detail resolution</dt><dd>${escapeHtml(message.answer_detail_resolution_reason || "No detail adjustment recorded")}</dd></div>${longFormMetadata}${answerSizeMetadata}<div><dt>Context scopes</dt><dd>${escapeHtml(message.adaptive_context_modes?.length ? message.adaptive_context_modes.join(", ") : "Focused legacy retrieval")}</dd></div><div><dt>Corpus generation</dt><dd>${escapeHtml(message.corpus_generation_id || "Not available")}</dd></div><div><dt>Wiki generation</dt><dd>${escapeHtml(message.wiki_generation_id || "No active wiki generation")}</dd></div><div><dt>Question graph</dt><dd>${escapeHtml(message.question_graph_generation_id || "No active graph generation")}</dd></div><div><dt>Semantic profile</dt><dd>${escapeHtml(message.semantic_pipeline_profile_id || "Not used")}</dd></div><div><dt>Answer checkpoint</dt><dd>${escapeHtml(message.release_checkpoint_digest || "Not available")}</dd></div>${recoveryHtml}<div><dt>Answer contract</dt><dd>${escapeHtml(message.answer_contract_version || "Not available")}</dd></div>${compatibilityHtml}${exactCandidateHtml}<div><dt>Reported requirement coverage</dt><dd>${escapeHtml(`${message.covered_requirement_count || 0} of ${message.material_requirement_count || 0}`)}</dd></div><div><dt>Corrective searches</dt><dd>${escapeHtml(message.corrective_retrieval_count || 0)}</dd></div><div><dt>Final review</dt><dd>${escapeHtml(message.final_review_action || "Not available")}</dd></div><div><dt>Evidence profile</dt><dd>${escapeHtml(message.evidence_lane_profile_id)}</dd></div><div><dt>Candidate lanes run</dt><dd>${escapeHtml(message.candidate_lanes_ran.length ? message.candidate_lanes_ran.join(", ") : "None")}</dd></div><div><dt>Prior answer route</dt><dd>${escapeHtml(continuationRoute)}</dd></div><div><dt>Partial evidence reused</dt><dd>${escapeHtml(message.partial_continuation_reused_evidence_count || 0)}</dd></div><div><dt>Partial evidence invalidated</dt><dd>${escapeHtml(message.partial_continuation_invalidated_evidence_count || 0)}</dd></div><div><dt>Partial predecessor</dt><dd>${escapeHtml(message.partial_continuation_predecessor_checkpoint_id || "None")}</dd></div><div><dt>Partial predecessor message</dt><dd>${escapeHtml(message.partial_continuation_predecessor_message_id || "None")}</dd></div><div><dt>Partial rejection reasons</dt><dd>${escapeHtml(message.partial_continuation_rejection_reasons?.length ? message.partial_continuation_rejection_reasons.join(", ") : "None")}</dd></div><div><dt>Saved partial checkpoint</dt><dd>${escapeHtml(message.partial_continuation_checkpoint_id || "None")}</dd></div><div><dt>Exact shortcut</dt><dd>${message.exact_memory_shortcut_used ? "Used" : "Not used"}</dd></div><div><dt>Wiki memory</dt><dd>${message.wiki_lane_used ? "Used" : "Not used"}</dd></div>${wikiContributionHtml}<div><dt>Full corpus search</dt><dd>${fullCorpusStatus}</dd></div><div><dt>Wiki admission</dt><dd>${escapeHtml(message.wiki_admission_status || "Not admitted")}</dd></div><div><dt>Graph publication</dt><dd>${escapeHtml(message.graph_publication_status || "Not requested")}</dd></div>${structuralRecoveryHtml(message.structural_recovery)}${performanceHtml(message.performance)}<div><dt>Run evidence</dt><dd>${escapeHtml(message.job.result_id || "Not yet available")}</dd></div></dl></div></details>` : "";
  const hierarchicalMetadata = isTerminal && message.hierarchical_document_reading
    ? `<details class="message-disclosure technical-details" data-disclosure="hierarchical-document-reading"><summary>Whole-document reading details</summary><div class="disclosure-body"><dl class="chat-metadata">${hierarchicalDocumentReadingHtml(message.hierarchical_document_reading)}</dl></div></details>`
    : "";
  const wikiAction = message.reviewed_claims_available
    ? `<button type="button" class="secondary-button chat-wiki-action" data-chat-action="open-reviewed-answer" data-message-id="${escapeHtml(message.message_id)}">View in Wiki</button>`
    : "";
  return `<article id="chat-message-${escapeHtml(message.message_id)}" class="chat-message" data-message-id="${escapeHtml(message.message_id)}" data-state="${escapeHtml(message.job.state)}"><div class="chat-question"><h3>You asked</h3><p>${escapeHtml(message.question)}</p></div><div class="chat-response">${response}${guidanceInfo}${detailResolution}${retryAction}${followUp}${expandAction}${savedProjectSourcesHtml(message)}${wikiAction}${citations}${answerNote}${canContinue || isTerminal ? evidenceExplorerHtml(message) : '<p class="guidance">Historical question. No processing is active in this topic.</p>'}${metadata}${hierarchicalMetadata}</div></article>`;
}

function updateMessagePresentation(message) {
  const article = document.querySelector(
    `[data-message-id="${CSS.escape(message.message_id)}"]`
  );
  if (!article) return;
  const state = presentationState(message);
  if (message.job.job_id === activeJobId && state === "cancellation_requested") {
    cancelButton.disabled = true;
    activeChatMessage.textContent = "RAGI is stopping this question safely.";
    statusElement.textContent = "Cancellation requested. RAGI is stopping this question.";
  }
}

function captureDisclosureState() {
  const state = new Map();
  historyElement.querySelectorAll(".chat-message details[data-disclosure], .chat-message details[data-progress-job]").forEach(details => {
    const message = details.closest(".chat-message");
    const key = details.dataset.disclosure || `progress:${details.dataset.progressJob}`;
    if (message) state.set(`${message.dataset.messageId}:${key}`, details.open);
  });
  return state;
}

function restoreDisclosureState(state) {
  historyElement.querySelectorAll(".chat-message details[data-disclosure], .chat-message details[data-progress-job]").forEach(details => {
    const message = details.closest(".chat-message");
    const key = details.dataset.disclosure || `progress:${details.dataset.progressJob}`;
    if (message && state.get(`${message.dataset.messageId}:${key}`)) details.open = true;
  });
}

function readPendingAttempt() {
  const raw = window.sessionStorage.getItem(pendingStorageKey);
  if (!raw) return null;
  try {
    const attempt = JSON.parse(raw);
    if (
      typeof attempt.session_id !== "string" ||
      typeof attempt.question !== "string" ||
      typeof attempt.profile_id !== "string" ||
      typeof attempt.idempotency_key !== "string" ||
      !attempt.session_id || !attempt.question || !attempt.idempotency_key
    ) throw new Error("invalid pending attempt");
    return attempt;
  } catch (_error) {
    window.sessionStorage.removeItem(pendingStorageKey);
    return null;
  }
}

function savePendingAttempt(attempt) {
  window.sessionStorage.setItem(pendingStorageKey, JSON.stringify(attempt));
}

function clearPendingAttempt() {
  window.sessionStorage.removeItem(pendingStorageKey);
}

function retainUnavailableAttempt(id) {
  const pending = readPendingAttempt();
  if (pending?.session_id !== id) return false;
  window.sessionStorage.setItem(readOnlyAttemptKey(id), JSON.stringify(pending));
  if (!pending.follow_up_to && window.sessionStorage.getItem(draftKey(id)) === null) {
    window.sessionStorage.setItem(draftKey(id), pending.question);
  }
  clearPendingAttempt();
  return true;
}

function showTimeExtension(message) {
  const pending = message && message.job.job_id === activeJobId ? message.time_extension : null;
  extensionForm.hidden = !pending;
  const calls = pending?.phase === "calls";
  extraMinutes.hidden = calls;
  extraMinutes.disabled = calls;
  extensionForm.querySelector("label").hidden = calls;
  const searching = pending?.phase === "search";
  extensionForm.querySelector("button").textContent = searching ? "Continue searching" : "Continue answer";
  workHeading.textContent = searching ? "Give the search more time?" : pending ? "More time is needed to continue this answer" : "RAGI is working on your question";
  if (!pending) {
    delete extensionForm.dataset.requestId;
    return;
  }
  if (extensionForm.dataset.requestId !== pending.request_id) {
    extensionForm.dataset.requestId = pending.request_id;
    extraMinutes.min = pending.minimum_minutes;
    extraMinutes.value = Math.max(5, pending.minimum_minutes);
    extensionFeedback.textContent = "";
  }
  if (calls) {
    workHeading.textContent = "Continue checking this answer?";
    activeChatMessage.textContent = `RAGI is close to the limit on model calls or tokens for this answer. Allow up to ${pending.additional_calls} more model calls to resume from here, or select Stop. Continuing increases the token allowance. Your time limit stays the same.`;
    return;
  }
  activeChatMessage.textContent = searching
    ? "Your search is paused. Choose how many minutes to add to resume where it paused, or select Stop."
    : "The allocated time has run out or is too short for the next step. Your work is held here. Choose how much time to add, or select Stop.";
}

async function extendChatTime(event) {
  event.preventDefault();
  const job = activeJobId;
  const requestId = extensionForm.dataset.requestId;
  if (!job || !requestId || !extensionForm.reportValidity()) return;
  const button = extensionForm.querySelector("button");
  button.disabled = true;
  try {
    await api(`/api/v1/jobs/${encodeURIComponent(job)}/extend-time`, {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(extraMinutes.disabled
        ? {request_id: requestId, continue_answer: true}
        : {request_id: requestId, minutes: Number(extraMinutes.value)}),
    });
    if (job === activeJobId && extensionForm.dataset.requestId === requestId) {
      showTimeExtension(null);
      activeChatMessage.textContent = "Continuing your answer.";
    }
  } catch (error) {
    extensionFeedback.textContent = userFacingErrorMessage(error.message);
  } finally {
    button.disabled = false;
  }
}

function synchronizeQuestionComposer() {
  const pending = readPendingAttempt();
  const pendingBusy = Boolean(pending && pending.status !== "failed");
  const busy = Boolean(activeMessageId || pendingSubmissionInFlight || pendingBusy);
  savedChats?.updateBusy();
  form.hidden = busy;
  activeChatControls.hidden = !busy;
  newSessionButton.hidden = busy;
  newSessionButton.disabled = chatNavigationBusy();
  restoreChatInputState();
  cancelButton.hidden = !activeJobId;
  if (!activeJobId) showTimeExtension(null);
  [answerMemoryToggle, graphRoutingToggle, freshRetrievalToggle, exactShortcutToggle]
    .forEach(toggle => {
      toggle.disabled = busy || (
        toggle === exactShortcutToggle && !answerMemoryToggle.checked
      );
    });
  profileControls.setAttribute("aria-disabled", busy ? "true" : "false");
  restoreProfileButton.disabled = busy;
  profileLockStatus.textContent = busy
    ? "Settings are locked while this question is active. Changes apply after the current run finishes."
    : "";
  activeChatMessage.textContent = activeJobId
    ? ""
    : "RAGI is submitting your question to the local processing queue.";
}

function renderPendingAttempt(attempt) {
  if (loadedSession?.read_only || attempt.session_id !== sessionId) return;
  historyElement.querySelector('[data-local-pending="true"]')?.remove();
  const status = attempt.status === "failed"
    ? `<p class="pending-error">${escapeHtml(attempt.error || "The question could not be admitted.")}</p><p>The question is still available locally. Retry this exact attempt or discard it.</p><div class="pending-actions"><button type="button" data-pending-action="retry">Retry</button><button type="button" class="secondary-button" data-pending-action="discard">Discard</button></div>`
    : '<p>Saving the question to the local processing queue…</p>';
  historyElement.querySelector(":scope > .guidance")?.remove();
  historyElement.insertAdjacentHTML(
    "beforeend",
    `<article class="chat-message pending-message" data-local-pending="true" aria-live="polite" aria-busy="${attempt.status === "failed" ? "false" : "true"}"><div class="chat-question"><h3>You asked</h3><p>${escapeHtml(attempt.question)}</p></div><div class="chat-response"><span class="outcome-badge" data-outcome="queued">${attempt.status === "failed" ? "Not submitted" : "Submitting"}</span>${status}</div></article>`
  );
  synchronizeQuestionComposer();
}

async function retryPendingAttempt() {
  const attempt = readPendingAttempt();
  if (!attempt || loadedSession?.read_only || attempt.session_id !== sessionId
    || attempt.status !== "failed" || pendingSubmissionInFlight) return;
  const retry = {...attempt, status: "sending"};
  delete retry.error;
  savePendingAttempt(retry);
  renderPendingAttempt(retry);
  submitButton.disabled = true;
  statusElement.textContent = "Retrying the saved question…";
  await admitPendingAttempt(retry);
}

function discardPendingAttempt() {
  const attempt = readPendingAttempt();
  if (!attempt || loadedSession?.read_only || attempt.session_id !== sessionId
    || attempt.status !== "failed" || pendingSubmissionInFlight) return;
  clearPendingAttempt();
  historyElement.querySelector('[data-local-pending="true"]')?.remove();
  if (!historyElement.querySelector(".chat-message")) {
    historyElement.innerHTML = "";
  }
  if (attempt.follow_up_to) {
    statusElement.textContent = "The failed follow-up was discarded. Your original answer is unchanged.";
    synchronizeQuestionComposer();
    followUps.recover(attempt);
    return;
  }
  questionElement.value = window.sessionStorage.getItem(draftKey(sessionId)) ?? attempt.question;
  saveCurrentDraft();
  statusElement.textContent = "The failed attempt was discarded. Your draft remains in the editor.";
  synchronizeQuestionComposer();
  questionElement.focus();
}

async function admitPendingAttempt(attempt) {
  if (loadedSession?.session_id !== attempt.session_id || loadedSession.read_only
    || attempt.session_id !== sessionId || pendingSubmissionInFlight) return;
  pendingSubmissionInFlight = true;
  synchronizeQuestionComposer();
  try {
    await waitForAnswerDetailConfiguration();
    const problem = topicSelectionProblem();
    if (problem && !attempt.selection) throw new Error(problem);
    if (scopedProjectsEnabled && !attempt.selection && !attempt.follow_up_to) {
      const current = questionTopicScope();
      const requested = new Set(attempt.project_ids || []);
      const selected = current.project_ids || [];
      if (attempt.working_topic_id !== current.working_topic_id
          || requested.size !== selected.length || selected.some(id => !requested.has(id))) {
        throw new Error("This attempt uses a different topic selection. Restore its selection or discard it and ask again.");
      }
    }
    const message = await api(`/api/v1/chat/sessions/${encodeURIComponent(attempt.session_id)}/messages`, {
      method: "POST",
      headers: {"Content-Type": "application/json", "Idempotency-Key": attempt.idempotency_key,
        ...(attempt.reasoning_digest ? {"X-RAGI-Reasoning-Profile": attempt.reasoning_digest} : {})},
      body: JSON.stringify({interactive_time_budget: attempt.interactive_time_budget === true, question: attempt.question, evidence_lane_profile_id: attempt.profile_id,
        answer_detail: attempt.answer_detail || "standard", effort: attempt.effort || "standard",
        expand_from_message_id: attempt.expand_from_message_id || null,
        ...(attempt.follow_up_to ? {follow_up_to: attempt.follow_up_to} : {}),
        ...(attempt.guidance_revisions ? {guidance_revisions: attempt.guidance_revisions,
          disable_guidance: attempt.disable_guidance} : {}),
        ...(attempt.selection ? {selection: attempt.selection} : {}),
        ...(attempt.project_ids ? {project_ids: attempt.project_ids} : {}),
        ...(attempt.working_topic_id ? {working_topic_id: attempt.working_topic_id} : {})})
    });
    activeMessageId = message.message_id;
    activeJobId = message.job.job_id;
    clearPendingAttempt();
    if (!attempt.follow_up_to) {
      const omit = document.querySelector("#omit-guidance");
      if (omit) omit.checked = false;
      editPointer = null;
      setProjectDraft(null);
      questionElement.value = "";
      window.sessionStorage.removeItem(draftKey(sessionId));
    }
    await loadSession();
    savedChats?.refresh();
    pollActiveMessage();
  } catch (error) {
    if (codexSignInMessage(error.message) || ["compatible_key_required", "reasoning_settings_changed"].includes(error.message)) {
      // The server refused this new question before admission. Keep the editable
      // draft, with the original scope, and never send it automatically on login.
      clearPendingAttempt();
      historyElement.querySelector('[data-local-pending="true"]')?.remove();
      showSignInProblem(error.message);
      if (attempt.follow_up_to) followUps.recover(attempt);
      else if (!attempt.expand_from_message_id) {
        questionElement.value = attempt.question;
        saveCurrentDraft();
      }
      statusElement.textContent = error.message === "reasoning_settings_changed"
        ? "The model changed in another window. Check the current provider before submitting your question again."
        : "Your question was not submitted.";
      return;
    }
    const message = attempt.follow_up_to && ["saved_topic_unavailable", "working_generation_changed",
      "follow_up_sources_changed", "follow_up_unavailable", "saved_topic_changed"].includes(error.message)
      ? "This follow-up no longer matches the original answer or sources. Discard the attempt and check the original Topic."
      : error.message === "saved_text_not_ready"
      ? "This saved Topic is not ready. Check saved search preparation in Topics before retrying."
      : error.message === "guidance_too_long"
      ? "Combined guidance exceeds 8,000 characters. Discard this attempt and shorten or disable guidance."
      : error.message === "guidance_paused" ? "Guidance is paused. Discard this attempt and disable guidance for the question."
      : error.message === "guidance_changed" ? "Guidance changed. Discard this attempt, refresh and check the Topic guidance."
      : error.message === "guidance_record_damaged" ? "Guidance could not be verified. Discard this attempt, refresh and deselect the affected Topic."
      : ["saved_topic_changed", "active_topic_changed", "active_topic_paused", "working_generation_changed"].includes(error.message)
      ? "The selected sources changed. Discard this attempt, check the topics and submit the draft again."
      : error.message === "learned_retrieval_not_ready"
      ? "The documents are still being prepared for semantic search. RAGI will finish this automatically; retry this question when Learned retrieval shows Ready."
      : error.message === "answer_detail_not_supported"
        ? "This profile cannot use the saved answer detail. Discard this attempt to keep the question as a draft, then ask with an available detail."
        : userFacingErrorMessage(error.message);
    const failed = {...attempt, status: "failed", error: message};
    savePendingAttempt(failed);
    renderPendingAttempt(failed);
    if (!attempt.follow_up_to) questionElement.value = attempt.question;
    statusElement.textContent = message;
  } finally {
    pendingSubmissionInFlight = false;
    synchronizeQuestionComposer();
  }
}

async function resumePendingAttempt() {
  const attempt = readPendingAttempt();
  if (!attempt || loadedSession?.session_id !== attempt.session_id || loadedSession.read_only
    || attempt.session_id !== sessionId) return;
  renderPendingAttempt(attempt);
  submitButton.disabled = true;
  if (attempt.status !== "failed") await admitPendingAttempt(attempt);
}

function replaceEvidenceExplorerBody(current, replacement) {
  if (current.tagName !== replacement.tagName) return false;
  const currentBody = current.querySelector(".evidence-explorer-body");
  const replacementBody = replacement.querySelector(".evidence-explorer-body");
  if (!currentBody || !replacementBody) return false;
  const scrollPositions = new Map(
    [...currentBody.querySelectorAll(".progress-feed, .evidence-working-context")]
      .map(element => [element.classList[0], element.scrollTop])
  );
  currentBody.replaceWith(replacementBody);
  scrollPositions.forEach((scrollTop, className) => {
    const element = replacementBody.querySelector(`.${CSS.escape(className)}`);
    if (element) element.scrollTop = scrollTop;
  });
  return true;
}

function updateEvidenceExplorer(jobId) {
  const message = messagesByJobId.get(jobId);
  const current = document.querySelector(`[data-progress-job="${CSS.escape(jobId)}"]`);
  if (!message || !current) return;
  const wasOpen = current.tagName === "DETAILS" && current.open;
  const wrapper = document.createElement("div");
  wrapper.innerHTML = evidenceExplorerHtml(message);
  const replacement = wrapper.firstElementChild;
  if (!replaceEvidenceExplorerBody(current, replacement)) {
    if (wasOpen && replacement.tagName === "DETAILS") replacement.open = true;
    current.replaceWith(replacement);
  }
  bindProgressDisclosure(message);
  updateMessagePresentation(message);
}

async function loadJobProgress(jobId) {
  const payload = await api(`/api/v1/jobs/${encodeURIComponent(jobId)}/events`);
  mergeProgressEvents(jobId, payload.items);
  updateEvidenceExplorer(jobId);
}

document.querySelector("#chat-history").addEventListener("toggle", async event => {
  const details = event.target;
  if (!(details instanceof HTMLDetailsElement) || !details.open || details.dataset.disclosure !== "technical") return;
  const output = details.querySelector("[data-chat-effort-receipt]");
  const messageId = details.closest("[data-message-id]")?.dataset.messageId;
  if (!output || !messageId || output.dataset.loaded) return;
  output.dataset.loaded = "true";
  const reviewSetting = details.querySelector("[data-review-setting]");
  try {
    const policy = await api(`/api/v1/chat/messages/${encodeURIComponent(messageId)}/execution-policy`);
    output.textContent = policy ? (policy.effective_effort === "thorough" ? "Thorough" : "Standard")
      : "Search effort was not recorded";
    if (reviewSetting) {
      const enabled = policy?.additional_scientific_review;
      reviewSetting.textContent = typeof enabled === "boolean" ? (enabled ? "On" : "Off") : "Not recorded";
    }
  } catch {
    output.textContent = "Search effort is unavailable";
    if (reviewSetting) reviewSetting.textContent = "Unavailable";
    delete output.dataset.loaded;
  }
}, true);

function bindProgressDisclosure(message) {
  const details = document.querySelector(`details[data-progress-job="${CSS.escape(message.job.job_id)}"]`);
  if (!details || details.dataset.progressBound) return;
  details.dataset.progressBound = "true";
  details.addEventListener("toggle", () => {
    if (details.open) loadJobProgress(message.job.job_id).catch(() => {});
  });
}

function renderSession(session, {preserveEarlier = true, selectionAtRequest = topicChoiceRevision} = {}) {
  const changedSession = loadedSession?.session_id !== session.session_id;
  if (!changedSession && preserveEarlier && loadedSession.messages.length && session.messages.length) {
    const incomingIds = new Set(session.messages.map(message => message.message_id));
    const first = session.messages[0];
    const prefix = loadedSession.messages.filter(message => !incomingIds.has(message.message_id)
      && (message.created_at < first.created_at
        || (message.created_at === first.created_at && message.message_id < first.message_id)));
    if (prefix.length) session = {...session, messages:[...prefix, ...session.messages], earlier_messages_cursor:earlierMessagesCursor};
  }
  loadedSession = session;
  sessionId = session.session_id;
  earlierMessagesCursor = session.earlier_messages_cursor || null;
  earlierMessagesButton.hidden = !earlierMessagesCursor;
  if (changedSession) {
    draftProjectIds = readProjectDraft(session.session_id);
    if (selectionAtRequest === topicChoiceRevision) {
      const inherited = draftProjectIds ?? session.selected_project_ids;
      if (singleChat && session.messages.length) editPointer = null;
      if ((topicSelection === null || (singleChat && session.messages.length)) && inherited && !session.read_only) {
        applyTopicSelection(inherited, true);
      }
    }
    projectSelection.open = false;
    questionElement.value = window.sessionStorage.getItem(draftKey(session.session_id)) || "";
  }
  savedChats?.setSelected(session.session_id, session.messages.length ? "Saved chat" : "New chat");
  sessionNotice.textContent = session.read_only ? "This chat belongs to an earlier topic or working copy. You can read it, but start a new chat to ask about the current documents." : "";
  const renderStarted = performance.now();
  const disclosureState = captureDisclosureState();
  window.localStorage.setItem(storageKey, sessionId);
  statusElement.textContent = session.read_only
    ? `${session.messages.length} saved ${session.messages.length === 1 ? "question" : "questions"} from ${session.originating_body_label || "an inactive body"}. This history is read-only; start a new session to ask a question in the active body.`
    : `${session.messages.length} saved ${session.messages.length === 1 ? "question" : "questions"} in ${session.originating_body_label || "the active body"}`;
  const htmlConstructionStarted = performance.now();
  const historyHtml = session.messages.length
    ? session.messages.map(messageHtml).join("")
    : "";
  const htmlConstructed = performance.now();
  historyElement.innerHTML = historyHtml;
  followUps.bind(historyElement, session, changedSession);
  const domCommitted = performance.now();
  restoreDisclosureState(disclosureState);
  let pending = readPendingAttempt();
  if (session.read_only && pending?.session_id === session.session_id) {
    retainUnavailableAttempt(session.session_id);
    questionElement.value = window.sessionStorage.getItem(draftKey(session.session_id)) || "";
    pending = null;
    sessionNotice.textContent += " Its unsent question is retained locally as a draft and will not be submitted.";
  }
  if (pending?.session_id === session.session_id) {
    if (pending.message_id && session.messages.some(item => item.message_id === pending.message_id)) {
      clearPendingAttempt();
    } else {
      renderPendingAttempt(pending);
    }
  }
  messagesByJobId.clear();
  session.messages.forEach(message => {
    messagesByJobId.set(message.job.job_id, message);
    bindProgressDisclosure(message);
    if (!session.read_only && !terminalStates.has(message.job.state)) {
      loadJobProgress(message.job.job_id).catch(() => {});
    }
  });
  const active = session.read_only ? null : [...session.messages].reverse().find(message => !terminalStates.has(message.job.state));
  activeMessageId = active?.message_id || null;
  activeJobId = active?.job.job_id || null;
  questionElement.disabled = Boolean(session.read_only);
  cancelButton.disabled = false;
  synchronizeQuestionComposer();
  const bindingsCompleted = performance.now();
  requestAnimationFrame(() => requestAnimationFrame(() => {
    window.dispatchEvent(new CustomEvent("ragi:session-render-timing", {detail: {
      message_count: session.messages.length,
      citation_count: session.messages.reduce(
        (total, message) => total + message.citations.length,
        0
      ),
      html_construction_ms: htmlConstructed - htmlConstructionStarted,
      dom_commit_ms: domCommitted - htmlConstructed,
      post_dom_binding_ms: bindingsCompleted - domCommitted,
      terminal_observation_ms: performance.now() - bindingsCompleted,
      render_total_ms: performance.now() - renderStarted
    }}));
  }));
}

async function createSession({forceNew = false} = {}) {
  if (sessionTransitionPromise && !forceNew) return sessionTransitionPromise;
  const generation = ++sessionOperationGeneration;
  const selectionAtRequest = topicChoiceRevision;
  const operation = api("/api/v1/chat/sessions", {method: "POST"}).then(session => {
    if (generation === sessionOperationGeneration) {
      renderSession(session, {selectionAtRequest});
      questionElement.focus();
    }
    return session;
  });
  sessionTransitionPromise = operation;
  restoreChatInputState();
  savedChats?.updateBusy();
  try {
    return await operation;
  } finally {
    if (sessionTransitionPromise === operation) sessionTransitionPromise = null;
    restoreChatInputState();
    savedChats?.updateBusy();
  }
}

async function loadSession() {
  if (sessionTransitionPromise) return sessionTransitionPromise;
  if (!sessionId) return createSession();
  const requestedSessionId = sessionId;
  const generation = ++sessionOperationGeneration;
  const selectionAtRequest = topicChoiceRevision;
  const operation = api(`/api/v1/chat/sessions/${encodeURIComponent(requestedSessionId)}`).then(session => {
    if (generation === sessionOperationGeneration && sessionId === requestedSessionId) {
      renderSession(session, {selectionAtRequest});
      if (activeMessageId) pollActiveMessage();
    }
    return session;
  }).catch(error => {
    if (error.message === "session_not_found") {
      if (generation !== sessionOperationGeneration || sessionId !== requestedSessionId) return null;
      const retained = retainUnavailableAttempt(requestedSessionId);
      sessionNotice.textContent = "This saved chat is unavailable. Select another chat or start a new one."
        + (retained ? " Its unsent question is retained locally and will not be submitted." : "");
      if (!loadedSession) {
        window.localStorage.removeItem(storageKey);
        sessionId = null;
        savedChats?.setSelected(null);
      }
      return null;
    }
    statusElement.textContent = userFacingErrorMessage(error.message);
    throw error;
  });
  sessionTransitionPromise = operation;
  restoreChatInputState();
  savedChats?.updateBusy();
  try { return await operation; }
  finally {
    if (sessionTransitionPromise === operation) sessionTransitionPromise = null;
    restoreChatInputState();
    savedChats?.updateBusy();
  }
}

async function resumeExistingSession() {
  const pending = readPendingAttempt();
  if (pending?.session_id) sessionId = pending.session_id;
  if (!sessionId) {
    statusElement.textContent = "No questions in this local session yet";
    historyElement.innerHTML = "";
    return null;
  }
  return loadSession();
}

async function pollActiveMessage() {
  if (polling || !activeMessageId) return;
  polling = true;
  try {
    while (activeMessageId) {
      const message = await api(`/api/v1/chat/messages/${encodeURIComponent(activeMessageId)}`);
      if (message.message_id !== activeMessageId) continue;
      showTimeExtension(message);
      const rendered = document.querySelector(
        `[data-message-id="${CSS.escape(message.message_id)}"]`
      );
      let sessionRefreshed = false;
      if (rendered && rendered.dataset.state !== message.job.state) {
        await loadSession();
        sessionRefreshed = true;
      }
      if (terminalStates.has(message.job.state)) {
        activeMessageId = null;
        activeJobId = null;
        synchronizeQuestionComposer();
        if (!sessionRefreshed) await loadSession();
        await knowledgeChanged();
        savedChats?.refresh();
        break;
      }
      await new Promise(resolve => setTimeout(resolve, 1000));
    }
  } catch (error) {
    statusElement.textContent = userFacingErrorMessage(error.message);
  } finally {
    polling = false;
  }
}

async function submitQuestion(event) {
  event.preventDefault();
  const question = questionElement.value.trim();
  if (loadedSession?.read_only || !question || !selectedEvidenceProfileId || chatNavigationBusy()) return;
  const problem = signInProblem || topicSelectionProblem();
  if (problem) {
    statusElement.textContent = problem;
    return;
  }
  const guidance = questionGuidance();
  const initialScope = singleChat ? JSON.stringify(questionTopicScope()) : null;
  preparingQuestion = true;
  submitButton.disabled = true;
  try {
    statusElement.textContent = "Confirming the available answer detail options…";
    await waitForChatPreferences();
    if (sessionTransitionPromise) await sessionTransitionPromise;
    if (loadedSession?.read_only || activeMessageId || readPendingAttempt()) return;
    const currentProblem = signInProblem || topicSelectionProblem();
    if (currentProblem) throw new Error(currentProblem);
    const scope = questionTopicScope();
    if (JSON.stringify(guidance) !== JSON.stringify(questionGuidance()) || (initialScope && JSON.stringify(scope) !== initialScope)) {
      throw new Error("The selected sources changed. Check the versions and submit the question again.");
    }
    if (!sessionId) await createSession();
    const attempt = {
      session_id: sessionId,
      question,
      profile_id: selectedEvidenceProfileId,
      interactive_time_budget: true,
      answer_detail: selectedAnswerDetail(),
      effort: effortSelect.value,
      ...scope,
      ...guidance,
      idempotency_key: crypto.randomUUID(), reasoning_digest: reasoningDigest,
      status: "sending"
    };
    savePendingAttempt(attempt);
    renderPendingAttempt(attempt);
    await admitPendingAttempt(attempt);
  } catch (error) {
    statusElement.textContent = userFacingErrorMessage(error.message);
  } finally {
    preparingQuestion = false;
    restoreChatInputState();
    savedChats?.updateBusy();
  }
}

function retryTerminalQuestion(messageId) {
  const pending = readPendingAttempt();
  if (loadedSession?.read_only || sessionTransitionPromise || activeMessageId || pendingSubmissionInFlight || pending) {
    statusElement.textContent = "Wait for the active question to finish before retrying.";
    return;
  }
  const message = [...messagesByJobId.values()].find(
    item => item.message_id === messageId
  );
  if (!message || !retryableQuestionOutcomes.has(presentationState(message))) return;
  if (message.follow_up_to) {
    if (chatNavigationBusy()) return;
    if (!followUps.recover(message)) {
      sessionNotice.textContent = earlierMessagesCursor
        ? "Load earlier messages to find the original answer, then review this follow-up again."
        : "The original answer or its sources are no longer available for this follow-up.";
    }
    return;
  }
  const projectIds = nextProjectIds();
  const problem = signInProblem || topicSelectionProblem();
  if (problem) {
    statusElement.textContent = problem;
    return;
  }
  questionElement.value = message.question;
  statusElement.textContent = projectIds === null
    ? "Starting a new independently grounded run of this question…"
    : "Asking the question again with your current projects…";
  form.requestSubmit();
}

function sameAnswerScope(message) {
  const selected = nextProjectIds();
  if (message.guidance_working_topic) return selected === null && activeTopicId === message.guidance_working_topic;
  if (!message.project_scope) return selected === null;
  if (singleChat) {
    const choices = questionTopicScope().selection.topics;
    // Like the CLI, only offer one-click expansion of an identical saved edition.
    return !editPointer && choices.length === message.project_scope.projects.length && choices.every(choice =>
      message.project_scope.projects.some(project => project.project_id === choice.project_id
        && project.version_id === choice.version_id));
  }
  const original = message.project_scope.projects.map(project => project.project_id);
  return selected !== null && original.length === selected.length
    && original.every(project => selected.includes(project));
}

async function expandTerminalAnswer(messageId) {
  await waitForChatPreferences();
  if (!selectedEvidenceProfileId || loadedSession?.read_only || chatNavigationBusy()) {
    statusElement.textContent = "Check the evidence settings and finish the active question before expanding an answer.";
    return;
  }
  const message = [...messagesByJobId.values()].find(item => item.message_id === messageId);
  if (!message || !answerOutcomes.has(message.job.chat_outcome)) return;
  const problem = signInProblem || topicSelectionProblem();
  if (problem || !sameAnswerScope(message)) {
    statusElement.textContent = problem || "Restore the topics used for this answer before expanding it.";
    return;
  }
  const current = message.effective_answer_detail || "standard";
  const next = expansionAnswerDetail(current, Boolean(message.evidence_limitations?.length));
  if (!next) return;
  const attempt = {
    session_id: sessionId,
    question: message.question,
    profile_id: selectedEvidenceProfileId,
    interactive_time_budget: true,
    answer_detail: next,
    effort: effortSelect.value,
    expand_from_message_id: message.message_id,
    ...questionTopicScope(),
    idempotency_key: crypto.randomUUID(), reasoning_digest: reasoningDigest,
    status: "sending"
  };
  savePendingAttempt(attempt);
  renderPendingAttempt(attempt);
  submitButton.disabled = true;
  statusElement.textContent = "Starting a new source-checked expansion run…";
  await admitPendingAttempt(attempt);
}

async function cancelActiveQuestion() {
  if (loadedSession?.read_only || !activeJobId) return;
  cancelButton.disabled = true;
  statusElement.textContent = "Stopping the active question…";
  try {
    await api(`/api/v1/jobs/${encodeURIComponent(activeJobId)}/cancel`, {method: "POST"});
    statusElement.textContent = "Cancellation requested. RAGI is stopping the active model call.";
  } catch (error) {
    statusElement.textContent = userFacingErrorMessage(error.message);
    cancelButton.disabled = false;
  }
}

function selectEvidenceProfile() {
  if (!answerMemoryToggle.checked) exactShortcutToggle.checked = false;
  exactShortcutToggle.disabled = !answerMemoryToggle.checked;
  const exact = answerMemoryToggle.checked && exactShortcutToggle.checked;
  const compatible = evidenceProfiles.filter(profile =>
    profile.answer_memory_enabled === answerMemoryToggle.checked &&
    profile.graph_routing_enabled === graphRoutingToggle.checked &&
    profile.fresh_retrieval_enabled === freshRetrievalToggle.checked &&
    profile.exact_memory_shortcut_enabled === exact
  );
  const match = compatible.find(profile => profile.profile_id === defaultEvidenceProfileId) ||
    compatible.find(profile => profile.answer_memory_mutation !== "read_write");
  if (!match) {
    selectedEvidenceProfileId = null;
    followUps.refresh();
    submitButton.disabled = true;
    restoreProfileButton.hidden = false;
    profileStatus.textContent = "No authenticated profile matches these controls.";
    chatProfileGuidance.hidden = false;
    window.dispatchEvent(new CustomEvent("ragi:evidence-profile-attention", {detail: {
      message: "Evidence settings do not match an authenticated profile."
    }}));
    return;
  }
  window.dispatchEvent(new CustomEvent("ragi:evidence-profile-attention", {detail: {message: null}}));
  selectedEvidenceProfileId = match.profile_id;
  const recommended = match.profile_id === defaultEvidenceProfileId;
  const componentText = [
    `answer memory ${match.answer_memory_enabled ? "on" : "off"}`,
    `graph routing ${match.graph_routing_enabled ? "on" : "off"}`,
    `fresh retrieval ${match.fresh_retrieval_enabled ? "on" : "off"}`,
    `exact shortcut ${match.exact_memory_shortcut_enabled ? "on" : "off"}`,
  ].join(", ");
  const memoryMode = match.answer_memory_mutation.replace("_", "-");
  const graphMode = match.graph_mutation.replace("_", "-");
  profileStatus.textContent = `${recommended ? "Recommended" : "Evaluation"} profile: ${componentText}. Answer memory is ${memoryMode}; graph memory is ${graphMode}.${recommended ? "" : " Answer quality may differ from the recommended settings."}`;
  chatProfileGuidance.hidden = true;
  restoreProfileButton.hidden = recommended;
  restoreChatInputState();
}

function restoreRecommendedProfile() {
  const profile = evidenceProfiles.find(item => item.profile_id === defaultEvidenceProfileId);
  if (!profile) {
    loadEvidenceProfiles().catch(error => { profileStatus.textContent = userFacingErrorMessage(error.message); });
    return;
  }
  answerMemoryToggle.checked = profile.answer_memory_enabled;
  graphRoutingToggle.checked = profile.graph_routing_enabled;
  freshRetrievalToggle.checked = profile.fresh_retrieval_enabled;
  exactShortcutToggle.checked = profile.exact_memory_shortcut_enabled;
  selectEvidenceProfile();
}

async function loadEvidenceProfiles() {
  const payload = await api("/api/v1/evidence-lane-profiles");
  evidenceProfiles = payload.profiles;
  defaultEvidenceProfileId = payload.default_profile_id;
  const defaultProfile = evidenceProfiles.find(
    profile => profile.profile_id === defaultEvidenceProfileId
  );
  if (defaultProfile) {
    answerMemoryToggle.checked = defaultProfile.answer_memory_enabled;
    graphRoutingToggle.checked = defaultProfile.graph_routing_enabled;
    freshRetrievalToggle.checked = defaultProfile.fresh_retrieval_enabled;
    exactShortcutToggle.checked = defaultProfile.exact_memory_shortcut_enabled;
  }
  selectEvidenceProfile();
}

export function initializeChat({
  onKnowledgeChanged = async () => {},
  onOpenReviewedAnswer = () => {},
  onCheckedTopicsChanged = () => {},
} = {}) {
  knowledgeChanged = onKnowledgeChanged;
  onTopicSelectionChanged = onCheckedTopicsChanged;
  savedChats = initializeChatSessions({isBusy:chatNavigationBusy, onSelect:selectSavedSession, onNew:startNewChat, onDeleted:removeDeletedSession});
  projectCheckboxes.addEventListener("change", event => {
    if (event.target.hasAttribute("data-include-edits") && !chatNavigationBusy()) {
      editPointer = event.target.checked ? editableTopic()?.working_pointer_digest || null : null;
      restoreChatInputState();
      return;
    }
    const id = event.target.dataset.chatProject;
    if (!id || chatNavigationBusy()) return;
    const selection = new Set(checkedTopicIds());
    if (event.target.checked) selection.add(id);
    else selection.delete(id);
    setSelectedTopics([...selection]);
  });
  questionElement.addEventListener("input", saveCurrentDraft);
  form.addEventListener("change", () => followUps.refresh());
  earlierMessagesButton.addEventListener("click", loadEarlierMessages);
  form.addEventListener("submit", submitQuestion);
  historyElement.addEventListener("toggle", event => {
    const details = event.target;
    if (details.matches("details[data-guidance-id]")) {
      previewGuidance(details, details.dataset.guidanceId, details.dataset.revision);
    }
  }, true);
  historyElement.addEventListener("click", event => {
    const referenceLink = event.target.closest('.reference-marker a[href^="#reference-"]');
    if (referenceLink) {
      document.getElementById(referenceLink.hash.slice(1))
        ?.closest("details.answer-references")?.setAttribute("open", "");
    }
    const reviewedButton = event.target.closest('button[data-chat-action="open-reviewed-answer"]');
    if (reviewedButton) onOpenReviewedAnswer(reviewedButton.dataset.messageId);
    const retryButton = event.target.closest('button[data-chat-action="retry-question"]');
    if (retryButton) retryTerminalQuestion(retryButton.dataset.messageId);
    const expandButton = event.target.closest('button[data-chat-action="expand-answer"]');
    if (expandButton) expandTerminalAnswer(expandButton.dataset.messageId).catch(error => {
      statusElement.textContent = userFacingErrorMessage(error.message);
    });
    const action = event.target.closest("button[data-pending-action]")?.dataset.pendingAction;
    if (action === "retry") retryPendingAttempt().catch(error => {
      statusElement.textContent = userFacingErrorMessage(error.message);
    });
    if (action === "discard") discardPendingAttempt();
  });
  extensionForm.addEventListener("submit", extendChatTime);
  cancelButton.addEventListener("click", cancelActiveQuestion);
  questionElement.addEventListener("keydown", event => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") form.requestSubmit();
  });
  newSessionButton.addEventListener("click", startNewChat);
  document.querySelector('[data-view="chat"]').addEventListener("click", () => {
    updateSharedPreferences();
    resumeExistingSession().catch(error => { sessionNotice.textContent = userFacingErrorMessage(error.message); });
    savedChats.refresh();
  });
  [answerMemoryToggle, graphRoutingToggle, freshRetrievalToggle, exactShortcutToggle]
    .forEach(toggle => toggle.addEventListener("change", selectEvidenceProfile));
  restoreProfileButton.addEventListener("click", restoreRecommendedProfile);
  const savedEffort = window.localStorage.getItem(effortStorageKey);
  const savedDetail = window.localStorage.getItem(answerDetailStorageKey);
  if (["standard", "thorough"].includes(savedEffort)) {
    legacyPreferences.effort = savedEffort;
    effortSelect.value = savedEffort;
  }
  if (knownAnswerDetailModes.includes(savedDetail)) {
    legacyPreferences.answer_detail = savedDetail;
    answerDetailSelect.value = savedDetail;
  }
  if (window.localStorage.getItem(preferenceMigrationKey)) legacyPreferences = {};
  effortSelect.disabled = true;
  answerDetailSelect.disabled = true;
  updateSharedPreferences();
  window.addEventListener("focus", () => updateSharedPreferences());
  effortSelect.addEventListener("change", () => {
    const effort = effortSelect.value;
    sharedPreferences = {...sharedPreferences, effort};
    updateSharedPreferences({effort});
  });
  answerDetailSelect.addEventListener("change", () => {
    const detail = selectedAnswerDetail();
    sharedPreferences = {...sharedPreferences, answer_detail: detail};
    updateSharedPreferences({answer_detail: detail});
  });
  // Apply the same readiness checks before either startup request can finish.
  // Otherwise an early click can be lost while the search profile is still unknown.
  restoreChatInputState();
  loadEvidenceProfiles().catch(error => {
    restoreProfileButton.hidden = false;
    profileStatus.textContent = userFacingErrorMessage(error.message);
    chatProfileGuidance.hidden = false;
    window.dispatchEvent(new CustomEvent("ragi:evidence-profile-attention", {detail: {
      message: "Evidence settings could not be loaded."
    }}));
    submitButton.disabled = true;
  });
  resumeExistingSession().then(resumePendingAttempt).catch(error => {
    statusElement.textContent = userFacingErrorMessage(error.message);
  });
}

export function configureAnswerDetail(health) {
  const rollback = health?.chat_execution_rollback === true;
  const thorough = effortSelect.querySelector('option[value="thorough"]');
  thorough.disabled = rollback;
  chatRollback = rollback;
  chatCapabilitiesKnown = true;
  displayReader(health?.semantic_configured_backend, health?.semantic_requested_model_id,
    health?.reasoning_endpoint, health?.reasoning_profile_digest);
  showSignInProblem(health?.semantic_provider_failure_code);
  const supported = health?.answer_detail_supported === true;
  const advertisedModes = Array.isArray(health?.answer_detail_modes)
    ? health.answer_detail_modes.filter(mode => knownAnswerDetailModes.includes(mode))
    : [];
  const presentations = new Map(
    (Array.isArray(health?.answer_detail_presentations)
      ? health.answer_detail_presentations
      : [])
      .filter(item => item && knownAnswerDetailModes.includes(item.mode))
      .map(item => [item.mode, item])
  );
  supportedAnswerDetailModes = new Set(supported ? advertisedModes : ["standard"]);
  if (!supportedAnswerDetailModes.size) supportedAnswerDetailModes.add("standard");
  answerDetailSupported = supported;
  const adaptive = supported && (
    supportedAnswerDetailModes.has("brief") || supportedAnswerDetailModes.has("expanded")
  );
  const capability = adaptive ? "adaptive" : "standard-only";
  const supportedModes = knownAnswerDetailModes
    .filter(mode => supportedAnswerDetailModes.has(mode))
    .join(" ");
  setAttributeIfChanged(answerDetailControls, "data-answer-detail-capability", capability);
  setAttributeIfChanged(answerDetailControls, "data-supported-answer-details", supportedModes);
  answerDetailSelect.querySelectorAll("option").forEach(option => {
    const disabled = !supportedAnswerDetailModes.has(option.value);
    if (option.disabled !== disabled) option.disabled = disabled;
    const presentation = presentations.get(option.value);
    if (presentation?.label && option.textContent !== presentation.label) {
      option.textContent = presentation.label;
    }
  });
  const expandedPresentation = presentations.get("expanded");
  setAttributeIfChanged(
    answerDetailControls,
    "data-expanded-long-form",
    expandedPresentation?.long_form_structured_analysis === true ? "true" : "false"
  );
  showSharedPreferences();
  let statusMessage;
  if (!adaptive) {
    statusMessage = "This application profile provides Standard answers only. Brief and Expanded are available with adaptive profiles.";
  } else {
    const unavailable = knownAnswerDetailModes
      .filter(mode => !supportedAnswerDetailModes.has(mode))
      .map(mode => answerDetailLabels[mode]);
    statusMessage = unavailable.length
      ? `This profile provides ${knownAnswerDetailModes.filter(mode => supportedAnswerDetailModes.has(mode)).map(mode => answerDetailLabels[mode]).join(" and ")} answers. ${unavailable.join(" and ")} ${unavailable.length === 1 ? "is" : "are"} unavailable.`
      : "";
  }
  setTextIfChanged(answerDetailStatus, statusMessage);
  setAttributeIfChanged(answerDetailControls, "aria-busy", "false");
  resolveAnswerDetailConfiguration();
}

export function refreshChatFromEvent(event) {
  if (event?.job_id && event.progress_stage) {
    mergeProgressEvents(event.job_id, [event]);
    updateEvidenceExplorer(event.job_id);
  }
  if (activeMessageId && event?.job_id === activeJobId) pollActiveMessage();
}
