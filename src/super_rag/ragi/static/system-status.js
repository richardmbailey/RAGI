export const retryStatus = {kind: "retry-status", label: "Check again"};
const openTopics = {kind: "open-topics", label: "Open Topics"};
export const showStatusControl = (label, target) => ({kind: "show-control", label, target});
const openLearnedRecovery = showStatusControl("Open search recovery", "#check-learned-provider");
const restartRagi = "Run ./run.sh again with the same library directory, then check again.";
export const savedSearchRunning = card => ["queued", "leased", "running"].includes(card.saved_search_preparation);
export const savedSearchNeedsRetry = card => ["completed", "retryable_failure", "terminal_failure"].includes(card.saved_search_preparation);
export const editingWorkspaceClosed = ({health, bodies, topics}) =>
  Boolean(health.editing_closed || bodies.editing_closed || topics.editing_closed);

export function systemStatusRows({health, figures, bodies, topics, contextInventoryJob}, {
  activeLifecycleProgress, pendingSavedSearches, learned, reasoningSettingsAvailable,
}) {
  const warnings = [];
  const activity = [];
  const details = [];
  if (health.error || health.api_ready === false) {
    warnings.push(["api", "API", `Unavailable. ${restartRagi}`, retryStatus]);
    return {warnings, activity, details};
  }

  const reasons = new Set(health.reasons);
  const startup = bodies.startup?.state;
  const uninitialized = startup === "empty_uninitialized" || reasons.has("empty_installation");
  const legacy = startup === "legacy_initialization_required" || reasons.has("fresh_initialization_required");
  const recovering = startup === "recovering" || reasons.has("incomplete_lifecycle_transaction");
  const blocked = startup === "recovery_required" || [
    "maintenance_state_unreadable", "maintenance_recovery_required", "active_body_authentication_failed",
    "active_pointer_roots_differ", "active_pointer_changed_during_integrity_check",
  ].some(reason => reasons.has(reason));
  const paused = topics.active_topic_paused ?? reasons.has("active_topic_paused");
  const editingClosed = editingWorkspaceClosed({health, bodies, topics});
  const editingAvailable = !uninitialized && !legacy && !recovering && !blocked;
  const integrityControl = (bodies.active_pointer && !editingClosed)
    || ["recovering", "recovery_required"].includes(startup) || bodies.startup?.degraded_reasons?.length
    ? showStatusControl("Review data integrity", "#check-knowledge-body-integrity") : retryStatus;

  details.push(["api", "API", "ready"]);
  if (health.release_id) details.push(["release", "Release", health.release_id]);
  if (health.application_runtime_profile_id) details.push(["application", "Runtime profile", health.application_runtime_profile_id]);
  if (health.database_ready === false) warnings.push(["database", "Library database", `Unavailable. ${restartRagi}`, retryStatus]);
  if (uninitialized || legacy) {
    activity.push(["setup", "Library setup", "Initialize a clean body before adding documents or asking questions.",
      bodies.error ? retryStatus : showStatusControl("Open setup", "#initialize-knowledge-body")]);
  } else if (blocked) {
    warnings.push(["storage", "Library recovery", `RAGI could not safely open the active library. Keep the current library files and check the Terminal recovery message. ${restartRagi}`, integrityControl]);
  } else if (recovering) {
    if (activeLifecycleProgress) {
      activity.push(["storage", "Editing workspace", "A change to the active topic is in progress."]);
    } else {
      warnings.push(["storage", "Library recovery", `A library change was interrupted. ${restartRagi}`, retryStatus]);
    }
  } else if (paused) {
    activity.push(["workspace", "Editing workspace", "Modifications are paused. Resume the active topic in Topics.", openTopics]);
  }

  const failedWorkers = new Set([...reasons].flatMap(reason => {
    const match = /^([a-z_]+)_worker_failed:/.exec(reason);
    return match ? [match[1]] : [];
  }));
  const workers = [
    ["ingestion", "ingestion worker", health.ingestion_worker_ready, paused || editingClosed],
    ["chat", "query worker", health.query_worker_ready, paused && !topics.project_selection_enabled],
  ];
  for (const [kind, label, ready, intentionallyPaused] of workers) {
    if (failedWorkers.delete(kind) || (editingAvailable && !intentionallyPaused && ready === false)) {
      warnings.push([kind, label, `Unavailable. ${restartRagi}`, retryStatus]);
    } else {
      const idle = kind === "ingestion" && editingClosed ? "available when a topic is open for editing" : "paused";
      details.push([kind, label, ready ? "ready" : intentionallyPaused ? idle : "waiting for library setup or recovery"]);
    }
  }
  const workerLabels = {
    paragraph_lexical_index: "Keyword search worker",
    dense_index: "Semantic search worker",
    internal_reference_projection: "Reference map worker",
    context_inventory: "Document reading worker",
    saved_topic_search_index: "Saved-topic search worker",
  };
  for (const kind of failedWorkers) {
    warnings.push([kind, workerLabels[kind] || "Background worker", `Stopped. ${restartRagi}`, retryStatus]);
  }

  if (!editingClosed && topics.cards?.length) {
    const cards = topics.cards;
    const entries = cards.reduce((total, card) => total + card.counts.document_count, 0);
    details.push(["saved-library", "Saved library",
      `${entries} document ${entries === 1 ? "entry" : "entries"} across ${cards.length} saved ${cards.length === 1 ? "topic" : "topics"}`]);
  }
  if (reasons.has("invalid_active_corpus")) {
    warnings.push(["corpus", "Document collection", "RAGI could not read the active documents. Check the library before adding documents or asking questions.", integrityControl]);
  } else if (editingAvailable && !editingClosed) {
    details.push(["corpus", "Editing workspace documents", health.corpus_ready ? "ready" : "empty"]);
  }
  if (reasons.has("invalid_active_wiki") || reasons.has("invalid_wiki_isolated_for_fresh_only")) {
    const wikiMessage = reasons.has("invalid_wiki_isolated_for_fresh_only")
      ? "RAGI kept the damaged Wiki for recovery and is using a fresh Wiki. Review the saved recovery location."
      : "RAGI could not read the active Wiki. Check the library to find out what needs recovery.";
    const retainedPathVisible = !editingClosed && bodies.active_pointer && bodies.startup?.retained_recovery_relative_paths?.length;
    warnings.push(["wiki", "Wiki", wikiMessage, retainedPathVisible
      ? showStatusControl("Show recovery location", "#topic-version-details > summary") : integrityControl]);
  } else if (editingAvailable && !editingClosed) {
    details.push(["wiki", "Editing workspace Wiki", health.wiki_ready && figures.wiki_entry_count !== 0 ? "ready" : "empty"]);
  }

  if (bodies.error) warnings.push(["topic-state", "topic state", "unavailable. The active topic status could not be read.", retryStatus]);
  if (topics.error) warnings.push(["topics", "Saved topics", "The list of saved topics could not be loaded.", retryStatus]);
  if (figures.error && !editingClosed) warnings.push(["figures", "Library summary", "The library counts could not be loaded.", retryStatus]);
  if (figures.attention_ingestion_count > 0 && !editingClosed) {
    const count = figures.attention_ingestion_count;
    warnings.push(["documents", "Document processing", `${count} ${count === 1 ? "file needs" : "files need"} recovery. Review the recorded reasons to retry processing or replace a PDF.`, {
      kind: "open-document-recovery", label: "Open document recovery",
    }]);
  }

  const savedTopics = topics.project_selection_enabled ? (topics.cards || []) : [];
  for (const card of savedTopics.filter(item => item.saved_search_missing)) {
    const id = `saved-search-${card.selected_version_id}`;
    if (savedSearchRunning(card) || pendingSavedSearches.has(card.selected_version_id)) {
      activity.push([id, card.title, "Preparing saved search…"]);
    } else {
      const retry = savedSearchNeedsRetry(card);
      const message = !retry ? "The saved search index needs preparation."
        : card.saved_search_preparation === "completed" ? "The saved search index is missing."
        : "The last attempt to prepare saved search failed.";
      warnings.push([id, card.title, message, {
        kind: "prepare-saved-search", label: retry ? "Retry saved search" : "Prepare saved search", card,
      }]);
    }
  }

  if (health.semantic_provider_ready === false || reasons.has("semantic_provider_unavailable")) {
    const problem = health.semantic_provider_failure_code;
    const message = problem === "compatible_key_required"
      ? "Enter the API key in Reasoning model, then check and apply the model."
      : problem === "codex_sign_in_required"
      ? "Codex is signed out. Run codex login in Terminal and recheck sign-in. Local browsing remains available."
      : problem === "codex_sign_in_unknown"
      ? "RAGI could not confirm your Codex sign-in. Check the account in Terminal and recheck sign-in."
      : reasoningSettingsAvailable
      ? "The configured model is unavailable. Check the selected model or choose another one."
      : "The configured model is unavailable. Check the model and provider in the Terminal window running RAGI.";
    warnings.push(["semantic", "Reasoning model", message,
      reasoningSettingsAvailable ? showStatusControl("Open model settings", "#reasoning-check") : retryStatus]);
  } else if (health.semantic_profile_id) {
    details.push(["semantic", "Reasoning model", health.semantic_effective_backend || health.semantic_configured_backend || "configured"]);
  }

  if (learned?.selected) {
    const editable = editingAvailable && !editingClosed && !paused;
    const lexical = learned.lexical_index;
    const lexicalFailed = lexical?.required && lexical.state === "failed";
    if (editable && lexicalFailed) {
      const retry = lexical.retryable_job;
      const message = retry ? "The keyword index needs another attempt."
        : "The keyword index could not be built. Check the Terminal window running RAGI for the build error.";
      warnings.push(["lexical", "Keyword search preparation", message, retry ? {
        kind: "retry-job", label: "Retry keyword search preparation", jobId: retry.job_id,
      } : retryStatus]);
    }
    const unavailableProviders = [learned.provider, learned.reranker_provider]
      .filter(provider => provider?.required && provider.state === "not_ready");
    const buildFailed = [learned.dense_index, learned.internal_references]
      .some(component => component?.required && component.state === "failed");
    const checkingProviders = [learned.provider, learned.reranker_provider]
      .some(provider => provider?.required && provider.state === "unchecked");
    if (unavailableProviders.length) {
      const messages = unavailableProviders.map(provider =>
        provider.recovery_message || "Check the configured local models and installation instructions.");
      warnings.push(["learned", "Local search models", [...new Set(messages)].join(" "), openLearnedRecovery]);
    } else if (checkingProviders) {
      activity.push(["learned", "Local search models", "The selected models have not been checked yet.", openLearnedRecovery]);
    } else if (editable && (buildFailed
      || (learned.overall_state === "not_ready" && !checkingProviders && !lexicalFailed))) {
      warnings.push(["learned", "Search preparation", "The active documents need search preparation. Open the recovery controls to see which index needs work.", openLearnedRecovery]);
    } else if (learned.overall_state === "indexing" && !paused && !editingClosed) {
      activity.push(["learned", "Search preparation", "RAGI is building the search indexes in the background."]);
    } else if (learned.overall_state === "ready") {
      details.push(["learned", "learned retrieval", "ready"]);
    }
  }

  const reading = health.hierarchical_document_reading;
  if (reading?.state === "not_ready" && reading.activation === "ordinary_guarded"
      && editingAvailable && !editingClosed && !paused && health.corpus_ready) {
    const jobState = contextInventoryJob?.state;
    if (["queued", "leased", "running"].includes(jobState) && !failedWorkers.has("context_inventory")) {
      activity.push(["reading", "Document reading", "RAGI is preparing extended document reading."]);
    } else if (jobState === "retryable_failure" && !failedWorkers.has("context_inventory")) {
      warnings.push(["reading", "Document reading", "Preparation stopped. RAGI can still use focused reading.", {
        kind: "retry-job", label: "Retry document reading preparation", jobId: contextInventoryJob.job_id,
      }]);
    } else if (jobState === "terminal_failure") {
      warnings.push(["reading", "Document reading", "Preparation stopped and needs investigation. Check the Terminal window running RAGI for the build error. Focused reading is still available.", retryStatus]);
    } else if (!jobState && learned?.overall_state === "indexing" && reading.inventory_state !== "deactivated"
        && reading.limitation_code !== "hierarchical_document_executor_not_connected") {
      details.push(["reading", "Document reading", "Waiting for document preparation"]);
    } else {
      warnings.push(["reading", "Document reading", `The document reading route is unavailable. RAGI can still use focused reading. ${restartRagi}`, retryStatus]);
    }
  } else if (reading) {
    const state = reading.activation !== "ordinary_guarded" ? "optional"
      : reading.state === "not_ready" ? "waiting for an active collection of documents" : reading.state;
    details.push(["reading", "Document reading", `${state} · ${reading.remote_disclosure_authorized ? "provider data allowed" : "local model only"}`]);
  }
  if (learned?.document_routing && !learned.document_routing_hardening) {
    details.push(["optional-routing", "Optional document routing", learned.document_routing.state.replaceAll("_", " ")]);
  }
  return {warnings, activity, details};
}
