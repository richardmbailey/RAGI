"""Static accessibility and offline-asset invariants for the RAGI shell."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from super_rag.runtime.progress import QuestionProgressStage

STATIC = Path("src/super_rag/ragi/static")


class _AuditParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.label_targets: set[str] = set()
        self.control_ids: set[str] = set()
        self.external_assets: list[str] = []
        self.tabs = 0
        self.panels = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("id"):
            self.ids.append(str(values["id"]))
        if tag == "label" and values.get("for"):
            self.label_targets.add(str(values["for"]))
        if tag in {"input", "textarea", "select"} and values.get("id"):
            self.control_ids.add(str(values["id"]))
        if values.get("role") == "tab":
            self.tabs += 1
        if values.get("role") == "tabpanel":
            self.panels += 1
        asset = values.get("src") if tag == "script" else values.get("href")
        if asset and (asset.startswith("http://") or asset.startswith("https://")):
            self.external_assets.append(asset)


def test_shell_has_unique_ids_labelled_controls_tabs_and_no_remote_assets() -> None:
    parser = _AuditParser()
    parser.feed((STATIC / "index.html").read_text(encoding="utf-8"))

    assert len(parser.ids) == len(set(parser.ids))
    assert parser.control_ids <= parser.label_targets | {
        "wiki-query",
        "wiki-node-select",
    }
    assert parser.tabs == parser.panels == 4
    assert parser.external_assets == []


def test_shell_uses_a_compact_header_and_accessible_system_status_drawer() -> None:
    markup = (STATIC / "index.html").read_text(encoding="utf-8")
    app_script = (STATIC / "app.js").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert "RAG-Wiki for a local, source-grounded document library" not in markup
    assert 'id="chat-title"' not in markup
    assert "Each question is grounded independently" not in markup
    assert "Questions, answers, and their immutable run evidence" not in markup
    assert ".retention-note" not in css
    assert 'id="chat-session-status" class="visually-hidden"' in markup
    assert 'id="status-panel-open"' in markup
    assert 'aria-controls="status-drawer"' in markup
    assert 'aria-expanded="false"' in markup
    assert '<dialog id="status-drawer"' in markup
    assert 'aria-labelledby="status-drawer-title"' in markup
    assert 'id="global-status"' in markup
    assert 'id="status-drawer-close"' in markup
    assert 'id="check-knowledge-body-integrity"' in markup
    assert 'id="knowledge-body-integrity-status"' in markup
    assert "Status &amp; Settings" in markup
    assert 'aria-label="Close status and settings"' in markup
    assert markup.index('id="system-status-title"') < markup.index('id="expert-controls-title"')
    assert "statusDrawer.showModal()" in app_script
    assert "statusDrawer.close()" in app_script
    assert 'statusPanelOpen.setAttribute("aria-expanded", "true")' in app_script
    assert 'statusPanelOpen.setAttribute("aria-expanded", "false")' in app_script
    status = (STATIC / "system-status.js").read_text(encoding="utf-8")
    assert '"Release", health.release_id' in status
    assert '"Runtime profile", health.application_runtime_profile_id' in status
    assert 'api("/api/v1/knowledge-bodies/integrity-check", {method: "POST"})' in app_script
    assert "active_pointer_root_scheme_reconciled" in app_script
    assert "document and Wiki content were unchanged" in app_script
    assert ".status-drawer::backdrop" in css
    assert '.status-panel-open[data-state="degraded"]' in css


def test_shell_keeps_the_shared_header_visible_while_page_content_scrolls() -> None:
    markup = (STATIC / "index.html").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert '<div id="app-header" class="app-header">' in markup
    assert markup.index('class="masthead"') < markup.index(
        'id="primary-navigation"'
    ) < markup.index('id="main-content"')
    assert "height: 100dvh" in css
    assert "overflow: hidden" in css
    assert ".app-header" in css
    assert "main { height: 100%; min-height: 0; overflow: hidden; }" in css
    assert ".view { height: 100%; max-width: 880px; overflow-y: auto;" in css
    assert "overflow-anchor: none" in css


def test_documents_queue_renders_accessible_measured_preparation_progress() -> None:
    app_script = (STATIC / "app.js").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert 'const readiness = readinessOverride || learnedReadiness' in app_script
    assert 'api("/api/v1/learned-retrieval")' not in app_script
    assert 'api("/api/v1/preparation")' in app_script
    assert 'class="queue-card preparation-card"' in app_script
    assert '<progress max="100" value="${progress.percent}"' in app_script
    assert '<progress aria-label="${escapeHtml(stage)}"></progress>' in app_script
    assert "preparationStageLabels" in app_script
    assert "progress.updated_at" in app_script
    assert 'publishing_corpus: "Writing corpus files"' in app_script
    assert 'finalizing_ingestion: "Finalizing document"' in app_script
    assert '"Waiting for document finalization"' in app_script
    assert '"Indexing starts after the document has been finalized."' in app_script
    assert "Math.abs(next.percent - lastQueueAnnouncement.percent) >= 5" in app_script
    assert (
        'id="queue-progress-status" class="visually-hidden" role="status" '
        'aria-live="polite"'
    ) in (STATIC / "index.html").read_text(encoding="utf-8")
    assert ".queue-card progress" in css


def test_empty_chat_starts_at_the_composer_and_primary_actions_are_pills() -> None:
    markup = (STATIC / "index.html").read_text(encoding="utf-8")
    app_script = (STATIC / "app.js").read_text(encoding="utf-8")
    script = (STATIC / "chat.js").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert "Ask the first independently grounded question in this session." not in script
    assert 'id="status-panel-open" class="status-panel-open pill-button"' in markup
    assert 'id="new-chat-session" type="button" class="secondary-button pill-button chat-nav-action"' in markup
    assert 'aria-label="New session">New <span class="new-session-label">session</span>' in markup
    assert '<button type="submit" class="pill-button">Ask RAGI</button>' in markup
    assert '<label for="question" class="visually-hidden">Question</label>' in markup
    assert 'id="primary-navigation" class="primary-navigation" data-active-view="documents"' in markup
    assert markup.index('id="new-chat-session"') < markup.index('id="main-content"')
    assert "chat-toolbar" not in markup
    assert "primaryNavigation.dataset.activeView = button.dataset.view" in app_script
    assert ".pill-button { border-radius: 999px; }" in css
    assert '.primary-navigation[data-active-view="chat"] .chat-nav-action:not([hidden])' in css
    assert ".chat-history:empty { margin-bottom: 0; }" in css


def test_topics_page_uses_accessible_cards_and_the_existing_lifecycle() -> None:
    markup = (STATIC / "index.html").read_text(encoding="utf-8")
    app_script = (STATIC / "app.js").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert 'id="topics-tab"' in markup
    assert 'aria-controls="topics"' in markup
    assert 'id="topics" class="view" role="tabpanel"' in markup
    assert 'id="topic-library-grid" class="topic-library-grid" aria-busy="true"' in markup
    assert 'id="topic-switch-dialog"' in markup
    assert 'name="topic-dirty-decision" value="save_current"' in markup
    assert 'name="topic-dirty-decision" value="discard_current"' in markup
    assert 'name="topic-dirty-decision" value="cancel"' in markup
    assert 'api("/api/v1/topics")' in app_script
    assert '"/api/v1/knowledge-bodies/save"' in app_script
    assert '"/api/v1/knowledge-bodies/load"' in app_script
    assert '"/api/v1/knowledge-bodies/new"' in app_script
    assert 'api("/api/v1/knowledge-bodies/transactions")' in app_script
    assert 'data-topic-operation-progress' in app_script
    assert "renderTopicLifecycleProgress" in app_script
    assert "completedFiles.toLocaleString()" in app_script
    assert "clearPredecessorChatSelection();" in app_script
    assert 'window.location.reload();' in app_script
    assert ".topic-library-grid" in css
    assert ".topic-card.is-active" in css
    assert ".topic-preview-fallback" in css
    assert ".topic-operation-progress" in css
    assert ".decision-dialog" in css


def test_chat_hides_next_question_controls_and_keeps_completed_progress_interactive() -> None:
    markup = (STATIC / "index.html").read_text(encoding="utf-8")
    script = (STATIC / "chat.js").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert 'id="active-chat-controls"' in markup
    assert 'id="active-chat-message"' in markup
    assert "The answer will appear above when it is ready." not in markup
    assert "The answer will appear above when it is ready." not in script
    assert markup.count('id="cancel-chat-job"') == 1
    assert markup.index('id="cancel-chat-job"') < markup.index('id="chat-form"')
    assert "form.hidden = busy" in script
    assert "activeChatControls.hidden = !busy" in script
    assert "newSessionButton.hidden = busy" in script
    assert "newSessionButton.disabled = chatNavigationBusy()" in script
    assert 'const pendingBusy = Boolean(pending && pending.status !== "failed")' in script
    navigation_guard = script.split("function chatNavigationBusy()", 1)[1].split("\n}", 1)[0]
    assert "|| earlierLoading || pending" in navigation_guard
    assert ".active-chat-controls[hidden] { display: none; }" in css
    assert "replaceEvidenceExplorerBody(current, replacement)" in script
    assert "currentBody.replaceWith(replacementBody)" in script
    assert "element.scrollTop = scrollTop" in script


def test_focus_and_text_colours_meet_relevant_contrast_floors() -> None:
    assert _contrast("#ffffff", "#0071e3") >= 4.5
    assert _contrast("#6e6e73", "#ffffff") >= 4.5
    assert _contrast("#0071e3", "#ffffff") >= 3.0
    css = (STATIC / "styles.css").read_text(encoding="utf-8")
    assert 'font-family: "SF Pro Text", -apple-system' in css
    assert "--surface-secondary: #f5f5f7" in css
    assert "background: linear-gradient" not in css
    assert "prefers-reduced-motion: reduce" in css
    assert ".skip-link:focus" in css
    assert "#wiki-graph { position: relative;" in css
    assert ".drawer { overflow-wrap: anywhere;" in css


def test_shell_polish_keeps_controls_clear_and_errors_human_readable() -> None:
    markup = (STATIC / "index.html").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")
    security_script = (STATIC / "security.js").read_text(encoding="utf-8")
    app_script = (STATIC / "app.js").read_text(encoding="utf-8")
    chat_script = (STATIC / "chat.js").read_text(encoding="utf-8")
    wiki_script = (STATIC / "wiki.js").read_text(encoding="utf-8")

    assert 'placeholder="Ask a question about your documents…"' in markup
    assert 'placeholder="Search Wiki entries"' in markup
    assert 'aria-label="New session">New <span class="new-session-label">session</span>' in markup
    assert 'input[type="file"]::file-selector-button' in css
    assert "button:disabled { cursor: not-allowed;" in css
    assert ':is(#wiki-view-switch, #wiki-scope-switch) button[aria-pressed="true"]' in css
    assert "html { height: 100%; overflow: hidden;" in css
    assert "@media (max-width: 420px)" in css
    assert ".new-session-label { display: none; }" in css
    assert "export function userFacingErrorMessage(message)" in security_script
    assert "Set up a clean body in Status & Settings" in security_script
    assert re.search(r'from "/static/security\.js\?v=\d+(?:\.\d+)*"', app_script)
    assert "userFacingErrorMessage(error.message)" in app_script
    assert "userFacingErrorMessage(error.message)" in chat_script
    assert "userFacingErrorMessage(error.message)" in wiki_script


def test_chat_trace_exposes_complete_question_performance_telemetry() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")
    expected_labels = {
        "Integrated profile",
        "Integrated profile digest",
        "Component profiles",
        "Reader variant",
        "Efficiency profile",
        "Total query time",
        "Queue time",
        "First evidence",
        "First token",
        "Stage latency semantics",
        "Stage breakdown",
        "Fresh retrieval calls",
        "Retrieval planner calls",
        "Model calls",
        "Model-call breakdown",
        "Semantic model attempts",
        "Failed semantic attempts",
        "Semantic failure codes",
        "Context characters",
        "Adaptive context path",
        "Scope readers",
        "Scope parallel width",
        "Scope elapsed",
        "Scope provider work",
        "Scope overlap",
        "Scope maximum active",
        "Scope contention limited",
        "Scope branch status",
        "Scope budget lease",
        "Scope join",
        "Input tokens",
        "Output tokens",
        "Peak RSS",
        "Index cache",
        "Index build",
        "Dense index",
    }
    for label in expected_labels:
        assert label in script
    assert "Not measured" in script
    assert 'telemetryList(performance.semantic_failure_codes, String, "None")' in script


def test_chat_prefers_the_server_declared_production_profile_for_default_toggles() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")
    assert "defaultEvidenceProfileId = payload.default_profile_id" in script
    assert "profile.profile_id === defaultEvidenceProfileId" in script


def test_chat_has_a_truthful_animated_evidence_explorer_and_live_feed() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert "Evidence Explorer" in script
    assert "How RAGI built this answer" in script
    assert 'aria-live="polite"' in script
    assert "progress_stage" in script
    for stage in (
        "understanding_question",
        "checking_exact_answer",
        "discovering_structure",
        "planning_requirements",
        "searching_requirements",
        "checking_coverage",
        "corrective_retrieval",
        "verifying_quality",
        "providing_response",
    ):
        assert stage in script
    assert "Check exact answer" in script
    assert "Reuse prior evidence" in script
    assert script.index('{id: "understanding_question"') < script.index(
        '{id: "checking_exact_answer"'
    ) < script.index('{id: "planning_requirements"')
    assert "Early exact-answer decision" in script
    assert "/events" in script
    assert "evidence-firefly" in script
    assert "evidence-edge is-${targetStatus}" in script
    assert "prefers-reduced-motion: reduce" in css
    assert "evidence-firefly" in css
    assert "evidence-edge.is-active" in css
    assert "RAGI is working" in script
    assert "Working locally" not in script
    assert 'state === "cancelled"' in script
    assert "This question was cancelled before processing completed." in script
    assert "fullCorpusStatus = !message.candidate_lanes_ran.length" in script
    assert "Related answers checked" in script
    assert "Related-answer sources retained" in script
    assert "Related-answer source bindings rejected" in script
    assert "Answer-memory lane policy" in script
    assert "Evidence fusion policy" in script


def test_evidence_explorer_shows_working_understanding_beside_unchanged_activity() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert "workingContextHtml(message, events)" in script
    assert "Working understanding" in script
    assert "Researching for this answer" in script
    assert "Evidence searches" in script
    assert "context.retrieval_components" in script
    assert "planningSettled" in script
    assert "A reviewed answer scope is not available to display for this run." in script
    assert "terminalStates.has(message.job.state)" in script
    assert 'class="evidence-working-context"' in script
    assert 'class="evidence-details-grid"' in script
    assert 'aria-live="polite" aria-label="Live RAGI activity"' in script
    assert "RAGI is exploring" in script
    assert (
        ".evidence-details-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);"
        in css
    )
    assert ".evidence-working-context {" in css
    assert ".evidence-working-context { min-width: 0; overflow-wrap: anywhere;" in css
    assert ".research-components" in css
    assert "@media (max-width: 1000px)" in css


def test_every_typed_question_progress_stage_is_wired_to_the_explorer() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")

    for stage in QuestionProgressStage:
        assert f'"{stage.value}"' in script

    assert (
        '{id: "assembling_evidence_pack", label: "Assemble context", x: 500, y: 175, '
        'additionalStages: ["consolidating_findings", "interpreting_figure"]}'
        in script
    )
    assert (
        '{id: "checking_evidence", label: "Match and assess evidence", x: 700, y: 175, '
        'labelY: -18, additionalStages: ["assessing_relevance"]}'
        in script
    )


def test_terminal_chat_keeps_sources_and_technical_trace_in_independent_disclosures() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")

    assert 'data-disclosure="sources"' in script
    assert 'data-disclosure="technical"' in script


def test_terminal_chat_exposes_content_safe_wiki_contribution_diagnostics() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")

    assert "Wiki candidates assessed" in script
    assert "Earlier questions matched" in script
    assert "Final evidence by route" in script
    assert "Detailed Wiki attribution" in script
    assert "Technical details" in script
    assert "sourceGroupHtml" in script
    assert "captureDisclosureState" in script
    assert "Answer-memory provenance records" in script
    assert "Answer compatibility" in script
    assert "Routing safety" in script
    assert "Checkpoint recovery" in script
    assert "checkpointRecovery.failure_category" in script
    assert "checkpointRecovery.failing_stage" in script


def test_answer_tables_use_a_bounded_escaped_renderer_and_responsive_container() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")
    answer_markup = (STATIC / "answer-markup.js").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert 'import { answerMarkupHtml } from "/static/answer-markup.js"' in script
    assert "function answerTableHtml" in answer_markup
    assert "escapeAnswerMarkup(cell.trim())" in answer_markup
    assert 'class="answer-table-wrap"' in answer_markup
    assert '<table class="answer-table">' in answer_markup
    assert "answerMarkupHtml(message.answer_text)" in script
    assert "function answerPresentationHtml(message)" in script
    assert 'class="reference-marker"' in script
    assert 'class="answer-references"' in script
    assert 'class="reference-evidence-note"' in script
    assert "Evidence limitations</strong>" not in script
    assert "One cross-reference in the document could not be checked." in script
    assert "presentation.references.map" in script
    assert 'summary id="references-${anchorToken}">References</summary>' in script
    assert "reference-source-details" not in script
    assert ".answer-table-wrap" in css
    assert ".answer-table" in css
    assert ".answer-section-heading" in css
    assert ".reference-evidence-note" in css
    assert "font-size: .8125rem" in css
    assert ".reference-source-details" not in css


def test_chat_uses_the_evidence_explorer_without_redundant_answer_status_labels() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")

    assert "RAGI is checking the verified wiki and document corpus." not in script
    assert "Verified answer" not in script
    assert 'data-outcome="${escapeHtml(state)}"' not in script
    assert 'const badge = article.querySelector(".outcome-badge");' not in script


def test_structural_recovery_is_visible_without_exposing_source_text() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")

    assert "structuralRecoveryHtml(message.structural_recovery)" in script
    assert "Structural passages admitted" in script
    assert "Repeated recovery requests ignored" in script
    assert "record.anchor_evidence_ids" in script
    assert "record.source_text" not in script


def test_all_mutable_static_assets_use_one_revalidation_policy() -> None:
    source = Path("src/super_rag/ragi/api.py").read_text(encoding="utf-8")

    assert 'request.url.path.startswith("/static/")' in source
    assert 'response.headers["Cache-Control"] = "no-cache"' in source


def test_operational_refresh_coalesces_without_recursive_promise_churn() -> None:
    script = (STATIC / "app.js").read_text(encoding="utf-8")

    assert "function scheduleOperationalRefresh()" in script
    assert "return scheduleOperationalRefresh()" not in script
    assert "operationalRefresh = (async () =>" in script
    assert "if (operationalRefreshRequested)" in script
    assert 'const TERMINAL_JOB_STATES = new Set(["completed", "retryable_failure", "terminal_failure"])' in script
    assert "&& TERMINAL_JOB_STATES.has(jobEvent.state)" in script
    assert "setInterval(() => scheduleOperationalRefresh()" not in script
    assert "function scheduleQueueRefresh(options = {})" in script
    assert "queueRefresh = refreshQueue(options).finally(() =>" in script
    # Normally only the queue changes. A selected saved Topic needs a status
    # refresh while its search index is being prepared, even if no event arrives.
    (poll,) = re.findall(r"^setInterval\(\(\) => \{(.*?)^\}, 5000\);", script, re.M | re.S)
    assert "const preparingSelection = topicLibrary?.full_text_chat && topicLibrary.cards.some(" in poll
    assert "selectedTopicProjects.has(card.body_id) && card.saved_search_missing && savedSearchRunning(card)" in poll
    assert "const refreshStatus = preparingSelection ? scheduleOperationalRefresh : scheduleQueueRefresh;" in poll
    assert "refreshStatus().catch(() => {});" in poll
    assert "scheduleOperationalRefresh(" not in poll
    assert "scheduleQueueRefresh(" not in poll
    assert "setInterval(() => refreshQueue()" not in script


def test_chat_ignores_replayed_events_from_unrelated_jobs() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")

    assert "event?.job_id === activeJobId" in script
    assert 'api("/api/v1/events?after=2147483647&limit=1")' in (STATIC / "app.js").read_text(
        encoding="utf-8"
    )
    assert "new EventSource(`/api/v1/events?after=${encodeURIComponent(after)}`)" in (
        STATIC / "app.js"
    ).read_text(encoding="utf-8")


def test_chat_persists_and_reconciles_one_optimistic_submission() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")

    assert "ragi.pendingChatAttempt.v1" in script
    assert "sessionStorage" in script
    assert "renderPendingAttempt" in script
    assert "resumePendingAttempt" in script
    assert "Idempotency-Key" in script
    assert 'aria-live="polite"' in script
    assert 'data-pending-action="retry"' in script
    assert 'data-pending-action="discard"' in script


def test_retryable_semantic_failures_offer_an_explicit_new_grounded_run() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")

    assert 'new Set(["timeout", "provider_unavailable"])' in script
    assert 'data-chat-action="retry-question"' in script
    assert "retryTerminalQuestion" in script
    assert "starts a new independently grounded run" in script


def test_chat_serializes_session_creation_and_ignores_stale_session_loads() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")

    assert "let sessionTransitionPromise = null" in script
    assert "let sessionOperationGeneration = 0" in script
    assert "if (sessionTransitionPromise) await sessionTransitionPromise" in script
    assert "generation === sessionOperationGeneration" in script
    assert "sessionId === requestedSessionId" in script
    assert "createSession({forceNew: true})" in script


def test_chat_derives_stopping_from_the_durable_cancellation_event() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")

    assert 'event.event_type === "cancellation_requested"' in script
    assert 'state === "cancellation_requested"' in script
    assert "RAGI is stopping this question safely." in script
    assert "updateMessagePresentation" in script


def test_wiki_has_progressive_graph_freshness_and_stale_request_guards() -> None:
    markup = (STATIC / "index.html").read_text(encoding="utf-8")
    script = (STATIC / "wiki.js").read_text(encoding="utf-8")
    layout_script = (STATIC / "wiki-graph-layout.js").read_text(encoding="utf-8")

    assert 'id="wiki-view-switch"' in markup
    assert 'value="claim" checked>' in markup
    assert 'value="source_leaf" checked>' in markup
    assert "Needs revalidation" in script
    assert "Current sources" in script
    assert "Source check unavailable" in script
    assert "wikiLoadGeneration" in script
    assert "drawerLoadGeneration" in script
    assert 'setAttribute("aria-busy", "true")' in script
    assert "focusEntryNeighborhood" in script
    assert "overviewPositions(graph.nodes(), layoutMode)" in script
    assert 'mode === "clouds" ? overviewCloudPositions(nodes) : overviewRingPositions(nodes)' in layout_script
    assert "positions = focusedRingPositions(focusedEntryId)" in script
    assert 'let overviewLayoutMode = "rings"' in script
    assert 'name: "preset"' in script
    assert 'graphElement.dataset.layoutMode = layoutMode' in script
    assert 'let focusedNodeId = null' in script
    assert 'let overviewLabelZoom = null' in script
    assert 'let loadedWikiQuery = null' in script
    assert 'if (loadedWikiQuery === query && generationId)' in script
    assert 'function focusNodeNeighborhood(nodeId)' in script
    assert 'function openNodeSummary(node, trigger = null)' in script
    assert '<h2 id="drawer-title">${escapeHtml(nodeType)}</h2>' in script
    assert 'function showNodeLabel(node)' in script
    assert 'const scale = Math.min(1, overviewLabelZoom / graph.zoom())' in script
    assert 'node.style("font-size", 30 * scale)' in script
    assert 'node.style("text-max-width", 450 * scale)' in script
    assert 'if (!focusedEntryId && !focusedNodeId) overviewLabelZoom = graph.zoom()' in script
    assert 'graph.nodes(".is-focused").forEach(showNodeLabel);' in script
    assert 'nodeSelect.value = nodeId' in script
    assert 'if (event.target.data("nodeType") !== "revision") {' in script
    assert 'focusNodeNeighborhood(event.target.id());' in script
    assert 'openNodeSummary(event.target, graphElement);' in script
    assert 'connections.addClass("is-focused-connection")' in script
    assert '.addClass("is-connected")' in script
    assert 'selector: "edge.is-focused-connection"' in layout_script
    assert 'selector: "node.is-connected"' in layout_script
    assert 'value="${escapeHtml(node.node_id)}"' in script
    assert (
        'nodeSelect.addEventListener("change", () => {\n'
        '    if (nodeSelect.value) focusNodeNeighborhood(nodeSelect.value);\n'
        '  });' in script
    )
    assert 'animationDuration: shouldAnimate ? 650 : 0' in script
    assert 'window.matchMedia("(prefers-reduced-motion: reduce)")' in script
    assert 'if (event.target === graph && (focusedEntryId || focusedNodeId))' in script
    assert 'name: "breadthfirst"' not in script


def test_wiki_nodes_use_stable_type_palette_shades_and_circle_shapes() -> None:
    script = (STATIC / "wiki.js").read_text(encoding="utf-8")
    layout_script = (STATIC / "wiki-graph-layout.js").read_text(encoding="utf-8")

    assert re.search(r'from "/static/wiki-graph-layout\.js\?v=\d+(?:\.\d+)*"', script)
    assert "style: graphStyles()" in script
    assert 'const nodeTypePalettes = Object.freeze({' in layout_script
    assert 'entry: ["#0071e3", "#2997ff", "#64a8ff", "#a8d1ff"]' in layout_script
    assert 'revision: ["#5e5ce6", "#7d7aff", "#9b99ff", "#c0bfff"]' in layout_script
    assert 'claim: ["#b25000", "#e56600", "#ff9500", "#ffcc66"]' in layout_script
    assert 'source_leaf: ["#b80f3d", "#d92d5b", "#ff375f", "#ff8aa3"]' in layout_script
    assert '"background-color": "data(nodeColor)"' in layout_script
    assert '"shape": "ellipse"' in layout_script
    assert '{selector: "node", style: {"label": "", "font-size": 10,' in layout_script
    assert (
        '{selector: ":selected", style: {"border-width": 4, '
        '"border-color": "#0071e3"}}' in layout_script
    )
    assert (
        '{selector: "node.is-focused", style: {"label": "data(label)", '
        '"font-size": 30, "text-max-width": 450, "z-index": 9999,' in layout_script
    )
    assert ':selected, node.is-focused' not in layout_script
    assert "hideNodeLabel(event.target);" in script
    assert "stableNodeShade(node.node_type, node.node_id)" in script
    assert "function questionNodeLabel(node)" in script
    assert "questionNodeLabel(node)" in script
    assert "Revision planning" not in script
    assert "Math.random" not in script + layout_script
    assert '"shape": "diamond"' not in layout_script
    assert '"shape": "rectangle"' not in layout_script


def test_wiki_uses_compact_graph_controls_and_keeps_deletion_in_settings() -> None:
    markup = (STATIC / "index.html").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert 'id="wiki-title"' not in markup
    assert "The wiki grows only from answers that pass" not in markup
    assert "Overview mode starts with entries and revisions" not in markup
    assert "active wiki ${entries.items.length" not in (
        STATIC / "wiki.js"
    ).read_text(encoding="utf-8")
    assert markup.index('id="status-drawer"') < markup.index('id="delete-wiki"')
    assert '<section id="wiki-settings" class="status-drawer-section"' in markup
    assert '<div class="wiki-graph-layout">' in markup
    assert markup.index('id="wiki-view-switch"') < markup.index('id="wiki-graph-view"')
    assert markup.index('id="wiki-graph-view"') < markup.index('id="wiki-list-view"')
    assert markup.index('id="wiki-list-view"') < markup.index('id="wiki-search"')
    assert '<div class="wiki-graph-footer">' in markup
    assert '<div class="wiki-node-selector">' in markup
    assert '<label for="wiki-node-select">Node list</label>' in markup
    assert "Keyboard graph node selection" not in markup
    assert markup.index('id="wiki-node-select"') < markup.index('id="wiki-fit"')
    assert markup.index('id="wiki-fit"') < markup.index('id="wiki-search"')
    assert '<button id="wiki-fit" type="button" class="pill-button wiki-fit-button">Fit graph</button>' in markup
    assert markup.index('id="wiki-graph"') < markup.index('class="wiki-filters"')
    assert 'value="entry"' not in markup
    assert '<input type="checkbox" value="revision" checked> Questions' in markup
    assert '> Revisions</label>' not in markup
    assert '<legend class="visually-hidden">Visible node types</legend>' in markup
    assert '<legend>Layout</legend>' in markup
    assert 'name="wiki-overview-layout" value="rings" checked' in markup
    assert 'name="wiki-overview-layout" value="clouds"' in markup
    assert 'name="wiki-overview-layout" value="semantic"' in markup
    script = (STATIC / "wiki.js").read_text(encoding="utf-8")
    layout_script = (STATIC / "wiki-graph-layout.js").read_text(encoding="utf-8")
    assert 'if (mode === "semantic") return semanticConstellationPositions(nodes)' in layout_script
    assert 'overviewLayoutMode === "semantic"' in script
    assert "semanticPosition: node.semantic_position" in script
    assert ".wiki-graph-layout { display: grid;" in css
    assert ".wiki-graph-options { display: flex; flex-direction: column;" in css
    assert ".wiki-filters { display: flex; flex-direction: column;" in css
    assert ".wiki-filters legend" not in css
    assert ":is(#wiki-view-switch, #wiki-scope-switch) button { padding: 5px 14px;" in css
    assert ':is(#wiki-view-switch, #wiki-scope-switch) button:hover:not([aria-pressed="true"])' in css
    assert "#wiki { max-width: none; padding-top: 12px; }" in css
    assert "#wiki-graph { position: relative; min-width: 0; height: 640px;" in css
    assert ".wiki-controls { display: flex; flex-wrap: wrap; align-items: end; gap: 8px; margin: 18px 0 0;" in css
    assert ".wiki-graph-footer { display: grid; grid-template-columns: minmax(0, 1fr) auto;" in css
    assert ".wiki-fit-button { justify-self: end; padding-block: 1px; }" in css


def test_health_and_expert_profiles_are_presented_from_server_truth() -> None:
    markup = (STATIC / "index.html").read_text(encoding="utf-8")
    app_script = (STATIC / "app.js").read_text(encoding="utf-8")
    chat_script = (STATIC / "chat.js").read_text(encoding="utf-8")

    assert "Expert evaluation controls" in markup
    assert markup.index('id="evidence-lane-controls"') > markup.index('id="status-drawer"')
    assert markup.index('id="evidence-lane-controls"') > markup.index('id="global-status"')
    assert markup.index('id="evidence-lane-controls"') > markup.index("</form>")
    assert 'id="restore-evidence-profile"' in markup
    assert "Loading the recommended evidence settings…" in markup
    assert "all evidence components enabled" not in markup
    status_script = (STATIC / "system-status.js").read_text(encoding="utf-8")
    assert "ingestion worker" in status_script
    assert "query worker" in status_script
    assert "health.semantic_provider_ready" in status_script
    assert "match.profile_id === defaultEvidenceProfileId" in chat_script
    assert "match.exact_memory_shortcut_enabled" in chat_script
    assert "match.answer_memory_mutation" in chat_script
    assert 'profileControls.setAttribute("aria-disabled", busy ? "true" : "false")' in chat_script
    assert "ragi:evidence-profile-attention" in app_script


def test_answer_detail_control_and_expansion_are_accessible_first_class_actions() -> None:
    markup = (STATIC / "index.html").read_text(encoding="utf-8")
    chat_script = (STATIC / "chat.js").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert (
        '<div id="answer-detail-controls" class="answer-detail-controls" '
        'aria-describedby="answer-detail-status"' in markup
    )
    assert '<div id="question-composer" class="question-composer">' in markup
    assert '<div class="question-composer-footer">' in markup
    assert '<label for="answer-detail" class="visually-hidden">Answer detail</label>' in markup
    assert (
        '<select id="answer-detail" name="answer-detail" '
        'aria-describedby="answer-detail-status" disabled>' in markup
    )
    assert '<option value="brief" disabled>Brief — Smallest complete direct answer</option>' in markup
    assert '<option value="standard" selected>Standard — Proportionate explanation</option>' in markup
    assert '<option value="expanded" disabled>Expanded — Fuller supported explanation</option>' in markup
    assert 'id="answer-detail-status" class="guidance answer-detail-status"' in markup
    assert (
        "Choose Brief, Standard, or Expanded. This changes response depth, not factual or "
        "citation checks."
    ) not in chat_script
    assert '"data-answer-detail-capability", capability' in chat_script
    assert "health?.answer_detail_presentations" in chat_script
    assert "option.textContent = presentation.label" in chat_script
    assert '"data-expanded-long-form"' in chat_script
    assert "option.disabled = disabled" in chat_script
    assert 'answerDetailSelect.addEventListener("change"' in chat_script
    assert "await waitForAnswerDetailConfiguration()" in chat_script
    assert "Answer detail options could not be confirmed" in chat_script
    assert "setTextIfChanged(answerDetailStatus, statusMessage)" in chat_script
    assert ".answer-detail-controls select" in css
    assert ".question-composer {" in css
    assert ".question-composer textarea {" in css
    assert ".question-composer-footer { display: flex;" in css
    assert ".question-composer:focus-within" not in css
    assert ".question-composer textarea:focus-visible { outline: none; }" in css
    assert ".answer-detail-status:empty { display: none; }" in css
    assert ".expand-answer { align-items: center; }" in css
    assert ".expand-answer button { padding: 0 10px; white-space: nowrap; }" in css
    assert "max-width: 360px" in css
    assert 'data-chat-action="expand-answer"' in chat_script
    assert "expand_from_message_id" in chat_script
    assert "ragi.answerDetail.v1" in chat_script


def test_evidence_explorer_has_roomy_desktop_and_stacked_mobile_layout() -> None:
    css = (STATIC / "styles.css").read_text(encoding="utf-8")
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    script = (STATIC / "chat.js").read_text(encoding="utf-8")
    app_script = (STATIC / "app.js").read_text(encoding="utf-8")

    assert re.search(r'<link rel="stylesheet" href="/static/styles\.css\?v=\d+(?:\.\d+)*"', html)
    assert re.search(r'<script type="module" src="/static/app\.js\?v=\d+(?:\.\d+)*"', html)
    assert re.search(r'from "/static/wiki\.js\?v=\d+(?:\.\d+)*"', app_script)
    assert re.search(r'from "/static/chat\.js\?v=\d+(?:\.\d+)*"', app_script)
    assert "const preparationProgressMarkup = progress =>" in app_script
    assert 'class="document-preparation-progress"' in app_script
    assert ".queue-card progress {" in css
    assert "#chat { max-width: none; }" in css
    assert ".evidence-explorer-body { display: grid; grid-template-columns: minmax(0, 1fr);" in css
    assert ".evidence-network svg { display: block; width: min(100%, 920px);" in css
    assert ".progress-feed { height: clamp(320px, 30vw, 390px);" in css
    assert "@media (max-width: 1000px)" in css
    assert ".evidence-network { display: grid; min-width: 0; place-items: start center; }" in css
    assert '<circle r="10.5"></circle>' in script
    assert "progressLabelHtml(node)" in script
    assert '<svg viewBox="0 0 760 360"' in script
    for label in (
            "Bind question",
            "Check exact answer",
            "Plan answer",
        "Find sections",
        "Review answer scope",
            "Reuse prior evidence",
        "Explore knowledge graph",
        "Search corpus",
        "Search requirements",
        "Fuse and admit sources",
        "Match and assess evidence",
        "Check coverage",
        "Fill evidence gaps",
        "Assemble context",
        "Extract claims",
        "Draft answer",
        "Verify factual support",
        "Review usefulness",
        "Revise answer",
        "Release checks",
        "Update memory",
        "Provide response",
    ):
        assert f'label: "{label}"' in script
    assert '{id: "revising_answer", label: "Revise answer", x: 150, y: 110' in script
    assert '{id: "checking_usefulness", label: "Review usefulness", x: 100, y: 175' in script
    assert (
        '{id: "checking_factual_support", label: "Verify factual support", x: 200, y: 175' in script
    )
    assert '{id: "release_checks", label: "Release checks", x: 100, y: 295' in script
    assert '{id: "publishing_memory", label: "Update memory", x: 300, y: 295' in script
    assert '{id: "providing_response", label: "Provide response", x: 500, y: 295' in script
    assert '{id: "corrective_retrieval", label: "Fill evidence gaps", x: 700, y: 245}' in script
    assert 'kind === "conditional"' in script
    assert "Normal route" not in script
    assert "Conditional return" not in script
    assert 'data-progress-node="${escapeHtml(node.id)}"' in script
    assert 'status === "active"' in script
    assert 'class="evidence-firefly"' in script
    assert "|| progressNodes[0]" not in script
    assert "activeIds.map" not in script


def test_evidence_explorer_separates_recovery_edge_and_wraps_coverage_label() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert (
        '{id: "checking_coverage", label: "Check coverage", '
        'labelLines: ["Check", "coverage"]' in script
    )
    assert "node.labelLines ?? wrapProgressLabel(node.label)" in script
    assert '["corrective_retrieval", "validating_sources", "conditional", "right-bypass"]' in script
    assert 'route === "right-bypass"' in script
    assert "const edgeId = escapeHtml(`${source.id}:${target.id}`)" in script
    assert 'data-progress-edge="${edgeId}"' in script
    assert '<path class="${edgeClass}"' in script
    assert ".evidence-edge { fill: none;" in css


def test_evidence_explorer_wraps_each_multiword_label_in_the_first_row() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")

    expected_labels = (
        ("understanding_question", "Bind question", '["Bind", "question"]'),
        ("checking_exact_answer", "Check exact answer", '["Check exact", "answer"]'),
        ("planning_requirements", "Plan answer", '["Plan", "answer"]'),
        ("discovering_structure", "Find sections", '["Find", "sections"]'),
        (
            "reviewing_answer_contract",
            "Review answer scope",
            '["Review", "answer scope"]',
        ),
    )
    for node_id, label, label_lines in expected_labels:
        assert (
            f'{{id: "{node_id}", label: "{label}", labelLines: {label_lines}' in script
        )
    assert (
        'label: "Find sections", labelLines: ["Find", "sections"], labelX: -4'
        in script
    )
    assert (
        'label: "Review answer scope", labelLines: ["Review", "answer scope"], '
        "labelX: 4" in script
    )


def test_learned_retrieval_controls_explain_separate_readiness_and_rollback() -> None:
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    app_script = (STATIC / "app.js").read_text(encoding="utf-8")
    chat_script = (STATIC / "chat.js").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert 'id="learned-retrieval-panel"' in html
    assert 'aria-labelledby="learned-retrieval-title"' in html
    assert 'id="learned-retrieval-status"' in html
    assert 'aria-live="polite" aria-busy="false"' in html
    assert html.index('id="summary"') < html.index('id="status-drawer"')
    assert html.index('id="status-drawer"') < html.index('id="learned-retrieval-panel"')
    assert 'id="status-summary"' in html
    assert 'class="learned-readiness-list"' in html
    assert 'id="check-learned-provider"' in html
    assert 'id="check-ollama-compatibility"' in html
    assert 'id="accept-ollama-compatibility"' in html
    assert 'id="ollama-compatibility-identities"' in html
    for identity in ("Configured", "Installed", "Accepted", "Candidate"):
        assert f"<dt>{identity}</dt>" in html
    assert 'aria-live="polite"' in html
    assert "automatically checks the configured local models" in html
    assert "Recovery and diagnostics" in html
    assert 'data-learned-action="build"' in app_script
    assert 'data-learned-action="validate"' in app_script
    assert 'data-learned-action="rebuild"' in app_script
    assert 'data-learned-action="deactivate"' in app_script
    assert "data-learned-cancel" in app_script
    assert "data-learned-retry" in app_script
    assert "component.generation_id" in app_script
    assert "component.component_profile_digest" in app_script
    assert "Return to BM25" in app_script
    assert "continues automatically in the background" in app_script
    assert "extract and prepare it for search automatically" in app_script
    assert (
        'api("/api/v1/learned-retrieval/ollama-compatibility/status")'
        in app_script
    )
    assert "renderOllamaCompatibilityIdentity()" in app_script
    assert 'candidate.state === "compatible"' in app_script
    assert 'candidate.state === "incompatible"' in app_script
    assert "window.confirm(" in app_script
    assert "A later Ollama release will require a new check" in app_script
    assert ".status-summary" in css
    assert ".learned-readiness-list" in css
    assert ".readiness-indicator" in css
    assert '[data-state="ready"] .readiness-indicator' in css
    assert '[data-state="not_ready"] .readiness-indicator' in css
    assert '"Retrieval methods"' in chat_script
    assert '"Fusion profile"' in chat_script
    assert '"Fused results with dense support"' in chat_script
    assert "RAGI will finish this automatically" in chat_script


def test_document_summary_is_a_compact_definition_list_instead_of_cards() -> None:
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    app_script = (STATIC / "app.js").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert 'id="documents-title"' not in html
    assert '<dl id="summary" class="summary" aria-live="polite"></dl>' in html
    assert html.index('id="document-list-title"') < html.index('id="summary"')
    assert "Removing a document keeps its immutable history" not in html
    assert '<div class="summary-item"><dt>' in app_script
    assert '<div class="metric">' not in app_script
    assert ".documents-heading" not in css
    assert ".summary-item" in css
    assert ".metric {" not in css


def test_document_intake_starts_immediately_and_hides_completed_jobs() -> None:
    markup = (STATIC / "index.html").read_text(encoding="utf-8")
    script = (STATIC / "app.js").read_text(encoding="utf-8")

    assert "<span>Choose one or more files, or drop them here.</span>" in markup
    assert "Processing starts immediately and each original is retained." not in markup
    assert 'id="document-language"' not in markup
    assert "Add to processing queue" not in markup
    assert "uploadFiles([...event.target.files])" in script
    assert "uploadFiles(droppedFiles)" in script
    assert 'body.append("declared_language"' not in script
    assert 'id="upload-result" class="result" aria-live="polite"' in markup
    upload_one = script.split("async function uploadOne(", 1)[1].split("\n}\n", 1)[0]
    assert 'const statusText = card.querySelector("span")' in upload_one
    assert (
        'request.addEventListener("error", () => reject(new Error("Local upload connection failed")))'
        in upload_one
    )
    assert "statusText.textContent = userFacingErrorMessage(error.message)" in upload_one
    assert "item.reason" in script
    assert 'item.job.state !== "completed"' in script
    assert ">Clear</button>" not in script
    assert 'data-action="acknowledge"' not in script
    assert "operationalRefreshRequested" in script
    assert "while (operationalRefreshRequested)" in script


def test_document_controls_use_accessible_trash_icons_and_keep_reset_in_settings() -> None:
    markup = (STATIC / "index.html").read_text(encoding="utf-8")
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert 'id="reset-corpus"' in markup
    documents_markup = markup.split('<section id="documents"', 1)[1].split(
        '<section id="wiki"', 1
    )[0]
    status_markup = markup.split('<dialog id="status-drawer"', 1)[1]
    assert 'id="reset-corpus"' not in documents_markup
    assert 'id="reset-corpus"' in status_markup
    assert 'id="reset-corpus-status"' in status_markup
    assert 'id="corpus-mutation-status"' in markup
    assert 'data-action="remove-document"' in script
    assert 'class="danger-button icon-button"' in script
    assert 'aria-hidden="true" focusable="false"' in script
    assert '>Remove</button>' not in script
    assert ".icon-button" in css
    assert "window.confirm" in script
    assert 'method: "DELETE"' in script
    assert "/api/v1/corpus" in script
    assert "clear derived Wiki knowledge" in script


def test_chat_keeps_prior_answer_routes_in_technical_details_and_never_reexpands_expanded_requests() -> None:
    script = (STATIC / "chat.js").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")

    assert 'normalizedCurrent !== "expanded"' in script
    assert "RAGI used a fresh route" not in script
    assert 'aria-label="Prior answer use"' not in script
    assert ".memory-route" not in css
    assert "Prior answer route" in script
    assert "Saved partial checkpoint" in script


def _contrast(first: str, second: str) -> float:
    light, dark = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def _luminance(value: str) -> float:
    channels = [int(value[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
