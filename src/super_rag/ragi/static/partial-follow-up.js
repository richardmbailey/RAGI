// Only the final Ask button can hand a reviewed question to the ordinary Chat queue.
// A suggestion is public answer text. Treat it, the Topic names and every edit as text.
export function followUpRequest(message, context) {
  const {scope, working_topic_id: working, reference} = message.follow_up_offer;
  const {cards, ids, active, single, edits, guidance, settings, problem} = context;
  if (problem) return {problem};
  const changed = {problem: "Choose the same Topics and versions as the original answer to ask this follow-up."};
  if (ids.length !== scope.projects.length || scope.projects.some(p => !ids.includes(p.project_id))) return changed;
  if ((working && working !== active) || (edits && !working)) return changed;
  if (!single && Boolean(working) !== context.usingWorking) return changed;
  if (!scope.explicit_selection && !working &&
      (context.inherited?.length !== ids.length || ids.some(id => !context.inherited.includes(id)))) return changed;

  const topics = [];
  const labels = [];
  for (const project of scope.projects) {
    const id = project.project_id;
    const card = cards.find(c => c.body_id === id);
    if (!card || (id !== working && card.selected_version_id !== project.version_id)) return changed;
    const choice = {project_id: id, version_id: card.selected_version_id};
    if (single && id === working && card.is_modified && (!edits || edits !== card.working_pointer_digest)) {
      return {problem: "Select Include my edits under Topics for the next question to check the same working copy."};
    }
    if (id === working && scope.explicit_selection) {
      if (!card.working_pointer_digest) return changed;
      choice.working_pointer_digest = card.working_pointer_digest;
    }
    topics.push(choice);
    const copy = id === working ? "working copy" : "saved version " + project.version_id.slice(-8);
    const applied = message.guidance_applied?.[id];
    if (applied && (guidance.guidance_revisions?.[id] !== applied || guidance.disable_guidance)) {
      return {problem: "Check the Topic guidance. The original answer used a different setting or revision."};
    }
    labels.push(project.title + " (" + copy + (applied ? ", guidance revision " + applied : "") + ")");
  }
  const source = !scope.explicit_selection ? (working ? {working_topic_id: working} : {})
    : single ? {selection: {version: 2, topics}} : {project_ids: ids};
  const request = {...settings, ...source, ...guidance, follow_up_to: reference};
  if (message.guidance_skipped) request.disable_guidance = true;
  const options = [settings.effort + " search effort", settings.answer_detail + " detail"];
  if (message.guidance_skipped) options.push("Topic guidance skipped as before");
  return {request, summary: labels.join(", ") + " · " + options.join(" · ")};
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function button(label, action, primary = false) {
  const node = element("button", label, primary ? "" : "secondary-button");
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

function actions(...buttons) {
  const group = element("div", "", "follow-up-actions");
  group.append(...buttons);
  return group;
}

function mount(card, message, state, {current, busy, submit}) {
  const offer = message.follow_up_offer;
  const purpose = element("p", offer.purpose, "follow-up-purpose");
  const panel = element("div");
  const status = element("p", "", "follow-up-status");
  status.setAttribute("role", "status");
  card.replaceChildren(purpose, panel, status);
  let send;
  function refresh() {
    const blocked = busy();
    for (const action of panel.querySelectorAll("button,textarea")) action.disabled = blocked;
    if (state.stage !== "review") return;
    const next = current(message);
    const changed = JSON.stringify(state.request) !== JSON.stringify(next.request);
    status.textContent = next.problem || (changed ? "Your settings changed. Edit and review the question again." : "");
    send.disabled = blocked || changed || Boolean(next.problem);
  }
  function show(stage, note = "", focus = true) {
    state.stage = stage;
    purpose.hidden = stage === "kept";
    panel.replaceChildren();
    status.textContent = note;
    let destination;
    const prepare = () => show("edit");
    const cancel = () => show("offer", "Nothing was sent. Your edit is available here until you leave this chat.");
    if (stage === "kept") {
      destination = button("Show the option again", () => show("offer"));
      panel.append(actions(destination));
    } else if (stage === "edit") {
      const label = element("label", "What would you like RAGI to check?");
      const input = element("textarea");
      input.id = "follow-up-" + message.message_id;
      input.maxLength = 20000;
      input.rows = 7;
      input.value = state.text;
      input.addEventListener("input", () => {
        state.text = input.value;
        status.textContent = "";
      });
      label.htmlFor = input.id;
      const restore = () => {
        input.value = state.text = offer.question;
        status.textContent = "";
        input.focus();
      };
      const review = () => {
        if (!input.value.trim()) {
          status.textContent = "Enter a question or restore the suggestion.";
          input.focus();
          return;
        }
        const next = current(message);
        if (next.problem) {
          status.textContent = next.problem;
          return;
        }
        state.text = input.value;
        state.request = next.request;
        state.summary = next.summary;
        show("review");
      };
      panel.append(label, input, actions(button("Review the question", review, true),
        button("Restore suggestion", restore), button("Cancel", cancel)));
      destination = input;
    } else if (stage === "review") {
      const preview = element("p", state.text.trim(), "follow-up-preview");
      preview.tabIndex = -1;
      send = button("Ask follow-up", async () => {
        refresh();
        if (send.disabled) return;
        const error = await submit(message, state.text.trim(), state.request);
        if (error) status.textContent = error;
      }, true);
      panel.append(preview, element("p", state.summary, "follow-up-summary"),
        element("p", "RAGI will check these sources again in a separate question. Your original answer will stay here.", "follow-up-hint"),
        actions(send, button("Edit question", prepare), button("Cancel", cancel)));
      destination = preview;
    } else {
      destination = button("Prepare a follow-up", prepare, true);
      panel.append(actions(destination, button("Keep this answer", () => show("kept", "No follow-up has started."))),
        element("p", "A separate source check will start only if you choose Ask follow-up.", "follow-up-hint"));
    }
    refresh();
    if (focus) destination.focus();
  }
  show(state.stage, "", false);
  return {refresh, edit: text => { state.text = text; show("edit"); }};
}

export function createFollowUps(callbacks) {
  const drafts = new Map();
  const cards = new Map();
  return {
    bind(history, session, changed) {
      if (changed || session.read_only) drafts.clear();
      cards.clear();
      const answered = new Set(session.messages.filter(m => m.follow_up_to && m.job.state === "completed" && m.answer_text)
        .map(m => m.follow_up_to.digest));
      const candidates = new Map(session.messages.filter(m => m.follow_up_offer).map(m => [m.message_id, m]));
      for (const card of history.querySelectorAll(".partial-follow-up")) {
        const message = candidates.get(card.closest(".chat-message").dataset.messageId);
        if (!message || session.read_only) continue;
        const {reference, question} = message.follow_up_offer;
        const key = reference.digest;
        if (answered.has(key)) {
          drafts.delete(key);
          continue;
        }
        if (!drafts.has(key)) drafts.set(key, {stage: "offer", text: question});
        cards.set(key, mount(card, message, drafts.get(key), callbacks));
        card.hidden = false;
      }
    },
    refresh() { for (const card of cards.values()) card.refresh(); },
    recover(attempt) {
      const card = cards.get(attempt.follow_up_to.digest);
      if (card) card.edit(attempt.question);
      return Boolean(card);
    },
  };
}
