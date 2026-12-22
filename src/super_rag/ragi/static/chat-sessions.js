import { apiRequest, userFacingErrorMessage } from "/static/security.js?v=0.1.3";

const escapeHtml = value => String(value).replace(/[&<>"']/g, c => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"})[c]);

export function initializeChatSessions({isBusy, onSelect, onNew, onDeleted}) {
  const list = document.querySelector("#chat-session-list");
  const feedback = document.querySelector("#chat-sessions-feedback");
  const more = document.querySelector("#load-more-chat-sessions");
  const retry = document.querySelector("#retry-chat-sessions");
  const newChat = document.querySelector("#sidebar-new-chat");
  const title = document.querySelector("#selected-chat-title");
  const toggle = document.querySelector("#toggle-chat-sessions");
  const sidebar = document.querySelector("#chat-sessions-sidebar");
  const dialog = document.querySelector("#delete-chat-dialog");
  const confirm = document.querySelector("#confirm-delete-chat");
  const cancel = document.querySelector("#cancel-delete-chat");
  const deleteFeedback = document.querySelector("#delete-chat-feedback");
  const narrow = window.matchMedia("(max-width: 800px)");
  let rows = [], cursor = null, selected = null, generation = 0;
  let fetching = false, deleting = false, deleteTarget = null;
  let mobileOpen = false;

  function applyLayout() {
    sidebar.hidden = narrow.matches && !mobileOpen;
    toggle.setAttribute("aria-expanded", String(!sidebar.hidden));
  }
  function closeMobile() { mobileOpen = false; applyLayout(); }
  function updateBusy() {
    const busy = isBusy() || deleting;
    list.querySelectorAll("button").forEach(button => { button.disabled = busy; });
    newChat.disabled = busy;
    more.disabled = fetching;
    confirm.disabled = deleting;
    cancel.disabled = deleting;
  }
  function setSelected(id, fallback = "New chat") {
    selected = id;
    title.textContent = rows.find(row => row.session_id === id)?.title || fallback;
    list.querySelectorAll("[data-session-open]").forEach(button => {
      if (button.dataset.sessionOpen === id) button.setAttribute("aria-current", "true");
      else button.removeAttribute("aria-current");
    });
    updateBusy();
  }
  function render() {
    list.innerHTML = rows.map(row => {
      const parsed = new Date(row.updated_at);
      const date = Number.isNaN(parsed.valueOf()) ? "Saved chat" : parsed.toLocaleDateString(undefined, {day:"numeric", month:"short", year:"numeric"});
      const label = row.originating_body_label && !row.originating_body_label.startsWith("knowledge-body:") && !row.originating_body_label.startsWith("Historical body")
        ? row.originating_body_label : (row.read_only ? "Earlier topic" : "Current topic");
      return `<li class="chat-session-row"><button type="button" class="chat-session-open" data-session-open="${escapeHtml(row.session_id)}" aria-label="Open chat: ${escapeHtml(row.title)}"><strong>${escapeHtml(row.title)}</strong><small>${escapeHtml(date)} · ${escapeHtml(label)}${row.read_only ? " · Read-only" : ""}</small></button><button type="button" class="chat-session-delete" data-session-delete="${escapeHtml(row.session_id)}" aria-label="Delete chat: ${escapeHtml(row.title)}">Delete</button></li>`;
    }).join("");
    setSelected(selected, title.textContent);
  }
  async function refresh({append = false} = {}) {
    if (append && (!cursor || fetching)) return;
    const requestGeneration = ++generation;
    fetching = true; updateBusy(); retry.hidden = true;
    feedback.textContent = "Loading saved chats…";
    try {
      const payload = await apiRequest(`/api/v1/chat/sessions${append ? `?cursor=${encodeURIComponent(cursor)}` : ""}`);
      if (requestGeneration !== generation) return;
      rows = append ? [...new Map([...rows, ...payload.items].map(row => [row.session_id, row])).values()] : payload.items;
      cursor = payload.next_cursor;
      more.hidden = !cursor;
      feedback.textContent = rows.length ? "" : "Your saved chats will appear here.";
      render();
    } catch (error) {
      if (requestGeneration !== generation) return;
      if (append && error.message === "session_history_changed") {
        fetching = false;
        return refresh();
      }
      feedback.textContent = "Could not load saved chats. Your open conversation is unchanged.";
      retry.hidden = false;
    } finally {
      if (requestGeneration === generation) { fetching = false; updateBusy(); }
    }
  }
  list.addEventListener("click", async event => {
    if (isBusy() || deleting) return;
    const open = event.target.closest("[data-session-open]");
    if (open) { if (await onSelect(open.dataset.sessionOpen)) closeMobile(); return; }
    const remove = event.target.closest("[data-session-delete]");
    if (!remove) return;
    deleteTarget = rows.find(row => row.session_id === remove.dataset.sessionDelete);
    if (!deleteTarget) return;
    document.querySelector("#delete-chat-name").textContent = deleteTarget.title;
    deleteFeedback.textContent = "";
    dialog.showModal(); cancel.focus();
  });
  cancel.addEventListener("click", () => dialog.close());
  dialog.addEventListener("cancel", event => { if (deleting) event.preventDefault(); });
  confirm.addEventListener("click", async () => {
    if (!deleteTarget || isBusy() || deleting) return;
    const id = deleteTarget.session_id;
    deleting = true; updateBusy(); deleteFeedback.textContent = "Removing chat from history…";
    try {
      await apiRequest(`/api/v1/chat/sessions/${encodeURIComponent(id)}`, {method:"DELETE"});
      dialog.close();
      await onDeleted(id);
      await refresh();
      const selectedButton = [...list.querySelectorAll("[data-session-open]")].find(button => button.dataset.sessionOpen === selected);
      (selectedButton || newChat).focus();
    } catch (error) {
      deleteFeedback.textContent = userFacingErrorMessage(error.message);
    } finally { deleting = false; updateBusy(); }
  });
  newChat.addEventListener("click", async () => { if (await onNew()) closeMobile(); });
  more.addEventListener("click", () => refresh({append:true}));
  retry.addEventListener("click", () => refresh());
  toggle.addEventListener("click", () => { mobileOpen = !mobileOpen; applyLayout(); });
  narrow.addEventListener("change", () => { mobileOpen = false; applyLayout(); });
  applyLayout();
  refresh();
  return {refresh, setSelected, updateBusy};
}
